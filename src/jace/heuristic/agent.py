"""Standalone ``JaceHeuristic`` agent covering all ``managym`` action spaces.

Combines fast general rules (color-aware land sequencing, full-turn mana subset
packing, keyword-aware combat exchange and multi-blocker solving, and TLA
action-space handlers) with selective 1-ply ``env.clone_env()`` lookahead on
contested main-phase choices, combat tricks, modals, and multi-target prompts.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import managym

from jace.heuristic.actions import (
    choose_discard,
    choose_legend_rule,
    choose_mulligan,
    choose_pay_or_not,
    choose_scry,
    choose_waterbend,
    is_mulligan_prompt,
)
from jace.heuristic.board_eval import score_permanent
from jace.heuristic.combat import (
    choose_attacker_action,
    choose_blocker_action,
    rank_removal_target,
)
from jace.heuristic.knowledge import AbilityProfile, CardProfile, ManaCostSpec, Polarity, load_card_knowledge
from jace.heuristic.lookahead import choose_via_1ply
from jace.heuristic.mana import (
    ManaPlayOption,
    can_pay_cost,
    choose_land_play,
    estimate_card_play_value,
    merge_costs,
    pick_mana_packed_play,
    untapped_land_masks,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_MAX_MAIN_LOOKAHEAD = 4
_MAX_INSTANT_LOOKAHEAD = 3
_CYCLING_LAND_CEIL = 4
_BURN_FACE_LIFE_CEIL = 6
_SIMPLE_SPACE_HANDLERS = (
    (managym.ActionSpaceEnum.SCRY, choose_scry),
    (managym.ActionSpaceEnum.DISCARD, choose_discard),
    (managym.ActionSpaceEnum.WATERBEND, choose_waterbend),
    (managym.ActionSpaceEnum.LEGEND_RULE, choose_legend_rule),
    (managym.ActionSpaceEnum.PAY_OR_NOT, choose_pay_or_not),
)
_LOOKAHEAD_SECONDARY_SPACES = (managym.ActionSpaceEnum.LOOK_AND_SELECT,)
_MAIN_PHASES = (managym.PhaseEnum.PRECOMBAT_MAIN, managym.PhaseEnum.POSTCOMBAT_MAIN)


def _pass_index(actions: Sequence[managym.Action]) -> int:
    for idx, act in enumerate(actions):
        if act.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY:
            return idx
    return len(actions) - 1


def _decline_index(actions: Sequence[managym.Action]) -> int | None:
    for idx, act in enumerate(actions):
        if act.action_type == managym.ActionEnum.DECLINE_CHOICE:
            return idx
    return None


def _is_cast_worth_considering(
    profile: CardProfile | None,
    *,
    obs: managym.Observation,
    in_blockers_window: bool,
    in_opp_end: bool = False,
) -> bool:
    if profile is None:
        return True
    if profile.requires_in_combat_target:
        opp_in_combat = any(
            p.characteristics.card_types.is_creature and (p.attacking or p.blocking) for p in obs.opponent_permanents
        )
        if not opp_in_combat:
            return False
    if profile.polarity == "harmful":
        has_opp_creature = any(p.characteristics.card_types.is_creature for p in obs.opponent_permanents)
        face_ok = profile.can_target_player and (in_opp_end or int(obs.opponent.life) <= _BURN_FACE_LIFE_CEIL)
        if not has_opp_creature and not face_ok:
            return False
    return not (profile.is_combat_trick and not in_blockers_window)


def _cost_spec_from_card(card: managym.Card, profile: CardProfile | None) -> ManaCostSpec:
    if profile is not None:
        return profile.mana_cost
    mc = card.characteristics.mana_cost
    raw = [int(x) for x in mc.cost]
    pips = (raw[0], raw[1], raw[2], raw[3], raw[4], raw[5])
    mv = int(mc.mana_value)
    return ManaCostSpec(pips=pips, generic=max(0, mv - sum(pips)), mana_value=mv)


def _ability_for_action(
    act: managym.Action,
    *,
    cards: dict[int, managym.Card],
    my_perms: dict[int, managym.Permanent],
    knowledge: dict[str, CardProfile],
) -> tuple[managym.Permanent | None, bool, AbilityProfile | None]:
    if not act.focus or act.ability_index is None:
        return None, False, None
    fid = int(act.focus[0])
    perm = my_perms.get(fid)
    from_hand = False
    if perm is not None:
        name = perm.characteristics.name
    elif (card := cards.get(fid)) is not None:
        name = card.characteristics.name
        from_hand = True
    else:
        return None, False, None
    profile = knowledge.get(name)
    if profile is None:
        return perm, from_hand, None
    ab_idx = int(act.ability_index)
    ability = next((item for item in profile.activated_abilities if item.index == ab_idx), None)
    return perm, from_hand, ability


def _score_permanent_ability(
    act_idx: int,
    *,
    perm: managym.Permanent,
    ability: AbilityProfile,
    obs: managym.Observation,
    in_own_main: bool,
    in_opp_end: bool,
) -> ManaPlayOption | None:
    is_creature = perm.characteristics.card_types.is_creature
    if ability.is_equip:
        has_creature = any(p.characteristics.card_types.is_creature for p in obs.agent_permanents)
        if in_own_main and has_creature and perm.attached_to is None:
            return ManaPlayOption(action_index=act_idx, cost=ability.cost, value=2.4, precombat_ok=True)
        return None
    if is_creature and (ability.sacrifice_source or (ability.tap_source and in_own_main)):
        return None
    has_opp_creature = any(p.characteristics.card_types.is_creature for p in obs.opponent_permanents)
    if ability.is_mana_sink and (in_own_main or in_opp_end) and (ability.polarity != "harmful" or has_opp_creature):
        return ManaPlayOption(action_index=act_idx, cost=ability.cost, value=1.8, precombat_ok=False)
    return None


def _score_ability_option(
    act_idx: int,
    *,
    perm: managym.Permanent | None,
    from_hand: bool,
    ability: AbilityProfile,
    obs: managym.Observation,
    in_own_main: bool,
    in_opp_end: bool,
) -> ManaPlayOption | None:
    if from_hand:
        lands = sum(1 for p in obs.agent_permanents if p.characteristics.card_types.is_land)
        if ability.is_mana_sink and (in_opp_end or (in_own_main and lands <= _CYCLING_LAND_CEIL)):
            return ManaPlayOption(action_index=act_idx, cost=ability.cost, value=2.3, precombat_ok=False)
        return None
    if perm is None:
        return None
    return _score_permanent_ability(
        act_idx, perm=perm, ability=ability, obs=obs, in_own_main=in_own_main, in_opp_end=in_opp_end
    )


def _evaluate_main_cast(
    idx: int,
    act: managym.Action,
    *,
    cards: dict[int, managym.Card],
    knowledge: dict[str, CardProfile],
    obs: managym.Observation,
) -> tuple[ManaPlayOption | None, bool]:
    card = cards.get(int(act.focus[0])) if act.focus else None
    if card is None:
        return None, False
    prof = knowledge.get(card.characteristics.name)
    if not _is_cast_worth_considering(prof, obs=obs, in_blockers_window=False):
        return None, False
    opt = ManaPlayOption(
        action_index=idx,
        cost=_cost_spec_from_card(card, prof),
        value=estimate_card_play_value(card, prof, obs=obs),
        precombat_ok=True,
    )
    needs_eval = prof is not None and prof.polarity in {"ambiguous", "harmful"}
    return opt, needs_eval


def _evaluate_main_action(
    idx: int,
    act: managym.Action,
    *,
    cards: dict[int, managym.Card],
    my_perms: dict[int, managym.Permanent],
    knowledge: dict[str, CardProfile],
    obs: managym.Observation,
) -> tuple[ManaPlayOption | None, bool]:
    if act.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL:
        return _evaluate_main_cast(idx, act, cards=cards, knowledge=knowledge, obs=obs)
    if act.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY and not act.is_mana_ability:
        perm, from_hand, ab = _ability_for_action(act, cards=cards, my_perms=my_perms, knowledge=knowledge)
        if ab is not None:
            opt = _score_ability_option(
                idx, perm=perm, from_hand=from_hand, ability=ab, obs=obs, in_own_main=True, in_opp_end=False
            )
            if opt is not None:
                return opt, True
    return None, False


def _collect_main_options(
    obs: managym.Observation,
    *,
    knowledge: dict[str, CardProfile],
) -> tuple[list[ManaPlayOption], bool]:
    cards = {int(c.id): c for c in obs.agent_cards}
    my_perms = {int(p.id): p for p in obs.agent_permanents}
    options: list[ManaPlayOption] = []
    needs_eval = False
    for idx, act in enumerate(obs.action_space.actions):
        opt, flag = _evaluate_main_action(idx, act, cards=cards, my_perms=my_perms, knowledge=knowledge, obs=obs)
        if opt is not None:
            options.append(opt)
            needs_eval = needs_eval or flag
    return options, needs_eval


def _evaluate_instant_cast(
    act: managym.Action,
    *,
    cards: dict[int, managym.Card],
    knowledge: dict[str, CardProfile],
    obs: managym.Observation,
    in_attackers_window: bool,
    in_blockers_window: bool,
    in_opp_end: bool,
) -> float | None:
    card = cards.get(int(act.focus[0])) if act.focus else None
    if card is None:
        return None
    prof = knowledge.get(card.characteristics.name)
    if not _is_cast_worth_considering(prof, obs=obs, in_blockers_window=in_blockers_window, in_opp_end=in_opp_end):
        return None
    if in_opp_end and (prof is None or not prof.is_combat_trick):
        return estimate_card_play_value(card, prof, obs=obs)
    if in_blockers_window and prof is not None and (prof.is_combat_trick or prof.polarity in {"harmful", "ambiguous"}):
        return estimate_card_play_value(card, prof, obs=obs)
    if in_attackers_window and (prof is None or not prof.is_combat_trick):
        return estimate_card_play_value(card, prof, obs=obs)
    return None


def _evaluate_instant_action(
    idx: int,
    act: managym.Action,
    *,
    cards: dict[int, managym.Card],
    my_perms: dict[int, managym.Permanent],
    knowledge: dict[str, CardProfile],
    obs: managym.Observation,
    in_attackers_window: bool,
    in_blockers_window: bool,
    in_opp_end: bool,
) -> float | None:
    if act.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL:
        return _evaluate_instant_cast(
            act,
            cards=cards,
            knowledge=knowledge,
            obs=obs,
            in_attackers_window=in_attackers_window,
            in_blockers_window=in_blockers_window,
            in_opp_end=in_opp_end,
        )
    if act.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY and not act.is_mana_ability:
        perm, from_hand, ab = _ability_for_action(act, cards=cards, my_perms=my_perms, knowledge=knowledge)
        if ab is None:
            return None
        if (
            in_blockers_window
            and ab.is_combat_pump
            and perm is not None
            and perm.characteristics.card_types.is_creature
            and (perm.attacking or perm.blocking)
        ):
            return 2.0
        opt = _score_ability_option(
            idx, perm=perm, from_hand=from_hand, ability=ab, obs=obs, in_own_main=False, in_opp_end=in_opp_end
        )
        return None if opt is None else opt.value
    return None


def _collect_instant_options(
    obs: managym.Observation,
    *,
    knowledge: dict[str, CardProfile],
    in_attackers_window: bool,
    in_blockers_window: bool,
    in_opp_end: bool,
) -> list[int]:
    cards = {int(c.id): c for c in obs.agent_cards}
    my_perms = {int(p.id): p for p in obs.agent_permanents}
    scored: list[tuple[float, int]] = []
    for idx, act in enumerate(obs.action_space.actions):
        val = _evaluate_instant_action(
            idx,
            act,
            cards=cards,
            my_perms=my_perms,
            knowledge=knowledge,
            obs=obs,
            in_attackers_window=in_attackers_window,
            in_blockers_window=in_blockers_window,
            in_opp_end=in_opp_end,
        )
        if val is not None:
            scored.append((val, idx))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [idx for _, idx in scored]


def _lookup_object_name(obs: managym.Observation, obj_id: int) -> str | None:
    card = next((c for c in obs.agent_cards if int(c.id) == obj_id), None)
    if card is not None:
        return card.characteristics.name
    perm = next((p for p in (*obs.agent_permanents, *obs.opponent_permanents) if int(p.id) == obj_id), None)
    return perm.characteristics.name if perm is not None else None


def _source_from_continuation(obs: managym.Observation) -> tuple[str | None, int | None]:
    raw = obs.continuation_json()
    frames = json.loads(raw) if raw else None
    if not isinstance(frames, list):
        return None, None
    for frame in reversed(frames):
        source = frame.get("source") if isinstance(frame, dict) else None
        obj_id = source.get("object") if isinstance(source, dict) else None
        name = _lookup_object_name(obs, int(obj_id)) if isinstance(obj_id, int) else None
        if name is not None:
            ab = frame.get("ability")
            return name, (int(ab) if isinstance(ab, int) else None)
    return None, None


def _source_name_for_target(obs: managym.Observation) -> tuple[str | None, int | None]:
    if obs.stack_objects:
        top = obs.stack_objects[-1]
        if top.characteristics is not None:
            return top.characteristics.name, (int(top.ability_index) if top.ability_index is not None else None)
    if obs.action_space.focus:
        name = _lookup_object_name(obs, int(obs.action_space.focus[0]))
        if name is not None:
            return name, None
    return _source_from_continuation(obs)


def _active_stack_polarity(
    obs: managym.Observation,
    knowledge: dict[str, CardProfile],
) -> tuple[Polarity, bool]:
    name, ab_idx = _source_name_for_target(obs)
    prof = knowledge.get(name) if name is not None else None
    if prof is None:
        return "ambiguous", False
    if ab_idx is not None:
        for ab in prof.activated_abilities:
            if ab.index == ab_idx:
                return ab.polarity, False
    use_trig = prof.polarity == "neutral" and prof.trigger_polarity != "neutral"
    return (prof.trigger_polarity if use_trig else prof.polarity), prof.targets_own_land


def _score_permanent_target(
    tid: int,
    *,
    obs: managym.Observation,
    polarity: Polarity,
    own_land: bool,
) -> float:
    opp_perm = next((p for p in obs.opponent_permanents if int(p.id) == tid), None)
    if opp_perm is not None:
        val = rank_removal_target(opp_perm)
        return val + 5.0 if polarity in {"harmful", "ambiguous"} else -val - 5.0
    my_perm = next((p for p in obs.agent_permanents if int(p.id) == tid), None)
    if my_perm is None:
        return 0.0
    if own_land and my_perm.characteristics.card_types.is_land:
        return 5.0 + (1.0 if not my_perm.tapped else 0.0)
    val = score_permanent(my_perm)
    return -val - 10.0 if polarity in {"harmful", "ambiguous"} else val + 3.0


def _score_target_candidate(
    act: managym.Action,
    *,
    obs: managym.Observation,
    polarity: Polarity,
    own_land: bool,
) -> float:
    if not act.focus:
        return -50.0
    tid = int(act.focus[0])
    if tid == int(obs.opponent.id):
        return 3.0 if polarity in {"harmful", "ambiguous"} else -50.0
    if tid == int(obs.agent.id):
        return -100.0 if polarity in {"harmful", "ambiguous"} else 2.0
    return _score_permanent_target(tid, obs=obs, polarity=polarity, own_land=own_land)


class JaceHeuristic:
    label = "JaceHeuristic"
    needs_decision_memory = False

    def __init__(self, *, use_lookahead: bool = True) -> None:
        self._knowledge = load_card_knowledge()
        self._use_lookahead = use_lookahead

    def _needs_main_lookahead(
        self,
        obs: managym.Observation,
        *,
        options: Sequence[ManaPlayOption],
        needs_eval: bool,
    ) -> bool:
        if needs_eval:
            return True
        if len(options) < 2:  # noqa: PLR2004 -- single castable creature needs no lookahead
            return False
        masks = untapped_land_masks(obs, self._knowledge)
        pool = [int(x) for x in obs.agent.mana]
        return not can_pay_cost(merge_costs(options), source_masks=masks, pool=pool)

    def _choose_main_priority(self, obs: managym.Observation, *, env: managym.Env | None, pass_idx: int) -> int:
        if obs.stack_objects:
            return pass_idx
        options, needs_eval = _collect_main_options(obs, knowledge=self._knowledge)
        if not options:
            return pass_idx
        if (
            env is not None
            and self._use_lookahead
            and self._needs_main_lookahead(obs, options=options, needs_eval=needs_eval)
        ):
            top = sorted(options, key=lambda o: (o.value, o.cost.mana_value), reverse=True)[:_MAX_MAIN_LOOKAHEAD]
            # Put pass_idx first so zero-EV ties prefer passing and cannot loop on 0-mana abilities.
            cands = [pass_idx, *(opt.action_index for opt in top if opt.action_index != pass_idx)]
            return choose_via_1ply(env, obs, candidates=cands, fast_choose=self.select_action, followup_main_casts=1)
        packed = pick_mana_packed_play(obs, options=options, knowledge=self._knowledge)
        return pass_idx if packed is None else packed

    def _choose_priority(self, obs: managym.Observation, *, env: managym.Env | None) -> int:
        actions = obs.action_space.actions
        pass_idx = _pass_index(actions)
        land_actions = [(i, a) for i, a in enumerate(actions) if a.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND]
        if land_actions:
            return choose_land_play(obs, land_actions=land_actions, knowledge=self._knowledge)

        is_own_turn = int(obs.turn.active_player_id) == int(obs.agent.id)
        if is_own_turn and obs.turn.phase in _MAIN_PHASES:
            return self._choose_main_priority(obs, env=env, pass_idx=pass_idx)

        step = obs.turn.step
        any_attacking = any(p.attacking for p in (*obs.agent_permanents, *obs.opponent_permanents))
        in_attackers = step == managym.StepEnum.COMBAT_DECLARE_ATTACKERS and any_attacking
        in_blockers = step == managym.StepEnum.COMBAT_DECLARE_BLOCKERS and any_attacking
        in_opp_end = (not is_own_turn) and step == managym.StepEnum.ENDING_END and not obs.stack_objects
        if not (in_attackers or in_blockers or in_opp_end):
            return pass_idx
        cands = _collect_instant_options(
            obs,
            knowledge=self._knowledge,
            in_attackers_window=in_attackers,
            in_blockers_window=in_blockers,
            in_opp_end=in_opp_end,
        )
        if not cands:
            return pass_idx
        if env is not None and self._use_lookahead:
            return choose_via_1ply(
                env,
                obs,
                candidates=[pass_idx, *cands[:_MAX_INSTANT_LOOKAHEAD]],
                fast_choose=self.select_action,
                resolve_combat_damage=in_blockers,
            )
        return cands[0]

    def _choose_target(self, obs: managym.Observation, *, env: managym.Env | None) -> int:
        actions = obs.action_space.actions
        if env is not None and self._use_lookahead and len(actions) > 1:
            return choose_via_1ply(env, obs, candidates=list(range(len(actions))), fast_choose=self.select_action)
        polarity, own_land = _active_stack_polarity(obs, self._knowledge)
        decline = _decline_index(actions)
        best_idx = 0
        best_score = float("-inf")
        for idx, act in enumerate(actions):
            if act.action_type == managym.ActionEnum.DECLINE_CHOICE:
                continue
            score = _score_target_candidate(act, obs=obs, polarity=polarity, own_land=own_land)
            if score > best_score:
                best_score = score
                best_idx = idx
        return decline if decline is not None and best_score < 0.0 else best_idx

    def _choose_modal(self, obs: managym.Observation, *, env: managym.Env | None) -> int:
        actions = obs.action_space.actions
        if is_mulligan_prompt(actions):
            return choose_mulligan(obs)
        if env is not None and self._use_lookahead:
            return choose_via_1ply(env, obs, candidates=list(range(len(actions))), fast_choose=self.select_action)
        return 0

    def _dispatch_complex_space(
        self,
        obs: managym.Observation,
        *,
        space: managym.ActionSpaceEnum,
        env: managym.Env | None,
    ) -> int:
        if space == managym.ActionSpaceEnum.PRIORITY:
            return self._choose_priority(obs, env=env)
        if space in (managym.ActionSpaceEnum.DECLARE_ATTACKER, managym.ActionSpaceEnum.DECLARE_BLOCKER):
            combat_fn = (
                choose_attacker_action if space == managym.ActionSpaceEnum.DECLARE_ATTACKER else choose_blocker_action
            )
            return combat_fn(obs)[0]
        if space == managym.ActionSpaceEnum.CHOOSE_TARGET:
            return self._choose_target(obs, env=env)
        if space == managym.ActionSpaceEnum.MODAL:
            return self._choose_modal(obs, env=env)
        if env is not None and self._use_lookahead and space in _LOOKAHEAD_SECONDARY_SPACES:
            return choose_via_1ply(
                env, obs, candidates=list(range(len(obs.action_space.actions))), fast_choose=self.select_action
            )
        return 0

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        if len(obs.action_space.actions) <= 1:
            return 0
        space = obs.action_space.action_space_type
        for target_space, handler in _SIMPLE_SPACE_HANDLERS:
            if space == target_space:
                return handler(obs)
        return self._dispatch_complex_space(obs, space=space, env=env)

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]:
        count = len(obs.action_space.actions)
        if count <= 0:
            return [], None
        chosen = self.select_action(obs, env=env)
        probs = [0.0] * count
        probs[chosen] = 1.0
        return probs, None


__all__ = ["JaceHeuristic"]

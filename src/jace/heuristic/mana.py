"""Color-aware mana matching, land sequencing, and full-turn spell packing.

Solves exact 5-color plus hybrid pip feasibility across untapped lands and pooled
mana, schedules enters-tapped lands on non-critical turns, packs full-turn spell
and ability subsets to minimize unspent mana, and defaults non-haste board plays
to Postcombat Main.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import managym

from jace.heuristic.board_eval import score_creature, score_permanent
from jace.heuristic.knowledge import CardProfile, ColorVec, ManaCostSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

_COLOR_COUNT = 6
_SUBSET_CAP = 7
_ANY_MASK = (1 << 5) - 1


def _source_mask(profile: CardProfile | None) -> int:
    if profile is None:
        return 1 << 5
    if profile.produces_any_color:
        return _ANY_MASK
    mask = 0
    for vec in profile.mana_outputs:
        for color_idx, amount in enumerate(vec):
            if amount > 0:
                mask |= 1 << color_idx
    return mask or (1 << 5)


def untapped_land_masks(
    obs: managym.Observation,
    knowledge: dict[str, CardProfile],
) -> list[int]:
    masks: list[int] = []
    for perm in obs.agent_permanents:
        if perm.tapped:
            continue
        ch = perm.characteristics
        if ch.card_types.is_land:
            masks.append(_source_mask(knowledge.get(ch.name)))
    return masks


def _build_required_masks(cost: ManaCostSpec) -> list[int]:
    reqs: list[int] = []
    for color_idx, count in enumerate(cost.pips):
        reqs.extend([1 << color_idx] * count)
    for c_a, c_b in cost.hybrid:
        reqs.append((1 << c_a) | (1 << c_b))
    return reqs


def _match_pips(reqs: list[int], masks: list[int]) -> bool:
    if len(reqs) > len(masks):
        return False
    matched: list[int] = [-1] * len(masks)
    for req_idx, req_mask in enumerate(reqs):
        seen = [False] * len(masks)
        if not _augment(req_idx, req_mask, reqs=reqs, masks=masks, matched=matched, seen=seen):
            return False
    return True


def _augment(
    req_idx: int,
    req_mask: int,
    *,
    reqs: list[int],
    masks: list[int],
    matched: list[int],
    seen: list[bool],
) -> bool:
    for src_idx, src_mask in enumerate(masks):
        if seen[src_idx] or not (src_mask & req_mask):
            continue
        seen[src_idx] = True
        prev = matched[src_idx]
        if prev == -1 or _augment(prev, reqs[prev], reqs=reqs, masks=masks, matched=matched, seen=seen):
            matched[src_idx] = req_idx
            return True
    return False


def can_pay_cost(cost: ManaCostSpec, *, source_masks: list[int], pool: Sequence[int]) -> bool:
    total_available = len(source_masks) + sum(pool)
    if total_available < cost.mana_value:
        return False
    rem_pips = list(cost.pips)
    for idx in range(min(_COLOR_COUNT, len(pool))):
        used = min(rem_pips[idx], int(pool[idx]))
        rem_pips[idx] -= used
    adjusted = ManaCostSpec(
        pips=(rem_pips[0], rem_pips[1], rem_pips[2], rem_pips[3], rem_pips[4], rem_pips[5]),
        generic=cost.generic,
        mana_value=cost.mana_value,
        hybrid=cost.hybrid,
        has_x=cost.has_x,
    )
    return _match_pips(_build_required_masks(adjusted), source_masks)


def _hand_pip_demand(cards: Sequence[managym.Card], knowledge: dict[str, CardProfile]) -> list[int]:
    demand = [0] * _COLOR_COUNT
    for card in cards:
        ch = card.characteristics
        if ch.card_types.is_land:
            continue
        profile = knowledge.get(ch.name)
        pips: ColorVec = profile.mana_cost.pips if profile is not None else (0, 0, 0, 0, 0, 0)
        for idx in range(_COLOR_COUNT):
            demand[idx] += pips[idx]
    return demand


def _max_castable_mana(
    cards: Sequence[managym.Card],
    *,
    source_masks: list[int],
    pool: Sequence[int],
    knowledge: dict[str, CardProfile],
) -> int:
    best = 0
    for card in cards:
        ch = card.characteristics
        if ch.card_types.is_land:
            continue
        profile = knowledge.get(ch.name)
        if profile is not None and can_pay_cost(profile.mana_cost, source_masks=source_masks, pool=pool):
            best = max(best, profile.mana_cost.mana_value)
    return best


def _score_land_choice(
    card: managym.Card,
    *,
    hand: Sequence[managym.Card],
    base_masks: list[int],
    pool: Sequence[int],
    demand: list[int],
    knowledge: dict[str, CardProfile],
    untapped_best_now: int,
) -> float:
    profile = knowledge.get(card.characteristics.name)
    enters_tapped = profile.enters_tapped if profile is not None else False
    land_mask = _source_mask(profile)
    masks_now = base_masks if enters_tapped else [*base_masks, land_mask]
    masks_next = [*base_masks, land_mask]
    cast_now = _max_castable_mana(hand, source_masks=masks_now, pool=pool, knowledge=knowledge)
    cast_next = _max_castable_mana(hand, source_masks=masks_next, pool=pool, knowledge=knowledge)
    existing_union = 0
    for mask in base_masks:
        existing_union |= mask
    missing_bonus = sum(
        demand[idx] * (1.2 if not (existing_union & (1 << idx)) else 0.25) for idx in range(5) if land_mask & (1 << idx)
    )
    tapped_bonus = 1.6 if enters_tapped and cast_now >= untapped_best_now else 0.0
    if enters_tapped and cast_now < untapped_best_now:
        tapped_bonus = -3.0
    return cast_now * 2.5 + cast_next * 0.7 + missing_bonus + tapped_bonus


def _best_untapped_castable(
    land_cards: Sequence[managym.Card],
    *,
    hand: Sequence[managym.Card],
    base_masks: list[int],
    pool: Sequence[int],
    knowledge: dict[str, CardProfile],
) -> int:
    best_now = _max_castable_mana(hand, source_masks=base_masks, pool=pool, knowledge=knowledge)
    for card in land_cards:
        prof = knowledge.get(card.characteristics.name)
        if prof is not None and not prof.enters_tapped:
            cand = _max_castable_mana(
                hand,
                source_masks=[*base_masks, _source_mask(prof)],
                pool=pool,
                knowledge=knowledge,
            )
            best_now = max(best_now, cand)
    return best_now


def choose_land_play(
    obs: managym.Observation,
    *,
    land_actions: Sequence[tuple[int, managym.Action]],
    knowledge: dict[str, CardProfile],
) -> int:
    if len(land_actions) == 1:
        return land_actions[0][0]
    hand = [card for card in obs.agent_cards if card.zone == managym.ZoneEnum.HAND]
    by_id = {int(card.id): card for card in hand}
    base_masks = untapped_land_masks(obs, knowledge)
    pool = [int(x) for x in obs.agent.mana]
    demand = _hand_pip_demand(hand, knowledge)
    cand_pairs = [
        (act_idx, card)
        for act_idx, act in land_actions
        if act.focus and (card := by_id.get(int(act.focus[0]))) is not None
    ]
    if not cand_pairs:
        return land_actions[0][0]
    untapped_best = _best_untapped_castable(
        [card for _, card in cand_pairs],
        hand=hand,
        base_masks=base_masks,
        pool=pool,
        knowledge=knowledge,
    )
    return max(
        cand_pairs,
        key=lambda pair: _score_land_choice(
            pair[1],
            hand=hand,
            base_masks=base_masks,
            pool=pool,
            demand=demand,
            knowledge=knowledge,
            untapped_best_now=untapped_best,
        ),
    )[0]


@dataclass(frozen=True, slots=True)
class ManaPlayOption:
    action_index: int
    cost: ManaCostSpec
    value: float
    precombat_ok: bool


def merge_costs(items: Sequence[ManaPlayOption]) -> ManaCostSpec:
    pips = [0] * _COLOR_COUNT
    generic = 0
    mv = 0
    hybrid: list[tuple[int, int]] = []
    for item in items:
        for idx in range(_COLOR_COUNT):
            pips[idx] += item.cost.pips[idx]
        generic += item.cost.generic
        mv += item.cost.mana_value
        hybrid.extend(item.cost.hybrid)
    return ManaCostSpec(
        pips=(pips[0], pips[1], pips[2], pips[3], pips[4], pips[5]),
        generic=generic,
        mana_value=mv,
        hybrid=tuple(hybrid),
    )


def pick_mana_packed_play(
    obs: managym.Observation,
    *,
    options: Sequence[ManaPlayOption],
    knowledge: dict[str, CardProfile],
) -> int | None:
    if not options:
        return None
    ranked = sorted(options, key=lambda opt: (opt.value, opt.cost.mana_value), reverse=True)[:_SUBSET_CAP]
    source_masks = untapped_land_masks(obs, knowledge)
    pool = [int(x) for x in obs.agent.mana]
    best_subset: list[ManaPlayOption] = []
    best_score = 0.0
    for mask in range(1, 1 << len(ranked)):
        subset = [ranked[i] for i in range(len(ranked)) if mask & (1 << i)]
        merged = merge_costs(subset)
        if not can_pay_cost(merged, source_masks=source_masks, pool=pool):
            continue
        score = sum(item.value for item in subset) + 0.85 * merged.mana_value
        if score > best_score:
            best_score = score
            best_subset = subset
    if not best_subset:
        return ranked[0].action_index
    best_subset.sort(key=lambda item: (item.cost.mana_value, item.value), reverse=True)
    return best_subset[0].action_index


def _score_noncreature_play(profile: CardProfile, *, mv: int, obs: managym.Observation) -> float:
    if profile.polarity == "harmful":
        opp_creatures = [p for p in obs.opponent_permanents if p.characteristics.card_types.is_creature]
        return max((score_permanent(p) for p in opp_creatures), default=-1.5) + 0.5
    if profile.polarity == "proactive":
        return 2.0 + 0.55 * mv
    if profile.is_equipment:
        return 1.8 + 0.35 * mv
    return (1.4 if profile.polarity == "beneficial" else 1.0) + 0.35 * mv


def estimate_card_play_value(card: managym.Card, profile: CardProfile | None, *, obs: managym.Observation) -> float:
    ch = card.characteristics
    mv = int(ch.mana_cost.mana_value)
    if ch.card_types.is_creature:
        return score_creature(power=int(ch.power), toughness=int(ch.toughness), keywords=ch.keywords, mana_value=mv)
    if profile is None:
        return 1.2 + 0.4 * mv
    return _score_noncreature_play(profile, mv=mv, obs=obs)


__all__ = [
    "ManaPlayOption",
    "can_pay_cost",
    "choose_land_play",
    "estimate_card_play_value",
    "merge_costs",
    "pick_mana_packed_play",
    "untapped_land_masks",
]

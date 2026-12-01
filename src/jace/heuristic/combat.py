"""Keyword-aware combat simulation, joint attack wave planning, and multi-blocker solving.

Evaluates single blocks, double-blocks, and menace-legal pairs using exact
first strike, double strike, deathtouch, trample, lifelink, and indestructible
rules, and solves joint attacker waves against the opponent's optimal blocking
response plus crack-back lethal risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from jace.heuristic.board_eval import life_value, score_creature, score_permanent

if TYPE_CHECKING:
    from collections.abc import Sequence

    import managym

_MAX_ATTACKERS_SEARCH = 5
_MAX_BLOCKERS_SEARCH = 5
_MAX_BLOCKERS_PER_ATTACKER = 2
_MAX_BLOCK_NODES = 1200
_MENACE_MIN_BLOCKERS = 2
_VIGILANCE_ATTACK_MIN = -0.45
_STANDARD_ATTACK_MIN = -0.15
_COUNTER_LETHAL_LIFE_MULT = 3.5


@dataclass(frozen=True, slots=True)
class CreatureStats:
    perm_id: int
    power: int
    toughness: int
    damage: int
    value: float
    flying: bool
    reach: bool
    first_strike: bool
    double_strike: bool
    deathtouch: bool
    lifelink: bool
    menace: bool
    trample: bool
    vigilance: bool
    indestructible: bool
    defender: bool


def extract_stats(perm: managym.Permanent) -> CreatureStats:
    ch = perm.characteristics
    kw = ch.keywords
    return CreatureStats(
        perm_id=int(perm.id),
        power=max(0, int(ch.power)),
        toughness=int(ch.toughness),
        damage=int(perm.damage),
        value=score_permanent(perm),
        flying=bool(kw.flying),
        reach=bool(kw.reach),
        first_strike=bool(kw.first_strike),
        double_strike=bool(kw.double_strike),
        deathtouch=bool(kw.deathtouch),
        lifelink=bool(kw.lifelink),
        menace=bool(kw.menace),
        trample=bool(kw.trample),
        vigilance=bool(kw.vigilance),
        indestructible=bool(kw.indestructible),
        defender=bool(kw.defender),
    )


def _lethal_needed(target: CreatureStats, *, attacker_deathtouch: bool) -> int:
    if target.indestructible:
        return max(1, target.toughness - target.damage)
    if attacker_deathtouch:
        return 1
    return max(1, target.toughness - target.damage)


def _apply_attacker_strike(
    attacker: CreatureStats,
    blockers: Sequence[CreatureStats],
    *,
    alive_flags: list[bool],
    dmg_taken: list[int],
) -> tuple[int, int, list[bool]]:
    pool = attacker.power
    trample_to_player = 0
    lifegain = 0
    next_alive = list(alive_flags)
    for idx, blocker in enumerate(blockers):
        if not alive_flags[idx] or pool <= 0:
            continue
        need = _lethal_needed(blocker, attacker_deathtouch=attacker.deathtouch) - dmg_taken[idx]
        need = max(1, need) if attacker.deathtouch else max(0, need)
        assign = min(pool, need) if idx < len(blockers) - 1 or attacker.trample else pool
        pool -= assign
        dmg_taken[idx] += assign
        lifegain += assign if attacker.lifelink else 0
        if not blocker.indestructible and (
            (attacker.deathtouch and assign > 0) or blocker.damage + dmg_taken[idx] >= blocker.toughness
        ):
            next_alive[idx] = False
    if pool > 0 and attacker.trample:
        trample_to_player += pool
        lifegain += pool if attacker.lifelink else 0
    return trample_to_player, lifegain, next_alive


def _apply_blocker_strike(
    blockers: Sequence[CreatureStats],
    *,
    alive_flags: list[bool],
    first_strike_only: bool,
) -> tuple[int, bool, int]:
    dmg_to_atk = 0
    deathtouch_hit = False
    def_lifegain = 0
    for idx, blocker in enumerate(blockers):
        if not alive_flags[idx] or blocker.power <= 0:
            continue
        strikes_now = (
            (blocker.first_strike or blocker.double_strike)
            if first_strike_only
            else (not blocker.first_strike or blocker.double_strike)
        )
        if not strikes_now:
            continue
        dmg_to_atk += blocker.power
        deathtouch_hit = deathtouch_hit or blocker.deathtouch
        def_lifegain += blocker.power if blocker.lifelink else 0
    return dmg_to_atk, deathtouch_hit, def_lifegain


def _combat_step_exchange(
    attacker: CreatureStats,
    ordered: Sequence[CreatureStats],
    *,
    alive: list[bool],
    blk_dmg: list[int],
    atk_dmg: int,
    first_strike_only: bool,
) -> tuple[bool, list[bool], int, int, int, int]:
    atk_strikes = (
        (attacker.first_strike or attacker.double_strike)
        if first_strike_only
        else (not attacker.first_strike or attacker.double_strike)
    )
    to_player = 0
    atk_gain = 0
    next_alive = list(alive)
    if atk_strikes:
        to_player, atk_gain, next_alive = _apply_attacker_strike(
            attacker, ordered, alive_flags=alive, dmg_taken=blk_dmg
        )
    # Blockers strike simultaneously using pre-step alive flags.
    b_dmg, b_dt, def_gain = _apply_blocker_strike(ordered, alive_flags=alive, first_strike_only=first_strike_only)
    new_atk_dmg = atk_dmg + b_dmg
    atk_dead = not attacker.indestructible and ((b_dt and b_dmg > 0) or new_atk_dmg >= attacker.toughness)
    return atk_dead, next_alive, new_atk_dmg, to_player, atk_gain, def_gain


def simulate_exchange(
    attacker: CreatureStats,
    blockers: Sequence[CreatureStats],
) -> tuple[bool, list[bool], int, int, int]:
    if not blockers:
        hits = 2 if attacker.double_strike else 1
        dmg = attacker.power * hits
        return False, [], dmg, (dmg if attacker.lifelink else 0), 0

    ordered = sorted(blockers, key=lambda b: (b.value, b.power), reverse=True)
    alive = [True] * len(ordered)
    blk_dmg = [0] * len(ordered)
    atk_dead, alive, atk_dmg, to_player, atk_gain, def_gain = _combat_step_exchange(
        attacker, ordered, alive=alive, blk_dmg=blk_dmg, atk_dmg=attacker.damage, first_strike_only=True
    )
    if not atk_dead:
        atk_dead, alive, atk_dmg, tp2, ag2, dg2 = _combat_step_exchange(
            attacker, ordered, alive=alive, blk_dmg=blk_dmg, atk_dmg=atk_dmg, first_strike_only=False
        )
        to_player += tp2
        atk_gain += ag2
        def_gain += dg2

    died_by_id = {ordered[i].perm_id: not alive[i] for i in range(len(ordered))}
    return atk_dead, [died_by_id[b.perm_id] for b in blockers], to_player, atk_gain, def_gain


def _score_block_assignment(
    attackers: Sequence[CreatureStats],
    groups: Sequence[list[CreatureStats]],
    *,
    def_life: int,
    atk_life: int,
    life_scale: float = 1.0,
) -> float:
    base_life_diff = life_value(def_life) - life_value(atk_life)
    total_dmg = 0
    def_gain = 0
    atk_gain = 0
    board_delta = 0.0
    for atk, blks in zip(attackers, groups, strict=True):
        if atk.menace and len(blks) == 1:
            return -10_000.0
        atk_dies, blk_dies, to_player, a_lg, d_lg = simulate_exchange(atk, blks)
        total_dmg += to_player
        atk_gain += a_lg
        def_gain += d_lg
        if atk_dies:
            board_delta += atk.value
        for blk, dead in zip(blks, blk_dies, strict=True):
            if dead:
                board_delta -= blk.value
    new_def_life = def_life - total_dmg + def_gain
    new_atk_life = atk_life + atk_gain
    life_delta = (life_value(new_def_life) - life_value(new_atk_life)) - base_life_diff
    return board_delta + life_delta * life_scale


@dataclass
class _BlockSearchState:
    attackers: list[CreatureStats]
    blockers: list[CreatureStats]
    def_life: int
    atk_life: int
    life_scale: float
    groups: list[list[CreatureStats]]
    current: dict[int, int]
    best_score: float
    best_map: dict[int, int]
    nodes: int = 0


def _eval_block_leaf(state: _BlockSearchState) -> None:
    state.nodes += 1
    score = _score_block_assignment(
        state.attackers,
        state.groups,
        def_life=state.def_life,
        atk_life=state.atk_life,
        life_scale=state.life_scale,
    )
    if score > state.best_score:
        state.best_score = score
        state.best_map = dict(state.current)


def _search_blocks(state: _BlockSearchState, blk_idx: int) -> None:
    if state.nodes >= _MAX_BLOCK_NODES:
        return
    if blk_idx == len(state.blockers):
        _eval_block_leaf(state)
        return
    blk = state.blockers[blk_idx]
    _search_blocks(state, blk_idx + 1)
    for atk_idx, atk in enumerate(state.attackers):
        if state.nodes >= _MAX_BLOCK_NODES:
            return
        if (atk.flying and not (blk.flying or blk.reach)) or len(state.groups[atk_idx]) >= _MAX_BLOCKERS_PER_ATTACKER:
            continue
        state.groups[atk_idx].append(blk)
        state.current[blk.perm_id] = atk.perm_id
        _search_blocks(state, blk_idx + 1)
        state.groups[atk_idx].pop()
        state.current.pop(blk.perm_id, None)


def solve_blocks(
    attackers: Sequence[CreatureStats],
    blockers: Sequence[CreatureStats],
    *,
    def_life: int,
    atk_life: int,
    def_counter_lethal: bool = False,
) -> tuple[dict[int, int], float]:
    atks = sorted(attackers, key=lambda a: (a.power * (2 if a.double_strike else 1), a.value), reverse=True)[
        :_MAX_ATTACKERS_SEARCH
    ]
    blks = sorted(blockers, key=lambda b: (b.value, b.power), reverse=True)[:_MAX_BLOCKERS_SEARCH]
    life_scale = _COUNTER_LETHAL_LIFE_MULT if def_counter_lethal else 1.0
    groups: list[list[CreatureStats]] = [[] for _ in atks]
    base_score = _score_block_assignment(atks, groups, def_life=def_life, atk_life=atk_life, life_scale=life_scale)
    state = _BlockSearchState(
        attackers=atks,
        blockers=blks,
        def_life=def_life,
        atk_life=atk_life,
        life_scale=life_scale,
        groups=groups,
        current={},
        best_score=base_score,
        best_map={},
    )
    _search_blocks(state, 0)
    return state.best_map, state.best_score


def _compute_block_plan(obs: managym.Observation) -> dict[int, int]:
    attackers = [extract_stats(p) for p in obs.opponent_permanents if p.attacking]
    blockers = [
        extract_stats(p)
        for p in obs.agent_permanents
        if p.characteristics.card_types.is_creature and not p.tapped and not p.blocking
    ]
    if not attackers or not blockers:
        return {}
    my_counter = [
        extract_stats(p)
        for p in obs.agent_permanents
        if p.characteristics.card_types.is_creature and not p.characteristics.keywords.defender
    ]
    opp_back = [
        extract_stats(p)
        for p in obs.opponent_permanents
        if p.characteristics.card_types.is_creature and not p.tapped and not p.attacking
    ]
    counter_lethal = _is_lethal_alpha(my_counter, opp_back, opp_life=int(obs.opponent.life))
    plan, _ = solve_blocks(
        attackers,
        blockers,
        def_life=int(obs.agent.life),
        atk_life=int(obs.opponent.life),
        def_counter_lethal=counter_lethal,
    )
    return plan


def choose_blocker_action(
    obs: managym.Observation,
    *,
    cached_plan: dict[int, int] | None = None,
) -> tuple[int, dict[int, int]]:
    actions = obs.action_space.actions
    if len(actions) == 1:
        return 0, {} if cached_plan is None else cached_plan
    plan = _compute_block_plan(obs) if cached_plan is None else cached_plan
    for idx, act in enumerate(actions):
        if act.declared and len(act.focus) >= _MENACE_MIN_BLOCKERS:
            blk_id, atk_id = int(act.focus[0]), int(act.focus[1])
            if plan.get(blk_id) == atk_id:
                return idx, plan
    return _decline_blocker_index(actions), plan


def _decline_blocker_index(actions: Sequence[managym.Action]) -> int:
    for idx, act in enumerate(actions):
        if not act.declared:
            return idx
    return len(actions) - 1


def _is_lethal_alpha(
    attackers: Sequence[CreatureStats],
    defenders: Sequence[CreatureStats],
    *,
    opp_life: int,
) -> bool:
    if not attackers:
        return False
    sorted_atks = sorted(attackers, key=lambda a: a.power * (2 if a.double_strike else 1), reverse=True)
    rem_defs = list(defenders)
    unblocked_dmg = 0
    for atk in sorted_atks:
        legal_idx = [i for i, d in enumerate(rem_defs) if not (atk.flying and not (d.flying or d.reach))]
        needed = _MENACE_MIN_BLOCKERS if atk.menace else 1
        if len(legal_idx) >= needed:
            for pop_i in sorted(legal_idx[:needed], reverse=True):
                rem_defs.pop(pop_i)
            if atk.trample:
                unblocked_dmg += max(0, atk.power - 2 * needed)
        else:
            unblocked_dmg += atk.power * (2 if atk.double_strike else 1)
    return unblocked_dmg >= opp_life


def _crackback_penalty(
    obs: managym.Observation,
    *,
    attacking_ids: set[int],
    my_creatures: Sequence[CreatureStats],
) -> float:
    # All opponent non-defender creatures untap on their turn and can crack back.
    opp_next_turn = [
        extract_stats(p)
        for p in obs.opponent_permanents
        if p.characteristics.card_types.is_creature and not p.characteristics.keywords.defender
    ]
    if not opp_next_turn:
        return 0.0
    stayed_back = [c for c in my_creatures if c.perm_id not in attacking_ids or c.vigilance]
    if _is_lethal_alpha(opp_next_turn, stayed_back, opp_life=int(obs.agent.life)):
        return -500.0
    return 0.0


def _exchange_attacker_delta(
    atk: CreatureStats,
    blockers: Sequence[CreatureStats],
    *,
    opp_life: int,
    my_life: int,
) -> float:
    atk_dies, blk_dies, to_player, a_lg, d_lg = simulate_exchange(atk, blockers)
    base = life_value(my_life) - life_value(opp_life)
    after = life_value(my_life + a_lg) - life_value(opp_life - to_player + d_lg)
    board = -atk.value if atk_dies else 0.0
    for blk, dead in zip(blockers, blk_dies, strict=True):
        if dead:
            board += blk.value
    return board + (after - base)


def _worst_block_delta(
    atk: CreatureStats,
    opp_defs: Sequence[CreatureStats],
    *,
    opp_life: int,
    my_life: int,
) -> float:
    legal = [d for d in opp_defs if not (atk.flying and not (d.flying or d.reach))]
    no_block = _exchange_attacker_delta(atk, (), opp_life=opp_life, my_life=my_life)
    if not legal or (atk.menace and len(legal) < _MENACE_MIN_BLOCKERS):
        return no_block
    worst = no_block
    if not atk.menace:
        for blk in legal:
            worst = min(worst, _exchange_attacker_delta(atk, (blk,), opp_life=opp_life, my_life=my_life))
    top_defs = sorted(legal, key=lambda d: (d.power, d.toughness), reverse=True)[:4]
    for i in range(len(top_defs)):
        for j in range(i + 1, len(top_defs)):
            worst = min(
                worst,
                _exchange_attacker_delta(atk, (top_defs[i], top_defs[j]), opp_life=opp_life, my_life=my_life),
            )
    return worst


_WIDE_ALPHA_MIN_DELTA = 0.35


def _best_greedy_block_group(
    atk: CreatureStats,
    legal: Sequence[CreatureStats],
    *,
    opp_life: int,
    my_life: int,
) -> tuple[float, tuple[CreatureStats, ...]]:
    worst_d = _exchange_attacker_delta(atk, (), opp_life=opp_life, my_life=my_life)
    best_group: tuple[CreatureStats, ...] = ()
    if atk.menace:
        if len(legal) >= _MENACE_MIN_BLOCKERS:
            d = _exchange_attacker_delta(atk, (legal[0], legal[1]), opp_life=opp_life, my_life=my_life)
            if d < worst_d:
                return d, (legal[0], legal[1])
        return worst_d, best_group
    for blk in legal:
        d = _exchange_attacker_delta(atk, (blk,), opp_life=opp_life, my_life=my_life)
        if d < worst_d:
            worst_d = d
            best_group = (blk,)
    return worst_d, best_group


def _wide_alpha_profitable(
    attackers: Sequence[CreatureStats],
    opp_defs: Sequence[CreatureStats],
    *,
    opp_life: int,
    my_life: int,
) -> bool:
    if len(attackers) <= len(opp_defs):
        return False
    rem_defs = sorted(opp_defs, key=lambda d: (d.value, d.power), reverse=True)
    total_delta = 0.0
    for atk in sorted(attackers, key=lambda a: (a.power, a.value), reverse=True):
        legal = [d for d in rem_defs if not (atk.flying and not (d.flying or d.reach))]
        delta, used_group = _best_greedy_block_group(atk, legal, opp_life=opp_life, my_life=my_life)
        total_delta += delta
        for used in used_group:
            rem_defs.remove(used)
    return total_delta > _WIDE_ALPHA_MIN_DELTA


def _select_profitable_attackers(
    obs: managym.Observation,
    *,
    my_ready: Sequence[CreatureStats],
    opp_defs: Sequence[CreatureStats],
    my_all: Sequence[CreatureStats],
) -> set[int]:
    opp_life = int(obs.opponent.life)
    my_life = int(obs.agent.life)
    chosen: set[int] = set()
    for atk in sorted(my_ready, key=lambda c: (c.vigilance, c.flying, c.power), reverse=True):
        delta = _worst_block_delta(atk, opp_defs, opp_life=opp_life, my_life=my_life)
        threshold = _VIGILANCE_ATTACK_MIN if atk.vigilance else _STANDARD_ATTACK_MIN
        if delta >= threshold:
            trial = chosen | {atk.perm_id}
            if _crackback_penalty(obs, attacking_ids=trial, my_creatures=my_all) >= 0.0:
                chosen = trial
    return chosen


def _pick_attacker_set(obs: managym.Observation, *, offered_id: int | None = None) -> set[int]:
    my_ready = [
        extract_stats(p)
        for p in obs.agent_permanents
        if p.characteristics.card_types.is_creature
        and (
            int(p.id) == offered_id
            or p.attacking
            or (not p.tapped and not p.is_summoning_sick and not p.characteristics.keywords.defender)
        )
    ]
    if not my_ready:
        return set()
    opp_defs = [
        extract_stats(p) for p in obs.opponent_permanents if p.characteristics.card_types.is_creature and not p.tapped
    ]
    opp_life = int(obs.opponent.life)
    if _is_lethal_alpha(my_ready, opp_defs, opp_life=opp_life):
        return {c.perm_id for c in my_ready}
    my_all = [
        extract_stats(p) for p in obs.agent_permanents if p.characteristics.card_types.is_creature and not p.tapped
    ]
    wide_ids = {c.perm_id for c in my_ready}
    if (
        _wide_alpha_profitable(my_ready, opp_defs, opp_life=opp_life, my_life=int(obs.agent.life))
        and _crackback_penalty(obs, attacking_ids=wide_ids, my_creatures=my_all) >= 0.0
    ):
        return wide_ids
    return _select_profitable_attackers(obs, my_ready=my_ready, opp_defs=opp_defs, my_all=my_all)


def choose_attacker_action(
    obs: managym.Observation,
    *,
    cached_plan: set[int] | None = None,
) -> tuple[int, set[int]]:
    yes_idx: int | None = None
    no_idx: int | None = None
    atk_id: int | None = None
    for idx, act in enumerate(obs.action_space.actions):
        if act.declared:
            yes_idx = idx
            if act.focus:
                atk_id = int(act.focus[0])
        else:
            no_idx = idx
    plan = _pick_attacker_set(obs, offered_id=atk_id) if cached_plan is None else cached_plan
    if yes_idx is None or no_idx is None or atk_id is None:
        return 0, plan
    return (yes_idx if atk_id in plan else no_idx), plan


def rank_removal_target(perm: managym.Permanent) -> float:
    ch = perm.characteristics
    if ch.card_types.is_creature:
        return score_creature(
            power=int(ch.power),
            toughness=int(ch.toughness),
            keywords=ch.keywords,
            damage=int(perm.damage),
            tapped=bool(perm.tapped),
            mana_value=int(perm.mana_value),
        )
    return score_permanent(perm)


__all__ = [
    "CreatureStats",
    "choose_attacker_action",
    "choose_blocker_action",
    "extract_stats",
    "rank_removal_target",
    "simulate_exchange",
    "solve_blocks",
]

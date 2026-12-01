"""Shared board evaluator for ``jace.heuristic``.

Scores any ``managym.Observation`` from a chosen player's perspective so combat
assignment, mana subset packing, targeting, scry, modal choices, and selective
1-ply ``env.clone_env()`` lookahead all optimize one consistent objective.
Strictly internal to ``jace.heuristic`` and never exposed as a Studio win rate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import managym

from jace.heuristic.knowledge import load_card_knowledge

if TYPE_CHECKING:
    from collections.abc import Sequence

_WIN_SCORE = 1000.0
_LOW_LIFE_THRESHOLD = 8
_HIGH_LIFE_THRESHOLD = 20
_HAND_SOFT_CAP = 5
_LAND_SOFT_CAP = 6

_KEYWORD_FLAT_BONUS: tuple[tuple[str, float], ...] = (
    ("flying", 1.25),
    ("first_strike", 0.85),
    ("double_strike", 1.9),
    ("deathtouch", 1.35),
    ("lifelink", 0.75),
    ("menace", 0.85),
    ("trample", 0.45),
    ("vigilance", 0.55),
    ("reach", 0.35),
    ("hexproof", 0.9),
    ("indestructible", 1.8),
    ("defender", -0.9),
)
_KEYWORD_POWER_SCALE: tuple[tuple[str, float, int], ...] = (
    ("double_strike", 0.8, 0),
    ("lifelink", 0.15, 0),
    ("trample", 0.1, 2),
)


def life_value(life: int) -> float:
    if life <= 0:
        return -_WIN_SCORE
    low = min(life, _LOW_LIFE_THRESHOLD)
    mid = max(0, min(life, _HIGH_LIFE_THRESHOLD) - _LOW_LIFE_THRESHOLD)
    high = max(0, life - _HIGH_LIFE_THRESHOLD)
    # Quadratic danger curve as life drops toward lethal (inspired by native-v4).
    deficit = (_HIGH_LIFE_THRESHOLD - min(life, _HIGH_LIFE_THRESHOLD)) / _HIGH_LIFE_THRESHOLD
    return low * 1.85 + mid * 0.55 + high * 0.22 - 3.0 * deficit * deficit


def _keyword_bonus(kw: object, *, power: int) -> float:
    bonus = sum(weight for attr, weight in _KEYWORD_FLAT_BONUS if getattr(kw, attr, False))
    bonus += sum(
        scale * max(0, power - offset) for attr, scale, offset in _KEYWORD_POWER_SCALE if getattr(kw, attr, False)
    )
    return bonus


def score_creature(
    *,
    power: int,
    toughness: int,
    keywords: object,
    damage: int = 0,
    tapped: bool = False,
    mana_value: int = 0,
    attached_count: int = 0,
) -> float:
    eff_tough = max(1, toughness - damage)
    base = 1.45 * max(0, power) + 0.75 * eff_tough + 0.18 * mana_value
    base += _keyword_bonus(keywords, power=power)
    if damage > 0:
        base -= 0.25 * damage
    if tapped:
        base -= 0.18
    if attached_count > 0:
        base += 0.65 * attached_count
    return max(0.35, base)


def score_permanent(perm: managym.Permanent, *, attached_count: int = 0) -> float:
    ch = perm.characteristics
    ctypes = ch.card_types
    prof = load_card_knowledge().get(ch.name)
    bonus = 0.0 if prof is None else prof.board_bonus
    if ctypes.is_creature:
        return (
            score_creature(
                power=int(ch.power),
                toughness=int(ch.toughness),
                keywords=ch.keywords,
                damage=int(perm.damage),
                tapped=bool(perm.tapped),
                mana_value=int(perm.mana_value),
                attached_count=attached_count,
            )
            + bonus
        )
    if ctypes.is_land:
        return 0.0
    if ctypes.is_planeswalker:
        loyalty = 0 if ch.printed_loyalty is None else int(ch.printed_loyalty)
        return 3.5 + 0.35 * loyalty + bonus
    mv = int(perm.mana_value)
    attached_discount = 0.5 if perm.attached_to is not None else 0.0
    if ctypes.is_artifact:
        base = 0.75 if perm.is_token else (1.0 + 0.55 * mv)
        return max(0.35, base + bonus - attached_discount)
    if ctypes.is_enchantment:
        return max(0.35, 1.0 + 0.55 * mv + bonus - attached_discount)
    return 0.5 + bonus


def _attachment_counts(permanents: Sequence[managym.Permanent]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for perm in permanents:
        host = perm.attached_to
        if host is not None:
            counts[int(host)] = counts.get(int(host), 0) + 1
    return counts


def _board_side_score(
    permanents: Sequence[managym.Permanent],
    *,
    hand_size: int,
    life: int,
    is_active: bool,
    in_combat: bool = False,
) -> float:
    attachments = _attachment_counts(permanents)
    land_count = 0
    untapped_lands = 0
    score = life_value(life)
    for perm in permanents:
        if perm.characteristics.card_types.is_land:
            land_count += 1
            untapped_lands += int(not perm.tapped)
            if perm.characteristics.card_types.is_creature:
                score += score_permanent(perm, attached_count=attachments.get(int(perm.id), 0))
        else:
            score += score_permanent(perm, attached_count=attachments.get(int(perm.id), 0))
    score += 1.05 * min(land_count, _LAND_SOFT_CAP) + 0.15 * max(0, land_count - _LAND_SOFT_CAP)
    score += 1.45 * min(hand_size, _HAND_SOFT_CAP) + 0.55 * max(0, hand_size - _HAND_SOFT_CAP)
    # Smooth untapped-land credit: zero in own main phases (no hand_size cliff), small in combat/opp turn.
    if is_active and in_combat:
        score += 0.18 * untapped_lands
    elif not is_active:
        score += 0.12 * untapped_lands
    return score


def _hand_count(player: object) -> int:
    counts = getattr(player, "zone_counts", None)
    if counts is not None and len(counts) > 1:
        return int(counts[1])
    return 0


def evaluate_board(obs: managym.Observation, *, viewer_id: int | None = None) -> float:
    agent_id = int(obs.agent.id)
    target_id = agent_id if viewer_id is None else viewer_id
    agent_is_viewer = target_id == agent_id
    if obs.game_over:
        if obs.won is None:
            return 0.0
        viewer_won = bool(obs.won) if agent_is_viewer else not bool(obs.won)
        return _WIN_SCORE if viewer_won else -_WIN_SCORE

    in_combat = obs.turn.phase == managym.PhaseEnum.COMBAT
    my_score = _board_side_score(
        obs.agent_permanents,
        hand_size=_hand_count(obs.agent),
        life=int(obs.agent.life),
        is_active=bool(obs.agent.is_active),
        in_combat=in_combat,
    )
    opp_score = _board_side_score(
        obs.opponent_permanents,
        hand_size=_hand_count(obs.opponent),
        life=int(obs.opponent.life),
        is_active=bool(obs.opponent.is_active),
        in_combat=in_combat,
    )
    diff = my_score - opp_score
    return diff if agent_is_viewer else -diff


__all__ = [
    "evaluate_board",
    "life_value",
    "score_creature",
    "score_permanent",
]

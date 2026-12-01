"""Non-priority action-space handlers for ``jace.heuristic``.

Handles mulligans, scry, discard, waterbend tapping, legend rule, and optional
cost payments so ``JaceHeuristic`` never falls back to blind index-0 choices on
TLA and Limited mechanics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import managym

from jace.heuristic.board_eval import score_creature, score_permanent

if TYPE_CHECKING:
    from collections.abc import Sequence

_MULLIGAN_MIN_HAND = 5
_MULLIGAN_MIN_LANDS = 2
_MULLIGAN_MAX_LANDS = 5
_EARLY_CURVE_MV = 3
_SCRY_KEEP_LAND_CEIL = 3
_SCRY_BOTTOM_LAND_FLOOR = 5
_DISCARD_EXCESS_LANDS = 5


def is_mulligan_prompt(actions: Sequence[managym.Action]) -> bool:
    if len(actions) != 2:  # noqa: PLR2004 -- mulligan prompt always offers Keep / Mulligan
        return False
    return any("mulligan" in str(act.description or "").lower() for act in actions)


def choose_mulligan(obs: managym.Observation) -> int:
    keep_idx = 0
    mull_idx = 1
    for idx, act in enumerate(obs.action_space.actions):
        desc = str(act.description or "").lower()
        if "keep" in desc:
            keep_idx = idx
        elif "mulligan" in desc:
            mull_idx = idx
    hand = [card for card in obs.agent_cards if card.zone == managym.ZoneEnum.HAND]
    lands = sum(1 for card in hand if card.characteristics.card_types.is_land)
    if len(hand) <= _MULLIGAN_MIN_HAND:
        return keep_idx if 1 <= lands <= len(hand) - 1 else mull_idx
    cheap = sum(
        1
        for card in hand
        if not card.characteristics.card_types.is_land
        and int(card.characteristics.mana_cost.mana_value) <= _EARLY_CURVE_MV
    )
    keep_ok = (_MULLIGAN_MIN_LANDS <= lands <= _MULLIGAN_MAX_LANDS and cheap >= 1) or lands in {2, 3, 4}
    return keep_idx if keep_ok else mull_idx


def choose_scry(obs: managym.Observation) -> int:
    actions = obs.action_space.actions
    keep_idx = next((i for i, a in enumerate(actions) if a.action_type == managym.ActionEnum.SCRY_KEEP), 0)
    bottom_idx = next((i for i, a in enumerate(actions) if a.action_type == managym.ActionEnum.SCRY_BOTTOM), keep_idx)
    focus_id = int(obs.action_space.focus[0]) if obs.action_space.focus else None
    card = next((c for c in obs.agent_cards if int(c.id) == focus_id), None) if focus_id is not None else None
    if card is None:
        return keep_idx
    lands_in_play = sum(1 for p in obs.agent_permanents if p.characteristics.card_types.is_land)
    hand_lands = sum(
        1 for c in obs.agent_cards if c.zone == managym.ZoneEnum.HAND and c.characteristics.card_types.is_land
    )
    total_lands = lands_in_play + hand_lands
    if card.characteristics.card_types.is_land:
        return keep_idx if total_lands <= _SCRY_KEEP_LAND_CEIL else bottom_idx
    mv = int(card.characteristics.mana_cost.mana_value)
    return keep_idx if (total_lands >= _SCRY_BOTTOM_LAND_FLOOR or mv <= lands_in_play + 2) else bottom_idx


def _card_discard_value(card: managym.Card, *, lands_total: int) -> float:
    ch = card.characteristics
    if ch.card_types.is_land:
        return 0.2 if lands_total >= _DISCARD_EXCESS_LANDS else 3.5
    mv = int(ch.mana_cost.mana_value)
    if ch.card_types.is_creature:
        return score_creature(power=int(ch.power), toughness=int(ch.toughness), keywords=ch.keywords, mana_value=mv)
    return 1.5 + 0.35 * mv


def choose_discard(obs: managym.Observation) -> int:
    cards = {int(c.id): c for c in obs.agent_cards}
    lands_total = sum(1 for p in obs.agent_permanents if p.characteristics.card_types.is_land) + sum(
        1 for c in obs.agent_cards if c.zone == managym.ZoneEnum.HAND and c.characteristics.card_types.is_land
    )
    best_idx = 0
    lowest = float("inf")
    for idx, act in enumerate(obs.action_space.actions):
        card = cards.get(int(act.focus[0])) if act.focus else None
        if card is None:
            continue
        score = _card_discard_value(card, lands_total=lands_total)
        if score < lowest:
            lowest = score
            best_idx = idx
    return best_idx


def choose_waterbend(obs: managym.Observation) -> int:
    my_perms = {int(p.id): p for p in obs.agent_permanents}
    best_idx = 0
    lowest_cost = float("inf")
    for idx, act in enumerate(obs.action_space.actions):
        if act.action_type == managym.ActionEnum.DECLINE_CHOICE:
            continue
        perm = my_perms.get(int(act.focus[0])) if act.focus else None
        if perm is None:
            return idx
        ch = perm.characteristics
        cost = 0.3 if not ch.card_types.is_creature else (0.8 if perm.is_summoning_sick else score_permanent(perm))
        if cost < lowest_cost:
            lowest_cost = cost
            best_idx = idx
    return best_idx


def choose_legend_rule(obs: managym.Observation) -> int:
    my_perms = {int(p.id): p for p in obs.agent_permanents}
    return max(
        range(len(obs.action_space.actions)),
        key=lambda idx: (
            score_permanent(perm)
            if (act := obs.action_space.actions[idx]).focus and (perm := my_perms.get(int(act.focus[0]))) is not None
            else 0.0
        ),
    )


def choose_pay_or_not(obs: managym.Observation) -> int:
    actions = obs.action_space.actions
    pay = next((i for i, a in enumerate(actions) if a.action_type == managym.ActionEnum.PAY_COST), None)
    if pay is not None:
        return pay
    return next((i for i, a in enumerate(actions) if a.action_type == managym.ActionEnum.TAP_FOR_COST), 0)


__all__ = [
    "choose_discard",
    "choose_legend_rule",
    "choose_mulligan",
    "choose_pay_or_not",
    "choose_scry",
    "choose_waterbend",
    "is_mulligan_prompt",
]

"""Zero-shot cross-set Limited evaluation on unseen compiled `managym` sets (default: `FDN`).

Builds deterministic, color-balanced 40-card Limited decks strictly from a target
set's deck-eligible `managym` cards (plus basic lands matching each two-color pair)
and evaluates any `PolicyNet` checkpoint, bundle, or registered player on mirrored
closed-decklist deals, emitting structured JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import managym

from jace.data.catalog import engine_cards
from jace.eval.arena import paired_los
from jace.eval.deals import Deal, build_deals
from jace.eval.parallel import play_deals_parallel, summarize_paired_deals
from jace.eval.players import resolve_player_spec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from managym.disclosure import DecklistDisclosure

__all__ = (
    "CrossSetEvalResult",
    "build_cross_set_deals",
    "build_cross_set_decks",
    "evaluate_cross_set",
    "main",
    "set_card_names",
)

_COLORS: tuple[str, ...] = ("W", "U", "B", "R", "G")
_BASIC_FOR_COLOR: dict[str, str] = {
    "W": "Plains",
    "U": "Island",
    "B": "Swamp",
    "R": "Mountain",
    "G": "Forest",
}
_COLOR_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (_COLORS[i], _COLORS[j]) for i in range(len(_COLORS)) for j in range(i + 1, len(_COLORS))
)
_SPELLS_PER_DECK = 23
_LANDS_PER_DECK = 17
_CREATURE_TARGET = 15
_MAX_COPIES_PER_SPELL = 2
_MIN_LANDS_PER_COLOR = 6


@dataclass(frozen=True, slots=True)
class _CardProfile:
    name: str
    colors: frozenset[str]
    pips: tuple[int, int, int, int, int]
    mana_value: int
    is_creature: bool


@dataclass(frozen=True, slots=True)
class CrossSetEvalResult:
    set_code: str
    unique_set_cards: int
    deck_count: int
    model_a: str
    model_b: str
    deals: int
    seed: int
    wins_a: int
    losses_a: int
    draws: int
    games: int
    sweeps_a: int
    sweeps_b: int
    splits: int
    win_rate_a: float
    ci95_low: float
    ci95_high: float
    los_a: float
    paired_diff: float
    ms_per_decision_a: float
    ms_per_decision_b: float


def set_card_names(set_code: str) -> frozenset[str]:
    target = set_code.strip().upper()
    return frozenset(card.name for card in engine_cards() if card.set_code == target)


def _extract_pips(raw_card: dict[str, object]) -> tuple[tuple[int, int, int, int, int], int]:
    raw_mc = raw_card.get("mana_cost")
    if not isinstance(raw_mc, dict):
        return (0, 0, 0, 0, 0), 0
    raw_cost = raw_mc.get("cost")
    if not isinstance(raw_cost, list) or len(raw_cost) < len(_COLORS):
        return (0, 0, 0, 0, 0), 0
    pips = (int(raw_cost[0]), int(raw_cost[1]), int(raw_cost[2]), int(raw_cost[3]), int(raw_cost[4]))
    raw_mv = raw_mc.get("mana_value", 0)
    mv = int(raw_mv) if isinstance(raw_mv, (int, float)) else 0
    return pips, mv


def _card_is_creature(raw_card: dict[str, object]) -> bool:
    raw_types = raw_card.get("types")
    if isinstance(raw_types, dict):
        type_list = raw_types.get("types")
        return isinstance(type_list, list) and "Creature" in type_list
    return isinstance(raw_types, list) and "Creature" in raw_types


def _load_set_profiles(set_code: str) -> list[_CardProfile]:
    target = set_code.strip().upper()
    names = sorted(set_card_names(target))
    if not names:
        msg = f"no deck-eligible cards found in managym for set {target!r}"
        raise ValueError(msg)
    raw_defs = {
        str(item["name"]): item
        for item in json.loads(managym.card_definitions_json())
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    profiles: list[_CardProfile] = []
    for name in names:
        raw_card = raw_defs.get(name, {})
        pips, mv = _extract_pips(raw_card)
        colors = frozenset(_COLORS[i] for i, count in enumerate(pips) if count > 0)
        profiles.append(
            _CardProfile(
                name=name,
                colors=colors,
                pips=pips,
                mana_value=mv,
                is_creature=_card_is_creature(raw_card),
            )
        )
    return profiles


def _curve_weight(mana_value: int) -> float:
    if mana_value in {2, 3, 4}:
        return 3.0
    if mana_value in {1, 5}:
        return 2.0
    return 1.0


def _pick_spells(
    pool: Sequence[_CardProfile],
    *,
    target: int,
    counts: Counter[str],
    rng: random.Random,
) -> list[_CardProfile]:
    picked: list[_CardProfile] = []
    while len(picked) < target:
        available = [card for card in pool if counts[card.name] < _MAX_COPIES_PER_SPELL]
        if not available:
            break
        weights = [_curve_weight(card.mana_value) for card in available]
        chosen = rng.choices(available, weights=weights, k=1)[0]
        counts[chosen.name] += 1
        picked.append(chosen)
    return picked


def _split_basic_lands(spells: Sequence[_CardProfile], *, c1: str, c2: str) -> dict[str, int]:
    idx1, idx2 = _COLORS.index(c1), _COLORS.index(c2)
    pips1 = sum(card.pips[idx1] for card in spells)
    pips2 = sum(card.pips[idx2] for card in spells)
    total_pips = pips1 + pips2
    if total_pips <= 0:
        count1 = _LANDS_PER_DECK // 2
    else:
        raw1 = round(_LANDS_PER_DECK * pips1 / total_pips)
        count1 = max(_MIN_LANDS_PER_COLOR, min(_LANDS_PER_DECK - _MIN_LANDS_PER_COLOR, raw1))
    return {_BASIC_FOR_COLOR[c1]: count1, _BASIC_FOR_COLOR[c2]: _LANDS_PER_DECK - count1}


def _build_pair_deck(
    profiles: Sequence[_CardProfile],
    *,
    c1: str,
    c2: str,
    rng: random.Random,
) -> managym.Deck:
    allowed = frozenset({c1, c2})
    eligible = [card for card in profiles if card.colors <= allowed]
    creatures = [card for card in eligible if card.is_creature]
    non_creatures = [card for card in eligible if not card.is_creature]
    counts: Counter[str] = Counter()
    picked = _pick_spells(creatures, target=_CREATURE_TARGET, counts=counts, rng=rng)
    picked.extend(_pick_spells(non_creatures, target=_SPELLS_PER_DECK - len(picked), counts=counts, rng=rng))
    if len(picked) < _SPELLS_PER_DECK:
        picked.extend(_pick_spells(eligible, target=_SPELLS_PER_DECK - len(picked), counts=counts, rng=rng))
    if len(picked) < _SPELLS_PER_DECK:
        msg = f"insufficient cards for color pair {c1}{c2}: built only {len(picked)} spells"
        raise ValueError(msg)
    main = dict(counts)
    main.update(_split_basic_lands(picked, c1=c1, c2=c2))
    return managym.Deck(main, {})


def build_cross_set_decks(
    set_code: str = "FDN",
    *,
    count: int = 20,
    seed: int = 9901,
) -> list[tuple[str, managym.Deck]]:
    if count < 1:
        msg = f"count must be >= 1, got {count}"
        raise ValueError(msg)
    target = set_code.strip().upper()
    profiles = _load_set_profiles(target)
    decks: list[tuple[str, managym.Deck]] = []
    for idx in range(count):
        c1, c2 = _COLOR_PAIRS[idx % len(_COLOR_PAIRS)]
        rng = random.Random(seed + idx * 997)
        deck = _build_pair_deck(profiles, c1=c1, c2=c2, rng=rng)
        decks.append((f"{target.lower()}-{c1.lower()}{c2.lower()}-{idx:02d}", deck))
    return decks


def build_cross_set_deals(
    set_code: str = "FDN",
    *,
    deals: int = 50,
    deck_count: int = 20,
    seed: int = 9901,
    decklists: DecklistDisclosure = "closed",
) -> list[Deal]:
    decks = build_cross_set_decks(set_code, count=deck_count, seed=seed)
    return build_deals(decks, count=deals, seed=seed, decklists=decklists)


def evaluate_cross_set(
    model_a: str,
    *,
    model_b: str = "heuristic",
    set_code: str = "FDN",
    deals: int = 50,
    deck_count: int = 20,
    seed: int = 9901,
    num_workers: int = 4,
    deterministic: bool = True,
    max_actions: int = 1200,
    runs_dir: Path | None = None,
) -> CrossSetEvalResult:
    target = set_code.strip().upper()
    unique_cards = len(set_card_names(target))
    spec_a = resolve_player_spec(model_a, runs_dir=runs_dir)
    spec_b = resolve_player_spec(model_b, runs_dir=runs_dir)
    deal_list = build_cross_set_deals(target, deals=deals, deck_count=deck_count, seed=seed)
    results = play_deals_parallel(
        spec_a,
        spec_b,
        deals=deal_list,
        num_workers=num_workers,
        seed=seed,
        deterministic=deterministic,
        max_actions=max_actions,
    )
    summary = summarize_paired_deals(results)
    dec_a = sum(item.decisions_a for item in results)
    dec_b = sum(item.decisions_b for item in results)
    ms_a = sum(item.decision_ms_a for item in results) / dec_a if dec_a > 0 else 0.0
    ms_b = sum(item.decision_ms_b for item in results) / dec_b if dec_b > 0 else 0.0
    return CrossSetEvalResult(
        set_code=target,
        unique_set_cards=unique_cards,
        deck_count=deck_count,
        model_a=model_a,
        model_b=model_b,
        deals=summary.deals,
        seed=seed,
        wins_a=summary.wins,
        losses_a=summary.losses,
        draws=summary.draws,
        games=summary.games,
        sweeps_a=summary.deal_sweeps_won,
        sweeps_b=summary.deal_sweeps_lost,
        splits=summary.deal_splits,
        win_rate_a=round(summary.win_rate, 4),
        ci95_low=round(summary.ci_low, 4),
        ci95_high=round(summary.ci_high, 4),
        los_a=round(paired_los(summary.win_rate, summary.paired_se), 4),
        paired_diff=round(summary.paired_diff, 4),
        ms_per_decision_a=round(ms_a, 3),
        ms_per_decision_b=round(ms_b, 3),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jace.eval.cross_set",
        description="Evaluate a PolicyNet checkpoint zero-shot on unseen compiled managym sets (default: FDN).",
    )
    parser.add_argument("--model-a", required=True, help="Checkpoint path, bundle dir, run::ckpt ref, or player name")
    parser.add_argument("--model-b", default="heuristic", help="Opponent spec (default: heuristic)")
    parser.add_argument("--set", dest="set_code", default="FDN", help="Target set code (default: FDN)")
    parser.add_argument("--deals", type=int, default=50, help="Number of mirrored paired deals")
    parser.add_argument("--decks", dest="deck_count", type=int, default=20, help="Number of deterministic decks")
    parser.add_argument("--seed", type=int, default=9901, help="RNG seed for decks and deals")
    parser.add_argument("--num-workers", type=int, default=4, help="Parallel worker count")
    parser.add_argument("--max-actions", type=int, default=1200, help="Max actions per game leg")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Optional runs dir for run::ckpt refs")
    parser.add_argument("--stochastic", action="store_true", default=False, help="Sample instead of argmax")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON metrics")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    result = evaluate_cross_set(
        args.model_a,
        model_b=args.model_b,
        set_code=args.set_code,
        deals=args.deals,
        deck_count=args.deck_count,
        seed=args.seed,
        num_workers=args.num_workers,
        deterministic=not args.stochastic,
        max_actions=args.max_actions,
        runs_dir=args.runs_dir,
    )
    rendered = json.dumps(asdict(result), indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

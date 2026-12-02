"""Parallel closed-decklist gameplay data collector for `BeliefNet` and `DeckScorer`.

Plays real closed-decklist games on `train` or `held_out` deck splits using a
policy checkpoint (or `heuristic`), recording exact public belief inputs,
rolling multi-turn event and earlier-belief histories, ground-truth hidden
opponent hand and unseen deck targets, and game outcomes for supervised
training and held-out evaluation.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import managym
import torch
from managym.enums import ZoneEnum

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    MAX_HISTORY_STEPS,
    BayesianDeckPoolPrior,
    BeliefHistoryBatch,
    BeliefHistoryBuffer,
    BeliefHistorySnapshot,
    FormatPrior,
)
from jace.collect.decks import HumanDeckCatalog, load_human_deck_catalog
from jace.eval.deals import Deal, PlayerFn, PolicyPlayer, build_human_deals, heuristic_player
from jace.forks.batch import engine_error_types
from jace.forks.search import extract_public_belief_inputs, extract_public_zone_tokens
from jace.policy import load_policy

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from torch import Tensor

__all__ = (
    "BeliefDataset",
    "collect_belief_dataset",
    "deck_count_vector",
)

_LOGGER = logging.getLogger(__name__)
_PRIOR_CHUNK = 256

type _GameRow = tuple[Tensor, Tensor, int, int, int, Tensor, Tensor, BeliefHistorySnapshot]


@dataclass(frozen=True, slots=True)
class _CollectedShard:
    revealed_counts: Tensor
    gameplay_signals: Tensor
    opp_hand_sizes: Tensor
    opp_library_sizes: Tensor
    turns: Tensor
    target_deck_copies: Tensor
    target_hand_copies: Tensor
    history: BeliefHistoryBatch | None
    matchup_my_decks: Tensor
    matchup_opp_decks: Tensor
    matchup_outcomes: Tensor


@dataclass(frozen=True, slots=True)
class BeliefDataset:
    deck_priors: Tensor
    revealed_counts: Tensor
    gameplay_signals: Tensor
    opp_hand_sizes: Tensor
    opp_library_sizes: Tensor
    turns: Tensor
    target_deck_copies: Tensor
    target_hand_copies: Tensor
    matchup_my_decks: Tensor
    matchup_opp_decks: Tensor
    matchup_outcomes: Tensor
    history: BeliefHistoryBatch | None = None


def deck_count_vector(deck: Mapping[str, int], *, name_to_idx: Mapping[str, int]) -> Tensor:
    vec = torch.zeros(len(name_to_idx), dtype=torch.float32)
    for name, count in deck.items():
        if (idx := name_to_idx.get(name)) is not None and count > 0:
            vec[idx] = float(count)
    return vec


def _collect_game_rows(
    deal: Deal,
    *,
    player: PlayerFn,
    card_names: tuple[str, ...],
    name_to_idx: dict[str, int],
    max_actions: int,
    sample_stride: int,
    max_history_steps: int,
    use_mem: bool,
) -> tuple[list[_GameRow], tuple[Tensor, Tensor, float] | None]:
    env = managym.Env(seed=deal.seed, skip_trivial=True, decision_memory=use_mem)
    deck_vecs = (
        deck_count_vector(deal.deck_a, name_to_idx=name_to_idx),
        deck_count_vector(deal.deck_b, name_to_idx=name_to_idx),
    )
    buffers = (
        BeliefHistoryBuffer(len(card_names), max_steps=max_history_steps),
        BeliefHistoryBuffer(len(card_names), max_steps=max_history_steps),
    )
    rows: list[_GameRow] = []
    outcome_pair: tuple[Tensor, Tensor, float] | None = None
    try:
        obs, _ = env.reset(deal.game_setup(swapped=False))
        term = trunc = False
        step_idx = 0
        while not term and not trunc and step_idx < max_actions:
            acting = int(obs.agent.player_index)
            opp = 1 - acting
            revealed, signals, hand_sz, lib_sz = extract_public_belief_inputs(
                obs, card_names=card_names, hero_seat=acting
            )
            public_zones = extract_public_zone_tokens(
                obs, card_names=card_names, hero_seat=acting, name_to_idx=name_to_idx
            )
            buffers[acting].record_step(
                revealed_counts=revealed,
                gameplay_signals=signals,
                opp_hand_size=hand_sz,
                opp_library_size=lib_sz,
                public_zones=public_zones,
            )
            opp_hand_sz = int(obs.opponent.zone_counts[int(ZoneEnum.HAND)])
            if opp_hand_sz > 0 and step_idx % sample_stride == 0:
                hand_snap = env.hand_snapshot(opp).cards
                target_hand = deck_count_vector(hand_snap, name_to_idx=name_to_idx)
                target_deck = (deck_vecs[opp] - revealed).clamp_min(0.0)
                # Offline collection never calls record_belief, so _pack_shard skips empty earlier-belief tensors.
                snap = buffers[acting].snapshot_tensors()
                rows.append(
                    (
                        revealed,
                        signals,
                        hand_sz,
                        lib_sz,
                        int(obs.turn.turn_number),
                        target_deck,
                        target_hand,
                        snap,
                    )
                )
            action = int(player(obs))
            obs, _, term, trunc, _ = env.step(action)
            step_idx += 1
        winner = env.winner_index() if term else None
        score_a = 0.5 if winner is None else (1.0 if int(winner) == 0 else 0.0)
        outcome_pair = (deck_vecs[0], deck_vecs[1], score_a)
    except engine_error_types() as exc:
        _LOGGER.warning("belief collector aborted deal seed=%d (%s): %s", deal.seed, type(exc).__name__, exc)
    return rows, outcome_pair


def _stack_snapshot_zones(
    snapshots: Sequence[BeliefHistorySnapshot],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    sample = next((s for s in snapshots if s.zone_card_ids is not None), None)
    if sample is None or sample.zone_card_ids is None:
        return None, None, None
    shape = tuple(sample.zone_card_ids.shape)
    z_cards = torch.stack(
        [torch.full(shape, -1, dtype=torch.int32) if s.zone_card_ids is None else s.zone_card_ids for s in snapshots],
        dim=0,
    )
    z_ids = torch.stack(
        [torch.zeros(shape, dtype=torch.uint8) if s.zone_ids is None else s.zone_ids for s in snapshots],
        dim=0,
    )
    z_counts = torch.stack(
        [torch.zeros(shape, dtype=torch.uint8) if s.zone_counts is None else s.zone_counts for s in snapshots],
        dim=0,
    )
    return z_cards, z_ids, z_counts


def _pack_shard(
    rows: Sequence[_GameRow],
    outcomes: Sequence[tuple[Tensor, Tensor, float]],
    *,
    num_cards: int,
) -> _CollectedShard:
    if rows:
        revealed = torch.stack([r[0] for r in rows])
        signals = torch.stack([r[1] for r in rows])
        hand_sizes = torch.tensor([r[2] for r in rows], dtype=torch.int64)
        lib_sizes = torch.tensor([r[3] for r in rows], dtype=torch.int64)
        turns = torch.tensor([r[4] for r in rows], dtype=torch.int64)
        target_deck = torch.stack([r[5] for r in rows])
        target_hand = torch.stack([r[6] for r in rows])
        snaps = [r[7] for r in rows]
        z_cards, z_ids, z_counts = _stack_snapshot_zones(snaps)
        history: BeliefHistoryBatch | None = BeliefHistoryBatch(
            events=torch.stack([s.events for s in snaps], dim=0),
            card_ids=torch.stack([s.card_ids for s in snaps], dim=0),
            mask=torch.stack([s.mask for s in snaps], dim=0),
            zone_card_ids=z_cards,
            zone_ids=z_ids,
            zone_counts=z_counts,
        )
    else:
        revealed = torch.zeros((0, num_cards), dtype=torch.float32)
        signals = torch.zeros((0, GAMEPLAY_SIGNAL_DIM), dtype=torch.float32)
        hand_sizes = torch.zeros((0,), dtype=torch.int64)
        lib_sizes = torch.zeros((0,), dtype=torch.int64)
        turns = torch.zeros((0,), dtype=torch.int64)
        target_deck = torch.zeros((0, num_cards), dtype=torch.float32)
        target_hand = torch.zeros((0, num_cards), dtype=torch.float32)
        history = None

    if outcomes:
        my_list: list[Tensor] = []
        opp_list: list[Tensor] = []
        out_list: list[float] = []
        for deck_a, deck_b, score_a in outcomes:
            my_list.extend((deck_a, deck_b))
            opp_list.extend((deck_b, deck_a))
            out_list.extend((score_a, 1.0 - score_a))
        my_decks = torch.stack(my_list)
        opp_decks = torch.stack(opp_list)
        matchup_outcomes = torch.tensor(out_list, dtype=torch.float32)
    else:
        my_decks = torch.zeros((0, num_cards), dtype=torch.float32)
        opp_decks = torch.zeros((0, num_cards), dtype=torch.float32)
        matchup_outcomes = torch.zeros((0,), dtype=torch.float32)

    return _CollectedShard(
        revealed_counts=revealed,
        gameplay_signals=signals,
        opp_hand_sizes=hand_sizes,
        opp_library_sizes=lib_sizes,
        turns=turns,
        target_deck_copies=target_deck,
        target_hand_copies=target_hand,
        history=history,
        matchup_my_decks=my_decks,
        matchup_opp_decks=opp_decks,
        matchup_outcomes=matchup_outcomes,
    )


def _worker_collect(
    args: tuple[Path | None, list[Deal], tuple[str, ...], int, int, int, int, bool],
) -> _CollectedShard:
    ckpt_path, deals, card_names, seed, max_actions, sample_stride, max_history_steps, deterministic = args
    torch.set_num_threads(1)
    name_to_idx = {name: i for i, name in enumerate(card_names)}
    rows_all: list[_GameRow] = []
    outcomes_all: list[tuple[Tensor, Tensor, float]] = []

    with contextlib.ExitStack() as stack:
        if ckpt_path is None:
            player: PlayerFn = heuristic_player()
            use_mem = False
        else:
            policy, obs_spec = load_policy(ckpt_path, bucketed_shapes=True)
            policy_player = stack.enter_context(
                PolicyPlayer(policy.eval(), obs_spec, seed=seed, deterministic=deterministic)
            )
            player = policy_player
            use_mem = policy_player.needs_decision_memory
        for deal in deals:
            rows, outcome = _collect_game_rows(
                deal,
                player=player,
                card_names=card_names,
                name_to_idx=name_to_idx,
                max_actions=max_actions,
                sample_stride=sample_stride,
                max_history_steps=max_history_steps,
                use_mem=use_mem,
            )
            rows_all.extend(rows)
            if outcome is not None:
                outcomes_all.append(outcome)

    # Pack rows into O(1) contiguous tensors before returning across the multiprocessing pipe;
    # pickling per-row tensors opens one /dev/shm descriptor per tensor and exhausts Linux limits.
    return _pack_shard(rows_all, outcomes_all, num_cards=len(card_names))


def _compute_bayesian_priors(revealed_counts: Tensor, prior: FormatPrior) -> Tensor:
    backend = BayesianDeckPoolPrior()
    chunks: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, revealed_counts.shape[0], _PRIOR_CHUNK):
            chunk = revealed_counts[start : start + _PRIOR_CHUNK]
            chunks.append(backend.posterior_deck(chunk, prior))
    return torch.cat(chunks, dim=0) if chunks else torch.zeros_like(revealed_counts)


def _concat_histories(histories: Sequence[BeliefHistoryBatch]) -> BeliefHistoryBatch:
    if len(histories) == 1:
        return histories[0]
    z_cards_list = [h.zone_card_ids for h in histories if h.zone_card_ids is not None]
    z_ids_list = [h.zone_ids for h in histories if h.zone_ids is not None]
    z_counts_list = [h.zone_counts for h in histories if h.zone_counts is not None]
    has_zones = (
        len(z_cards_list) == len(histories)
        and len(z_ids_list) == len(histories)
        and len(z_counts_list) == len(histories)
    )
    return BeliefHistoryBatch(
        events=torch.cat([h.events for h in histories], dim=0),
        card_ids=torch.cat([h.card_ids for h in histories], dim=0),
        mask=torch.cat([h.mask for h in histories], dim=0),
        zone_card_ids=torch.cat(z_cards_list, dim=0) if has_zones else None,
        zone_ids=torch.cat(z_ids_list, dim=0) if has_zones else None,
        zone_counts=torch.cat(z_counts_list, dim=0) if has_zones else None,
    )


def _concat_outcomes(shards: Sequence[_CollectedShard], *, num_cards: int) -> tuple[Tensor, Tensor, Tensor]:
    with_outcomes = [s for s in shards if s.matchup_outcomes.numel() > 0]
    if not with_outcomes:
        return (
            torch.zeros((0, num_cards), dtype=torch.float32),
            torch.zeros((0, num_cards), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
        )
    return (
        torch.cat([s.matchup_my_decks for s in with_outcomes], dim=0),
        torch.cat([s.matchup_opp_decks for s in with_outcomes], dim=0),
        torch.cat([s.matchup_outcomes for s in with_outcomes], dim=0),
    )


def _merge_shards(
    shards: Sequence[_CollectedShard],
    *,
    prior: FormatPrior,
    seed: int,
) -> BeliefDataset:
    non_empty = [s for s in shards if s.turns.numel() > 0]
    if not non_empty:
        msg = "belief data collection produced zero decision rows"
        raise RuntimeError(msg)

    revealed = torch.cat([s.revealed_counts for s in non_empty], dim=0)
    signals = torch.cat([s.gameplay_signals for s in non_empty], dim=0)
    hand_sizes = torch.cat([s.opp_hand_sizes for s in non_empty], dim=0)
    lib_sizes = torch.cat([s.opp_library_sizes for s in non_empty], dim=0)
    turns = torch.cat([s.turns for s in non_empty], dim=0)
    target_deck = torch.cat([s.target_deck_copies for s in non_empty], dim=0)
    target_hand = torch.cat([s.target_hand_copies for s in non_empty], dim=0)
    histories = [s.history for s in non_empty if s.history is not None]
    history = _concat_histories(histories) if len(histories) == len(non_empty) else None

    rng = random.Random(seed)
    order = list(range(turns.numel()))
    rng.shuffle(order)
    perm = torch.tensor(order, dtype=torch.int64)

    revealed = revealed[perm]
    my_decks, opp_decks, matchup_outcomes = _concat_outcomes(shards, num_cards=len(prior.card_names))
    return BeliefDataset(
        deck_priors=_compute_bayesian_priors(revealed, prior),
        revealed_counts=revealed,
        gameplay_signals=signals[perm],
        opp_hand_sizes=hand_sizes[perm],
        opp_library_sizes=lib_sizes[perm],
        turns=turns[perm],
        target_deck_copies=target_deck[perm],
        target_hand_copies=target_hand[perm],
        matchup_my_decks=my_decks,
        matchup_opp_decks=opp_decks,
        matchup_outcomes=matchup_outcomes,
        history=None if history is None else history.slice_rows(perm),
    )


def collect_belief_dataset(
    *,
    catalog: HumanDeckCatalog | Path,
    prior: FormatPrior,
    split: Literal["train", "held_out"],
    num_games: int,
    seed: int,
    checkpoint: Path | None = None,
    num_workers: int = 4,
    max_actions: int = 600,
    sample_stride: int = 2,
    max_history_steps: int = MAX_HISTORY_STEPS,
    deterministic: bool = False,
) -> BeliefDataset:
    loaded = catalog if isinstance(catalog, HumanDeckCatalog) else load_human_deck_catalog(catalog)
    deals = build_human_deals(loaded, split=split, count=num_games, seed=seed, decklists="closed")
    if not deals:
        msg = "belief data collection produced zero decision rows"
        raise RuntimeError(msg)
    workers = max(1, min(num_workers, len(deals)))
    shards = [[d for i, d in enumerate(deals) if i % workers == r] for r in range(workers)]
    tasks = [
        (
            checkpoint,
            shard,
            prior.card_names,
            seed + r * 1009,
            max_actions,
            max(1, sample_stride),
            max(1, max_history_steps),
            deterministic,
        )
        for r, shard in enumerate(shards)
        if shard
    ]
    if len(tasks) == 1:
        collected = [_worker_collect(tasks[0])]
    else:
        with mp.get_context("spawn").Pool(len(tasks)) as pool:
            collected = pool.map(_worker_collect, tasks)
    return _merge_shards(collected, prior=prior, seed=seed)

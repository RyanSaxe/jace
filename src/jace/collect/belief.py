"""Frozen `BeliefNet` conditioning tracker and CLI specification for rollout collection.

Extracts strictly public opponent board/zone counts and gameplay tells directly from
`managym.ObservationBatch` CSR tables (zero opponent hidden-zone leakage), maintains
independent per-env, per-seat `BeliefHistoryBuffer` state with clean episode resets,
caches exact `BayesianDeckPoolPrior` posteriors until new opponent cards are revealed,
and produces detached top-K `(belief_card_rows, belief_probs)` arrays for `PolicyNet`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import managym
import numpy as np
import torch

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    BayesianDeckPoolPrior,
    BeliefHistoryBuffer,
    BeliefNet,
    FormatPrior,
    PriorBackend,
    load_belief_net,
    load_format_prior,
    pack_history_batches,
)
from jace.policy._csr import RowSpans, extract_spans

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from jace.policy import ObservationSpec

__all__ = (
    "DEFAULT_BELIEF_TOP_K",
    "BeliefConditioningSpec",
    "FrozenBeliefTracker",
    "add_belief_cond_cli_args",
    "build_frozen_belief_tracker",
    "extract_public_belief_inputs_from_batch",
)

DEFAULT_BELIEF_TOP_K = 12
_SCORE_EPS = 1e-7
_DECK_TIEBREAK_SCALE = 1e-3
_DECK_TOTAL_EPS = 1e-6
_PHASE_SCALE = 10.0
_STEP_SCALE = 15.0
_MANA_SCALE = 10.0
_ZONE_COUNT_SCALE = 60.0

_BASIC_SLOTS: Mapping[str, int] = {
    "Plains": 0,
    "Island": 1,
    "Swamp": 2,
    "Mountain": 3,
    "Forest": 4,
}
_MANA_COLS = ("mana_white", "mana_blue", "mana_black", "mana_red", "mana_green")
_PHASE_COLS = (
    "phase_beginning",
    "phase_precombat_main",
    "phase_combat",
    "phase_postcombat_main",
    "phase_ending",
)
_STEP_COLS = (
    "step_untap",
    "step_upkeep",
    "step_draw",
    "step_main",
    "step_beginning_of_combat",
    "step_declare_attackers",
    "step_declare_blockers",
    "step_combat_damage",
    "step_end_of_combat",
    "step_postcombat_main",
    "step_end",
    "step_cleanup",
    "step_first_strike_combat_damage",
)
_PUBLIC_ZONE_COLS = (
    "zone_battlefield",
    "zone_graveyard",
    "zone_stack",
    "zone_exile",
    "zone_command",
)


@dataclass(frozen=True, slots=True)
class BeliefConditioningSpec:
    checkpoint: Path | None = None
    prior_path: Path | None = None
    top_k: int = 0

    @property
    def enabled(self) -> bool:
        return self.checkpoint is not None or self.prior_path is not None or self.top_k > 0

    def _require_files(self) -> None:
        if self.checkpoint is None or self.prior_path is None:
            msg = "belief conditioning requires both --belief-cond-checkpoint and --belief-cond-prior"
            raise ValueError(msg)
        for label, path in (("checkpoint", self.checkpoint), ("prior", self.prior_path)):
            if not path.is_file():
                msg = f"belief conditioning {label} not found: {path}"
                raise FileNotFoundError(msg)

    def validate(self) -> None:
        if self.top_k < 0:
            msg = f"--belief-cond-top-k must be non-negative, got {self.top_k}"
            raise ValueError(msg)
        if not self.enabled:
            return
        self._require_files()
        if self.top_k <= 0:
            msg = f"belief conditioning requires --belief-cond-top-k > 0, got {self.top_k}"
            raise ValueError(msg)

    @classmethod
    def from_namespace(cls, ns: argparse.Namespace) -> BeliefConditioningSpec:
        checkpoint = ns.belief_cond_checkpoint
        prior_path = ns.belief_cond_prior
        raw_top_k = ns.belief_cond_top_k
        if raw_top_k is None:
            top_k = DEFAULT_BELIEF_TOP_K if (checkpoint is not None or prior_path is not None) else 0
        else:
            top_k = int(raw_top_k)
        spec = cls(checkpoint=checkpoint, prior_path=prior_path, top_k=top_k)
        spec.validate()
        return spec


def add_belief_cond_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--belief-cond-checkpoint",
        type=Path,
        default=None,
        help="Path to a frozen pre-trained BeliefNet checkpoint (belief_net.pt) for PolicyNet conditioning.",
    )
    parser.add_argument(
        "--belief-cond-prior",
        type=Path,
        default=None,
        help="Path to the matching frozen FormatPrior file (prior.pt) for PolicyNet belief conditioning.",
    )
    parser.add_argument(
        "--belief-cond-top-k",
        type=int,
        default=None,
        help=f"Top-K predicted opponent cards fed into PolicyNet (default {DEFAULT_BELIEF_TOP_K} when enabled).",
    )


def _map_card_rows(
    card_names: Sequence[str],
    *,
    eligible_ids: Mapping[str, int],
    fallback_ids: Mapping[str, int],
    definition_rows: np.ndarray | None,
) -> np.ndarray:
    card_idx_to_def_row = np.zeros(len(card_names), dtype=np.int64)
    for idx, name in enumerate(card_names):
        def_id = eligible_ids.get(name, fallback_ids.get(name, 0))
        if def_id <= 0:
            continue
        use_table = definition_rows is not None and def_id < len(definition_rows)
        mapped = int(definition_rows[def_id]) if (use_table and definition_rows is not None) else def_id
        card_idx_to_def_row[idx] = max(0, mapped)
    return card_idx_to_def_row


def _build_catalog_card_maps(
    card_names: Sequence[str], *, definition_rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    reg_names = [str(name) for name in managym.catalog_tokens()["registry_names"]]
    name_to_idx = {name: idx for idx, name in enumerate(card_names)}
    def_to_card_idx = np.full(len(reg_names) + 1, -1, dtype=np.int64)
    basic_def_slot: dict[int, int] = {}
    fallback_ids: dict[str, int] = {}
    for def_id, name in enumerate(reg_names, start=1):
        if (card_idx := name_to_idx.get(name)) is not None:
            def_to_card_idx[def_id] = card_idx
        if (slot := _BASIC_SLOTS.get(name)) is not None:
            basic_def_slot[def_id] = slot
        fallback_ids.setdefault(name, def_id)
    eligible_ids = {
        str(entry["registry_name"]): int(entry["card_def_id"]) + 1
        for entry in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if entry.get("eligibility") == "eligible"
    }
    card_idx_to_def_row = _map_card_rows(
        card_names,
        eligible_ids=eligible_ids,
        fallback_ids=fallback_ids,
        definition_rows=definition_rows,
    )
    return def_to_card_idx, card_idx_to_def_row, basic_def_slot


def _record_revealed_def(def_id: int, *, def_to_card_idx: np.ndarray, revealed: np.ndarray) -> None:
    if 0 < def_id < len(def_to_card_idx):
        cidx = int(def_to_card_idx[def_id])
        if cidx >= 0:
            revealed[cidx] += 1.0


def _accumulate_opp_permanents(
    row: int,
    *,
    op_span: RowSpans,
    def_to_card_idx: np.ndarray,
    basic_def_slot: Mapping[int, int],
    revealed: np.ndarray,
    colors: list[float],
) -> tuple[float, float, float, float]:
    start, stop = int(op_span.offsets[row]), int(op_span.offsets[row + 1])
    untapped = attacked = blocked = recent_lands = 0.0
    for rec in op_span.records[start:stop]:
        did = int(rec["definition"])
        if not bool(rec["is_token"]):
            _record_revealed_def(did, def_to_card_idx=def_to_card_idx, revealed=revealed)
        is_land = bool(rec["is_land"])
        if is_land and not bool(rec["tapped"]):
            untapped += 1.0
            if (slot := basic_def_slot.get(did)) is not None:
                colors[slot] += 1.0
        attacked = 1.0 if (attacked or bool(rec["attacking"]) or bool(rec["attacked_this_turn"])) else 0.0
        blocked = 1.0 if (blocked or bool(rec["blocking"])) else 0.0
        recent_lands += float(is_land and bool(rec["entered_this_turn"]))
    return untapped, attacked, blocked, recent_lands


def _accumulate_opp_public_cards(
    row: int,
    *,
    oc_span: RowSpans,
    sc_span: RowSpans,
    def_to_card_idx: np.ndarray,
    revealed: np.ndarray,
) -> None:
    c_start, c_stop = int(oc_span.offsets[row]), int(oc_span.offsets[row + 1])
    sc_start, sc_stop = int(sc_span.offsets[2 * row + 1]), int(sc_span.offsets[2 * row + 2])
    max_def = len(def_to_card_idx)
    for rec, did_val in zip(oc_span.records[c_start:c_stop], sc_span.integers[sc_start:sc_stop], strict=True):
        if bool(rec["is_token"]) or not any(bool(rec[col_name]) for col_name in _PUBLIC_ZONE_COLS):
            continue
        did = int(did_val)
        if 0 < did < max_def:
            cidx = int(def_to_card_idx[did])
            if cidx >= 0:
                revealed[cidx] += 1.0


def extract_public_belief_inputs_from_batch(
    batch: managym.ObservationBatch,
    *,
    spec: ObservationSpec,
    card_names: Sequence[str],
    def_to_card_idx: np.ndarray,
    basic_def_slot: Mapping[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly public opponent belief inputs from a `managym.ObservationBatch`.

    Reads only viewer-filtered public opponent permanents, public opponent card zones
    (battlefield, graveyard, stack, exile, command), and public gameplay tells, matching
    `jace.forks.search.extract_public_belief_inputs` with zero hidden-zone leakage.
    """
    spans = extract_spans(batch, spec, bucketed=False)
    n_batch = batch.batch_size
    num_cards = len(card_names)
    revealed = np.zeros((n_batch, num_cards), dtype=np.float32)
    signals = np.zeros((n_batch, GAMEPLAY_SIGNAL_DIM), dtype=np.float32)
    hand_sizes = np.zeros((n_batch,), dtype=np.int64)
    lib_sizes = np.zeros((n_batch,), dtype=np.int64)

    ap_recs = spans.tables["agent_player"].records
    op_recs = spans.tables["opponent_player"].records
    pts_span = spans.tables.get("player_turn_state")
    oc_span = spans.tables["opponent_cards"]
    op_span = spans.tables["opponent_permanents"]
    sc_span = spans.tables["semantic_cards"]

    for row in range(n_batch):
        ap_row = ap_recs[row]
        op_row = op_recs[row]
        colors = [float(op_row[col_name]) * _MANA_SCALE for col_name in _MANA_COLS]
        pool_sum = sum(colors) + float(op_row["mana_colorless"]) * _MANA_SCALE
        untapped, attacked, blocked, recent_lands = _accumulate_opp_permanents(
            row,
            op_span=op_span,
            def_to_card_idx=def_to_card_idx,
            basic_def_slot=basic_def_slot,
            revealed=revealed[row],
            colors=colors,
        )
        _accumulate_opp_public_cards(
            row,
            oc_span=oc_span,
            sc_span=sc_span,
            def_to_card_idx=def_to_card_idx,
            revealed=revealed[row],
        )
        phase_idx = next((idx for idx, col_name in enumerate(_PHASE_COLS) if bool(ap_row[col_name])), 0)
        step_idx = next((idx for idx, col_name in enumerate(_STEP_COLS) if bool(ap_row[col_name])), 0)
        spells_cast = 0.0
        if pts_span is not None:
            opp_pts_idx = int(pts_span.offsets[row]) + 1
            if opp_pts_idx < int(pts_span.offsets[row + 1]):
                spells_cast = float(pts_span.records[opp_pts_idx]["spells_cast"]) * _MANA_SCALE
        signals[row] = (
            *colors,
            untapped + pool_sum,
            float(op_row["turn"]),
            phase_idx / _PHASE_SCALE,
            step_idx / _STEP_SCALE,
            0.0 if bool(op_row["is_active"]) else 1.0,
            attacked,
            blocked,
            spells_cast,
            recent_lands,
            float(ap_row["life"]),
            float(op_row["life"]),
        )
        hand_sizes[row] = max(0, round(float(op_row["hand_count"]) * _ZONE_COUNT_SCALE))
        lib_sizes[row] = max(0, round(float(op_row["library_count"]) * _ZONE_COUNT_SCALE))
    return revealed, signals, hand_sizes, lib_sizes


def _select_top_k_belief(
    deck_copies: Tensor,
    hand_probs: Tensor,
    *,
    top_k: int,
    card_idx_to_def_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    batch_size, num_cards = deck_copies.shape
    deck_f = deck_copies.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0)
    hand_f = hand_probs.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0)
    deck_share = deck_f / deck_f.sum(dim=-1, keepdim=True).clamp_min(_DECK_TOTAL_EPS)

    valid_card = torch.from_numpy(card_idx_to_def_row > 0).unsqueeze(0)
    score = torch.where(valid_card, hand_f + _DECK_TIEBREAK_SCALE * deck_share, torch.zeros_like(hand_f))
    k_eff = min(top_k, num_cards)
    top_scores, top_idx = torch.topk(score, k=k_eff, dim=-1)

    top_idx_np = top_idx.numpy()
    active = top_scores.numpy() > _SCORE_EPS
    rows_out = np.zeros((batch_size, top_k), dtype=np.int64)
    probs_out = np.zeros((batch_size, top_k, 2), dtype=np.float32)

    mapped_rows = card_idx_to_def_row[top_idx_np]
    rows_out[:, :k_eff] = np.where(active, mapped_rows, 0)
    top_hand = torch.gather(hand_f, 1, top_idx).numpy()
    top_deck = torch.gather(deck_share, 1, top_idx).numpy()
    probs_out[:, :k_eff, 0] = np.where(active, top_hand, 0.0)
    probs_out[:, :k_eff, 1] = np.where(active, top_deck, 0.0)
    return rows_out, probs_out


class FrozenBeliefTracker:
    """Maintains per-env/per-seat `BeliefHistoryBuffer` state and runs a frozen `BeliefNet`.

    Implements `jace.rl.rollout.BeliefTracker` so `RolloutCollector`, `LocalShardedCollector`,
    `MultiProcessCollector`, and `PolicyPlayer` can compute detached top-K opponent belief
    predictions with zero gradient flow into `BeliefNet` and clean episode resets.
    """

    def __init__(
        self,
        model: BeliefNet,
        prior: FormatPrior,
        *,
        obs_spec: ObservationSpec,
        top_k: int,
        num_envs: int,
        device: str | torch.device = "cpu",
        definition_rows: np.ndarray | None = None,
        prior_backend: PriorBackend | None = None,
    ) -> None:
        if top_k < 1:
            msg = f"top_k must be >= 1, got {top_k}"
            raise ValueError(msg)
        if num_envs < 1:
            msg = f"num_envs must be >= 1, got {num_envs}"
            raise ValueError(msg)
        self._device = torch.device(device)
        self._model = model.to(self._device).eval()
        for param in self._model.parameters():
            param.requires_grad = False
        self._prior = prior
        self._obs_spec = obs_spec
        self._top_k = top_k
        self._num_envs = num_envs
        self._prior_backend: PriorBackend = BayesianDeckPoolPrior() if prior_backend is None else prior_backend
        self._copy_limits: Tensor | None = (
            None if prior.copy_limits is None else prior.copy_limits.to(device=self._device, dtype=torch.float32)
        )
        self._def_to_card_idx, self._card_idx_to_def_row, self._basic_def_slot = _build_catalog_card_maps(
            prior.card_names, definition_rows=definition_rows
        )
        num_cards = len(prior.card_names)
        self.buffers: list[tuple[BeliefHistoryBuffer, BeliefHistoryBuffer]] = [
            (BeliefHistoryBuffer(num_cards), BeliefHistoryBuffer(num_cards)) for _ in range(num_envs)
        ]
        self._prior_cache: list[list[tuple[bytes, Tensor] | None]] = [[None, None] for _ in range(num_envs)]

    @property
    def top_k(self) -> int:
        return self._top_k

    def reset_envs(self, env_indices: Sequence[int]) -> None:
        for env_idx in env_indices:
            self.buffers[env_idx][0].reset()
            self.buffers[env_idx][1].reset()
            self._prior_cache[env_idx][0] = None
            self._prior_cache[env_idx][1] = None

    def _resolve_deck_priors(
        self,
        revealed_np: np.ndarray,
        *,
        env_indices: Sequence[int],
        acting_seats: Sequence[int],
    ) -> Tensor:
        cached_rows: list[Tensor | None] = [None] * len(env_indices)
        miss_positions: list[int] = []
        miss_keys: list[bytes] = []
        for pos, (env_idx, seat) in enumerate(zip(env_indices, acting_seats, strict=True)):
            key = revealed_np[pos].tobytes()
            entry = self._prior_cache[env_idx][seat]
            if entry is not None and entry[0] == key:
                cached_rows[pos] = entry[1]
            else:
                miss_positions.append(pos)
                miss_keys.append(key)
        if miss_positions:
            miss_rev = torch.from_numpy(revealed_np[miss_positions])
            computed = self._prior_backend.posterior_deck(miss_rev, self._prior).detach().cpu()
            for idx, pos in enumerate(miss_positions):
                prior_row = computed[idx]
                cached_rows[pos] = prior_row
                self._prior_cache[env_indices[pos]][acting_seats[pos]] = (miss_keys[idx], prior_row)
        return torch.stack([row for row in cached_rows if row is not None], dim=0)

    @torch.no_grad()
    def predict_batch(
        self,
        obs_batch: managym.ObservationBatch,
        *,
        env_indices: Sequence[int],
        acting_seats: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        revealed_np, signals_np, hand_np, lib_np = extract_public_belief_inputs_from_batch(
            obs_batch,
            spec=self._obs_spec,
            card_names=self._prior.card_names,
            def_to_card_idx=self._def_to_card_idx,
            basic_def_slot=self._basic_def_slot,
        )
        revealed_t = torch.from_numpy(revealed_np)
        signals_t = torch.from_numpy(signals_np)
        snaps: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        for pos, (env_idx, seat) in enumerate(zip(env_indices, acting_seats, strict=True)):
            buf = self.buffers[env_idx][seat]
            buf.record_step(
                revealed_counts=revealed_t[pos],
                gameplay_signals=signals_t[pos],
                opp_hand_size=int(hand_np[pos]),
                opp_library_size=int(lib_np[pos]),
            )
            if self._model.use_history:
                snaps.append(buf.snapshot_tensors())

        deck_prior = self._resolve_deck_priors(revealed_np, env_indices=env_indices, acting_seats=acting_seats)
        history = pack_history_batches(snaps).to(self._device) if snaps else None
        deck_copies, hand_probs = self._model(
            deck_prior.to(self._device),
            revealed_t.to(self._device),
            signals_t.to(self._device),
            torch.from_numpy(hand_np).to(self._device),
            torch.from_numpy(lib_np).to(self._device),
            copy_limits=self._copy_limits,
            history=history,
        )
        for pos, (env_idx, seat) in enumerate(zip(env_indices, acting_seats, strict=True)):
            self.buffers[env_idx][seat].record_belief(deck_copies=deck_copies[pos], hand_probs=hand_probs[pos])
        return _select_top_k_belief(
            deck_copies,
            hand_probs,
            top_k=self._top_k,
            card_idx_to_def_row=self._card_idx_to_def_row,
        )


def build_frozen_belief_tracker(
    spec: BeliefConditioningSpec,
    *,
    num_envs: int,
    obs_spec: ObservationSpec,
    device: str | torch.device = "cpu",
    definition_rows: np.ndarray | None = None,
) -> FrozenBeliefTracker | None:
    if not spec.enabled:
        return None
    spec.validate()
    if spec.checkpoint is None or spec.prior_path is None:
        msg = "belief conditioning requires both checkpoint and prior_path"
        raise ValueError(msg)
    model = load_belief_net(spec.checkpoint)
    prior = load_format_prior(spec.prior_path)
    return FrozenBeliefTracker(
        model,
        prior,
        obs_spec=obs_spec,
        top_k=spec.top_k,
        num_envs=num_envs,
        device=device,
        definition_rows=definition_rows,
    )

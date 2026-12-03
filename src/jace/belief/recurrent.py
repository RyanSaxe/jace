"""O(1)-per-step recurrent GRU history encoder over public board zones and scalars.

Compresses each decision step's public game scalars (`HISTORY_EVENT_DIM`),
newly revealed opponent card embedding, and five public-zone card multiset
summaries (`opp_permanents`, `hero_permanents`, `stack`, `graveyard`, `exile`)
into a fixed-width step vector `step_t`, then updates `h_t = GRU(h_{t-1}, step_t)`.

Supports both batched trajectory encoding `[B, T, ...]` for GPU training and
single-step stateful `step(step_input, hidden=h_prev)` for O(1) live inference
with unbounded horizon, plus `compute_expected_hand_vec` for set-agnostic
expected-hand embedding summaries `sum_c p_hand(c) * emb(c)`. Zero parameters
depend on catalog size `C`, so trained weights transfer zero-shot across sets.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from jace.belief.history import (
    HISTORY_EVENT_DIM,
    NUM_PUBLIC_ZONES,
    BeliefHistoryBatch,
    PublicStepInput,
)

__all__ = (
    "RecurrentHistoryEncoder",
    "compute_expected_hand_vec",
)

_UNBATCHED_EVENT_NDIM = 1
_BATCHED_EVENT_NDIM = 2
_UNBATCHED_HIDDEN_NDIM = 2
_BATCHED_HIDDEN_NDIM = 3
_EMBED_TABLE_NDIM = 2


def compute_expected_hand_vec(hand_probs: Tensor, card_embeddings: Tensor) -> Tensor:
    if card_embeddings.ndim != _EMBED_TABLE_NDIM:
        msg = f"card_embeddings must be 2D [C, E], got shape {tuple(card_embeddings.shape)}"
        raise ValueError(msg)
    if hand_probs.ndim not in (_UNBATCHED_EVENT_NDIM, _BATCHED_EVENT_NDIM):
        msg = f"hand_probs must be 1D [C] or 2D [B, C], got shape {tuple(hand_probs.shape)}"
        raise ValueError(msg)
    if hand_probs.shape[-1] != card_embeddings.shape[0]:
        msg = (
            f"hand_probs catalog width ({hand_probs.shape[-1]}) does not match "
            f"card_embeddings rows ({card_embeddings.shape[0]})"
        )
        raise ValueError(msg)
    return hand_probs.to(device=card_embeddings.device, dtype=card_embeddings.dtype) @ card_embeddings


def _pool_public_zones(
    *,
    zone_card_ids: Tensor | None,
    zone_ids: Tensor | None,
    zone_counts: Tensor | None,
    card_proj_table: Tensor | None,
    prefix_shape: tuple[int, ...],
    device: torch.device,
) -> tuple[Tensor, Tensor | None]:
    if zone_card_ids is None or zone_ids is None or zone_counts is None:
        zero_counts = torch.zeros((*prefix_shape, NUM_PUBLIC_ZONES), dtype=torch.float32, device=device)
        if card_proj_table is None:
            return zero_counts, None
        zero_zones = torch.zeros(
            (*prefix_shape, NUM_PUBLIC_ZONES * card_proj_table.shape[-1]),
            dtype=torch.float32,
            device=device,
        )
        return zero_counts, zero_zones

    z_cards = zone_card_ids.to(device=device, dtype=torch.int64)
    z_ids = zone_ids.to(device=device, dtype=torch.int64)
    z_cnt = zone_counts.to(device=device, dtype=torch.float32).clamp_min(0.0)
    valid = (z_cards >= 0) & (z_cnt > 0.0) & (z_ids >= 0) & (z_ids < NUM_PUBLIC_ZONES)
    if card_proj_table is not None:
        valid = valid & (z_cards < card_proj_table.shape[0])
    weights = torch.where(valid, z_cnt, torch.zeros_like(z_cnt))
    one_hot = functional.one_hot(z_ids.clamp(0, NUM_PUBLIC_ZONES - 1), num_classes=NUM_PUBLIC_ZONES).to(
        dtype=torch.float32
    )
    zone_weights = one_hot * weights.unsqueeze(-1)
    zone_totals = zone_weights.sum(dim=-2)
    count_feats = zone_totals.log1p()
    if card_proj_table is None or card_proj_table.shape[0] == 0:
        return count_feats, None

    safe_ids = z_cards.clamp(0, card_proj_table.shape[0] - 1)
    slot_vecs = card_proj_table[safe_ids]
    zone_sums = zone_weights.transpose(-1, -2) @ slot_vecs
    zone_means = zone_sums / zone_totals.clamp_min(1.0).unsqueeze(-1)
    return count_feats, zone_means.flatten(start_dim=-2)


def _run_gru_masked_loop(gru: nn.GRU, steps: Tensor, *, mask: Tensor, h0: Tensor) -> tuple[Tensor, Tensor]:
    batch, seq_len, _ = steps.shape
    h_cur = h0
    outputs: list[Tensor] = []
    for t in range(seq_len):
        step_out, h_next = gru(steps[:, t : t + 1], h_cur)
        m = mask[:, t]
        h_cur = torch.where(m.view(1, batch, 1), h_next, h_cur)
        outputs.append(torch.where(m.view(batch, 1), step_out[:, 0], torch.zeros_like(step_out[:, 0])))
    return torch.stack(outputs, dim=1), h_cur


def _run_gru_packed(gru: nn.GRU, steps: Tensor, *, lengths: Tensor, h0: Tensor) -> tuple[Tensor, Tensor]:
    seq_len = steps.shape[1]
    active = lengths > 0
    packed = pack_padded_sequence(
        steps[active],
        lengths[active].to(device="cpu", dtype=torch.int64),
        batch_first=True,
        enforce_sorted=False,
    )
    packed_out, h_active = gru(packed, h0[:, active])
    out_active, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=seq_len)

    outputs = torch.zeros_like(steps)
    outputs[active] = out_active
    final_h = h0.clone()
    final_h[:, active] = h_active
    return outputs, final_h


def _is_contiguous_prefix(mask: Tensor) -> bool:
    if mask.shape[1] <= 1:
        return True
    return bool((mask[:, 1:].to(dtype=torch.int8) <= mask[:, :-1].to(dtype=torch.int8)).all())


class RecurrentHistoryEncoder(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        has_card_embeddings: bool,
        layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers = max(1, layers)
        self.has_card_embeddings = has_card_embeddings
        self.scalar_proj = nn.Linear(HISTORY_EVENT_DIM + NUM_PUBLIC_ZONES, hidden_dim)
        self.zone_fuse: nn.Linear | None = (
            nn.Linear(NUM_PUBLIC_ZONES * hidden_dim, hidden_dim) if has_card_embeddings else None
        )
        self.step_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        gru_dropout = dropout if self.layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=self.layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        # Zero-init residual projection so untrained GRU history preserves exact calibrated prior behavior.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return torch.zeros((self.layers, batch_size, self.hidden_dim), device=device, dtype=dtype)

    def encode_steps(
        self,
        *,
        events: Tensor,
        card_ids: Tensor,
        zone_card_ids: Tensor | None,
        zone_ids: Tensor | None,
        zone_counts: Tensor | None,
        card_proj_table: Tensor | None,
    ) -> Tensor:
        device = self.scalar_proj.weight.device
        ev = events.to(device=device, dtype=torch.float32)
        prefix_shape = tuple(ev.shape[:-1])
        count_feats, zone_flat = _pool_public_zones(
            zone_card_ids=zone_card_ids,
            zone_ids=zone_ids,
            zone_counts=zone_counts,
            card_proj_table=card_proj_table,
            prefix_shape=prefix_shape,
            device=device,
        )
        base = self.scalar_proj(torch.cat((ev, count_feats), dim=-1))
        if card_proj_table is not None and card_proj_table.shape[0] > 0:
            c_ids = card_ids.to(device=device, dtype=torch.int64)
            has_card = (c_ids >= 0) & (c_ids < card_proj_table.shape[0])
            safe_c = c_ids.clamp(0, card_proj_table.shape[0] - 1)
            base = base + card_proj_table[safe_c] * has_card.unsqueeze(-1).to(dtype=base.dtype)
            if self.zone_fuse is not None and zone_flat is not None:
                base = base + self.zone_fuse(zone_flat)
        return self.step_mlp(base)

    def step(
        self,
        step_input: PublicStepInput,
        *,
        hidden: Tensor | None = None,
        card_proj_table: Tensor | None = None,
    ) -> Tensor:
        unbatched = step_input.event.ndim == _UNBATCHED_EVENT_NDIM
        if not unbatched and step_input.event.ndim != _BATCHED_EVENT_NDIM:
            msg = f"PublicStepInput.event must be 1D or 2D, got shape {tuple(step_input.event.shape)}"
            raise ValueError(msg)
        event = step_input.event.unsqueeze(0) if unbatched else step_input.event
        card_id = step_input.card_id.unsqueeze(0) if unbatched else step_input.card_id
        z_cards = (
            None
            if step_input.zone_card_ids is None
            else (step_input.zone_card_ids.unsqueeze(0) if unbatched else step_input.zone_card_ids)
        )
        z_ids = (
            None
            if step_input.zone_ids is None
            else (step_input.zone_ids.unsqueeze(0) if unbatched else step_input.zone_ids)
        )
        z_cnt = (
            None
            if step_input.zone_counts is None
            else (step_input.zone_counts.unsqueeze(0) if unbatched else step_input.zone_counts)
        )
        step_vec = self.encode_steps(
            events=event,
            card_ids=card_id,
            zone_card_ids=z_cards,
            zone_ids=z_ids,
            zone_counts=z_cnt,
            card_proj_table=card_proj_table,
        )
        h_in = self._normalize_hidden(hidden, batch=step_vec.shape[0], device=step_vec.device, dtype=step_vec.dtype)
        _, h_next = self.gru(step_vec.unsqueeze(1), h_in)
        return h_next.squeeze(1) if unbatched else h_next

    def encode_sequence(
        self,
        history: BeliefHistoryBatch,
        *,
        card_proj_table: Tensor | None = None,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        steps = self.encode_steps(
            events=history.events,
            card_ids=history.card_ids,
            zone_card_ids=history.zone_card_ids,
            zone_ids=history.zone_ids,
            zone_counts=history.zone_counts,
            card_proj_table=card_proj_table,
        )
        batch, seq_len, _ = steps.shape
        mask = history.mask.to(device=steps.device, dtype=torch.bool)
        h0 = self._normalize_hidden(hidden, batch=batch, device=steps.device, dtype=steps.dtype)
        if seq_len == 0 or not bool(mask.any()):
            return torch.zeros_like(steps), h0
        if bool(mask.all()):
            outputs, h_final = self.gru(steps, h0)
            return outputs, h_final
        if steps.device.type != "mps" and _is_contiguous_prefix(mask):
            return _run_gru_packed(self.gru, steps, lengths=mask.sum(dim=1), h0=h0)
        return _run_gru_masked_loop(self.gru, steps, mask=mask, h0=h0)

    def project_hidden(self, hidden: Tensor, *, batch: int) -> Tensor:
        h = self._normalize_hidden(hidden, batch=batch, device=self.out_proj.weight.device, dtype=torch.float32)
        return self.out_proj(h[-1])

    def _normalize_hidden(
        self,
        hidden: Tensor | None,
        *,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if hidden is None:
            return self.initial_state(batch, device=device, dtype=dtype)
        h = hidden.to(device=device, dtype=dtype)
        if h.ndim == _UNBATCHED_HIDDEN_NDIM and batch == 1 and h.shape == (self.layers, self.hidden_dim):
            return h.unsqueeze(1)
        expected = (self.layers, batch, self.hidden_dim)
        if h.ndim != _BATCHED_HIDDEN_NDIM or tuple(h.shape) != expected:
            msg = f"GRU hidden state must have shape {expected}, got {tuple(h.shape)}"
            raise ValueError(msg)
        return h

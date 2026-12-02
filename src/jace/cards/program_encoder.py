"""Packed-GRU program card encoder shared across Jace models.

Encodes each card's `managym` rules program (a variable-length sequence of
`(kind, value)` token ids padded with `padding_idx`) into a dense vector using
a one-layer GRU over packed real tokens only, matching gameplay RL's
`SemanticCardEncoder` pattern with zero per-card ID parameters and zero engine
or `manabot` imports.

Every downstream model (`BeliefNet`, `SetTransformerPrior`, `MatchupPredictor`,
`PolicyBeliefAuxHead`, and future draft/deck models) reads card vectors through
the `CardVectors` protocol and owns its own task-specific projection head.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self, override

import numpy as np
import torch
from torch import Tensor, nn
from torch.autograd import Function
from torch.nn import functional
from torch.nn.utils.rnn import PackedSequence

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class _GruCtx(Protocol):
    saved_tensors: tuple[Tensor, ...]
    sizes: tuple[int, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


__all__ = (
    "CardTable",
    "CardVectors",
    "PackedProgramEncoder",
    "ProgramSchedule",
    "own_parameters",
    "pack_programs",
    "packed_gru",
)

_PROGRAM_NDIM = 2
_CHUNK_STEPS = 64


class CardVectors(Protocol):
    @property
    def cards(self) -> int: ...

    @property
    def width(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    def __call__(self, cards: Tensor) -> Tensor: ...


class CardTable(nn.Module):
    def __init__(self, table: Tensor) -> None:
        super().__init__()
        self.table: Tensor
        self.register_buffer("table", table.detach().clone())

    @property
    def cards(self) -> int:
        return self.table.shape[0]

    @property
    def width(self) -> int:
        return self.table.shape[1]

    @property
    def device(self) -> torch.device:
        return self.table.device

    @override
    def forward(self, cards: Tensor) -> Tensor:
        return self.table[cards]


def own_parameters(model: nn.Module, embedding: nn.Module) -> tuple[nn.Parameter, ...]:
    shared = {id(parameter) for parameter in embedding.parameters()}
    return tuple(parameter for parameter in model.parameters() if id(parameter) not in shared)


@dataclass(frozen=True, slots=True)
class ProgramSchedule:
    packed_tokens: Tensor
    sizes: tuple[int, ...]
    restore: Tensor


def pack_programs(program: Tensor, *, padding_idx: int = 0) -> ProgramSchedule:
    """Pack `[cards, longest]` padded token ids into time-major real-token order.

    Sequences are sorted by descending real-token length (`stable=True`) so step
    `t` holds the `sizes[t]` active sequences. Every card must contain at least
    one non-padding token; empty rows raise `ValueError`.
    """
    if program.ndim != _PROGRAM_NDIM or program.shape[0] == 0:
        msg = f"program must be a non-empty 2D tensor [cards, longest], got shape {tuple(program.shape)}"
        raise ValueError(msg)
    real = program != padding_idx
    lengths = real.sum(dim=1)
    if bool((lengths <= 0).any()):
        empty_row = int(lengths.argmin().item())
        msg = f"card row {empty_row} has no non-padding program tokens"
        raise ValueError(msg)
    order = lengths.argsort(descending=True, stable=True)
    sorted_lengths = lengths[order]
    sorted_program = program[order]
    max_len = int(sorted_lengths[0].item())
    sizes = tuple(int((sorted_lengths > step).sum().item()) for step in range(max_len))
    chunks = [sorted_program[:live, step] for step, live in enumerate(sizes)]
    packed_tokens = torch.cat(chunks, dim=0).to(dtype=torch.int64)
    restore = torch.empty_like(order)
    restore[order] = torch.arange(order.shape[0], device=order.device, dtype=order.dtype)
    return ProgramSchedule(packed_tokens=packed_tokens, sizes=sizes, restore=restore)


class _PackedGruRecurrence(Function):
    @staticmethod
    def forward(  # noqa: PLR0917 -- torch.autograd.Function.apply requires positional tensor args
        ctx: _GruCtx,
        projected: Tensor,
        w_hh: Tensor,
        b_hh: Tensor,
        initial: Tensor,
        prev_rows: Tensor,
        sizes: tuple[int, ...],
    ) -> Tensor:
        total, width = projected.shape[0], initial.shape[1]
        outputs = projected.new_empty((total, width))
        reset_buf = projected.new_empty((total, width))
        update_buf = projected.new_empty((total, width))
        cand_buf = projected.new_empty((total, width))
        un_buf = projected.new_empty((total, width))
        state = initial
        offset = 0
        for live in sizes:
            stop = offset + live
            x = projected[offset:stop]
            rec = functional.linear(state[:live], w_hh, b_hh)
            gates = torch.sigmoid(x[:, : 2 * width] + rec[:, : 2 * width])
            reset, update = gates[:, :width], gates[:, width:]
            u_n = rec[:, 2 * width :]
            cand = torch.tanh(x[:, 2 * width :] + reset * u_n)
            state = torch.lerp(cand, state[:live], update)
            outputs[offset:stop] = state
            reset_buf[offset:stop] = reset
            update_buf[offset:stop] = update
            cand_buf[offset:stop] = cand
            un_buf[offset:stop] = u_n
            offset = stop
        ctx.save_for_backward(outputs, reset_buf, update_buf, cand_buf, un_buf, prev_rows, w_hh, initial)
        ctx.sizes = sizes
        return outputs

    @staticmethod
    def backward(ctx: _GruCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, None, None]:
        grad_out = grad_outputs[0]
        outputs, reset_buf, update_buf, cand_buf, un_buf, prev_rows, w_hh, initial = ctx.saved_tensors
        sizes = ctx.sizes
        total, width = grad_out.shape
        d_proj = grad_out.new_empty((total, 3 * width))
        d_u = grad_out.new_empty((total, 3 * width))
        all_states = torch.cat((outputs, initial), dim=0)
        prev_states = all_states[prev_rows]
        carry = grad_out.new_zeros((0, width))
        offset = total
        for live in reversed(sizes):
            start = offset - live
            dh = grad_out[start:offset]
            if carry.shape[0] > 0:
                dh = dh.clone()
                dh[: carry.shape[0]].add_(carry)
            r = reset_buf[start:offset]
            z = update_buf[start:offset]
            n = cand_buf[start:offset]
            u_n = un_buf[start:offset]
            s_prev = prev_states[start:offset]
            da_n = dh * (1.0 - z) * (1.0 - n * n)
            da_z = dh * (s_prev - n) * z * (1.0 - z)
            da_r = da_n * u_n * r * (1.0 - r)
            du_n = da_n * r
            d_proj[start:offset, :width] = da_r
            d_proj[start:offset, width : 2 * width] = da_z
            d_proj[start:offset, 2 * width :] = da_n
            d_u[start:offset, :width] = da_r
            d_u[start:offset, width : 2 * width] = da_z
            d_u[start:offset, 2 * width :] = du_n
            carry = dh * z + d_u[start:offset] @ w_hh
            offset = start
        d_w_hh = d_u.T @ prev_states
        d_b_hh = d_u.sum(dim=0)
        return d_proj, d_w_hh, d_b_hh, carry, None, None


def _unrolled_packed_gru(
    gru: nn.GRU,
    data: Tensor,
    *,
    sizes: Sequence[int],
    initial: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    w_ih = gru.get_parameter("weight_ih_l0")
    w_hh = gru.get_parameter("weight_hh_l0")
    b_ih = gru.get_parameter("bias_ih_l0")
    b_hh = gru.get_parameter("bias_hh_l0")
    sizes_t = tuple(int(s) for s in sizes)
    with torch.autocast(data.device.type, enabled=False):
        projected = functional.linear(data.to(dtype=w_ih.dtype), w_ih, b_ih)
        init = (
            projected.new_zeros(sizes_t[0], gru.hidden_size) if initial is None else initial.to(dtype=projected.dtype)
        )
        offsets = np.concatenate(([0], np.cumsum(sizes_t, dtype=np.int64)))
        total = int(offsets[-1])
        prev = [np.arange(sizes_t[0], dtype=np.int64) + total] + [
            offsets[step - 1] + np.arange(sizes_t[step], dtype=np.int64) for step in range(1, len(sizes_t))
        ]
        following = [*sizes_t[1:], 0]
        final = [
            offsets[step] + np.arange(following[step], sizes_t[step], dtype=np.int64) for step in range(len(sizes_t))
        ][::-1]
        rows = torch.from_numpy(np.concatenate(prev + final)).to(data.device)
        outputs = _PackedGruRecurrence.apply(projected, w_hh, b_hh, init, rows[:total], sizes_t)
        if not isinstance(outputs, Tensor):
            msg = "packed GRU recurrence did not return a tensor"
            raise TypeError(msg)
        return outputs, outputs[rows[total:]]


def packed_gru(
    gru: nn.GRU,
    data: Tensor,
    *,
    sizes: Sequence[int],
    initial: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run a 1-layer `nn.GRU` over packed rows `[N, I]` with per-step `sizes`.

    Uses PyTorch's fused `PackedSequence` kernel on CPU and CUDA, and a hoisted
    input-projection recurrence on MPS where `PackedSequence` dispatches slowly.
    Returns `(packed_outputs [N, H], final_hidden [sizes[0], H])` in sorted order.
    """
    if data.device.type == "mps":
        return _unrolled_packed_gru(gru, data, sizes=sizes, initial=initial)
    packed = PackedSequence(data, torch.tensor(sizes, dtype=torch.int64))
    output, hidden = gru(packed, None if initial is None else initial.unsqueeze(0))
    return output.data, hidden[0]


class PackedProgramEncoder(nn.Module):
    """Encode each card's engine program with a packed 1-layer GRU.

    `program` is int64 `[cards, longest]` padded with `padding_idx` (as returned
    by `jace.data.program_tokens` or `jace.data.program_tokens_for_names`). Only
    non-padding tokens are embedded and stepped through the GRU, so a card's
    vector depends strictly on its own rules program regardless of pool ordering
    or maximum sequence length.
    """

    def __init__(
        self,
        program: Tensor,
        *,
        vocabulary_size: int,
        width: int,
        embed_dim: int | None = None,
        padding_idx: int = 0,
        norm: bool = True,
    ) -> None:
        super().__init__()
        if vocabulary_size <= padding_idx:
            msg = f"vocabulary_size ({vocabulary_size}) must exceed padding_idx ({padding_idx})"
            raise ValueError(msg)
        schedule = pack_programs(program, padding_idx=padding_idx)
        self.width: int = width
        self.embed_dim: int = width if embed_dim is None else embed_dim
        self.vocabulary_size: int = vocabulary_size
        self.padding_idx: int = padding_idx
        self.sizes: tuple[int, ...] = schedule.sizes
        self.program: Tensor
        self.packed_tokens: Tensor
        self.restore_order: Tensor
        self.register_buffer("program", program.detach().clone().to(dtype=torch.int64), persistent=False)
        self.register_buffer("packed_tokens", schedule.packed_tokens, persistent=False)
        self.register_buffer("restore_order", schedule.restore, persistent=False)
        self.token_embedding: nn.Embedding = nn.Embedding(vocabulary_size, self.embed_dim, padding_idx=padding_idx)
        self.encoder: nn.GRU = nn.GRU(self.embed_dim, width, num_layers=1)
        self.norm: nn.LayerNorm | None = nn.LayerNorm(width) if norm else None

    @property
    def cards(self) -> int:
        return int(self.program.shape[0])

    @property
    def device(self) -> torch.device:
        return self.packed_tokens.device

    def encode_catalog(self) -> Tensor:
        tokens = self.token_embedding(self.packed_tokens)
        steps = self.sizes
        chunk = len(steps) if tokens.device.type == "mps" else _CHUNK_STEPS
        state: Tensor | None = None
        finished: list[Tensor] = []
        offset = 0
        for start in range(0, len(steps), chunk):
            batch_sizes = steps[start : start + chunk]
            count = sum(batch_sizes)
            data = tokens[offset : offset + count]
            offset += count
            _, state = packed_gru(
                self.encoder,
                data,
                sizes=batch_sizes,
                initial=None if state is None else state[: batch_sizes[0]],
            )
            remaining = steps[start + chunk] if start + chunk < len(steps) else 0
            finished.append(state[remaining:])
        encoded = torch.cat(finished[::-1], dim=0)[self.restore_order]
        return encoded if self.norm is None else self.norm(encoded)

    @override
    def forward(self, cards: Tensor) -> Tensor:
        table = self.encode_catalog()
        if table.is_cuda and torch.is_grad_enabled() and table.requires_grad:
            return functional.embedding(cards, table)
        return table[cards]

    def freeze(self) -> CardTable:
        with torch.no_grad():
            return CardTable(self.encode_catalog())

    def rebind_program(self, program: Tensor) -> Self:
        tokens_i64 = program.detach().clone().to(dtype=torch.int64)
        schedule = pack_programs(tokens_i64, padding_idx=self.padding_idx)
        min_tok = int(tokens_i64.min().item())
        max_tok = int(tokens_i64.max().item())
        if min_tok < 0 or max_tok >= self.vocabulary_size:
            msg = f"program token ids [{min_tok}, {max_tok}] exceed vocabulary_size ({self.vocabulary_size})"
            raise ValueError(msg)
        target_device = self.packed_tokens.device
        self.sizes = schedule.sizes
        self.register_buffer("program", tokens_i64.to(device=target_device), persistent=False)
        self.register_buffer("packed_tokens", schedule.packed_tokens.to(device=target_device), persistent=False)
        self.register_buffer("restore_order", schedule.restore.to(device=target_device), persistent=False)
        return self

    def rebind_cards(
        self,
        card_names: Sequence[str],
        *,
        programs: Mapping[str, Sequence[int]] | None = None,
        vocabulary: Mapping[tuple[int, int], int] | None = None,
    ) -> Self:
        """Rebind catalog buffers to `card_names` from `managym` (or explicit `programs`/`vocabulary`).

        Preserves 100% of the trained `token_embedding`, GRU `encoder`, and `norm`
        weights so a `BeliefNet` or `MatchupPredictor` can evaluate zero-shot on an
        unseen set.
        """
        # Lazy imports keep `jace.cards` free of engine startup overhead and avoid a cards<->data cycle.
        from jace.data.catalog import engine_cards, program_vocabulary  # noqa: PLC0415
        from jace.data.programs import program_tokens_for_names  # noqa: PLC0415

        resolved_vocab = program_vocabulary() if vocabulary is None else vocabulary
        resolved_programs = {card.name: card.program for card in engine_cards()} if programs is None else programs
        tokens = program_tokens_for_names(card_names, programs=resolved_programs, vocabulary=resolved_vocab)
        return self.rebind_program(tokens)

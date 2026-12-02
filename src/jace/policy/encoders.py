"""Neural sub-encoders for Jace's v11 gameplay policy.

Reuses `jace.cards.packed_gru` for all packed-sequence GRU reductions (card
programs, fact program sequences, and shared continuous-effect details) and
provides `BeliefCardEncoder` for zero-gated top-K opponent card belief
conditioning with zero `manabot` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch
from torch import Tensor, nn
from torch.nn import functional

from jace.cards.program_encoder import packed_gru

if TYPE_CHECKING:
    from jace.policy.catalog import CatalogPrograms, PackedSchedule
    from jace.policy.prepare import EffectRoutes, FactRoutes, PreparedBatch

__all__ = (
    "BeliefCardEncoder",
    "ContinuationEncoder",
    "FactEncoder",
    "KnowledgeEncoder",
    "LiveTokenAttention",
    "NameCandidateEncoder",
    "ProjectionMLP",
    "SharedEffectEncoder",
    "layer_init",
)

_CHUNK_STEPS = 64
_EMBED_ATTENUATION = 60.0
_NUMBER_LOG_SCALE = 10.0


def layer_init(layer: nn.Linear, *, gain: float = 1.0, bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def _program_number(value: Tensor) -> Tensor:
    return value.sign() * value.abs().log1p() / _NUMBER_LOG_SCALE


def _embedding_rows(table: nn.Embedding, rows: Tensor) -> Tensor:
    if rows.numel() == 0:
        return table.weight.new_zeros((*rows.shape, table.embedding_dim))
    return table(rows)


def _lookup_definitions(definitions: Tensor, rows: Tensor) -> Tensor:
    if definitions.is_cuda and torch.is_grad_enabled() and definitions.requires_grad:
        return functional.embedding(rows, definitions)
    return definitions[rows]


def _masked_norm(norm: nn.LayerNorm | None, stream: Tensor, *, weights: Tensor) -> Tensor:
    if norm is None:
        return stream
    present = (weights > 0).flatten(2).any(dim=-1)
    return norm(stream) * present.unsqueeze(-1).to(dtype=stream.dtype)


class ProjectionMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            layer_init(nn.Linear(input_dim, output_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(output_dim, output_dim)),
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.projection(x)


class KnowledgeEncoder(nn.Module):
    """Encodes card rules programs via packed GRU and pools player knowledge streams.

    State-dict parameter and buffer names match Jace's existing `.safetensors`
    checkpoints (`semantic_cards.*`) so `Flagship-u2000` weights load directly.
    """

    def __init__(
        self,
        buffers: dict[str, Tensor],
        *,
        embedding_rows: int,
        hidden_dim: int,
        stream_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(embedding_rows, hidden_dim)
        self.encoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.tokens: Tensor
        self.lengths: Tensor
        self.definition_rows: Tensor
        for name, tensor in buffers.items():
            self.register_buffer(name, tensor)
        self.decklist_projection = nn.Linear(4 * hidden_dim, hidden_dim)
        self.library_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.hand_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim) if stream_norm else None
        self.library_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim) if stream_norm else None
        self.decklist_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim) if stream_norm else None

    def encode_definitions(self, programs: CatalogPrograms[Tensor]) -> Tensor:
        count = int(self.tokens.shape[0])
        table = self.token_embedding.weight.new_zeros((count + 1, self.token_embedding.embedding_dim))
        if programs.rows.numel() == 0:
            return table
        tokens = self.token_embedding(programs.tokens)
        steps = programs.schedule.sizes
        chunk = len(steps) if tokens.device.type == "mps" else _CHUNK_STEPS
        state: Tensor | None = None
        finished: list[Tensor] = []
        offset = 0
        for start in range(0, len(steps), chunk):
            batch_sizes = steps[start : start + chunk]
            count_step = sum(batch_sizes)
            data = tokens[offset : offset + count_step]
            offset += count_step
            _, state = packed_gru(
                self.encoder,
                data,
                sizes=batch_sizes,
                initial=None if state is None else state[: batch_sizes[0]],
            )
            remaining = steps[start + chunk] if start + chunk < len(steps) else 0
            finished.append(state[remaining:])
        encoded = torch.cat(finished[::-1], dim=0)[programs.schedule.restore]
        return table.index_copy(0, programs.rows, encoded.to(dtype=table.dtype))

    @staticmethod
    def lookup(definitions: Tensor, rows: Tensor) -> Tensor:
        return _lookup_definitions(definitions, rows)

    @override
    def forward(self, batch: PreparedBatch[Tensor], definitions: Tensor) -> tuple[Tensor, Tensor]:
        cards = _lookup_definitions(definitions, batch.card_rows)
        attenuation = _EMBED_ATTENUATION if self.hand_norm is None else 1.0
        hand = (_lookup_definitions(definitions, batch.known_rows) * batch.known_counts[..., None] / attenuation).sum(
            dim=2
        )
        hand = _masked_norm(self.hand_norm, hand, weights=batch.known_counts)
        lib_pooled = (
            _lookup_definitions(definitions, batch.library_rows) * batch.library_weights[..., None] / attenuation
        ).sum(dim=2)
        library = _masked_norm(self.library_norm, self.library_projection(lib_pooled), weights=batch.library_weights)
        deck_pooled = torch.einsum(
            "bsrh,bsrc->bsch",
            _lookup_definitions(definitions, batch.deck_rows),
            batch.deck_counts,
        ).flatten(start_dim=2)
        decklist = _masked_norm(self.decklist_norm, self.decklist_projection(deck_pooled), weights=batch.deck_counts)
        return cards, hand + library + decklist


class FactEncoder(nn.Module):
    def __init__(self, width: int, *, numeric: int, fact_kinds: int) -> None:
        super().__init__()
        self.kind = nn.Embedding(fact_kinds + 1, width)
        self.numeric = nn.Linear(numeric, width)
        self.program_numeric = nn.Linear(1, width)
        self.program_sequence = nn.GRU(width, width, batch_first=True)
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @override
    def forward(
        self,
        rows: FactRoutes[Tensor],
        objects: Tensor,
        *,
        token_embedding: nn.Embedding,
        definitions: Tensor,
    ) -> Tensor:
        id_emb = torch.where(rows.id_mask.bool().unsqueeze(-1), _embedding_rows(token_embedding, rows.id_rows), 0)
        det_emb = torch.where(
            rows.detail_mask.bool().unsqueeze(-1), _embedding_rows(token_embedding, rows.detail_rows), 0
        )
        tok_emb = torch.where(
            rows.token_mask.bool().unsqueeze(-1), _embedding_rows(token_embedding, rows.token_rows), 0
        )
        src_emb = _lookup_definitions(definitions, rows.source_rows)
        hidden = self.kind(rows.kinds) + id_emb + det_emb + tok_emb + src_emb + self.numeric(rows.columns)
        if rows.programs is not None:
            prog = rows.programs
            tokens = hidden.flatten(0, 1)[prog.rows] + self.program_numeric(_program_number(prog.numbers).unsqueeze(-1))
            packed, _ = packed_gru(self.program_sequence, tokens[prog.schedule.gather], sizes=prog.schedule.sizes)
            sequence = packed[prog.schedule.unpack]
            hidden = hidden.masked_scatter(
                prog.mask.view_as(rows.kinds).unsqueeze(-1), (tokens + sequence).to(dtype=hidden.dtype)
            )
        encoded = self.output(torch.tanh(hidden)).masked_fill((rows.linked == 0).unsqueeze(-1), 0)
        if rows.compact:
            flat = torch.zeros_like(objects).flatten(0, 1)
            return objects + flat.index_add(0, rows.targets, encoded[0].to(dtype=objects.dtype)).view_as(objects)
        batch_offsets = torch.arange(objects.shape[0], device=objects.device)[:, None] * objects.shape[1]
        targets = rows.targets.view(rows.kinds.shape) - batch_offsets
        delta = torch.zeros_like(objects).scatter_add(
            1, targets.unsqueeze(-1).expand(-1, -1, objects.shape[-1]), encoded.to(dtype=objects.dtype)
        )
        return objects + delta


class _RecordReducer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gru = nn.GRU(width, width, batch_first=True)
        self.output = nn.Linear(width, width)

    @override
    def forward(self, tokens: Tensor, schedule: PackedSchedule[Tensor]) -> Tensor:
        _, hidden = packed_gru(self.gru, tokens[schedule.gather], sizes=schedule.sizes)
        return self.output(torch.tanh(hidden[schedule.restore]))


class SharedEffectEncoder(nn.Module):
    def __init__(self, width: int, *, numeric: int) -> None:
        super().__init__()
        self.detail_kind = nn.Embedding(20, width)
        self.detail_number = nn.Linear(1, width)
        self.header = nn.Linear(numeric + 2 * width, width)
        self.reducer = _RecordReducer(width)

    @override
    def forward(
        self,
        rows: EffectRoutes[Tensor] | None,
        objects: Tensor,
        *,
        token_embedding: nn.Embedding,
        definitions: Tensor,
    ) -> Tensor:
        if rows is None:
            return objects
        table = objects.flatten(0, 1)
        controller = table[rows.controller].masked_fill((rows.controller_mask == 0)[:, None], 0)
        source_obj = table[rows.source_object].masked_fill((rows.source_object_mask == 0)[:, None], 0)
        header = self.header(torch.cat((rows.numeric, controller, source_obj), dim=-1))
        mod = _embedding_rows(token_embedding, rows.modification_rows)
        sources = _lookup_definitions(definitions, rows.source_rows)
        detail = _embedding_rows(token_embedding, rows.detail_rows)
        detail_tokens = detail + _embedding_rows(self.detail_kind, rows.detail_kinds)
        num_term = self.detail_number(_program_number(rows.detail_numbers.to(dtype=objects.dtype)).unsqueeze(-1))
        detail_tokens = detail_tokens + num_term.masked_fill((rows.detail_is_number == 0).unsqueeze(-1), 0)
        tokens = torch.cat((torch.stack((mod, sources, torch.tanh(header)), dim=1).flatten(0, 1), detail_tokens))
        encoded = self.reducer(tokens[rows.token_indexes], rows.schedule)
        delta = torch.zeros_like(table).index_add(0, rows.routes, encoded[rows.member_records].to(dtype=table.dtype))
        return objects + delta.reshape_as(objects)


class ContinuationEncoder(nn.Module):
    def __init__(self, width: int, *, relation_features: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(relation_features + 4 * width, width),
            nn.Tanh(),
            nn.Linear(width, width),
        )

    def encode_rows(self, batch: PreparedBatch[Tensor], objects: Tensor, *, definitions: Tensor) -> Tensor:
        features: list[Tensor] = [batch.relation_features]
        for indexes, mask in zip(batch.relation_objects, batch.relation_object_masks, strict=True):
            linked = objects.flatten(0, 1)[indexes].view(*batch.relation_valid.shape, objects.shape[-1])
            features.append(linked.masked_fill((mask == 0).unsqueeze(-1), 0))
        features.extend((definitions[:, :, 0], definitions[:, :, 1]))
        encoded = self.projection(torch.cat(features, dim=-1))
        return encoded.masked_fill((batch.relation_valid == 0).unsqueeze(-1), 0)

    @staticmethod
    def frame_context(batch: PreparedBatch[Tensor], encoded: Tensor) -> Tensor:
        flat = encoded.flatten(0, 1)
        indexes = batch.frame_indexes.unsqueeze(-1).expand_as(flat)
        pooled = torch.zeros_like(flat).scatter_add(0, indexes, flat).view_as(encoded)
        valid = batch.relation_valid
        counts = torch.zeros_like(valid).flatten().scatter_add(0, batch.frame_indexes, valid.flatten()).view_as(valid)
        return pooled / counts.clamp_min(1).unsqueeze(-1)


class NameCandidateEncoder(nn.Module):
    def __init__(
        self,
        definitions: Tensor,
        *,
        program_rows: Tensor,
        hidden_dim: int,
        onto_definitions: bool = False,
    ) -> None:
        super().__init__()
        self.onto_definitions = onto_definitions
        self.definitions: Tensor
        self.program_rows: Tensor
        self._public_mask: Tensor
        self.register_buffer("definitions", definitions)
        self.register_buffer("program_rows", program_rows)
        self.register_buffer("_public_mask", definitions != 0, persistent=False)
        self.embedding = nn.Embedding(int(definitions.shape[0]), hidden_dim, padding_idx=0)

    @override
    def forward(self, batch: PreparedBatch[Tensor]) -> Tensor:
        embedded = self.embedding(batch.name_rows)
        names = self.embedding.weight[1:]
        prefix = torch.cat((names.new_zeros((1, names.shape[1])), names.cumsum(dim=0)), dim=0)
        totals = prefix[batch.group_last] - prefix[batch.group_first]
        groups = torch.where(batch.group_mask.bool().unsqueeze(-1), totals / batch.group_counts.unsqueeze(-1), 0.0)
        return embedded + groups

    def public_definitions(self, programs: Tensor) -> Tensor:
        if not self.onto_definitions:
            return programs
        masked = torch.where(self._public_mask[:, None], self.embedding.weight, 0).to(dtype=programs.dtype)
        return programs.index_add(0, self.program_rows, masked)


class BeliefCardEncoder(nn.Module):
    """Encodes detached top-K opponent card beliefs into a zero-gated trunk residual.

    Reuses `KnowledgeEncoder`'s card-program definitions table for top-K predicted
    opponent cards, combines them with projected `(hand_prob, deck_share)` scalars,
    pools hand-weighted and deck-weighted summaries, and projects through a
    zero-initialized gate so untrained weights preserve baseline outputs bit-for-bit.
    """

    def __init__(self, hidden_dim: int, *, top_k: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.prob_proj = nn.Sequential(
            layer_init(nn.Linear(2, hidden_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
        )
        self.card_mlp = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
        )
        self.norm = nn.LayerNorm(2 * hidden_dim)
        self.output_gate = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.output_gate.weight)

    @override
    def forward(
        self,
        definitions: Tensor,
        *,
        card_rows: Tensor | None,
        probs: Tensor | None,
        batch_size: int,
        dtype: torch.dtype,
    ) -> Tensor:
        if card_rows is None or probs is None:
            return definitions.new_zeros((batch_size, self.hidden_dim), dtype=dtype)
        rows = card_rows.to(device=definitions.device, dtype=torch.int64)
        valid = rows > 0
        valid_f = valid.unsqueeze(-1).to(dtype=dtype)
        card_emb = _lookup_definitions(definitions, rows).to(dtype=dtype)
        probs_t = probs.to(device=definitions.device, dtype=dtype).clamp_min(0.0)
        tokens = self.card_mlp(card_emb + self.prob_proj(probs_t)) * valid_f
        w_hand = probs_t[..., 0:1] * valid_f
        w_deck = probs_t[..., 1:2] * valid_f
        hand_pool = (tokens * w_hand).sum(dim=1) / w_hand.sum(dim=1).clamp_min(1.0)
        deck_pool = (tokens * w_deck).sum(dim=1) / w_deck.sum(dim=1).clamp_min(1.0)
        has_any = valid.any(dim=1, keepdim=True).to(dtype=dtype)
        pooled = self.norm(torch.cat((hand_pool, deck_pool), dim=-1)) * has_any
        return self.output_gate(pooled).to(dtype=dtype) * has_any


@dataclass(frozen=True, slots=True)
class LiveTokenAttention:
    index: Tensor
    offsets: Tensor
    batch: int
    slots: int

    def gather(self, values: Tensor) -> Tensor:
        return values.reshape(self.batch * self.slots, *values.shape[2:]).index_select(0, self.index)

    def scatter(self, packed: Tensor) -> Tensor:
        rest = packed.shape[1:]
        full = packed.new_zeros((self.batch * self.slots, *rest))
        return full.index_copy(0, self.index, packed).view(self.batch, self.slots, *rest)

    def self_attention(self, mha: nn.MultiheadAttention, packed: Tensor) -> Tensor:
        length, width = packed.shape
        heads = mha.num_heads
        qkv = functional.linear(packed, mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = (
            torch.nested.nested_tensor_from_jagged(
                part.contiguous(),
                self.offsets,
                min_seqlen=1,
                max_seqlen=min(self.slots, length),
            ).transpose(1, 2)
            for part in qkv.view(length, 3, heads, width // heads).unbind(1)
        )
        out = functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).values().reshape(length, width)
        return functional.linear(out, mha.out_proj.weight, mha.out_proj.bias)

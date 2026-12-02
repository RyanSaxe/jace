"""Host-side preparation, row sizing, and magnet distributions on `managym.ObservationBatch`.

Reads `managym.ObservationBatch.tables()` via `_csr.py`, builds object features,
fact/shared-effect/continuation/action routes, computes row sizes and reference
magnet distributions directly from CSR buffers, and converts arrays cleanly to
CPU, MPS, or CUDA tensors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import managym
import numpy as np
from managym.enums import ActionEnum

from jace.policy._batch import EffectRoutes, FactPrograms, FactRoutes, PreparedBatch, move_to_device
from jace.policy._csr import NativeSpans, bucket_power_of_two, extract_spans, object_slots
from jace.policy.catalog import LookupTables, RecordNamespace, object_ownership, pack_lengths
from jace.policy.spec import (
    FACT_COMBAT_RESTRICTION,
    NAME_ID_KINDS,
    NAMED_DETAIL_KINDS,
    NUMBER_TOKEN_KINDS,
    ORDINAL_ID_KINDS,
    PROGRAM_KINDS,
    PROGRAM_TOKEN_KIND,
    RANK_SCALE,
    ObservationSpec,
    col,
    cols,
    duration_flags,
    read_numeric,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = (
    "EffectRoutes",
    "FactPrograms",
    "FactRoutes",
    "PreparedBatch",
    "encode_observations",
    "move_to_device",
    "observation_row_sizes",
    "prepare_batch",
    "reference_distribution",
)

type Array = np.ndarray
type AttentionLayout = Literal["padded", "used_columns", "bucketed_columns", "live_tokens"]
type FactLayout = Literal["padded", "used_columns", "live_rows", "bucketed_live_rows"]

_MIN_LIVE_FACT_ROWS = 64
_TOKEN_KIND_INT = 4
_TOKEN_KIND_BOOL = 5
_SEATS = ("agent", "opponent")
_PERM_KEYS = ("agent_permanents", "opponent_permanents")
_OBJECT_KEYS = ("agent_player", "opponent_player", "agent_cards", "opponent_cards", *_PERM_KEYS)
_PACKED_SKIP = frozenset(
    {
        "facts",
        "effects",
        "effect_details",
        "effect_members",
        "actions",
        "action_focus",
        "name_candidates",
        "agent_cards",
        "opponent_cards",
    }
)
_FEATURE_DENSE_KEYS = frozenset({"agent_player", "opponent_player", "player_turn_state"})

_PERM_DEF = col("agent_permanents", "definition")
_STACK_IS_MINE = col("stack", "is_mine")
_STACK_DEF = col("stack", "definition")
_STACK_SRC = col("stack", "source")
_REL_VALID = col("relations", "valid")
_REL_OBJS = cols("relations", "source", "reference")
_REL_DEFS = cols("relations", "source_definition", "reference_definition")
_REL_FRAME = col("relations", "frame")
_REL_FRAME_KIND = col("relations", "frame_kind")
_NAME_COL, _NAME_DEF, _GROUP_FIRST, _GROUP_LAST = cols(
    "name_candidates", "name", "definition", "group_first", "group_last"
)
_HAND_DEF, _HAND_CNT = cols("known_hand", "definition", "count")
_LIB_DEF, _LIB_POS = cols("known_library", "definition", "position")
_DECK_DEF, _DECK_MAIN = cols("decklists", "definition", "main")
_FACT_OBJ = col("facts", "object")
_FACT_KIND = col("facts", "kind")
_FACT_ID = col("facts", "id_high")
_FACT_DETAIL = col("facts", "detail_high")
_FACT_VAL = col("facts", "value")
_FACT_VAL2 = col("facts", "value_2")
_FACT_DUR = col("facts", "duration")
_FACT_ORDER = col("facts", "timestamp")
_FACT_SRC = col("facts", "source_definition")
_EFF_MOD = col("effects", "modification_high")
_EFF_LINKS = cols("effects", "controller", "source")
_EFF_SRC = col("effects", "source_definition")
_EFF_SPANS = cols("effects", "detail_offset", "detail_count", "member_offset", "member_count")
_DET_KIND = col("effect_details", "kind")
_DET_VAL = col("effect_details", "value_high")
_MEM_OBJ = col("effect_members", "object")


def encode_observations(
    observations: Sequence[managym.Observation], spec: ObservationSpec, *, overflow: str | None = None
) -> managym.ObservationBatch:
    return managym.encode_observation_batch(list(observations), spec.layout, overflow or spec.action_overflow)


def _padded_rows(values: Array, selected: Array) -> Array:
    out = np.zeros((*selected.shape, *values.shape[1:]), dtype=values.dtype)
    out[selected] = values
    return out


def _select_attention_columns(spans: NativeSpans, *, total_width: int, bucketed: bool) -> Array | None:
    start = 0
    segments: list[Array] = []
    for key in (*_OBJECT_KEYS, "stack"):
        segments.append(start + np.arange(int(spans.tables[key].counts.max(initial=0))))
        start += spans.capacities[key]
    used = np.concatenate(segments)
    if len(used) == 0 or len(used) >= total_width:
        return None
    if not bucketed:
        return used
    target = bucket_power_of_two(len(used), total_width)
    if target >= total_width:
        return None
    if target == len(used):
        return used
    keep = np.zeros(total_width, dtype=bool)
    keep[used] = True
    keep[np.flatnonzero(~keep)[: target - len(used)]] = True
    return np.flatnonzero(keep)


def _live_token_coords(spans: NativeSpans) -> tuple[Array, Array]:
    keys = (*_OBJECT_KEYS, "stack")
    counts = np.column_stack([spans.tables[k].counts for k in keys])
    caps = np.array([spans.capacities[k] for k in keys])
    gaps = (caps - counts).ravel()
    skipped = np.cumsum(gaps) - gaps
    lengths = counts.sum(1)
    live_index = np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(skipped, counts.ravel())
    live_offsets = np.concatenate(([0], lengths.cumsum())).astype(np.int64)
    return live_index, live_offsets


def _prepare_fact_programs(
    program_facts: Array, *, word: Array, program_mask: Array, rows: Array
) -> FactPrograms[Array] | None:
    flat = program_mask.reshape(-1)
    if not len(rows):
        return None
    starts = np.nonzero(program_facts[:, _FACT_VAL2] == 0)[0]
    lengths = np.diff(np.append(starts, len(rows)))
    signed = np.where(word >= 2**31, word - 2**32, word).astype(np.float32)
    kind = program_facts[:, _FACT_VAL]
    numbers = np.where((kind == _TOKEN_KIND_INT) | (kind == _TOKEN_KIND_BOOL), signed, 0.0).astype(np.float32)
    positions = np.zeros(flat.size, dtype=np.int64)
    positions[rows] = np.arange(len(rows), dtype=np.int64)
    return FactPrograms(rows=rows, numbers=numbers, positions=positions, mask=flat, schedule=pack_lengths(lengths))


def _prepare_facts(spans: NativeSpans, tables: LookupTables, *, objects: int, layout: FactLayout) -> FactRoutes[Array]:
    fact_span = spans.tables["facts"]
    stop = int(fact_span.counts.max(initial=0)) if layout == "used_columns" else spans.capacities["facts"]
    valid = fact_span.mask(stop)
    live = fact_span.integers[:, : tables.layout.widths["facts"]]
    known = live[..., _FACT_KIND] <= tables.fact_kinds
    if not known.all():
        valid = valid.copy()
        valid[valid] = known
        live = live[known]
    compact = layout in ("live_rows", "bucketed_live_rows")
    owners = np.nonzero(valid)[0][None] if compact else np.arange(len(valid))[:, None]
    if layout == "bucketed_live_rows":
        size = max(_MIN_LIVE_FACT_ROWS, 1 << max(len(live) - 1, 0).bit_length())
        live = np.concatenate((live, np.zeros((size - len(live), *live.shape[1:]), dtype=live.dtype)))
        owners = np.pad(owners, ((0, 0), (0, size - owners.shape[1])))
    pad = (lambda a: a[None]) if compact else (lambda a: _padded_rows(a, valid))
    kinds = live[..., _FACT_KIND].astype(np.int64)
    ident = live[..., _FACT_ID].view(np.uint32).astype(np.int64)
    detail = live[..., _FACT_DETAIL].view(np.uint32).astype(np.int64)
    ordinal = np.isin(kinds, ORDINAL_ID_KINDS)
    readings = tables.layout.readings["facts"]
    payloads = read_numeric(spans.fact_payloads(live), readings=readings[_FACT_VAL : _FACT_VAL + 2], fact_kinds=kinds)
    order = read_numeric(live[..., _FACT_ORDER : _FACT_ORDER + 1], readings=readings[_FACT_ORDER : _FACT_ORDER + 1])
    ord_col = (np.where(ordinal, ident, 0).astype(np.float32) / np.float32(RANK_SCALE))[:, None]
    dur = duration_flags(live[..., _FACT_DUR], readings[_FACT_DUR])
    columns = np.concatenate((payloads, dur, order, ord_col), axis=-1)
    named = (kinds > 0) & ~ordinal
    program = np.isin(kinds, PROGRAM_KINDS)
    restriction = kinds == FACT_COMBAT_RESTRICTION
    named_detail = (np.isin(kinds, NAMED_DETAIL_KINDS) & (detail != 0)) | restriction
    id_space = np.where(np.isin(kinds, NAME_ID_KINDS), RecordNamespace.NAME, RecordNamespace.TOKEN)
    det_space = np.where(restriction, RecordNamespace.RESTRICTION, RecordNamespace.TOKEN)
    id_rows = np.zeros(kinds.shape, dtype=np.int64)
    detail_rows = np.zeros_like(id_rows)
    token_rows = np.zeros_like(id_rows)
    id_rows[named] = tables.names(id_space[named], ident[named])
    detail_rows[named_detail] = tables.names(det_space[named_detail], detail[named_detail])
    token_rows[program] = tables.tokens(live[program, _FACT_VAL], detail[program])
    links = pad(live[..., _FACT_OBJ].astype(np.int64))
    all_prog = pad(program)
    prog_rows = np.flatnonzero(program) if compact else np.flatnonzero(valid)[program]
    return FactRoutes(
        kinds=pad(kinds),
        columns=pad(columns),
        id_rows=pad(id_rows),
        id_mask=pad(named.astype(np.float32)),
        detail_rows=pad(detail_rows),
        detail_mask=pad(named_detail.astype(np.float32)),
        token_rows=pad(token_rows),
        token_mask=all_prog.astype(np.float32),
        source_rows=pad(tables.rows(live[..., _FACT_SRC])),
        targets=(owners * objects + object_slots(links, spans.object_remap)).reshape(-1),
        linked=(links > 0).astype(np.float32),
        programs=_prepare_fact_programs(live[program], word=detail[program], program_mask=all_prog, rows=prog_rows),
        compact=compact,
    )


def _prepare_effects(spans: NativeSpans, tables: LookupTables, *, objects: int) -> EffectRoutes[Array] | None:
    eff_span = spans.tables["effects"]
    live_batches, _ = eff_span.coordinates
    selected = eff_span.integers[:, : tables.layout.widths["effects"]]
    if not len(selected):
        return None
    live = selected.astype(np.int64)
    mod = selected[..., _EFF_MOD].view(np.uint32).astype(np.int64)
    links = live[:, list(_EFF_LINKS)]
    _, counts, _, member_counts = live[:, list(_EFF_SPANS)].T
    det_vals = spans.tables["effect_details"].integers
    det_kinds = det_vals[:, _DET_KIND].astype(np.int64)
    records = np.repeat(np.arange(len(member_counts)), member_counts)
    member_batches = live_batches[records]
    targets = spans.tables["effect_members"].integers[:, _MEM_OBJ].astype(np.int64)
    token_indexes: list[int] = []
    det_start = 3 * len(live)
    for idx, cnt in enumerate(counts.tolist()):
        token_indexes.extend(range(3 * idx, 3 * idx + 3))
        token_indexes.extend(range(det_start, det_start + cnt))
        det_start += cnt
    eff_readings = tables.layout.readings["effects"]
    numeric = read_numeric(eff_span.features(eff_readings), readings=eff_readings)
    base = live_batches * objects
    unsigned = det_vals[..., _DET_VAL].view(np.uint32).astype(np.int64)
    tok_kinds = PROGRAM_TOKEN_KIND[det_kinds]
    is_prog = tok_kinds != 0
    det_rows = np.zeros(len(det_kinds), dtype=np.int64)
    if (~is_prog).any():
        det_rows[~is_prog] = tables.names(RecordNamespace.TOKEN, unsigned[~is_prog])
    if is_prog.any():
        det_rows[is_prog] = tables.tokens(tok_kinds[is_prog], unsigned[is_prog])
    signed = np.where(unsigned >= 2**31, unsigned - 2**32, unsigned).astype(np.float32)
    return EffectRoutes(
        numeric=numeric,
        controller=base + object_slots(links[:, 0], spans.object_remap),
        controller_mask=(links[:, 0] > 0).astype(np.float32),
        source_object=base + object_slots(links[:, 1], spans.object_remap),
        source_object_mask=(links[:, 1] > 0).astype(np.float32),
        modification_rows=tables.names(RecordNamespace.TOKEN, mod),
        source_rows=tables.rows(live[:, _EFF_SRC]),
        detail_rows=det_rows,
        detail_kinds=det_kinds,
        detail_numbers=signed,
        detail_is_number=np.isin(tok_kinds, NUMBER_TOKEN_KINDS).astype(np.float32),
        token_indexes=np.asarray(token_indexes, dtype=np.int64),
        schedule=pack_lengths(3 + counts),
        routes=member_batches * objects + object_slots(targets, spans.object_remap),
        member_records=records,
    )


def _referenced_defs(
    dense: Mapping[str, Array],
    spans: NativeSpans,
    *,
    tables: LookupTables,
    candidates: Array,
    belief_card_rows: Array | None = None,
) -> Array:
    refs = [
        dense["semantic_cards"],
        *(dense[k][..., _PERM_DEF] for k in _PERM_KEYS),
        dense["known_hand"][..., _HAND_DEF],
        dense["known_library"][..., _LIB_DEF],
        dense["decklists"][..., _DECK_DEF],
        dense["relations"][..., list(_REL_DEFS)],
        candidates[:, _NAME_DEF],
        dense["stack"][..., _STACK_DEF],
        spans.tables["facts"].integers[:, _FACT_SRC],
        spans.tables["effects"].integers[:, _EFF_SRC],
    ]
    rows = tables.rows(np.concatenate([arr.reshape(-1) for arr in refs]))
    if belief_card_rows is not None and belief_card_rows.size > 0:
        rows = np.concatenate((rows, belief_card_rows.reshape(-1).astype(np.int64, copy=False)))
    unique = np.unique(rows)
    return unique[unique > 0]


def _choose_layouts(
    *, device_type: str, bucketed_shapes: bool, live_tokens: bool, inference: bool
) -> tuple[AttentionLayout, FactLayout, bool]:
    if live_tokens:
        attn: AttentionLayout = "live_tokens"
    elif inference and device_type == "cpu":
        attn = "used_columns"
    elif inference and device_type == "mps":
        attn = "bucketed_columns"
    else:
        attn = "padded"
    if device_type == "mps":
        fact: FactLayout = "bucketed_live_rows"
    elif inference and device_type == "cpu" and not bucketed_shapes:
        fact = "used_columns"
    else:
        fact = "padded"
    return attn, fact, inference or (bucketed_shapes and device_type == "cuda")


def _scatter_dense_tables(spans: NativeSpans, tables: LookupTables) -> dict[str, Array]:
    dense: dict[str, Array] = {}
    for key, span in spans.tables.items():
        if key in _PACKED_SKIP or key.startswith("decision_"):
            continue
        vals = span.features(tables.layout.readings[key]) if key in _FEATURE_DENSE_KEYS else span.integers
        arr = span.scatter(vals, capacity=spans.capacities[key])
        if key in tables.layout.widths and arr.shape[-1] > tables.layout.widths[key]:
            arr = arr[..., : tables.layout.widths[key]]
        dense[key] = arr
    return dense


def _prepare_relations(
    dense: Mapping[str, Array],
    spans: NativeSpans,
    *,
    tables: LookupTables,
    base: Array,
    batch: int,
) -> tuple[Array, Array, Array, tuple[Array, ...], tuple[Array, ...], Array]:
    relations = dense["relations"]
    valid = spans.tables["relations"].mask(relations.shape[1])
    live = spans.tables["relations"].integers[:, : relations.shape[-1]].copy()
    pending = np.isin(live[:, _REL_FRAME_KIND], (7, 8, 10))
    live[pending, _REL_FRAME:_REL_FRAME_KIND] = 0
    rel_features = _padded_rows(read_numeric(live, readings=tables.layout.readings["relations"]), valid)
    rel_objs: list[Array] = []
    rel_masks: list[Array] = []
    for col_idx in _REL_OBJS:
        idxs = np.where(valid, relations[..., col_idx], 0)
        rel_objs.append((base + object_slots(idxs, spans.object_remap)).reshape(-1))
        rel_masks.append((idxs > 0).astype(np.float32))
    frame_ids = np.where(valid, relations[..., _REL_FRAME], 1).astype(np.int64)
    frame_base = np.arange(batch)[:, None] * relations.shape[1]
    frame_indexes = (frame_base + (frame_ids - 1).clip(min=0)).reshape(-1)
    return (
        rel_features,
        relations[..., _REL_VALID].astype(np.float32),
        np.ascontiguousarray(tables.rows(relations[..., list(_REL_DEFS)])),
        tuple(rel_objs),
        tuple(rel_masks),
        frame_indexes,
    )


_BELIEF_ROWS_NDIM = 2
_BELIEF_PROB_CHANNELS = 2


def _validate_belief_arrays(
    belief_card_rows: Array | None, belief_probs: Array | None, *, batch_size: int
) -> tuple[Array | None, Array | None]:
    if belief_card_rows is None and belief_probs is None:
        return None, None
    if belief_card_rows is None or belief_probs is None:
        msg = "belief_card_rows and belief_probs must be provided together"
        raise ValueError(msg)
    rows = np.asarray(belief_card_rows, dtype=np.int64)
    probs = np.asarray(belief_probs, dtype=np.float32)
    if rows.ndim != _BELIEF_ROWS_NDIM or rows.shape[0] != batch_size:
        msg = f"belief_card_rows must have shape ({batch_size}, K), got {rows.shape}"
        raise ValueError(msg)
    if probs.shape != (batch_size, rows.shape[1], _BELIEF_PROB_CHANNELS):
        expected = (batch_size, rows.shape[1], _BELIEF_PROB_CHANNELS)
        msg = f"belief_probs must have shape {expected}, got {probs.shape}"
        raise ValueError(msg)
    return rows, probs


def prepare_batch(
    batch: managym.ObservationBatch,
    tables: LookupTables,
    *,
    spec: ObservationSpec,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
    inference: bool = False,
    device_type: str = "cpu",
    include_programs: bool = True,
    belief_card_rows: Array | None = None,
    belief_probs: Array | None = None,
) -> PreparedBatch[Array]:
    spans = extract_spans(batch, spec, bucketed=bucketed_shapes)
    attn_layout, fact_layout, full_catalog = _choose_layouts(
        device_type=device_type, bucketed_shapes=bucketed_shapes, live_tokens=live_tokens, inference=inference
    )
    dense = _scatter_dense_tables(spans, tables)
    f32 = np.float32
    layout = tables.layout
    validity = np.concatenate(
        [spans.tables[k].mask(spans.capacities[k]).astype(f32) for k in (*_OBJECT_KEYS, "stack")], axis=1
    )
    n_batch, n_objs = batch.batch_size, int(validity.shape[1])
    b_rows, b_probs = _validate_belief_arrays(belief_card_rows, belief_probs, batch_size=n_batch)
    base = np.arange(n_batch)[:, None] * n_objs

    def _obj_feats(key: str) -> Array:
        sp = spans.tables[key]
        rd = layout.readings[key]
        return sp.scatter(read_numeric(sp.features(rd), readings=rd), capacity=spans.capacities[key])

    players = [read_numeric(dense[f"{s}_player"], readings=layout.readings[f"{s}_player"]) for s in _SEATS]
    cards = [_obj_feats(f"{s}_cards") for s in _SEATS]
    if "player_turn_state" in dense:
        ts = read_numeric(dense["player_turn_state"], readings=layout.readings["player_turn_state"])
        players = [np.concatenate((row, ts[:, i : i + 1]), axis=-1) for i, row in enumerate(players)]
        cards = [np.concatenate((row, dense["card_turn_state"][:, i, :, None]), axis=-1) for i, row in enumerate(cards)]
    permanents = np.stack([dense[k] for k in _PERM_KEYS], axis=1)
    perm_numeric = np.stack([_obj_feats(k) for k in _PERM_KEYS], axis=1)
    link_targets = tuple(
        (base + object_slots(np.concatenate([dense[k][..., c] for k in _PERM_KEYS], 1), spans.object_remap)).reshape(-1)
        for c in layout.link_columns
    )
    link_masks = tuple(
        (np.concatenate([dense[k][..., c] for k in _PERM_KEYS], 1) > 0).astype(f32) for c in layout.link_columns
    )
    rel_feats, rel_valid, rel_rows, rel_objs, rel_masks, frame_indexes = _prepare_relations(
        dense, spans, tables=tables, base=base, batch=n_batch
    )
    legal = spans.tables["actions"].mask(spans.capacities["actions"])
    if spans.action_capacity != legal.shape[1]:
        legal = np.pad(legal, ((0, 0), (0, spans.action_capacity - legal.shape[1])))
    legal_batches, legal_slots = np.nonzero(legal)
    act_span = spans.tables["actions"]
    act_rd = layout.readings["actions"]
    act_feats = read_numeric(act_span.features(act_rd), readings=act_rd).astype(f32)
    frames = act_span.records["continuation"].astype(np.int64, copy=False)
    names = spans.tables["name_candidates"].integers[:, : layout.widths["name_candidates"]]
    focus = spans.tables["action_focus"].integers.astype(np.int64)
    has_grp = names.shape[-1] > _GROUP_LAST
    first = names[:, _GROUP_FIRST].astype(np.int64) if has_grp else np.zeros(len(names), np.int64)
    last = names[:, _GROUP_LAST].astype(np.int64) if has_grp else np.zeros(len(names), np.int64)
    stack = dense["stack"]
    seat_own = object_ownership(int(cards[0].shape[1]), int(permanents.shape[2]))
    is_agent = np.concatenate((np.broadcast_to(seat_own, (n_batch, len(seat_own))), stack[..., _STACK_IS_MINE] > 0), 1)
    attn_cols = (
        _select_attention_columns(spans, total_width=n_objs, bucketed=attn_layout == "bucketed_columns")
        if attn_layout in ("used_columns", "bucketed_columns")
        else None
    )
    live_idx, live_off = _live_token_coords(spans) if attn_layout == "live_tokens" else (None, None)
    lib = dense["known_library"]
    lib_pos = lib[..., _LIB_POS]
    lib_w = np.divide(f32(1), lib_pos, out=np.zeros(lib.shape[:-1], dtype=f32), where=lib_pos > 0).astype(f32)
    programs = None
    if include_programs:
        sel = (
            None
            if full_catalog
            else _referenced_defs(dense, spans, tables=tables, candidates=names, belief_card_rows=b_rows)
        )
        programs = tables.programs(sel)
    return PreparedBatch(
        batch=n_batch,
        legal_support=bool(legal.any(-1).all()),
        agent_player=players[0],
        opponent_player=players[1],
        agent_cards=cards[0],
        opponent_cards=cards[1],
        permanents=perm_numeric,
        validity=validity,
        card_rows=tables.rows(dense["semantic_cards"]),
        known_rows=tables.rows(dense["known_hand"][..., _HAND_DEF]),
        known_counts=dense["known_hand"][..., _HAND_CNT].astype(f32),
        library_rows=tables.rows(lib[..., _LIB_DEF]),
        library_weights=lib_w,
        deck_rows=tables.rows(dense["decklists"][..., _DECK_DEF]),
        deck_counts=(dense["decklists"][..., _DECK_MAIN:] / f32(60)).astype(f32),
        permanent_rows=tables.rows(permanents[..., _PERM_DEF]),
        stack=_obj_feats("stack"),
        stack_rows=tables.rows(stack[..., _STACK_DEF]),
        stack_targets=(base + object_slots(stack[..., _STACK_SRC], spans.object_remap)).reshape(-1),
        stack_mask=(stack[..., _STACK_SRC] > 0).astype(f32),
        link_targets=link_targets,
        link_masks=link_masks,
        facts=_prepare_facts(spans, tables, objects=n_objs, layout=fact_layout),
        effects=_prepare_effects(spans, tables, objects=n_objs),
        relation_features=rel_feats,
        relation_valid=rel_valid,
        relation_rows=rel_rows,
        relation_objects=rel_objs,
        relation_object_masks=rel_masks,
        frame_indexes=frame_indexes,
        legal=legal,
        legal_batches=legal_batches.astype(np.int64),
        legal_slots=legal_slots.astype(np.int64),
        action_features=act_feats,
        action_frames=legal_batches * dense["relations"].shape[1] + (frames - 1).clip(min=0),
        action_frame_mask=(frames != 0).astype(f32),
        name_rows=names[:, _NAME_COL].astype(np.int64),
        group_first=(first - 1).clip(min=0),
        group_last=last,
        group_mask=(first > 0).astype(f32),
        group_counts=(last - first + 1).clip(min=1).astype(f32),
        candidate_rows=tables.rows(names[:, _NAME_DEF]),
        focus=legal_batches[:, None] * n_objs + object_slots(focus, spans.object_remap, base=0),
        focus_mask=(focus != -1).astype(f32),
        is_agent=is_agent,
        attention_columns=attn_cols,
        programs=programs,
        live_index=live_idx,
        live_offsets=live_off,
        belief_card_rows=b_rows,
        belief_probs=b_probs,
    )


_ACTION_TYPE_FIELDS = tuple(
    name for name, _dt, idx in ObservationSpec().layout.csr_fields["actions"] if idx < len(ActionEnum)
)
_ROW_SIZE_TABLES = (
    "agent_cards",
    "opponent_cards",
    "agent_permanents",
    "opponent_permanents",
    "stack",
    "relations",
    "facts",
    "effects",
    "actions",
)


def observation_row_sizes(batch: managym.ObservationBatch) -> Array:
    tables = batch.tables()
    sizes = np.zeros(batch.batch_size, dtype=np.int64)
    for key in _ROW_SIZE_TABLES:
        if key not in tables:
            continue
        two_seat, offsets_buf, _ = tables[key]
        offsets = np.frombuffer(offsets_buf, dtype=np.int32)
        if two_seat:
            sizes += offsets[2::2] - offsets[:-1:2]
        else:
            sizes += offsets[1:] - offsets[:-1]
    return sizes


def reference_distribution(
    batch: managym.ObservationBatch,
    kind: Literal["uniform", "action_type_uniform"] = "action_type_uniform",
    *,
    width: int | None = None,
) -> Array:
    if kind not in {"uniform", "action_type_uniform"}:
        msg = f"unknown reference distribution kind: {kind!r}"
        raise ValueError(msg)
    _, offsets_buf, records_buf = batch.tables()["actions"]
    offsets = np.frombuffer(offsets_buf, dtype=np.int32)
    counts = offsets[1:] - offsets[:-1]
    if np.any(counts <= 0):
        msg = "reference_distribution requires at least one legal action per row"
        raise ValueError(msg)
    out_width = int(counts.max()) if width is None else width
    n_batch = batch.batch_size
    out = np.zeros((n_batch, out_width), dtype=np.float32)
    if kind == "uniform":
        slots = np.arange(out_width, dtype=np.int32)[None, :] < counts[:, None]
        out[slots] = np.repeat(1.0 / counts.astype(np.float32), counts)
        return out
    schema = np.dtype([(str(name), str(dt)) for name, dt, _ in ObservationSpec().layout.csr_fields["actions"]])
    recs = np.frombuffer(records_buf, dtype=schema)
    n_types = len(_ACTION_TYPE_FIELDS)
    type_mat = np.column_stack([recs[name] for name in _ACTION_TYPE_FIELDS])
    act_types = type_mat.argmax(axis=1)
    row_ids = np.repeat(np.arange(n_batch, dtype=np.int64), counts)
    slot_ids = np.arange(len(recs), dtype=np.int64) - np.repeat(offsets[:-1].astype(np.int64), counts)
    flat_bins = row_ids * n_types + act_types
    type_counts = np.bincount(flat_bins, minlength=n_batch * n_types).reshape(n_batch, n_types)
    distinct_types = (type_counts > 0).sum(axis=1).astype(np.float32)
    weights = 1.0 / (distinct_types[row_ids] * type_counts[row_ids, act_types].astype(np.float32))
    out[row_ids, slot_ids] = weights
    return out

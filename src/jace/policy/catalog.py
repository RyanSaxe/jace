"""Native `managym` catalog tables, packed schedules, and checkpoint rebinding.

Builds the card-program token table, record-id lookup vocabulary, naming-candidate
table, and packed GRU schedules directly from `managym.catalog_tokens()`,
`managym.content_pool()`, `managym.record_vocabulary()`, and
`managym.naming_catalog()`. Also rebinds checkpoints trained on older engine
worlds (such as `Flagship-u2000`) onto the running `managym 0.2.7` catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar

import managym
import numpy as np
import torch

from jace.policy.spec import FACT_KINDS, NUMBER_TOKEN_KINDS, LayoutSpec, ObservationSpec

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = (
    "CatalogPrograms",
    "CatalogTables",
    "LookupTables",
    "PackedSchedule",
    "RecordNamespace",
    "bind_writer_catalog",
    "build_fresh_buffers",
    "current_writer_catalog",
    "object_ownership",
    "pack_catalog_programs",
    "pack_lengths",
    "record_key",
)

type Array = np.ndarray

_DEFINITION_REF_TOKEN_KIND = 7


class RecordNamespace(IntEnum):
    TOKEN = 1
    NAME = 2
    RESTRICTION = 3


def record_key(high: Array | int, low: Array | int) -> Array:
    return (np.asarray(high, dtype=np.int64) << 32) | (np.asarray(low, dtype=np.int64) & 0xFFFFFFFF)


def _lookup_sorted(keys: Array, rows: Array, *, query: Array) -> Array:
    if query.size == 0:
        return np.zeros(query.shape, dtype=np.int64)
    return rows[np.searchsorted(keys, query).clip(max=len(keys) - 1)]


@dataclass(frozen=True, slots=True)
class PackedSchedule[A]:
    gather: A
    sizes: tuple[int, ...]
    unpack: A
    restore: A


def pack_lengths(lengths: Sequence[int] | Array) -> PackedSchedule[Array]:
    arr = np.asarray(lengths, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(arr)[:-1])) if arr.size else np.zeros(0, dtype=np.int64)
    order = torch.from_numpy(arr).sort(descending=True).indices.numpy() if arr.size else np.zeros(0, dtype=np.int64)
    ordered = arr[order]
    sizes: list[int] = []
    gather_parts: list[Array] = []
    for step in range(int(arr.max(initial=0))):
        live = order[: int((ordered > step).sum())]
        sizes.append(len(live))
        gather_parts.append(offsets[live] + step)
    flat = np.concatenate(gather_parts) if gather_parts else np.zeros(0, dtype=np.int64)
    unpack = np.empty_like(flat)
    unpack[flat] = np.arange(len(flat), dtype=np.int64)
    restore = np.empty(len(order), dtype=np.int64)
    restore[order] = np.arange(len(order), dtype=np.int64)
    return PackedSchedule(flat, tuple(sizes), unpack, restore)


@dataclass(frozen=True, slots=True)
class CatalogPrograms[A]:
    rows: A
    tokens: A
    schedule: PackedSchedule[A]


def pack_catalog_programs(tokens: Array, lengths: Array, *, rows: Array | None = None) -> CatalogPrograms[Array]:
    sel_rows = np.arange(1, len(lengths) + 1, dtype=np.int64) if rows is None else rows
    sel_lengths = lengths[sel_rows - 1]
    schedule = pack_lengths(sel_lengths)
    if len(sel_rows):
        flat = np.concatenate([tokens[r - 1, :ln] for r, ln in zip(sel_rows, sel_lengths, strict=True)])
    else:
        flat = np.zeros(0, dtype=np.int64)
    return CatalogPrograms(sel_rows, flat[schedule.gather], schedule)


def _sorted_pair_table(table: Mapping[tuple[int, int], int]) -> tuple[Array, Array]:
    pairs = np.array(list(table), dtype=np.int64)
    keys = record_key(pairs[:, 0], pairs[:, 1])
    order = keys.argsort()
    return keys[order], np.asarray(list(table.values()), dtype=np.int64)[order]


def _build_record_tables(
    vocab: Mapping[tuple[int, int], int], *, decision_memory: bool
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int], dict[int, int], int]:
    tokens = dict(vocab)
    names: dict[tuple[int, int], int] = {}
    size = len(vocab) + 1
    for space, name, value, kind, token in managym.record_vocabulary():
        if name.startswith("DecisionMemory::") and not decision_memory:
            continue
        key = (int(RecordNamespace[space.upper()]), int(value))
        if kind is None or token is None:
            names[key] = size
            size += 1
        else:
            tok_key = (int(kind), int(token))
            if tok_key not in tokens:
                tokens[tok_key] = size
                size += 1
            names[key] = tokens[tok_key]
    numbers: dict[int, int] = {}
    for kind in NUMBER_TOKEN_KINDS:
        numbers[kind] = size
        size += 1
    return names, tokens, numbers, size


def _expand_definition_programs(
    raw: managym.CatalogTokens,
    *,
    vocab: Mapping[tuple[int, int], int],
    pairs: Sequence[tuple[int, int]],
) -> list[list[int]]:
    def_offs = raw["definition_offsets"]
    prog_offs = raw["program_offsets"]
    def_prog_offs = raw["definition_program_offsets"]
    def_prog_rows = raw["definition_program_rows"]
    refs = dict(
        zip(
            map(int, raw["definition_ref_source_tokens"]),
            map(int, raw["definition_ref_target_rows"]),
            strict=True,
        )
    )

    def _expand(row: int, ancestors: tuple[int, ...] = ()) -> list[int]:
        spans = [(int(def_offs[row]), int(def_offs[row + 1]))]
        p_start, p_stop = int(def_prog_offs[row]), int(def_prog_offs[row + 1])
        spans.extend((int(prog_offs[p]), int(prog_offs[p + 1])) for p in def_prog_rows[p_start:p_stop])
        out: list[int] = []
        for s, e in spans:
            for pos in range(s, e):
                out.append(vocab[pairs[pos]])
                target = refs.get(pos)
                if target is not None and target not in (*ancestors, row):
                    out.extend(_expand(target, (*ancestors, row)))
        return out

    return [_expand(i) for i in range(len(def_offs) - 1)]


@dataclass(frozen=True, slots=True)
class CatalogTables:
    buffers: dict[str, Array]
    embedding_rows: int


def build_catalog_tables(*, decision_memory: bool = False) -> CatalogTables:
    raw = managym.catalog_tokens()
    pairs = list(zip(map(int, raw["token_kind"]), map(int, raw["token_value"]), strict=True))
    vocab = {pair: idx + 1 for idx, pair in enumerate(sorted(set(pairs)))}
    rows = _expand_definition_programs(raw, vocab=vocab, pairs=pairs)
    width = max(map(len, rows))
    names, tokens, numbers, size = _build_record_tables(vocab, decision_memory=decision_memory)
    pool = managym.content_pool(managym.WORLD_SETUP)
    max_def_id = max(int(d["card_def_id"]) for d in pool["definitions"])
    lookup = np.full(max_def_id + 2, -1, dtype=np.int64)
    lookup[0] = 0
    for entry in pool["definitions"]:
        cid = int(entry["card_def_id"])
        lookup[cid + 1] = cid + 1
    name_keys, name_rows = _sorted_pair_table(names)
    tok_keys, tok_rows = _sorted_pair_table(tokens)
    num_rows = np.asarray([numbers.get(k, 0) for k in range(max(numbers) + 1)], dtype=np.int64)
    buffers: dict[str, Array] = {
        "tokens": np.asarray([r + [0] * (width - len(r)) for r in rows], dtype=np.int64),
        "lengths": np.asarray(list(map(len, rows)), dtype=np.int64),
        "definition_rows": lookup,
        "record_name_keys": name_keys,
        "record_name_rows": name_rows,
        "record_token_keys": tok_keys,
        "record_token_rows": tok_rows,
        "record_number_rows": num_rows,
    }
    return CatalogTables(buffers, size)


def current_writer_catalog() -> dict[str, object]:
    raw = managym.catalog_tokens()
    def_keys = [str(k) if k is not None else str(n) for k, n in zip(raw["keys"], raw["registry_names"], strict=True)]
    naming = [{"name": str(c.name), "definition": c.definition} for c in managym.naming_catalog()]
    return {
        "world_digest": str(raw["content_digest"]),
        "definition_keys": def_keys,
        "naming_catalog": naming,
    }


def object_ownership(cards: int, permanents: int) -> Array:
    return np.repeat([True, False] * 3, [1, 1, cards, cards, permanents, permanents])


def build_fresh_buffers(spec: ObservationSpec) -> tuple[dict[str, Array], int, int]:
    catalog = build_catalog_tables(decision_memory=bool(spec.max_decision_records))
    candidates = managym.naming_catalog()
    name_defs = np.asarray([0] + [c.definition + 1 if c.definition is not None else 0 for c in candidates], np.int64)
    buffers: dict[str, Array] = {f"semantic_cards.{k}": v for k, v in catalog.buffers.items()}
    buffers["name_candidates.definitions"] = name_defs
    buffers["name_candidates.program_rows"] = catalog.buffers["definition_rows"][name_defs]
    buffers["_is_agent_template"] = object_ownership(spec.max_cards_per_player, spec.max_permanents_per_player)[None]
    return buffers, catalog.embedding_rows, len(name_defs)


@dataclass(frozen=True)
class LookupTables:
    definition_rows: Array
    catalog_tokens: Array
    catalog_lengths: Array
    record_name_keys: Array
    record_name_rows: Array
    record_token_keys: Array
    record_token_rows: Array
    record_number_rows: Array
    name_definitions: Array
    name_program_rows: Array
    is_agent: Array
    layout: LayoutSpec
    fact_kinds: int = FACT_KINDS

    BUFFER_NAMES: ClassVar[tuple[tuple[str, str], ...]] = (
        ("definition_rows", "semantic_cards.definition_rows"),
        ("catalog_tokens", "semantic_cards.tokens"),
        ("catalog_lengths", "semantic_cards.lengths"),
        ("record_name_keys", "semantic_cards.record_name_keys"),
        ("record_name_rows", "semantic_cards.record_name_rows"),
        ("record_token_keys", "semantic_cards.record_token_keys"),
        ("record_token_rows", "semantic_cards.record_token_rows"),
        ("record_number_rows", "semantic_cards.record_number_rows"),
        ("name_definitions", "name_candidates.definitions"),
        ("name_program_rows", "name_candidates.program_rows"),
        ("is_agent", "_is_agent_template"),
    )

    @classmethod
    def from_buffers(
        cls, buffers: Mapping[str, Array], layout: LayoutSpec, *, fact_kinds: int = FACT_KINDS
    ) -> LookupTables:
        values = {field_name: np.asarray(buffers[buf_key]) for field_name, buf_key in cls.BUFFER_NAMES}
        values["is_agent"] = values["is_agent"].reshape(-1).astype(bool)
        return cls(**values, layout=layout, fact_kinds=fact_kinds)

    @cached_property
    def full_programs(self) -> CatalogPrograms[Array]:
        return pack_catalog_programs(self.catalog_tokens, self.catalog_lengths)

    def programs(self, rows: Array | None = None) -> CatalogPrograms[Array]:
        if rows is None:
            return self.full_programs
        return pack_catalog_programs(self.catalog_tokens, self.catalog_lengths, rows=rows)

    def rows(self, ids: Array) -> Array:
        return self.definition_rows[ids.astype(np.int64)]

    def names(self, namespace: Array | int, words: Array) -> Array:
        return _lookup_sorted(self.record_name_keys, self.record_name_rows, query=record_key(namespace, words))

    def tokens(self, kinds: Array, words: Array) -> Array:
        k_arr = kinds.astype(np.int64)
        is_num = np.isin(k_arr, NUMBER_TOKEN_KINDS)
        out = np.empty_like(k_arr)
        out[is_num] = self.record_number_rows[k_arr[is_num]]
        if (~is_num).any():
            out[~is_num] = _lookup_sorted(
                self.record_token_keys, self.record_token_rows, query=record_key(k_arr[~is_num], words[~is_num])
            )
        return out


# Compatibility-only catalog rebinding (`_renames_by_family` through
# `bind_writer_catalog`) for loading checkpoints trained on earlier `managym`
# worlds (such as Flagship-u2000) onto the current card/token catalog. Delete
# this section once Jace only loads checkpoints trained on the current world.
def _renames_by_family() -> dict[str, dict[int, int | None]]:
    tokens, records = managym.catalog_token_renames()
    families = {
        "record_token": [(int(k), str(o), n) for k, o, n in tokens],
        "record_name": [(int(RecordNamespace[s.upper()]), str(o), n) for s, o, n in records],
    }
    return {
        family: {
            int(record_key(kind, managym.catalog_token_value(old))): (
                None if new is None else int(record_key(kind, managym.catalog_token_value(new)))
            )
            for kind, old, new in entries
        }
        for family, entries in families.items()
    }


def _resolve_runtime_key(
    raw_key: int,
    *,
    family: str,
    runtime: Mapping[int, int],
    changes: Mapping[int, int | None],
    writer_defs: Sequence[str],
    now_index: Mapping[str, int],
) -> int | None:
    resolved: int | None = raw_key
    kind, value = divmod(raw_key, 1 << 32)
    if family == "record_token" and kind == _DEFINITION_REF_TOKEN_KIND:
        resolved = int(record_key(kind, now_index[writer_defs[value]]))
        if resolved not in runtime:
            return None
    if resolved not in runtime:
        resolved = changes[resolved]
    return resolved


def _rebind_token_rows(
    old_buffers: Mapping[str, Array],
    new_buffers: Mapping[str, Array],
    *,
    weights: Array,
    writer_defs: Sequence[str],
    now_index: Mapping[str, int],
    new_size: int,
) -> tuple[Array, Array]:
    move = np.full(new_size, -1, dtype=np.int64)
    move[0] = 0
    for family, changes in _renames_by_family().items():
        keys_k, rows_k = f"{family}_keys", f"{family}_rows"
        runtime = dict(zip(new_buffers[keys_k].tolist(), new_buffers[rows_k].tolist(), strict=True))
        for raw_key, row in zip(old_buffers[keys_k].tolist(), old_buffers[rows_k].tolist(), strict=True):
            resolved = _resolve_runtime_key(
                raw_key,
                family=family,
                runtime=runtime,
                changes=changes,
                writer_defs=writer_defs,
                now_index=now_index,
            )
            if resolved is not None:
                move[runtime[resolved]] = row
    for src, dst in zip(old_buffers["record_number_rows"], new_buffers["record_number_rows"], strict=True):
        if dst:
            move[int(dst)] = int(src)
    unseen = move == -1
    retained = np.flatnonzero(~unseen)
    writer_to_bound = np.full(len(weights), -1, dtype=np.int64)
    writer_to_bound[move[retained]] = retained
    retired = np.flatnonzero(writer_to_bound < 0)
    writer_to_bound[retired] = np.arange(len(move), len(move) + len(retired))
    table = np.empty((len(move) + len(retired), weights.shape[1]), dtype=weights.dtype)
    table[retained] = weights[move[retained]]
    table[np.flatnonzero(unseen)] = weights[1:].mean(axis=0)
    table[len(move) :] = weights[retired]
    return table, writer_to_bound


def _rebind_name_rows(weights: Array, *, old_names: Sequence[str], cur_names: Sequence[str]) -> Array:
    indices = {name: i for i, name in enumerate(old_names, 1)}
    mean = weights[1:].mean(axis=0)
    return np.stack([weights[0], *(weights[indices[n]] if n in indices else mean for n in cur_names)])


def _string_list(raw: object, *, label: str) -> list[str]:
    if not isinstance(raw, list):
        msg = f"expected list for {label}"
        raise TypeError(msg)
    return [str(x) for x in raw]


def _naming_entries(raw: object) -> list[tuple[str, int | None]]:
    if not isinstance(raw, list):
        msg = "expected list for naming_catalog"
        raise TypeError(msg)
    out: list[tuple[str, int | None]] = []
    for entry in raw:
        if isinstance(entry, dict):
            defn = entry.get("definition")
            out.append((str(entry["name"]), int(defn) if isinstance(defn, int) else None))
    return out


def bind_writer_catalog(
    parameters: Mapping[str, Array],
    buffers: Mapping[str, Array],
    *,
    writer_catalog: Mapping[str, object],
    decision_memory: bool = False,
) -> tuple[dict[str, Array], dict[str, Array]]:
    current = current_writer_catalog()
    catalog = build_catalog_tables(decision_memory=decision_memory)
    new_bufs = dict(catalog.buffers)
    prefix = "semantic_cards."
    old_bufs = {k.removeprefix(prefix): v for k, v in buffers.items() if k.startswith(prefix)}
    writer_defs = _string_list(writer_catalog.get("definition_keys"), label="writer definition_keys")
    cur_defs = _string_list(current.get("definition_keys"), label="current definition_keys")
    now_index = {key: i for i, key in enumerate(cur_defs)}
    params = dict(parameters)
    tok_key = prefix + "token_embedding.weight"
    params[tok_key], writer_to_bound = _rebind_token_rows(
        old_bufs,
        new_bufs,
        weights=params[tok_key],
        writer_defs=writer_defs,
        now_index=now_index,
        new_size=catalog.embedding_rows,
    )
    lengths = new_bufs["lengths"].copy()
    programs = new_bufs["tokens"]
    width = max(programs.shape[1], old_bufs["tokens"].shape[1])
    programs = np.pad(programs, ((0, 0), (0, width - programs.shape[1])))
    for idx, key in enumerate(writer_defs):
        if key not in now_index:
            continue
        row = now_index[key]
        ln = int(old_bufs["lengths"][idx])
        programs[row].fill(0)
        programs[row, :ln] = writer_to_bound[old_bufs["tokens"][idx, :ln]]
        lengths[row] = ln
    new_bufs["tokens"], new_bufs["lengths"] = programs, lengths
    old_naming = _naming_entries(writer_catalog.get("naming_catalog"))
    cur_naming = _naming_entries(current.get("naming_catalog"))
    params["name_candidates.embedding.weight"] = _rebind_name_rows(
        params["name_candidates.embedding.weight"],
        old_names=[n for n, _ in old_naming],
        cur_names=[n for n, _ in cur_naming],
    )
    name_defs = np.array([0] + [0 if d is None else d + 1 for _, d in cur_naming], dtype=np.int64)
    out_bufs = dict(buffers)
    out_bufs.update({prefix + k: v for k, v in new_bufs.items()})
    out_bufs["name_candidates.definitions"] = name_defs
    out_bufs["name_candidates.program_rows"] = new_bufs["definition_rows"][name_defs]
    return params, out_bufs

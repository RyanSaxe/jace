"""Native `managym.ObservationBatch` CSR parsing and power-of-two bucketing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING

import numpy as np

from jace.policy.spec import ColumnReading, ObservationSpec, col, input_width

if TYPE_CHECKING:
    from collections.abc import Mapping

    import managym

__all__ = (
    "NativeSpans",
    "RowSpans",
    "bucket_power_of_two",
    "extract_spans",
    "object_slots",
)

type Array = np.ndarray

_MIN_BUCKET = 8
_NDIM_SEAT_AXIS = 2
_OBJECT_AXES = ("cards", "permanents", "stack")
_AXES = (
    "facts",
    "effects",
    "details",
    "members",
    "relations",
    "actions",
    "events",
    "cards",
    "known",
    "decklists",
    "permanents",
    "stack",
)
_FACT_KIND = col("facts", "kind")
_FACT_VAL = col("facts", "value")


def bucket_power_of_two(need: int, capacity: int) -> int:
    return min(capacity, max(_MIN_BUCKET, 1 << max(need - 1, 0).bit_length()))


def object_slots(values: Array, remap: Array | None, *, base: int = 1) -> Array:
    slots = (values.astype(np.int64, copy=False) - base).clip(min=0)
    return slots if remap is None else remap[slots]


@dataclass(frozen=True, slots=True)
class _RecordSchema:
    dtype: np.dtype[np.void] | np.dtype[np.generic]
    fields: tuple[tuple[str, int], ...]
    words: tuple[int, ...]
    width: int


@dataclass(frozen=True, slots=True)
class _BatchSchema:
    records: dict[str, _RecordSchema]
    fact_divisors: Array


@lru_cache(maxsize=32)
def _batch_schema(layout: managym.ObservationLayout) -> _BatchSchema:
    arrays = layout.arrays
    records: dict[str, _RecordSchema] = {}
    for key, flds in layout.csr_fields.items():
        array = arrays[key]
        width = len(array["columns"])
        indexes = {int(idx) for _, _, idx in flds}
        dtype: np.dtype[np.void] | np.dtype[np.generic] = (
            np.dtype(flds[0][1]) if "element" in array else np.dtype([(str(name), str(dt)) for name, dt, _ in flds])
        )
        records[key] = _RecordSchema(
            dtype=dtype,
            fields=tuple((str(n), int(i)) for n, _, i in flds),
            words=tuple(i for i in sorted(indexes) if i + 1 < width and i + 1 not in indexes),
            width=width,
        )
    scales = layout.csr_fact_divisors
    divisors = np.ones(max(scales) + 1, dtype=np.float32)
    for kind, div in scales.items():
        divisors[int(kind)] = float(div)
    return _BatchSchema(records, divisors)


@lru_cache(maxsize=256)
def _numeric_fields(schema: _RecordSchema, readings: tuple[ColumnReading, ...] | None) -> tuple[tuple[str, int], ...]:
    if readings is None:
        return schema.fields
    selected = {i for i, r in enumerate(readings) if input_width(r)}
    return tuple((n, i) for n, i in schema.fields if i in selected or (i in schema.words and i + 1 in selected))


@dataclass(frozen=True)
class RowSpans:
    records: Array
    schema: _RecordSchema
    offsets: Array
    groups: tuple[int, ...]

    @cached_property
    def integers(self) -> Array:
        if self.records.dtype.names is None:
            return self.records
        if all(self.records.dtype[n] == np.int32 for n, _ in self.schema.fields) and not self.schema.words:
            return self.records.view(np.int32).reshape(len(self.records), self.schema.width)
        out = np.zeros((len(self.records), self.schema.width), dtype=np.int32)
        for name, idx in self.schema.fields:
            col_arr = self.records[name]
            if col_arr.dtype.kind != "f":
                out[:, idx] = col_arr
        return out

    def features(self, readings: tuple[ColumnReading, ...] | None = None) -> Array:
        width = self.schema.width if readings is None else len(readings)
        out = np.zeros((len(self.records), width), dtype=np.float32)
        for name, idx in _numeric_fields(self.schema, readings):
            col_arr = self.records[name]
            if idx in self.schema.words:
                bits = col_arr.view(np.uint32)
                out[:, idx] = bits >> 16
                if idx + 1 < width:
                    out[:, idx + 1] = bits & 65535
            else:
                out[:, idx] = col_arr
        return out

    @cached_property
    def counts(self) -> Array:
        return np.diff(self.offsets).reshape(self.groups)

    @cached_property
    def coordinates(self) -> tuple[Array, Array]:
        grp = np.repeat(np.arange(self.counts.size), self.counts.ravel())
        return grp, np.arange(len(grp)) - self.offsets[grp]

    def mask(self, capacity: int) -> Array:
        return np.arange(capacity) < self.counts[..., None]

    def scatter(self, values: Array, *, capacity: int, fill: int = 0) -> Array:
        out = np.full((self.counts.size, capacity, *values.shape[1:]), fill, dtype=values.dtype)
        out[self.coordinates] = values
        return out.reshape(*self.groups, capacity, *values.shape[1:])


def _axis_capacities(spec: ObservationSpec) -> dict[str, int]:
    caps: dict[str, int] = {}
    for axis in _AXES:
        bufs = spec.axis_buffers.get(axis)
        caps[axis] = spec.shapes[bufs[0][0]][bufs[0][1]] if bufs else 0
    return caps


def _build_object_remap(capacities: Mapping[str, int], sizes: Mapping[str, int]) -> Array | None:
    if not any(sizes[a] < capacities[a] for a in _OBJECT_AXES):
        return None
    seg_axes = ("cards", "cards", "permanents", "permanents", "stack")
    remap = np.arange(2 + sum(capacities[a] for a in seg_axes), dtype=np.int64)
    start = 2
    removed = 0
    for axis in seg_axes:
        cap = capacities[axis]
        remap[start : start + cap] -= removed
        removed += cap - sizes[axis]
        start += cap
    return remap


def _compute_buckets(
    tables: Mapping[str, RowSpans], spec: ObservationSpec, *, batch_size: int
) -> tuple[dict[str, int], Array | None]:
    capacities = _axis_capacities(spec)
    needs = np.zeros((batch_size, len(_AXES)), dtype=np.int64)
    for axis, flds in spec.axis_buffers.items():
        extent = needs[:, _AXES.index(axis)]
        for key, _ in flds:
            if key in tables:
                cnts = tables[key].counts
                np.maximum(extent, cnts.max(1) if cnts.ndim == _NDIM_SEAT_AXIS else cnts, out=extent)
    most = needs.max(0, initial=0)
    sizes = {axis: bucket_power_of_two(int(most[idx]), capacities[axis]) for idx, axis in enumerate(_AXES)}
    return sizes, _build_object_remap(capacities, sizes)


@dataclass(frozen=True, slots=True)
class NativeSpans:
    fact_divisors: Array
    tables: dict[str, RowSpans]
    capacities: dict[str, int]
    action_capacity: int
    object_remap: Array | None

    def fact_payloads(self, rows: Array) -> Array:
        vals = rows[..., _FACT_VAL : _FACT_VAL + 2].astype(np.float32)
        return vals / self.fact_divisors[rows[..., _FACT_KIND], None]


def extract_spans(batch: managym.ObservationBatch, spec: ObservationSpec, *, bucketed: bool) -> NativeSpans:
    schema = _batch_schema(batch.layout)
    tables: dict[str, RowSpans] = {}
    capacities: dict[str, int] = {}
    for key, (seat_axis, offsets, values) in batch.tables().items():
        axis = int(seat_axis)
        shape = spec.shapes[key]
        capacities[key] = shape[axis]
        groups = (batch.batch_size, *shape[:axis])
        trailing = shape[axis + 1 :]
        rec_schema = schema.records[key]
        recs = np.frombuffer(values, rec_schema.dtype)
        if rec_schema.dtype.names is None:
            recs = recs.reshape(-1, *trailing)
        tables[key] = RowSpans(recs, rec_schema, np.frombuffer(offsets, np.int32), groups)
    remap: Array | None = None
    if bucketed:
        sizes, remap = _compute_buckets(tables, spec, batch_size=batch.batch_size)
        for axis, flds in spec.axis_buffers.items():
            for key, _ in flds:
                capacities[key] = sizes[axis]
    return NativeSpans(schema.fact_divisors, tables, capacities, spec.max_actions, remap)

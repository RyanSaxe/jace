"""Policy architecture, v11 native observation layout, and column reading specs.

Derives all v11 buffer shapes, column indices, and numeric reading plans directly
from `managym.observation_layout()` so Jace owns its policy input contract with
zero `manabot` dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, Literal

import managym
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

__all__ = (
    "DURATION_FLAGS",
    "FACT_KINDS",
    "NUMBER_TOKEN_KINDS",
    "PROGRAM_KINDS",
    "PROGRAM_TOKEN_KIND",
    "RANK_SCALE",
    "BackboneKind",
    "ColumnKind",
    "ColumnReading",
    "LayoutSpec",
    "MemoryMode",
    "ObservationSpec",
    "PolicySpec",
    "Reading",
    "Readings",
    "SizedReading",
    "col",
    "cols",
    "duration_flags",
    "fresh_readings",
    "input_width",
    "legacy_readings",
    "parse_reading",
    "read_numeric",
    "reading_plan",
    "recorded_readings",
)

type Array = np.ndarray
type BackboneKind = Literal["legacy", "modern"]
type MemoryMode = Literal["none", "gru_film", "expected_hand", "both"]
type ValueKind = Literal["categorical_wdl"]
type ValueAggregation = Literal["masked_mean"]

V11_LAYOUT = managym.observation_layout(policy_history=True, decision_memory=True)


def col(array: str, name: str) -> int:
    return int(V11_LAYOUT[array]["columns"][name]["index"])


def cols(array: str, *names: str) -> tuple[int, ...]:
    return tuple(int(V11_LAYOUT[array]["columns"][name]["index"]) for name in names)


_FACT_KIND_MAP: dict[str, int] = {str(k): int(v) for k, v in V11_LAYOUT["facts"]["row_kind_names"].items()}
FACT_SET_NAME = _FACT_KIND_MAP["set_name"]
NAME_ID_KINDS = (FACT_SET_NAME, _FACT_KIND_MAP["chosen_name"])
FACT_ABILITY_RESOLUTION = _FACT_KIND_MAP["ability_resolution"]
FACT_TRIGGERING_AMOUNT = _FACT_KIND_MAP["triggering_amount"]
FACT_USED_ABILITY = _FACT_KIND_MAP["used_ability"]
FACT_COPY_EXCEPTION = _FACT_KIND_MAP["copy_exception"]
FACT_TRANSFORMS = _FACT_KIND_MAP["transforms"]
FACT_COMBAT_RESTRICTION = _FACT_KIND_MAP["combat_restriction"]
FACT_EFFECT_PROGRAM = _FACT_KIND_MAP["effect_program"]
FACT_CONTINUATION_PROGRAM = _FACT_KIND_MAP["continuation_program"]
FACT_EFFECT = 6
FACT_KINDS = max(_FACT_KIND_MAP.values())

_DETAIL_LAYOUT = V11_LAYOUT["effect_details"]
_DETAIL_NAMES: dict[str, int] = {str(k): int(v) for k, v in _DETAIL_LAYOUT["row_kind_names"].items()}
_DETAIL_PROG_MAP: dict[int, int] = {int(k): int(v) for k, v in _DETAIL_LAYOUT["program_token_kinds"].items()}
PROGRAM_TOKEN_KIND = np.zeros(max(_DETAIL_NAMES.values()) + 1, dtype=np.int64)
for _dk, _tk in _DETAIL_PROG_MAP.items():
    PROGRAM_TOKEN_KIND[_dk] = _tk
NUMBER_TOKEN_KINDS: tuple[int, ...] = tuple(
    int(PROGRAM_TOKEN_KIND[_DETAIL_NAMES[name]]) for name in ("program_integer", "program_boolean")
)

RANK_SCALE = 128
SELECTOR_SIZE = 15
TENTHS_SCALE = 10
TENTHS_STEPS = 8
PROGRAM_KINDS = (FACT_EFFECT_PROGRAM, FACT_CONTINUATION_PROGRAM)
FACT_COUNT_KINDS = (FACT_TRANSFORMS, FACT_ABILITY_RESOLUTION, FACT_TRIGGERING_AMOUNT)
ORDINAL_ID_KINDS = (
    FACT_TRANSFORMS,
    FACT_ABILITY_RESOLUTION,
    FACT_TRIGGERING_AMOUNT,
    FACT_USED_ABILITY,
    FACT_CONTINUATION_PROGRAM,
    FACT_COMBAT_RESTRICTION,
)
NAMED_DETAIL_KINDS = (FACT_EFFECT, FACT_COPY_EXCEPTION)

READ_BY_READINGS = frozenset(
    {
        "agent_player",
        "opponent_player",
        "player_turn_state",
        "agent_cards",
        "opponent_cards",
        "agent_permanents",
        "opponent_permanents",
        "stack",
        "actions",
        "relations",
        "facts",
        "effects",
    }
)


class Reading(StrEnum):
    AS_IS = "as_is"
    ONE_HOT = "one_hot"
    STEPS = "steps"
    LOG = "log"
    RANK = "rank"
    GATHER = "gather"
    LOOKUP = "lookup"
    MASK = "mask"
    FACT_VALUE = "fact_value"
    FACT_ID = "fact_id"
    DURATION = "duration"
    OWN = "own"
    FACT_VALUE_RAW = "fact_value_raw"
    DURATION_TWO = "duration_two"


SIZED_READINGS = frozenset({Reading.ONE_HOT, Reading.STEPS})
NUMERIC_READINGS = frozenset({Reading.AS_IS, Reading.LOG, Reading.RANK, Reading.FACT_VALUE, Reading.FACT_VALUE_RAW})
DURATION_FLAGS: Mapping[Reading, int] = {Reading.DURATION: 4, Reading.DURATION_TWO: 2}


@dataclass(frozen=True, slots=True)
class SizedReading:
    reading: Reading
    size: int

    def __post_init__(self) -> None:
        if self.reading not in SIZED_READINGS or self.size < 1:
            msg = f"invalid sized reading {self.reading}:{self.size}"
            raise ValueError(msg)

    def __str__(self) -> str:
        return f"{self.reading}:{self.size}"


type ColumnReading = Reading | SizedReading
type Readings = Mapping[str, tuple[ColumnReading, ...]]


def parse_reading(text: object) -> ColumnReading:
    if not isinstance(text, str):
        msg = "reading name must be a string"
        raise TypeError(msg)
    name, sep, size = text.partition(":")
    reading = Reading(name)
    if reading in SIZED_READINGS and size.isascii() and size.isdigit():
        return SizedReading(reading, int(size))
    if reading not in SIZED_READINGS and not sep:
        return reading
    msg = f"malformed reading {text!r}"
    raise ValueError(msg)


def input_width(reading: ColumnReading) -> int:
    if isinstance(reading, SizedReading):
        return reading.size + 1
    return int(reading in NUMERIC_READINGS)


@dataclass(frozen=True, slots=True)
class ColumnKind:
    name: str
    kind: str
    scale: int | None
    size: int | None = None


_PLACED_READINGS: Mapping[tuple[str, str], Reading] = {
    ("actions", "valid"): Reading.MASK,
    ("relations", "frame"): Reading.GATHER,
    ("relations", "parent"): Reading.GATHER,
    ("relations", "valid"): Reading.MASK,
    ("facts", "kind"): Reading.LOOKUP,
    ("facts", "id_high"): Reading.FACT_ID,
    ("facts", "id_low"): Reading.FACT_ID,
    ("facts", "detail_high"): Reading.LOOKUP,
    ("facts", "detail_low"): Reading.LOOKUP,
    ("facts", "duration"): Reading.DURATION,
    ("facts", "valid"): Reading.MASK,
    ("effects", "detail_count"): Reading.GATHER,
    ("effects", "member_count"): Reading.GATHER,
    ("effects", "valid"): Reading.MASK,
}

# Compatibility-only table for loading pre-0.2.7 `.safetensors` checkpoints
# (such as Flagship-u2000) saved before `input_readings` metadata existed.
# Delete `_LEGACY_PLACED_READINGS` and `legacy_readings` once Jace no longer
# needs to load pre-0.2.7 checkpoints.
_LEGACY_PLACED_READINGS: Mapping[tuple[str, str], Reading] = {
    ("actions", "continuation"): Reading.GATHER,
    ("actions", "valid"): Reading.MASK,
    **{
        (f"{seat}_permanents", field): reading
        for seat in ("agent", "opponent")
        for field, reading in (
            ("definition", Reading.LOOKUP),
            ("attached_to", Reading.GATHER),
            ("blocking", Reading.GATHER),
        )
    },
    ("stack", "definition"): Reading.LOOKUP,
    ("stack", "source"): Reading.GATHER,
    ("relations", "source_definition"): Reading.LOOKUP,
    ("relations", "source"): Reading.GATHER,
    ("relations", "reference_definition"): Reading.LOOKUP,
    ("relations", "reference"): Reading.GATHER,
    ("relations", "valid"): Reading.MASK,
    ("facts", "object"): Reading.GATHER,
    ("facts", "kind"): Reading.LOOKUP,
    ("facts", "id_high"): Reading.FACT_ID,
    ("facts", "id_low"): Reading.FACT_ID,
    ("facts", "detail_high"): Reading.LOOKUP,
    ("facts", "detail_low"): Reading.LOOKUP,
    ("facts", "value"): Reading.FACT_VALUE_RAW,
    ("facts", "value_2"): Reading.FACT_VALUE_RAW,
    ("facts", "duration"): Reading.DURATION_TWO,
    ("facts", "timestamp"): Reading.RANK,
    ("facts", "source_definition"): Reading.LOOKUP,
    ("facts", "valid"): Reading.MASK,
    ("effects", "modification_high"): Reading.LOOKUP,
    ("effects", "modification_low"): Reading.LOOKUP,
    ("effects", "timestamp"): Reading.RANK,
    ("effects", "controller"): Reading.GATHER,
    ("effects", "source_definition"): Reading.LOOKUP,
    ("effects", "source"): Reading.GATHER,
    ("effects", "detail_offset"): Reading.GATHER,
    ("effects", "detail_count"): Reading.GATHER,
    ("effects", "member_offset"): Reading.GATHER,
    ("effects", "member_count"): Reading.GATHER,
    ("effects", "valid"): Reading.MASK,
}

_SIMPLE_KIND_READINGS: Mapping[str, Reading] = {
    "flag": Reading.AS_IS,
    "rank": Reading.RANK,
    "position": Reading.LOG,
    "reference": Reading.GATHER,
    "id": Reading.LOOKUP,
    "tagged": Reading.FACT_VALUE,
}


def _int_field(raw: Mapping[str, object], key: str, *, default: int) -> int:
    val = raw.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return default


@dataclass(frozen=True)
class ObservationSpec:
    policy_input_version: int = 11
    policy_history_version: int = 0
    max_cards_per_player: int = 80
    max_permanents_per_player: int = 64
    max_stack_objects: int = 32
    max_actions: int = 512
    max_focus_objects: int = 2
    max_events: int = 32
    max_facts: int = 512
    max_decision_records: int = 0
    max_decision_references: int = 0
    max_decision_reference_details: int = 0
    max_decision_members: int = 0
    action_overflow: Literal["error", "truncate"] = "error"

    @cached_property
    def layout(self) -> managym.ObservationLayout:
        return managym.ObservationLayout(
            policy_input_version=self.policy_input_version,
            policy_history=self.policy_history_version == 1,
            max_cards_per_player=self.max_cards_per_player,
            max_permanents_per_player=self.max_permanents_per_player,
            max_stack_objects=self.max_stack_objects,
            max_actions=self.max_actions,
            max_focus_objects=self.max_focus_objects,
            max_events=self.max_events,
            max_facts=self.max_facts,
            max_decision_records=self.max_decision_records,
            max_decision_references=self.max_decision_references,
            max_decision_reference_details=self.max_decision_reference_details,
            max_decision_members=self.max_decision_members,
        )

    @cached_property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {k: tuple(v) for k, v in self.layout.shapes.items()}

    @cached_property
    def axis_buffers(self) -> dict[str, tuple[tuple[str, int], ...]]:
        return {k: tuple((str(n), int(d)) for n, d in v) for k, v in self.layout.axis_buffers.items()}

    def to_hypers(self) -> dict[str, object]:
        return {
            "policy_input_version": self.policy_input_version,
            "policy_history_version": self.policy_history_version,
            "max_cards_per_player": self.max_cards_per_player,
            "max_permanents_per_player": self.max_permanents_per_player,
            "max_stack_objects": self.max_stack_objects,
            "max_actions": self.max_actions,
            "max_focus_objects": self.max_focus_objects,
            "max_events": self.max_events,
            "max_facts": self.max_facts,
            "max_decision_records": self.max_decision_records,
            "max_decision_references": self.max_decision_references,
            "max_decision_reference_details": self.max_decision_reference_details,
            "max_decision_members": self.max_decision_members,
        }

    @classmethod
    def from_hypers(cls, raw: Mapping[str, object]) -> ObservationSpec:
        d = cls()
        return cls(
            policy_input_version=_int_field(raw, "policy_input_version", default=d.policy_input_version),
            policy_history_version=_int_field(raw, "policy_history_version", default=d.policy_history_version),
            max_cards_per_player=_int_field(raw, "max_cards_per_player", default=d.max_cards_per_player),
            max_permanents_per_player=_int_field(raw, "max_permanents_per_player", default=d.max_permanents_per_player),
            max_stack_objects=_int_field(raw, "max_stack_objects", default=d.max_stack_objects),
            max_actions=_int_field(raw, "max_actions", default=d.max_actions),
            max_focus_objects=_int_field(raw, "max_focus_objects", default=d.max_focus_objects),
            max_events=_int_field(raw, "max_events", default=d.max_events),
            max_facts=_int_field(raw, "max_facts", default=d.max_facts),
            max_decision_records=_int_field(raw, "max_decision_records", default=d.max_decision_records),
            max_decision_references=_int_field(raw, "max_decision_references", default=d.max_decision_references),
            max_decision_reference_details=_int_field(
                raw, "max_decision_reference_details", default=d.max_decision_reference_details
            ),
            max_decision_members=_int_field(raw, "max_decision_members", default=d.max_decision_members),
        )


def _parse_backbone(raw: object) -> BackboneKind:
    if raw == "legacy":
        return "legacy"
    if raw == "modern":
        return "modern"
    msg = f"unsupported backbone {raw!r}; expected 'legacy' or 'modern'"
    raise ValueError(msg)


def _parse_memory_mode(raw: object) -> MemoryMode:
    if raw == "none":
        return "none"
    if raw == "gru_film":
        return "gru_film"
    if raw == "expected_hand":
        return "expected_hand"
    if raw == "both":
        return "both"
    msg = f"unsupported memory_mode {raw!r}; expected 'none', 'gru_film', 'expected_hand', or 'both'"
    raise ValueError(msg)


def _swiglu_hidden_dim(hidden_dim: int) -> int:
    raw = (8 * hidden_dim) // 3
    return max(64, ((raw + 32) // 64) * 64)


@dataclass(frozen=True, slots=True)
class PolicySpec:
    hidden_dim: int = 160
    attention_layers: int = 2
    num_attention_heads: int = 4
    feedforward_dim: int | None = None
    policy_film: bool = True
    focus_film: bool = False
    stream_norm: bool = False
    definition_names: bool = False
    backbone: BackboneKind = "legacy"
    value_kind: ValueKind = "categorical_wdl"
    value_aggregation: ValueAggregation = "masked_mean"
    memory_mode: MemoryMode = "none"
    memory_dim: int = 0
    expected_hand_dim: int = 0

    def __post_init__(self) -> None:
        _parse_memory_mode(self.memory_mode)
        if self.memory_dim < 0 or self.expected_hand_dim < 0:
            msg = (
                "memory dimensions must be non-negative, got "
                f"memory_dim={self.memory_dim}, expected_hand_dim={self.expected_hand_dim}"
            )
            raise ValueError(msg)
        if self.memory_mode in ("gru_film", "both") and self.memory_dim <= 0:
            msg = f"memory_dim must be > 0 when memory_mode={self.memory_mode!r}, got {self.memory_dim}"
            raise ValueError(msg)
        if self.memory_mode in ("expected_hand", "both") and self.expected_hand_dim <= 0:
            msg = f"expected_hand_dim must be > 0 when memory_mode={self.memory_mode!r}, got {self.expected_hand_dim}"
            raise ValueError(msg)

    @property
    def effective_feedforward_dim(self) -> int:
        if self.feedforward_dim is not None:
            return self.feedforward_dim
        if self.backbone == "modern":
            return _swiglu_hidden_dim(self.hidden_dim)
        return self.num_attention_heads * self.hidden_dim

    def to_hypers(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "world": managym.WORLD_SETUP,
            "value_kind": self.value_kind,
            "value_aggregation": self.value_aggregation,
            "policy_film": self.policy_film,
            "focus_film": self.focus_film,
            "stream_norm": self.stream_norm,
            "definition_names": self.definition_names,
            "backbone": self.backbone,
            "attention_layers": self.attention_layers,
            "hidden_dim": self.hidden_dim,
            "num_attention_heads": self.num_attention_heads,
            "attention_on": True,
            "record_vocabulary": "catalog",
        }
        if self.feedforward_dim is not None:
            payload["attention_feedforward_dim"] = self.feedforward_dim
        if self.memory_mode != "none":
            payload["memory_mode"] = self.memory_mode
            payload["memory_dim"] = self.memory_dim
            payload["expected_hand_dim"] = self.expected_hand_dim
        return payload

    @classmethod
    def from_hypers(cls, raw: Mapping[str, object]) -> PolicySpec:
        ff_raw = raw.get("attention_feedforward_dim")
        return cls(
            hidden_dim=_int_field(raw, "hidden_dim", default=160),
            attention_layers=_int_field(raw, "attention_layers", default=2),
            num_attention_heads=_int_field(raw, "num_attention_heads", default=4),
            feedforward_dim=int(ff_raw) if isinstance(ff_raw, int) and not isinstance(ff_raw, bool) else None,
            policy_film=bool(raw.get("policy_film", True)),
            focus_film=bool(raw.get("focus_film", False)),
            stream_norm=bool(raw.get("stream_norm", False)),
            definition_names=bool(raw.get("definition_names", True)),
            backbone=_parse_backbone(raw.get("backbone", "legacy")),
            memory_mode=_parse_memory_mode(raw.get("memory_mode", "none")),
            memory_dim=_int_field(raw, "memory_dim", default=0),
            expected_hand_dim=_int_field(raw, "expected_hand_dim", default=0),
        )


def _kind_reading(column: ColumnKind) -> ColumnReading:
    simple = _SIMPLE_KIND_READINGS.get(column.kind)
    if simple is not None:
        return simple
    if column.kind in {"count", "number", "mana"} and column.scale is not None:
        if column.kind != "mana" and column.scale == TENTHS_SCALE:
            return SizedReading(Reading.STEPS, TENTHS_STEPS)
        return Reading.AS_IS if column.scale > 1 else Reading.LOG
    if column.kind == "category" and column.size is not None:
        return SizedReading(Reading.ONE_HOT, column.size)
    if column.kind == "selector":
        return SizedReading(Reading.ONE_HOT, SELECTOR_SIZE)
    msg = f"unsupported column kind {column.kind!r} for {column.name}"
    raise ValueError(msg)


def _assign_readings(
    spec: ObservationSpec,
    *,
    rule: Callable[[ColumnKind], ColumnReading],
    placed: Mapping[tuple[str, str], Reading],
) -> dict[str, tuple[ColumnReading, ...]]:
    out: dict[str, tuple[ColumnReading, ...]] = {}
    for key, row in spec.layout.arrays.items():
        if not row["columns"]:
            continue
        ordered = sorted(row["columns"].items(), key=lambda item: item[1]["index"])
        kinds = [ColumnKind(n, e["kind"], e.get("scale"), e.get("size")) for n, e in ordered]
        out[key] = tuple(
            placed.get((key, c.name)) or (Reading.OWN if key not in READ_BY_READINGS else rule(c)) for c in kinds
        )
    return out


def fresh_readings(spec: ObservationSpec) -> dict[str, tuple[ColumnReading, ...]]:
    return _assign_readings(spec, rule=_kind_reading, placed=_PLACED_READINGS)


def legacy_readings(spec: ObservationSpec) -> dict[str, tuple[ColumnReading, ...]]:
    return _assign_readings(spec, rule=lambda _c: Reading.AS_IS, placed=_LEGACY_PLACED_READINGS)


def recorded_readings(
    recorded: Mapping[str, Sequence[object]], columns: Mapping[str, Sequence[str]]
) -> dict[str, tuple[ColumnReading, ...]]:
    if set(recorded.keys()) != set(columns.keys()):
        msg = "checkpoint input_readings keys differ from input_columns"
        raise ValueError(msg)
    out: dict[str, tuple[ColumnReading, ...]] = {}
    for key, names in columns.items():
        values = recorded[key]
        if len(values) != len(names):
            msg = f"checkpoint {key} readings length {len(values)} != columns {len(names)}"
            raise ValueError(msg)
        out[key] = tuple(parse_reading(v) for v in values)
    return out


def signed_log(values: Array) -> Array:
    arr = np.asarray(values, dtype=np.float64)
    return (np.sign(arr) * np.log1p(np.abs(arr)) / 10.0).astype(np.float32)


def duration_flags(duration: Array, reading: ColumnReading) -> Array:
    if not isinstance(reading, Reading) or reading not in DURATION_FLAGS:
        msg = f"expected duration reading, got {reading!r}"
        raise ValueError(msg)
    codes = np.arange(1, DURATION_FLAGS[reading] + 1)
    return (np.asarray(duration)[..., None] == codes).astype(np.float32)


def _apply_sized_reading(out: Array, stored: Array, *, reading: SizedReading, targets: Array) -> None:
    if reading.reading is Reading.STEPS:
        flags = np.arange(1, reading.size + 1)
        out[..., targets] = stored
        counts = np.rint(stored.astype(np.float64) * 10.0)
        out[..., targets[:, None] + flags] = counts[..., None] >= flags
    else:
        codes = np.trunc(np.clip(stored, 0, reading.size + 1))
        flags = np.arange(1, reading.size + 2)
        out[..., targets[:, None] + flags - 1] = codes[..., None] == flags


def _apply_scalar_reading(
    stored: Array, *, reading: Reading, shape: tuple[int, ...], fact_kinds: Array | None
) -> Array:
    cols_arr = stored.astype(np.float32, copy=False)
    if reading is Reading.LOG:
        return signed_log(cols_arr)
    if reading is Reading.RANK:
        return cols_arr / np.float32(RANK_SCALE)
    if reading is Reading.FACT_VALUE:
        if fact_kinds is None:
            msg = "fact_value reading requires fact_kinds"
            raise ValueError(msg)
        kinds = np.asarray(fact_kinds).reshape(shape)
        out = cols_arr.copy()
        count_mask = np.isin(kinds, FACT_COUNT_KINDS)
        out[count_mask] = signed_log(out[count_mask])
        out[np.isin(kinds, PROGRAM_KINDS)] = 0.0
        return out
    return cols_arr


@dataclass(frozen=True, slots=True)
class ReadingPlan:
    width: int
    copies: tuple[tuple[slice, slice], ...]
    groups: tuple[tuple[ColumnReading, Array, Array], ...]

    def read(self, values: Array, fact_kinds: Array | None = None) -> Array:
        out = np.empty((*values.shape[:-1], self.width), dtype=np.float32)
        for src, dst in self.copies:
            out[..., dst] = values[..., src]
        for reading, sources, targets in self.groups:
            stored = values[..., sources]
            if isinstance(reading, SizedReading):
                _apply_sized_reading(out, stored, reading=reading, targets=targets)
            else:
                out[..., targets] = _apply_scalar_reading(
                    stored, reading=reading, shape=values.shape[:-1], fact_kinds=fact_kinds
                )
        return out


@lru_cache(maxsize=256)
def reading_plan(readings: tuple[ColumnReading, ...]) -> ReadingPlan:
    copies: list[tuple[slice, slice]] = []
    groups: dict[ColumnReading, list[tuple[int, int]]] = {}
    offset = 0
    for idx, reading in enumerate(readings):
        w = input_width(reading)
        if not w:
            continue
        if reading in (Reading.AS_IS, Reading.FACT_VALUE_RAW):
            if copies and copies[-1][0].stop == idx:
                src, dst = copies.pop()
                copies.append((slice(src.start, idx + 1), slice(dst.start, offset + 1)))
            else:
                copies.append((slice(idx, idx + 1), slice(offset, offset + 1)))
        else:
            groups.setdefault(reading, []).append((idx, offset))
        offset += w
    packed: list[tuple[ColumnReading, Array, Array]] = []
    for reading, pairs in groups.items():
        pair_arr = np.asarray(pairs, dtype=np.intp)
        packed.append((reading, pair_arr[:, 0], pair_arr[:, 1]))
    return ReadingPlan(offset, tuple(copies), tuple(packed))


def read_numeric(values: Array, *, readings: Sequence[ColumnReading], fact_kinds: Array | None = None) -> Array:
    return reading_plan(tuple(readings)).read(values, fact_kinds)


@dataclass(frozen=True)
class LayoutSpec:
    readings: Readings

    @cached_property
    def widths(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.readings.items()}

    def numeric_width(self, key: str) -> int:
        return reading_plan(self.readings[key]).width

    def fact_width(self) -> int:
        fact_readings = self.readings["facts"]
        return self.numeric_width("facts") + sum(DURATION_FLAGS.get(r, 0) for r in fact_readings) + 1

    @cached_property
    def link_columns(self) -> tuple[int, ...]:
        return tuple(i for i, r in enumerate(self.readings["agent_permanents"]) if r is Reading.GATHER)

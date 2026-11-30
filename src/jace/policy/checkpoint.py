"""Portable `.safetensors` checkpoint I/O for Jace's v11 `PolicyNet`.

Reads and writes Jace/Academy `.safetensors` containers with canonical
framework-neutral GRU/MHA parameter names and JSON metadata (`hypers`,
`world_binding`, `writer_catalog`, `input_columns`, `input_readings`).
Automatically rebinds older checkpoints (such as `Flagship-u2000`) onto the
running `managym 0.2.7` world via `bind_writer_catalog`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from jace.policy.catalog import bind_writer_catalog, current_writer_catalog
from jace.policy.model import PolicyNet
from jace.policy.spec import (
    ColumnReading,
    ObservationSpec,
    PolicySpec,
    legacy_readings,
    recorded_readings,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = (
    "canonical_name",
    "load_policy",
    "read_safetensors",
    "save_policy",
    "torch_name",
    "write_safetensors",
)

type Array = np.ndarray

_BUFFER_PREFIX = "buffer/"
_GRU_PREFIXES = (
    "semantic_cards.encoder",
    "facts.program_sequence",
    "shared_effects.reducer.gru",
    "decision_memory.gru",
)
_GRU_TORCH_TO_CANON = {
    "weight_ih_l0": "input_weight",
    "weight_hh_l0": "hidden_weight",
    "bias_ih_l0": "input_bias",
    "bias_hh_l0": "hidden_bias",
}
_GRU_CANON_TO_TORCH = {v: k for k, v in _GRU_TORCH_TO_CANON.items()}
_ATTN_TORCH_TO_CANON = {
    ".mha.in_proj_weight": ".mha.qkv_weight",
    ".mha.in_proj_bias": ".mha.qkv_bias",
    ".self_attn.in_proj_weight": ".self_attn.qkv_weight",
    ".self_attn.in_proj_bias": ".self_attn.qkv_bias",
}
_ATTN_CANON_TO_TORCH = {v: k for k, v in _ATTN_TORCH_TO_CANON.items()}

_STR_TO_DTYPE: dict[str, type[np.generic]] = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U64": np.uint64,
    "U32": np.uint32,
    "U16": np.uint16,
    "U8": np.uint8,
    "BOOL": np.bool_,
}
_DTYPE_TO_STR = {np.dtype(dt): code for code, dt in _STR_TO_DTYPE.items()}


def canonical_name(name: str) -> str:
    for prefix in _GRU_PREFIXES:
        if name.startswith(prefix + "."):
            leaf = name[len(prefix) + 1 :]
            if leaf not in _GRU_TORCH_TO_CANON:
                msg = f"unmapped GRU parameter {name}"
                raise KeyError(msg)
            return f"{prefix}.{_GRU_TORCH_TO_CANON[leaf]}"
    for suffix, canon in _ATTN_TORCH_TO_CANON.items():
        if name.endswith(suffix):
            return name[: -len(suffix)] + canon
    return name


def torch_name(name: str) -> str:
    for prefix in _GRU_PREFIXES:
        if name.startswith(prefix + "."):
            leaf = name[len(prefix) + 1 :]
            if leaf not in _GRU_CANON_TO_TORCH:
                msg = f"unmapped canonical GRU parameter {name}"
                raise KeyError(msg)
            return f"{prefix}.{_GRU_CANON_TO_TORCH[leaf]}"
    for suffix, torch_suf in _ATTN_CANON_TO_TORCH.items():
        if name.endswith(suffix):
            return name[: -len(suffix)] + torch_suf
    return name


def read_safetensors(path: Path) -> tuple[dict[str, Array], dict[str, str]]:
    data = path.read_bytes()
    (header_len,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + header_len])
    metadata = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
    body = memoryview(data)[8 + header_len :]
    arrays: dict[str, Array] = {}
    for name, entry in header.items():
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        dtype = np.dtype(_STR_TO_DTYPE[str(entry["dtype"])]).newbyteorder("<")
        arr = np.frombuffer(body[start:end], dtype=dtype).reshape(entry["shape"])
        arrays[str(name)] = np.array(arr.astype(dtype.newbyteorder("=")), copy=True)
    return arrays, metadata


def write_safetensors(path: Path, arrays: Mapping[str, Array], *, metadata: Mapping[str, str]) -> None:
    header: dict[str, object] = {"__metadata__": dict(metadata)}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        code = _DTYPE_TO_STR.get(arr.dtype)
        if code is None:
            msg = f"unsupported safetensors dtype {arr.dtype} for {name}"
            raise TypeError(msg)
        blob = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {"dtype": code, "shape": list(arr.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for blob in blobs:
            handle.write(blob)


def _resolve_readings(meta: Mapping[str, object], obs_spec: ObservationSpec) -> dict[str, tuple[ColumnReading, ...]]:
    recorded = meta.get("input_readings")
    columns = meta.get("input_columns")
    if isinstance(recorded, dict) and isinstance(columns, dict):
        rec_map: dict[str, Sequence[object]] = {str(k): v for k, v in recorded.items() if isinstance(v, list)}
        col_map: dict[str, Sequence[str]] = {
            str(k): [str(c) for c in v] for k, v in columns.items() if isinstance(v, list)
        }
        return recorded_readings(rec_map, col_map)
    binding = meta.get("world_binding")
    schema = binding.get("input_schema") if isinstance(binding, dict) else None
    widths: dict[str, int] = {}
    if isinstance(schema, dict):
        for key, entry in schema.items():
            if isinstance(entry, dict) and isinstance(entry.get("shape"), list) and entry["shape"]:
                widths[str(key)] = int(entry["shape"][-1])
    return {key: vals[: widths.get(key)] for key, vals in legacy_readings(obs_spec).items()}


def _maybe_rebind(
    params: dict[str, Array],
    buffers: dict[str, Array],
    *,
    meta: Mapping[str, object],
    obs_spec: ObservationSpec,
) -> tuple[dict[str, Array], dict[str, Array]]:
    writer = meta.get("writer_catalog")
    if not isinstance(writer, dict):
        return params, buffers
    current = current_writer_catalog()
    if writer == current:
        return params, buffers
    return bind_writer_catalog(
        params, buffers, writer_catalog=writer, decision_memory=bool(obs_spec.max_decision_records)
    )


def load_policy(
    path: str | Path,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> tuple[PolicyNet, ObservationSpec]:
    arrays, raw_meta = read_safetensors(Path(path))
    meta: dict[str, object] = {k: v if k == "converted_from" else json.loads(v) for k, v in raw_meta.items()}
    hypers = meta.get("hypers")
    if not isinstance(hypers, dict):
        msg = f"{path} is missing checkpoint hypers metadata"
        raise TypeError(msg)
    agent_hypers = hypers.get("agent_hypers")
    obs_hypers = hypers.get("observation_hypers")
    if not isinstance(agent_hypers, dict) or not isinstance(obs_hypers, dict):
        msg = f"{path} has malformed hypers metadata"
        raise TypeError(msg)
    obs_spec = ObservationSpec.from_hypers(obs_hypers)
    policy_spec = PolicySpec.from_hypers(agent_hypers)
    readings = _resolve_readings(meta, obs_spec)
    params = {k: v for k, v in arrays.items() if not k.startswith(_BUFFER_PREFIX)}
    buffers = {k[len(_BUFFER_PREFIX) :]: v for k, v in arrays.items() if k.startswith(_BUFFER_PREFIX)}
    params, buffers = _maybe_rebind(params, buffers, meta=meta, obs_spec=obs_spec)
    fact_kinds = int(params["facts.kind.weight"].shape[0]) - 1
    token_rows = int(params["semantic_cards.token_embedding.weight"].shape[0])
    net = PolicyNet(
        obs_spec,
        policy_spec,
        readings=readings,
        fact_kinds=fact_kinds,
        buffers=buffers,
        token_rows=token_rows,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens,
    )
    state: dict[str, torch.Tensor] = {torch_name(k): torch.from_numpy(v) for k, v in params.items()}
    state.update({k: torch.from_numpy(v) for k, v in buffers.items()})
    net.load_state_dict(state, strict=True)
    net.eval()
    return net, obs_spec


def save_policy(
    net: PolicyNet,
    obs_spec: ObservationSpec,
    *,
    path: str | Path,
    extra: Mapping[str, object] | None = None,
) -> None:
    arrays: dict[str, Array] = {}
    param_names: list[str] = []
    for name, param in net.named_parameters():
        param_names.append(name)
        arrays[canonical_name(name)] = param.detach().cpu().to(dtype=torch.float32).numpy()
    param_set = set(param_names)
    for name, tensor in net.state_dict().items():
        if name not in param_set:
            arrays[_BUFFER_PREFIX + name] = tensor.detach().cpu().numpy()
    columns = {
        key: list(obs_spec.layout.arrays[key]["columns"])[: len(vals)]
        for key, vals in net.readings.items()
        if key in obs_spec.layout.arrays
    }
    metadata = {
        "hypers": json.dumps(
            {
                "agent_hypers": net.policy_spec.to_hypers(),
                "observation_hypers": obs_spec.to_hypers(),
                "train_hypers": {},
            }
        ),
        "writer_catalog": json.dumps(current_writer_catalog()),
        "input_columns": json.dumps(columns),
        "input_readings": json.dumps({k: [str(v) for v in vals] for k, vals in net.readings.items()}),
        "parameter_names": json.dumps(param_names),
        "bc": json.dumps(dict(extra) if extra is not None else {}),
    }
    write_safetensors(Path(path), arrays, metadata=metadata)

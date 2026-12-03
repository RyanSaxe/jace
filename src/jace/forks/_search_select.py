"""Pure-math action filtering, statistics, MMD selection, probe gating, and selective-tree backup."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, assert_never

from jace.eval.deals import wilson_interval

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

type ActionFilterKind = Literal["all", "uniform_scaled", "min_p", "nucleus"]
type SelectiveBackupKind = Literal["expectimax", "minimax"]

__all__ = (
    "ActionFilterKind",
    "SelectiveBackupKind",
    "SplitNode",
    "_action_stats",
    "_select_action",
    "_should_expand_probe",
    "backup_selective_tree",
    "filter_actions",
    "parse_action_filter",
    "parse_selective_backup",
)

_Z_95 = 1.959963984540054
_TIE_XOR = 0x5A5A
_MIN_PRIOR_PROB = 1e-8
_MIN_MARGIN_ACTIONS = 2
_NUCLEUS_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class SplitNode:
    acting_is_hero: bool
    child_probs: tuple[float, ...]
    child_ids: tuple[int, ...]


def parse_action_filter(value: str) -> ActionFilterKind:
    if value == "all":
        return "all"
    if value == "uniform_scaled":
        return "uniform_scaled"
    if value == "min_p":
        return "min_p"
    if value == "nucleus":
        return "nucleus"
    msg = f"unknown action filter kind: {value!r}"
    raise ValueError(msg)


def parse_selective_backup(value: str) -> SelectiveBackupKind:
    if value == "expectimax":
        return "expectimax"
    if value == "minimax":
        return "minimax"
    msg = f"unknown selective backup kind: {value!r}"
    raise ValueError(msg)


def _filter_uniform_scaled(priors: Sequence[float], param: float) -> list[int]:
    threshold = param / len(priors)
    kept = [i for i, prob in enumerate(priors) if prob > threshold]
    return kept or [max(range(len(priors)), key=priors.__getitem__)]


def _filter_min_p(priors: Sequence[float], param: float) -> list[int]:
    best_idx = max(range(len(priors)), key=priors.__getitem__)
    threshold = param * priors[best_idx]
    kept = [i for i, prob in enumerate(priors) if prob >= threshold]
    return kept or [best_idx]


def _filter_nucleus(priors: Sequence[float], param: float) -> list[int]:
    ranked = sorted(range(len(priors)), key=lambda i: (-priors[i], i))
    kept: list[int] = []
    cumulative = 0.0
    for idx in ranked:
        kept.append(idx)
        cumulative += priors[idx]
        if cumulative + _NUCLEUS_EPS >= param:
            break
    return kept


def _apply_filter_rule(priors: Sequence[float], *, kind: ActionFilterKind, param: float) -> list[int]:
    if kind == "all":
        return list(range(len(priors)))
    if kind == "uniform_scaled":
        return _filter_uniform_scaled(priors, param)
    if kind == "min_p":
        return _filter_min_p(priors, param)
    if kind == "nucleus":
        return _filter_nucleus(priors, param)
    assert_never(kind)


def filter_actions(
    priors: Sequence[float],
    *,
    kind: ActionFilterKind = "all",
    param: float = 0.5,
    max_actions: int | None = None,
) -> tuple[int, ...]:
    if max_actions is not None and max_actions < 1:
        msg = f"max_actions must be >= 1, got {max_actions}"
        raise ValueError(msg)
    if not priors:
        return ()
    kept = _apply_filter_rule(priors, kind=kind, param=param)
    if max_actions is not None and len(kept) > max_actions:
        kept = sorted(kept, key=lambda i: (-priors[i], i))[:max_actions]
    return tuple(sorted(kept))


def _reduce_opponent_children(probs: Sequence[float], values: Sequence[float], *, backup: SelectiveBackupKind) -> float:
    if backup == "minimax":
        return min(values)
    total_prob = sum(probs)
    if total_prob <= 0.0:
        return sum(values) / len(values)
    return sum(prob * val for prob, val in zip(probs, values, strict=True)) / total_prob


def backup_selective_tree(
    nodes: Mapping[int, SplitNode],
    leaf_values: Mapping[int, float | None],
    *,
    root_id: int = 0,
    backup: SelectiveBackupKind = "expectimax",
) -> float | None:
    node = nodes.get(root_id)
    if node is None:
        return leaf_values.get(root_id)
    evaluated = [
        (prob, child_val)
        for prob, child_id in zip(node.child_probs, node.child_ids, strict=True)
        if (child_val := backup_selective_tree(nodes, leaf_values, root_id=child_id, backup=backup)) is not None
    ]
    if not evaluated:
        return None
    if node.acting_is_hero:
        return max(val for _, val in evaluated)
    probs = [prob for prob, _ in evaluated]
    vals = [val for _, val in evaluated]
    return _reduce_opponent_children(probs, vals, backup=backup)


def _action_stats(scores: Sequence[float]) -> tuple[float, tuple[float, float]]:
    if not scores:
        return 0.5, (0.0, 1.0)
    mean_v = sum(scores) / len(scores)
    if len(scores) == 1:
        return mean_v, wilson_interval(mean_v, 1)
    var = sum((s - mean_v) ** 2 for s in scores) / (len(scores) - 1)
    half = _Z_95 * math.sqrt(max(0.0, var) / len(scores))
    return mean_v, (max(0.0, mean_v - half), min(1.0, mean_v + half))


def _mmd_scores(values: Sequence[float], *, priors: Sequence[float], prior_alpha: float) -> list[float]:
    if prior_alpha <= 0.0:
        return list(values)
    return [
        values[i] + prior_alpha * math.log(max(_MIN_PRIOR_PROB, priors[i] if i < len(priors) else _MIN_PRIOR_PROB))
        for i in range(len(values))
    ]


def _select_action(
    values: Sequence[float],
    *,
    priors: Sequence[float],
    temperature: float,
    seed: int,
    prior_alpha: float = 0.0,
    candidates: Sequence[int] | None = None,
) -> int:
    scores = _mmd_scores(values, priors=priors, prior_alpha=prior_alpha)
    eligible = list(range(len(scores))) if candidates is None else list(candidates)
    if not eligible:
        msg = "cannot select an action from an empty candidate set"
        raise ValueError(msg)
    if temperature <= 0.0:
        return max(eligible, key=lambda i: (scores[i], priors[i] if i < len(priors) else 0.0))
    hi = max(scores[i] for i in eligible)
    weights = [math.exp((scores[i] - hi) / temperature) for i in eligible]
    return random.Random(seed ^ _TIE_XOR).choices(eligible, weights=weights, k=1)[0]


def _should_expand_probe(
    probe_values: Sequence[float],
    *,
    priors: Sequence[float],
    probe_chosen: int,
    expand_confidence: float,
    expand_margin: float,
    candidates: Sequence[int] | None = None,
) -> bool:
    if not priors or not probe_values:
        return False
    eligible = list(range(len(probe_values))) if candidates is None else list(candidates)
    policy_top1 = max(range(len(priors)), key=lambda i: priors[i])
    if probe_chosen != policy_top1 or priors[policy_top1] < expand_confidence:
        return True
    if expand_margin > 0.0 and len(eligible) >= _MIN_MARGIN_ACTIONS:
        top_two = sorted((probe_values[i] for i in eligible), reverse=True)[:_MIN_MARGIN_ACTIONS]
        if (top_two[0] - top_two[1]) < expand_margin:
            return True
    return False

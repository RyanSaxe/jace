"""Pure-math action statistics, MMD selection, and adaptive probe-expansion rules."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from jace.eval.deals import wilson_interval

if TYPE_CHECKING:
    from collections.abc import Sequence

_Z_95 = 1.959963984540054
_TIE_XOR = 0x5A5A
_MIN_PRIOR_PROB = 1e-8
_MIN_MARGIN_ACTIONS = 2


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
    values: Sequence[float], *, priors: Sequence[float], temperature: float, seed: int, prior_alpha: float = 0.0
) -> int:
    scores = _mmd_scores(values, priors=priors, prior_alpha=prior_alpha)
    if temperature <= 0.0:
        return max(range(len(scores)), key=lambda i: (scores[i], priors[i] if i < len(priors) else 0.0))
    hi = max(scores)
    weights = [math.exp((v - hi) / temperature) for v in scores]
    return random.Random(seed ^ _TIE_XOR).choices(range(len(scores)), weights=weights, k=1)[0]


def _should_expand_probe(
    probe_values: Sequence[float],
    *,
    priors: Sequence[float],
    probe_chosen: int,
    expand_confidence: float,
    expand_margin: float,
) -> bool:
    if not priors or not probe_values:
        return False
    policy_top1 = max(range(len(priors)), key=lambda i: priors[i])
    if probe_chosen != policy_top1 or priors[policy_top1] < expand_confidence:
        return True
    if expand_margin > 0.0 and len(probe_values) >= _MIN_MARGIN_ACTIONS:
        top_two = sorted(probe_values, reverse=True)[:_MIN_MARGIN_ACTIONS]
        if (top_two[0] - top_two[1]) < expand_margin:
            return True
    return False

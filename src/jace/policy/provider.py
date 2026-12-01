"""Managym Academy ``PolicyProvider`` for native ``jace.policy`` checkpoints."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import TYPE_CHECKING

from managym.policy import (
    PolicyDecision,
    PolicyDescriptor,
    PolicySpec,
    PolicyView,
    ValueEstimate,
)

from jace.policy.checkpoint import load_policy
from jace.policy.model import PolicyNet, PolicyScope, evaluate_observation

if TYPE_CHECKING:
    from collections.abc import Sequence

    import managym

    from jace.policy.spec import ObservationSpec


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _JacePolicySession:
    def __init__(
        self,
        net: PolicyNet,
        obs_spec: ObservationSpec,
        *,
        deterministic: bool,
        seed: int,
    ) -> None:
        self._obs_spec = obs_spec
        self._deterministic = deterministic
        self._rng = random.Random(seed)
        self._scope = PolicyScope(net, cache_catalog=True)
        self._closed = False

    def observe(self, view: PolicyView) -> None:
        del view

    def choose(self, view: PolicyView) -> PolicyDecision:
        if self._closed:
            msg = "jace policy session is closed"
            raise RuntimeError(msg)
        probs, value = evaluate_observation(self._scope, view.observation, obs_spec=self._obs_spec)
        if len(probs) != len(view.choices):
            msg = f"jace policy produced {len(probs)} probabilities for {len(view.choices)} choices"
            raise ValueError(msg)
        if self._deterministic:
            action = max(range(len(probs)), key=probs.__getitem__)
        else:
            action = self._rng.choices(range(len(probs)), weights=probs, k=1)[0]
        return PolicyDecision(
            choice=view.choices[action],
            binding=view.binding,
            probabilities=probs,
            value=ValueEstimate(value=value, seat=view.seat),
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._scope.__exit__(None, None, None)


class JacePolicy:
    def __init__(self, checkpoint_path: Path, *, deterministic: bool = False) -> None:
        resolved = checkpoint_path.resolve()
        if resolved.is_dir() and (resolved / "policy.safetensors").is_file():
            resolved = resolved / "policy.safetensors"
        if not resolved.is_file():
            msg = f"jace policy checkpoint not found: {resolved}"
            raise ValueError(msg)
        self._checkpoint_path = resolved
        self._deterministic = deterministic
        self._net, self._obs_spec = load_policy(resolved)

    def describe(self) -> PolicyDescriptor:
        if not self._checkpoint_path.is_file():
            msg = f"jace policy checkpoint no longer exists: {self._checkpoint_path}"
            raise ValueError(msg)
        return PolicyDescriptor(
            name=self._checkpoint_path.stem,
            provider="jace",
            runner="jace.policy.provider:JacePolicy",
            artifacts={"checkpoint": _sha256_file(self._checkpoint_path)},
            config={"deterministic": self._deterministic},
        )

    def admit(self, setup: Sequence[managym.PlayerConfig]) -> None:
        if not setup:
            msg = "jace policy requires at least one player config"
            raise ValueError(msg)

    def load(self, *, seat: int, seed: int) -> _JacePolicySession:
        del seat
        return _JacePolicySession(
            self._net,
            self._obs_spec,
            deterministic=self._deterministic,
            seed=seed,
        )


class JacePolicyProvider:
    def policy(self, spec: PolicySpec) -> JacePolicy:
        if not spec.artifact:
            msg = "jace PolicySpec requires an artifact path"
            raise ValueError(msg)
        unknown = set(spec.config) - {"deterministic", "backbone"}
        if unknown:
            msg = f"Unknown jace policy config keys: {sorted(unknown)}"
            raise ValueError(msg)
        deterministic = spec.config.get("deterministic", False)
        if not isinstance(deterministic, bool):
            msg = "jace policy config 'deterministic' must be a bool"
            raise TypeError(msg)
        backbone = spec.config.get("backbone")
        if backbone is not None and backbone not in ("legacy", "modern"):
            msg = f"jace policy config 'backbone' must be 'legacy' or 'modern', got {backbone!r}"
            raise ValueError(msg)
        return JacePolicy(Path(spec.artifact), deterministic=deterministic)


provider = JacePolicyProvider()

__all__ = ["JacePolicy", "JacePolicyProvider", "provider"]

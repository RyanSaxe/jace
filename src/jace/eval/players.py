"""Unified player contract, registry, and spec resolution across eval, Arena, train, and Studio.

Every evaluation surface resolves opponent and model strings through this module instead
of hardcoding `Literal["heuristic", "random"]` or per-opponent CLI flags. Built-in
players (`heuristic`, `random`) register at import time; checkpoints, ensembles, and
`BeliefPolicySpec` belief-conditioned checkpoints open through `open_player`.

Unknown player names and missing checkpoint paths fail fast with `FileNotFoundError` or
`ValueError` rather than falling back to a default bot.
"""

from __future__ import annotations

import random
import re
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import managym

from jace.collect.belief import BeliefConditioningSpec, build_frozen_belief_tracker
from jace.eval.deals import EnsemblePolicyPlayer, PolicyPlayer
from jace.policy import load_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

__all__ = (
    "BeliefPolicySpec",
    "PlayerFactory",
    "PlayerHandle",
    "PlayerSpec",
    "is_registered_player",
    "open_player",
    "parse_opponent_specs",
    "register_player",
    "registered_players",
    "resolve_player_spec",
    "unregister_player",
)


@dataclass(frozen=True, slots=True)
class BeliefPolicySpec:
    checkpoint: Path
    belief_cond: BeliefConditioningSpec


type PlayerSpec = str | Path | tuple[Path, ...] | BeliefPolicySpec

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class PlayerHandle(Protocol):
    @property
    def label(self) -> str: ...

    @property
    def needs_decision_memory(self) -> bool: ...

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int: ...

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]: ...


class PlayerFactory(Protocol):
    def __call__(
        self,
        *,
        seed: int = 0,
        deterministic: bool = True,
    ) -> AbstractContextManager[PlayerHandle]: ...


_REGISTRY: dict[str, PlayerFactory] = {}


def _normalize_name(name: str) -> str:
    cleaned = name.strip().lower()
    if not cleaned or not _NAME_RE.match(cleaned):
        msg = f"invalid player name {name!r}; expected lowercase slug matching {_NAME_RE.pattern}"
        raise ValueError(msg)
    return cleaned


def register_player(name: str, factory: PlayerFactory) -> None:
    _REGISTRY[_normalize_name(name)] = factory


def unregister_player(name: str) -> None:
    _REGISTRY.pop(name.strip().lower(), None)


def registered_players() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def is_registered_player(name: str) -> bool:
    return name.strip().lower() in _REGISTRY


def parse_opponent_specs(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "none":
        return ()
    return tuple(part.strip() for part in cleaned.split(",") if part.strip())


class _HeuristicPlayerHandle:
    label = "Heuristic"
    needs_decision_memory = False

    def __init__(self) -> None:
        self._native = managym.Heuristic()

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        _ = env
        choice = int(self._native.select_action(obs))
        count = len(obs.action_space.actions)
        if choice < 0 or choice >= count:
            msg = f"heuristic selected out-of-range action {choice} for {count} legal actions"
            raise RuntimeError(msg)
        return choice

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]:
        count = len(obs.action_space.actions)
        if count <= 0:
            return [], None
        chosen = self.select_action(obs, env=env)
        probs = [0.0] * count
        probs[chosen] = 1.0
        return probs, None


class _RandomPlayerHandle:
    label = "Random"
    needs_decision_memory = False

    def __init__(self, *, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        _ = env
        count = len(obs.action_space.actions)
        if count <= 0:
            msg = "no legal actions available"
            raise RuntimeError(msg)
        return self._rng.randrange(count)

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]:
        _ = env
        count = len(obs.action_space.actions)
        if count <= 0:
            return [], None
        uniform = 1.0 / count
        return [uniform] * count, None


class _PolicyPlayerHandle:
    def __init__(self, player: PolicyPlayer, *, label: str) -> None:
        self._player = player
        self._label = label

    @property
    def label(self) -> str:
        return self._label

    @property
    def needs_decision_memory(self) -> bool:
        return self._player.needs_decision_memory

    def reset_game(self) -> None:
        self._player.reset_game()

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        _ = env
        return self._player(obs)

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]:
        _ = env
        _, probs, _ = self._player.evaluate(obs)
        return list(probs), self._player.evaluate_wdl(obs)


class _EnsemblePlayerHandle:
    def __init__(self, ensemble: EnsemblePolicyPlayer, *, label: str) -> None:
        self._ensemble = ensemble
        self._label = label

    @property
    def label(self) -> str:
        return self._label

    @property
    def needs_decision_memory(self) -> bool:
        return self._ensemble.needs_decision_memory

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        _ = env
        return self._ensemble(obs)

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]:
        _ = env
        _, probs, _ = self._ensemble.evaluate(obs)
        return list(probs), None


@contextmanager
def _open_heuristic(*, seed: int = 0, deterministic: bool = True) -> Generator[PlayerHandle]:
    _ = seed, deterministic
    yield _HeuristicPlayerHandle()


@contextmanager
def _open_random(*, seed: int = 0, deterministic: bool = True) -> Generator[PlayerHandle]:
    _ = deterministic
    yield _RandomPlayerHandle(seed=seed)


register_player("heuristic", _open_heuristic)
register_player("random", _open_random)


def _resolve_run_checkpoint(raw: str, *, runs_dir: Path) -> Path:
    run_part, ckpt_part = raw.split("::", 1)
    ckpt_name = ckpt_part.strip()
    if not ckpt_name.endswith(".safetensors"):
        ckpt_name = f"{ckpt_name}.safetensors"
    candidate = runs_dir / run_part.strip() / "checkpoints" / ckpt_name
    if candidate.is_file():
        return candidate
    msg = f"checkpoint not found for run ref {raw!r}: {candidate}"
    raise FileNotFoundError(msg)


def _resolve_single_path(raw: str, *, runs_dir: Path | None) -> Path:
    if "::" in raw:
        if runs_dir is None:
            msg = f"run checkpoint ref {raw!r} requires runs_dir"
            raise ValueError(msg)
        return _resolve_run_checkpoint(raw, runs_dir=runs_dir)
    candidate = Path(raw)
    if candidate.is_file():
        return candidate
    if runs_dir is not None and (runs_dir / raw).is_file():
        return runs_dir / raw
    msg = f"unknown player or missing checkpoint path: {raw}"
    raise FileNotFoundError(msg)


def resolve_player_spec(spec: str, *, runs_dir: Path | None = None) -> PlayerSpec:
    cleaned = spec.strip()
    if not cleaned:
        msg = "player spec must be non-empty"
        raise ValueError(msg)
    lowered = cleaned.lower()
    if lowered in _REGISTRY:
        return lowered
    if "," in cleaned:
        parts = [part.strip() for part in cleaned.split(",") if part.strip()]
        if not parts:
            msg = f"empty ensemble spec: {spec!r}"
            raise ValueError(msg)
        return tuple(_resolve_single_path(part, runs_dir=runs_dir) for part in parts)
    return _resolve_single_path(cleaned, runs_dir=runs_dir)


@contextmanager
def _open_checkpoint(
    path: Path,
    *,
    seed: int,
    deterministic: bool,
    belief_cond: BeliefConditioningSpec | None = None,
) -> Generator[PlayerHandle]:
    policy, obs_spec = load_policy(path, bucketed_shapes=True)
    tracker = (
        build_frozen_belief_tracker(
            belief_cond,
            num_envs=1,
            obs_spec=obs_spec,
            device="cpu",
            definition_rows=policy.lookup_tables().definition_rows,
        )
        if belief_cond is not None and belief_cond.enabled
        else None
    )
    with PolicyPlayer(
        policy.eval(), obs_spec, seed=seed, deterministic=deterministic, belief_tracker=tracker
    ) as player:
        yield _PolicyPlayerHandle(player, label=path.stem)


@contextmanager
def _open_ensemble(paths: tuple[Path, ...], *, seed: int, deterministic: bool) -> Generator[PlayerHandle]:
    members = [
        PolicyPlayer(policy.eval(), obs_spec, seed=seed + idx, deterministic=deterministic)
        for idx, path in enumerate(paths)
        for policy, obs_spec in (load_policy(path, bucketed_shapes=True),)
    ]
    label = "+".join(path.stem for path in paths)
    with EnsemblePolicyPlayer(members, seed=seed, deterministic=deterministic) as ensemble:
        yield _EnsemblePlayerHandle(ensemble, label=label)


def open_player(
    spec: PlayerSpec,
    *,
    runs_dir: Path | None = None,
    seed: int = 0,
    deterministic: bool = True,
) -> AbstractContextManager[PlayerHandle]:
    resolved: PlayerSpec = resolve_player_spec(spec, runs_dir=runs_dir) if isinstance(spec, str) else spec
    if isinstance(resolved, str):
        factory: Callable[..., AbstractContextManager[PlayerHandle]] = _REGISTRY[resolved]
        return factory(seed=seed, deterministic=deterministic)
    if isinstance(resolved, tuple):
        return _open_ensemble(resolved, seed=seed, deterministic=deterministic)
    if isinstance(resolved, BeliefPolicySpec):
        return _open_checkpoint(
            resolved.checkpoint, seed=seed, deterministic=deterministic, belief_cond=resolved.belief_cond
        )
    return _open_checkpoint(resolved, seed=seed, deterministic=deterministic)

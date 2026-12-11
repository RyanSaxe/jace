"""In-process sharded collector for GPU/multi-thread native collection on full 17Lands data.

Wraps `jace.rl.rollout.RolloutCollector` (`threads=1, 2, or 4`) with rotating 17Lands
deck shards, smooth nested curriculum transitions, snapshot opponent games, and
`GameErrorPolicy` panic isolation. Keeping shard rotation and curriculum blending
in-process lets CUDA and MPS runs use `--collect-workers 0` with the exact same deck
coverage as `MultiProcessCollector` without spawning Python worker processes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
import torch

from jace.collect.decks import (
    DeckSource,
    HumanDeckCatalog,
    build_curriculum_deck_source,
    build_human_deck_source,
    needs_curriculum_refresh,
    top_card_pool,
)
from jace.rl.pool import PrecisionKind, SnapshotEntry, load_snapshot
from jace.rl.rollout import (
    GameErrorPolicy,
    RolloutBatch,
    RolloutCollector,
    RolloutCollectorConfig,
    collect_snapshot_rollout,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable
    from pathlib import Path

    from jace.collect.memory import LiveBeliefMemory
    from jace.policy import ObservationSpec, PolicyNet

__all__ = (
    "LocalCollectorConfig",
    "LocalShardedCollector",
    "add_full_data_rl_args",
)

_GAME_ERROR_POLICY = GameErrorPolicy(threshold=0.05, window=200, warmup=100, recover_capacity=True)


def add_full_data_rl_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--attention-layers", type=int, default=6)
    parser.add_argument("--backbone", choices=("legacy", "modern"), default="modern")
    parser.add_argument(
        "--memory-mode",
        choices=("none", "gru_film", "expected_hand", "both"),
        default="none",
    )
    parser.add_argument("--stream-norm", action="store_true", default=True)
    parser.add_argument("--no-stream-norm", dest="stream_norm", action="store_false")
    parser.add_argument("--focus-film", action="store_true", default=True)
    parser.add_argument("--no-focus-film", dest="focus_film", action="store_false")
    parser.add_argument("--live-tokens", dest="live_tokens", action="store_true", default=None)
    parser.add_argument("--no-live-tokens", dest="live_tokens", action="store_false")
    parser.add_argument("--precision", choices=("auto", "float32", "tf32", "bf16"), default="auto")
    parser.add_argument("--lam-policy", type=float, default=0.5)
    parser.add_argument("--lam-value", type=float, default=0.8)
    parser.add_argument("--select", dest="select_kind", choices=("top25", "top50", "all"), default="top50")
    parser.add_argument("--filter-scope", choices=("actor", "actor_critic"), default="actor")
    parser.add_argument("--min-advantage", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--collection-kl", type=float, default=0.1)
    parser.add_argument("--magnet-kl", type=float, default=0.1)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--z-loss-coef", type=float, default=1e-4)
    parser.add_argument("--critic-epochs", type=int, default=0)
    parser.add_argument("--ppg-kl-coef", type=float, default=1.0)
    parser.add_argument("--schedule-kind", choices=("damped", "decay", "none"), default="damped")
    parser.add_argument("--schedule-decay", type=float, default=9.0)
    parser.add_argument("--ema", type=float, default=0.996)
    parser.add_argument("--no-ema", dest="ema", action="store_const", const=None)
    parser.add_argument("--snapshot-fraction", type=float, default=0.25)
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument("--snapshot-pool-size", type=int, default=16)
    parser.add_argument("--snapshot-matching", choices=("uniform", "even_odds"), default="even_odds")
    parser.add_argument("--log-grad-agreement", action="store_true", default=True)
    parser.add_argument("--no-log-grad-agreement", dest="log_grad_agreement", action="store_false")
    parser.add_argument("--collect-workers", type=int, default=8)
    parser.add_argument("--native-workers", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--async-collect", action="store_true", default=False)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--shard-refresh-every", type=int, default=50)
    parser.add_argument("--card-pool-size", type=int, default=None)
    parser.add_argument("--curriculum-stages", type=str, default=None)
    parser.add_argument("--curriculum-blend-updates", type=int, default=10)


@dataclass(frozen=True, slots=True)
class LocalCollectorConfig:
    num_envs: int
    steps_per_env: int
    collect_device: str
    precision: PrecisionKind = "float32"
    native_workers: Literal[1, 2, 4] = 1
    seed: int = 1
    games_path: Path | None = None
    record_fraction: float = 0.0
    enable_snapshots: bool = False
    shard_size: int = 512
    shard_refresh_every: int = 50
    card_pool_size: int | None = None
    curriculum_pools: tuple[tuple[int, int, frozenset[str]], ...] = ()
    curriculum_blend_updates: int = 10
    start_update: int = 1


class LocalShardedCollector:
    """In-process collector with rotating 17Lands shards and native Rust threads.

    Combines multi-threaded `managym.VectorEnv` (`native_workers=2` or `4`) with batched
    `collect_device` inference (`cuda`, `mps`, or `cpu`), rotating 17Lands deck shards and
    advancing nested curriculum pools on schedule without spawning worker processes.
    """

    def __init__(
        self,
        cfg: LocalCollectorConfig,
        *,
        catalog: HumanDeckCatalog,
        obs_space: ObservationSpec,
        template_agent: PolicyNet,
        memory_provider: LiveBeliefMemory | None = None,
        sync_memory: Callable[[LiveBeliefMemory], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._catalog = catalog
        self._obs_space = obs_space
        self._device = torch.device(cfg.collect_device)
        self._rng = np.random.default_rng(cfg.seed + 202)
        self._allowed = (
            top_card_pool(catalog, card_count=cfg.card_pool_size)
            if not cfg.curriculum_pools and cfg.card_pool_size is not None
            else None
        )
        self._memory_provider = memory_provider
        self._sync_memory = sync_memory
        self._opponent = copy.deepcopy(template_agent).to(self._device).eval() if cfg.enable_snapshots else None
        self._deck_source = self._build_deck_source(cfg.start_update)
        self._collector: RolloutCollector | None = self._open_self_collector(cfg.start_update)
        self._closed = False

    def _build_deck_source(self, update_idx: int) -> DeckSource:
        seed = self._cfg.seed + 7_919 * update_idx
        if self._cfg.curriculum_pools:
            return build_curriculum_deck_source(
                self._catalog,
                count=self._cfg.shard_size,
                seed=seed,
                update_idx=update_idx,
                stage_pools=self._cfg.curriculum_pools,
                blend_updates=self._cfg.curriculum_blend_updates,
            )
        return build_human_deck_source(
            self._catalog, count=self._cfg.shard_size, seed=seed, allowed_cards=self._allowed
        )

    def _needs_refresh(self, update_idx: int) -> bool:
        if update_idx <= self._cfg.start_update:
            return False
        if self._cfg.curriculum_pools:
            stages = [(size, start_u) for size, start_u, _ in self._cfg.curriculum_pools]
            if needs_curriculum_refresh(update_idx, stages=stages, blend_updates=self._cfg.curriculum_blend_updates):
                return True
        every = self._cfg.shard_refresh_every
        return every > 0 and (update_idx - 1) % every == 0

    def _open_self_collector(self, update_idx: int) -> RolloutCollector:
        seed = self._cfg.seed + 1_009 * update_idx
        return RolloutCollector(
            self._obs_space,
            RolloutCollectorConfig(
                num_envs=self._cfg.num_envs,
                seed=seed,
                collect_device=self._cfg.collect_device,
                precision=self._cfg.precision,
                native_workers=self._cfg.native_workers,
                games_path=self._cfg.games_path,
                record_fraction=self._cfg.record_fraction,
                error_policy=_GAME_ERROR_POLICY,
                label="local collector",
            ),
            deck_source=self._deck_source,
        )

    def _collect_snapshot(self, agent: PolicyNet, *, entry: SnapshotEntry, update_idx: int) -> RolloutBatch:
        if self._opponent is None:
            msg = "snapshot opponent requested when enable_snapshots=False"
            raise RuntimeError(msg)
        load_snapshot(self._opponent, entry)
        self._opponent.to(self._device).eval()
        snap_cfg = RolloutCollectorConfig(
            num_envs=self._cfg.num_envs,
            seed=self._cfg.seed + 10_000 + update_idx,
            collect_device=self._cfg.collect_device,
            precision=self._cfg.precision,
            native_workers=self._cfg.native_workers,
            error_policy=_GAME_ERROR_POLICY,
            label="local snapshot collector",
        )
        return collect_snapshot_rollout(
            agent,
            self._opponent,
            obs_spec=self._obs_space,
            deck_source=self._deck_source,
            cfg=snap_cfg,
            steps_per_env=self._cfg.steps_per_env,
            rng=self._rng,
            memory_provider=self._memory_provider,
        )

    def collect(
        self,
        agent: PolicyNet,
        *,
        opponent_entry: SnapshotEntry | None,
        update_idx: int,
    ) -> RolloutBatch:
        if self._closed or self._collector is None:
            msg = "LocalShardedCollector is closed"
            raise RuntimeError(msg)
        if self._memory_provider is not None and self._sync_memory is not None:
            self._sync_memory(self._memory_provider)
        if self._needs_refresh(update_idx):
            self._collector.close()
            self._deck_source = self._build_deck_source(update_idx)
            self._collector = self._open_self_collector(update_idx)
        agent.to(self._device).eval()
        if opponent_entry is not None:
            return self._collect_snapshot(agent, entry=opponent_entry, update_idx=update_idx)
        return self._collector.collect(
            agent,
            steps_per_env=self._cfg.steps_per_env,
            memory_provider=self._memory_provider,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._collector is not None:
            self._collector.close()
            self._collector = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()

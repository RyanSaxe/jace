"""Persistent multi-process CPU rollout collector for Jace v2 self-play.

Spawning one persistent CPU worker process per core (with `torch.set_num_threads(1)`
inside each process) collects complete-game rollouts in parallel for both current-self
play and frozen-snapshot opponents, then merges every worker's `RolloutBatch` into one
flat batch for accelerator learning. Only rank 0 writes Academy training replays so
concurrent processes never interleave JSONL records.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from queue import Empty
from typing import TYPE_CHECKING, Self

import numpy as np
import torch

from jace.collect.agent import build_agent
from jace.collect.decks import (
    DeckSource,
    HumanDeckCatalog,
    build_curriculum_deck_source,
    build_human_deck_source,
    elemental_decks,
    load_human_deck_catalog,
    needs_curriculum_refresh,
    top_card_pool,
)
from jace.collect.memory import LiveBeliefMemory, load_live_belief_memory_for_checkpoint
from jace.rl.rollout import (
    GameErrorPolicy,
    RolloutBatch,
    RolloutCollector,
    RolloutCollectorConfig,
    collect_snapshot_rollout,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from multiprocessing.process import BaseProcess
    from pathlib import Path

    from jace.policy import BackboneKind, MemoryMode, ObservationSpec, PolicyNet
    from jace.rl.pool import SnapshotEntry

__all__ = (
    "MultiProcessCollector",
    "WorkerPoolConfig",
)

_POLL_TIMEOUT_S = 5.0
_GAME_ERROR_POLICY = GameErrorPolicy(threshold=0.05, window=200, warmup=100, recover_capacity=True)

type _WorkerTask = (
    tuple[int, dict[str, torch.Tensor], dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None] | None
)


@dataclass(frozen=True, slots=True)
class _WorkerReady:
    rank: int


@dataclass(frozen=True, slots=True)
class _WorkerBatch:
    rank: int
    batch: RolloutBatch


@dataclass(frozen=True, slots=True)
class _WorkerError:
    rank: int
    message: str


type _WorkerResult = _WorkerReady | _WorkerBatch | _WorkerError


def _worker_error_types() -> tuple[type[BaseException], ...]:
    panic_types = tuple(cls for cls in BaseException.__subclasses__() if cls.__name__ == "PanicException")
    return (*panic_types, Exception)


@dataclass(frozen=True, slots=True)
class WorkerPoolConfig:
    num_workers: int
    envs_per_worker: int
    steps_per_env: int
    hidden_dim: int
    attention_layers: int
    backbone: BackboneKind = "legacy"
    stream_norm: bool = False
    focus_film: bool = False
    memory_mode: MemoryMode = "none"
    memory_dim: int = 0
    expected_hand_dim: int = 0
    belief_dir: Path | None = None
    seed: int = 1
    games_path: Path | None = None
    record_fraction: float = 0.0
    enable_snapshots: bool = False
    human_decks_path: Path | None = None
    shard_size: int = 512
    shard_refresh_every: int = 50
    card_pool_size: int | None = None
    curriculum_pools: tuple[tuple[int, int, frozenset[str]], ...] = ()
    curriculum_blend_updates: int = 10
    start_update: int = 1


def _build_worker_agent(cfg: WorkerPoolConfig) -> tuple[PolicyNet, ObservationSpec]:
    agent, obs_space = build_agent(
        hidden_dim=cfg.hidden_dim,
        attention_layers=cfg.attention_layers,
        stream_norm=cfg.stream_norm,
        focus_film=cfg.focus_film,
        backbone=cfg.backbone,
        memory_mode=cfg.memory_mode,
        memory_dim=cfg.memory_dim,
        expected_hand_dim=cfg.expected_hand_dim,
        bucketed_shapes=True,
        live_tokens=False,
    )
    return agent.eval(), obs_space


def _open_worker_memory(cfg: WorkerPoolConfig) -> LiveBeliefMemory | None:
    if cfg.memory_mode == "none":
        return None
    if cfg.belief_dir is None:
        msg = f"WorkerPoolConfig with memory_mode={cfg.memory_mode!r} requires belief_dir"
        raise ValueError(msg)
    return load_live_belief_memory_for_checkpoint(
        cfg.belief_dir / "belief_net.pt",
        memory_mode=cfg.memory_mode,
        belief_dir=cfg.belief_dir,
        device="cpu",
    )


def _build_worker_deck_source(
    cfg: WorkerPoolConfig,
    *,
    catalog: HumanDeckCatalog | None,
    allowed_cards: frozenset[str] | None,
    seed: int,
    update_idx: int,
) -> DeckSource:
    if catalog is not None and cfg.curriculum_pools:
        return build_curriculum_deck_source(
            catalog,
            count=cfg.shard_size,
            seed=seed,
            update_idx=update_idx,
            stage_pools=cfg.curriculum_pools,
            blend_updates=cfg.curriculum_blend_updates,
        )
    if catalog is not None:
        return build_human_deck_source(catalog, count=cfg.shard_size, seed=seed, allowed_cards=allowed_cards)
    named_decks = elemental_decks()
    return DeckSource(
        decks=tuple(deck for _, deck in named_decks), decklists="closed", sampling="uniform-independent-v1"
    )


def _open_worker_collector(
    obs_space: ObservationSpec,
    *,
    deck_source: DeckSource,
    cfg: WorkerPoolConfig,
    worker_seed: int,
    rank: int,
    games_path: Path | None,
    record_fraction: float,
) -> RolloutCollector:
    return RolloutCollector(
        obs_space,
        RolloutCollectorConfig(
            num_envs=cfg.envs_per_worker,
            seed=worker_seed,
            collect_device="cpu",
            native_workers=1,
            games_path=games_path,
            record_fraction=record_fraction,
            error_policy=_GAME_ERROR_POLICY,
            label=f"worker {rank}",
        ),
        deck_source=deck_source,
    )


def _should_refresh_shard(cfg: WorkerPoolConfig, *, has_catalog: bool, update_idx: int) -> bool:
    if not has_catalog or update_idx <= 1:
        return False
    if cfg.curriculum_pools:
        stages = [(size, start_u) for size, start_u, _ in cfg.curriculum_pools]
        if needs_curriculum_refresh(update_idx, stages=stages, blend_updates=cfg.curriculum_blend_updates):
            return True
    return cfg.shard_refresh_every > 0 and (update_idx - 1) % cfg.shard_refresh_every == 0


def _run_worker_loop(
    rank: int,
    cfg: WorkerPoolConfig,
    *,
    req_queue: mp.Queue[_WorkerTask],
    res_queue: mp.Queue[_WorkerResult],
) -> None:
    catalog = load_human_deck_catalog(cfg.human_decks_path) if cfg.human_decks_path is not None else None
    allowed_cards = (
        top_card_pool(catalog, card_count=cfg.card_pool_size)
        if catalog is not None and cfg.card_pool_size is not None and not cfg.curriculum_pools
        else None
    )
    worker_seed = cfg.seed + rank * 1000
    deck_source = _build_worker_deck_source(
        cfg, catalog=catalog, allowed_cards=allowed_cards, seed=worker_seed, update_idx=cfg.start_update
    )
    agent, obs_space = _build_worker_agent(cfg)
    opponent = _build_worker_agent(cfg)[0] if cfg.enable_snapshots else None
    memory_provider = _open_worker_memory(cfg)
    rng = np.random.default_rng(worker_seed + 500)
    # Only rank 0 writes Academy training replays so processes never interleave JSONL lines.
    games_path = cfg.games_path if rank == 0 else None
    record_fraction = min(1.0, cfg.record_fraction * cfg.num_workers) if rank == 0 else 0.0
    collector = _open_worker_collector(
        obs_space,
        deck_source=deck_source,
        cfg=cfg,
        worker_seed=worker_seed,
        rank=rank,
        games_path=games_path,
        record_fraction=record_fraction,
    )
    res_queue.put(_WorkerReady(rank))
    try:
        while True:
            task = req_queue.get()
            if task is None:
                break
            update_idx, agent_weights, opp_weights, belief_weights = task
            if _should_refresh_shard(cfg, has_catalog=catalog is not None, update_idx=update_idx):
                collector.close()
                refresh_seed = worker_seed + update_idx * 37
                deck_source = _build_worker_deck_source(
                    cfg, catalog=catalog, allowed_cards=allowed_cards, seed=refresh_seed, update_idx=update_idx
                )
                collector = _open_worker_collector(
                    obs_space,
                    deck_source=deck_source,
                    cfg=cfg,
                    worker_seed=refresh_seed,
                    rank=rank,
                    games_path=games_path,
                    record_fraction=record_fraction,
                )
            agent.load_state_dict(agent_weights)
            agent.clear_cache()
            if memory_provider is not None and belief_weights is not None:
                memory_provider.sync_state_dict(belief_weights)
            if opp_weights is not None and opponent is not None:
                opponent.load_state_dict(opp_weights)
                opponent.clear_cache()
                snap_cfg = RolloutCollectorConfig(
                    num_envs=cfg.envs_per_worker,
                    seed=worker_seed + 10_000 + update_idx,
                    collect_device="cpu",
                    native_workers=1,
                    error_policy=_GAME_ERROR_POLICY,
                    label=f"worker {rank} snapshot",
                )
                batch = collect_snapshot_rollout(
                    agent,
                    opponent,
                    obs_spec=obs_space,
                    deck_source=deck_source,
                    cfg=snap_cfg,
                    steps_per_env=cfg.steps_per_env,
                    rng=rng,
                    memory_provider=memory_provider,
                )
            else:
                batch = collector.collect(agent, steps_per_env=cfg.steps_per_env, memory_provider=memory_provider)
            res_queue.put(_WorkerBatch(rank, batch))
    finally:
        collector.close()


def _worker_main(
    rank: int,
    cfg: WorkerPoolConfig,
    *,
    req_queue: mp.Queue[_WorkerTask],
    res_queue: mp.Queue[_WorkerResult],
) -> None:
    torch.set_num_threads(1)
    try:
        _run_worker_loop(rank, cfg, req_queue=req_queue, res_queue=res_queue)
    except _worker_error_types() as exc:
        res_queue.put(_WorkerError(rank, f"{type(exc).__name__}: {exc}"))


class MultiProcessCollector:
    """Spawned CPU worker pool that collects complete-game rollouts in parallel.

    Spawns `cfg.num_workers` persistent worker processes once on construction, broadcasts
    CPU weight snapshots on each `collect` call, and merges every worker's complete-game
    `RolloutBatch` in deterministic rank order. Use as a context manager (or call `close`)
    to send shutdown sentinels and join every worker process cleanly.
    """

    _cfg: WorkerPoolConfig
    _req_queues: list[mp.Queue[_WorkerTask]]
    _res_queue: mp.Queue[_WorkerResult]
    _procs: list[BaseProcess]
    _get_belief_state: Callable[[], Mapping[str, torch.Tensor]] | None
    _closed: bool

    def __init__(
        self,
        cfg: WorkerPoolConfig,
        *,
        get_belief_state: Callable[[], Mapping[str, torch.Tensor]] | None = None,
    ) -> None:
        if cfg.num_workers < 1:
            msg = f"num_workers must be >= 1, got {cfg.num_workers}"
            raise ValueError(msg)
        self._cfg = cfg
        self._get_belief_state = get_belief_state
        ctx = mp.get_context("spawn")
        self._req_queues = [ctx.Queue() for _ in range(cfg.num_workers)]
        self._res_queue = ctx.Queue()
        self._procs = [
            ctx.Process(
                target=_worker_main,
                args=(rank, cfg),
                kwargs={"req_queue": self._req_queues[rank], "res_queue": self._res_queue},
            )
            for rank in range(cfg.num_workers)
        ]
        self._closed = False
        for proc in self._procs:
            proc.start()
        try:
            for _ in range(cfg.num_workers):
                self._get_result()
        except RuntimeError:
            self.close()
            raise

    def _get_result(self) -> _WorkerResult:
        while True:
            try:
                item = self._res_queue.get(timeout=_POLL_TIMEOUT_S)
            except Empty:
                dead = [
                    (rank, proc.exitcode)
                    for rank, proc in enumerate(self._procs)
                    if not proc.is_alive() and proc.exitcode not in (None, 0)
                ]
                if dead:
                    msg = f"rollout worker exited unexpectedly: {dead}"
                    raise RuntimeError(msg) from None
                continue
            match item:
                case _WorkerError(rank=rank, message=message):
                    msg = f"rollout worker {rank} failed: {message}"
                    raise RuntimeError(msg)
                case _:
                    return item

    def collect(
        self,
        agent: PolicyNet,
        *,
        opponent_entry: SnapshotEntry | None,
        update_idx: int,
    ) -> RolloutBatch:
        """Broadcast weights to every worker and return one merged `RolloutBatch`.

        Detaches `agent`'s parameters onto CPU before enqueueing so MPS tensors never
        cross process boundaries. When `opponent_entry` is provided, each worker loads
        `opponent_entry.state` into its frozen opponent and collects one-seat games;
        otherwise every worker runs both-seat current-self play on its persistent collector.
        """
        agent_weights = {key: tensor.detach().to("cpu") for key, tensor in agent.state_dict().items()}
        opp_weights = None if opponent_entry is None else opponent_entry.state
        belief_weights = (
            None
            if self._get_belief_state is None
            else {key: tensor.detach().to("cpu") for key, tensor in self._get_belief_state().items()}
        )
        for queue in self._req_queues:
            queue.put((update_idx, agent_weights, opp_weights, belief_weights))
        ordered: dict[int, RolloutBatch] = {}
        for _ in range(self._cfg.num_workers):
            item = self._get_result()
            if isinstance(item, _WorkerBatch):
                ordered[item.rank] = item.batch
        return RolloutBatch.concatenate([ordered[rank] for rank in sorted(ordered)])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for queue in self._req_queues:
            queue.put(None)
        for proc in self._procs:
            proc.join(timeout=30.0)
            if proc.is_alive():
                proc.terminate()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()

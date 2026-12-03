"""Self-play reinforcement learning update step and training loop on `jace.policy.PolicyNet`.

Bridges Jace's native `managym.VectorEnv` rollout collector (`jace.rl.rollout`) to pure
RL math (`credit`, `select`, `losses`, `pool`, `diagnostics`) with zero upstream `manabot`
imports. Separate `collect_device` and `learn_device` settings let Apple Silicon runs
collect on CPU streams while updating on MPS with length-bucketed minibatches and
once-per-epoch catalog program encoding.
"""

from __future__ import annotations

import copy
import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
import torch

from jace.policy import (
    ObservationSpec,
    PolicyNet,
    PreparedBatch,
    move_to_device,
    observation_row_sizes,
    reference_distribution,
)
from jace.rl.credit import CreditFn, Trajectory, standardize_advantages
from jace.rl.diagnostics import GradientAgreementTracker, snapshot_win_rate
from jace.rl.ema import EmaWeights, resolve_ema_weights
from jace.rl.losses import LossFn, PolicyBatch, policy_log_probs, ppg_auxiliary_loss
from jace.rl.pool import (
    PrecisionKind,
    SnapshotEntry,
    SnapshotPool,
    StepRecord,
    TrainConfig,
    UpdateConfig,
    UpdateStats,
    load_snapshot,
    resolve_snapshot_pool,
    update_snapshot_pool,
)
from jace.rl.prefetch import RolloutScheduler
from jace.rl.rollout import (
    DeckSource,
    RolloutBatch,
    RolloutCollector,
    RolloutCollectorConfig,
    collect_snapshot_rollout,
)
from jace.rl.schedules import current_optimizer_lr, set_optimizer_lr
from jace.rl.select import SelectFn, bucketed_minibatch_order, training_row_indexes

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from torch.optim import Optimizer

__all__ = (
    "AuxLossFn",
    "CollectFn",
    "LossScheduleFn",
    "PrepareAuxFn",
    "StepRecord",
    "TrainConfig",
    "UpdateCallback",
    "UpdateConfig",
    "UpdateStats",
    "train_self_play",
    "update_step",
)

_SCALAR_TARGET_NDIM = 2
_METRIC_KEYS = (
    "policy_loss",
    "value_loss",
    "collection_kl",
    "magnet_kl",
    "entropy",
    "clip_fraction",
    "grad_norm",
    "z_loss",
)

type UpdateCallback = Callable[[StepRecord], None]
type LossScheduleFn = Callable[[int], tuple[float, float, LossFn]]
type AuxLossFn = Callable[[], torch.Tensor | None]
type PrepareAuxFn = Callable[[PolicyNet, int], AuxLossFn | None]


class CollectFn(Protocol):
    def __call__(self, agent: PolicyNet, *, opponent_entry: SnapshotEntry | None, update_idx: int) -> RolloutBatch: ...


def _apply_precision(precision: PrecisionKind, device: torch.device) -> None:
    if device.type == "cuda" and precision in ("tf32", "bf16"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True


def _forward_autocast(precision: PrecisionKind, device: torch.device) -> AbstractContextManager[object]:
    if precision == "bf16" and device.type in ("cuda", "mps"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


@contextmanager
def _epoch_catalog_cache(
    agent: PolicyNet, optimizer: Optimizer, *, max_grad_norm: float
) -> Generator[tuple[torch.Tensor, torch.Tensor]]:
    # Encode the semantic catalog once per epoch and accumulate gradients across minibatches.
    full_defs = agent.encode_full_catalog()
    defs_leaf = full_defs.detach().clone()
    defs_leaf.requires_grad = True
    defs_grad = torch.zeros_like(defs_leaf)
    agent.set_epoch_program_leaf(defs_leaf)
    try:
        yield defs_leaf, defs_grad
    finally:
        agent.set_epoch_program_leaf(None)
    if float(defs_grad.abs().sum().item()) > 0.0:
        optimizer.zero_grad(set_to_none=True)
        full_defs.backward(defs_grad)
        torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        optimizer.step()


def _minibatch_step(
    agent: PolicyNet,
    optimizer: Optimizer,
    *,
    batch: PolicyBatch,
    loss_fn: LossFn,
    max_grad_norm: float,
    catalog_pair: tuple[torch.Tensor, torch.Tensor],
    aux_loss: AuxLossFn | None = None,
    grad_tracker: GradientAgreementTracker | None = None,
) -> tuple[dict[str, float], float]:
    breakdown = loss_fn(batch)
    total = breakdown.total
    if aux_loss is not None:
        aux = aux_loss()
        if aux is not None:
            total = total + aux.to(device=total.device).to(dtype=total.dtype)
    catalog_pair[0].grad = None
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    if catalog_pair[0].grad is not None:
        catalog_pair[1].add_(catalog_pair[0].grad)
    if grad_tracker is not None:
        grad_tracker.accumulate(agent.parameters())
    grad_norm = float(torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm).item())
    optimizer.step()
    metrics = {
        "policy_loss": breakdown.policy,
        "value_loss": breakdown.value,
        "collection_kl": breakdown.collection_kl,
        "magnet_kl": breakdown.magnet_kl,
        "entropy": breakdown.entropy,
        "clip_fraction": breakdown.clip_fraction,
        "z_loss": breakdown.z_loss,
    }
    return metrics, grad_norm


def _attach_rollout_memory(
    obs_t: PreparedBatch[torch.Tensor],
    *,
    batch: RolloutBatch,
    idx: np.ndarray,
    device: torch.device,
) -> PreparedBatch[torch.Tensor]:
    if batch.belief_hidden is None and batch.expected_hand_vec is None:
        return obs_t
    return replace(
        obs_t,
        belief_hidden=(
            None
            if batch.belief_hidden is None
            else torch.as_tensor(batch.belief_hidden[idx], dtype=torch.float32, device=device)
        ),
        expected_hand_vec=(
            None
            if batch.expected_hand_vec is None
            else torch.as_tensor(batch.expected_hand_vec[idx], dtype=torch.float32, device=device)
        ),
    )


@torch.no_grad()
def _cache_old_policy_logs(
    agent: PolicyNet,
    *,
    batch: RolloutBatch,
    indexes: np.ndarray,
    minibatch_size: int,
    device: torch.device,
    precision: PrecisionKind,
) -> torch.Tensor:
    total_rows = int(batch.actions.size)
    max_width = max(int(batch.action_counts.max()), 1)
    cached = torch.full((total_rows, max_width), -torch.inf, dtype=torch.float32)
    agent.eval()
    agent.cache_programs()
    try:
        for start in range(0, len(indexes), minibatch_size):
            idx = indexes[start : start + minibatch_size]
            mb_obs = batch.observations.gather([(batch.observations, int(i)) for i in idx.tolist()])
            obs_t = _attach_rollout_memory(
                move_to_device(agent.prepare(mb_obs, inference=True, include_programs=False), device),
                batch=batch,
                idx=idx,
                device=device,
            )
            with _forward_autocast(precision, device):
                logits, _ = agent.forward_distribution(obs_t)
            logs = policy_log_probs(logits.float(), obs_t.legal.bool()).cpu()
            keep_w = min(int(logs.shape[-1]), max_width)
            cached[idx, :keep_w] = logs[:, :keep_w]
    finally:
        agent.clear_cache()
    return cached


def _slice_old_logs(cached: torch.Tensor, idx: np.ndarray, *, width: int, device: torch.device) -> torch.Tensor:
    base = cached[idx]
    if width <= base.shape[-1]:
        return base[:, :width].to(device)
    padded = torch.full((base.shape[0], width), -torch.inf, dtype=torch.float32, device=device)
    padded[:, : base.shape[-1]] = base.to(device)
    return padded


def _critic_minibatch_step(
    agent: PolicyNet,
    optimizer: Optimizer,
    *,
    logits: torch.Tensor,
    value_output: torch.Tensor,
    old_logs: torch.Tensor,
    value_targets: torch.Tensor,
    legal_mask: torch.Tensor,
    kl_coef: float,
    max_grad_norm: float,
    catalog_pair: tuple[torch.Tensor, torch.Tensor],
) -> tuple[float, float]:
    total, val_loss, kl_loss = ppg_auxiliary_loss(
        logits,
        value_output,
        old_logs=old_logs,
        value_targets=value_targets,
        legal_mask=legal_mask,
        kl_coef=kl_coef,
    )
    catalog_pair[0].grad = None
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    if catalog_pair[0].grad is not None:
        catalog_pair[1].add_(catalog_pair[0].grad)
    torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
    optimizer.step()
    return val_loss, kl_loss


def _run_critic_phase(
    agent: PolicyNet,
    optimizer: Optimizer,
    *,
    batch: RolloutBatch,
    value_targets: torch.Tensor,
    all_row_sizes: np.ndarray,
    config: UpdateConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if config.critic_epochs <= 0:
        return 0.0, 0.0
    indexes = np.arange(int(batch.actions.size), dtype=np.int64)
    cached_old_logs = _cache_old_policy_logs(
        agent,
        batch=batch,
        indexes=indexes,
        minibatch_size=config.minibatch_size,
        device=device,
        precision=config.precision,
    )
    val_total, kl_total, steps = 0.0, 0.0, 0
    agent.train()
    for _ in range(config.critic_epochs):
        rel_order = bucketed_minibatch_order(
            len(indexes), minibatch_size=config.minibatch_size, row_sizes=all_row_sizes, rng=rng
        )
        order = indexes[rel_order]
        with _epoch_catalog_cache(agent, optimizer, max_grad_norm=config.max_grad_norm) as catalog_pair:
            for start in range(0, len(order), config.minibatch_size):
                idx = order[start : start + config.minibatch_size]
                mb_obs = batch.observations.gather([(batch.observations, int(i)) for i in idx.tolist()])
                obs_t = _attach_rollout_memory(
                    move_to_device(agent.prepare(mb_obs, include_programs=False), device),
                    batch=batch,
                    idx=idx,
                    device=device,
                )
                with _forward_autocast(config.precision, device):
                    logits, value_output = agent.forward_distribution(obs_t)
                logits, value_output = logits.float(), value_output.float()
                val_loss, kl_loss = _critic_minibatch_step(
                    agent,
                    optimizer,
                    logits=logits,
                    value_output=value_output,
                    old_logs=_slice_old_logs(cached_old_logs, idx, width=int(logits.shape[-1]), device=device),
                    value_targets=value_targets[idx].to(device),
                    legal_mask=obs_t.legal.bool(),
                    kl_coef=config.ppg_kl_coef,
                    max_grad_norm=config.max_grad_norm,
                    catalog_pair=catalog_pair,
                )
                val_total += val_loss
                kl_total += kl_loss
                steps += 1
    denom = max(steps, 1)
    return val_total / denom, kl_total / denom


def _open_local_collector(
    agent: PolicyNet,
    *,
    obs_space: ObservationSpec,
    deck_source: DeckSource,
    config: TrainConfig,
    enable_snapshots: bool,
) -> tuple[RolloutCollector, CollectFn]:
    base_cfg = RolloutCollectorConfig(
        num_envs=config.num_envs,
        seed=config.seed,
        collect_device=config.collect_device,
        precision=config.precision,
        native_workers=config.native_workers,
        games_path=config.games_path,
        record_fraction=config.record_fraction,
    )
    collector = RolloutCollector(obs_space, base_cfg, deck_source=deck_source)
    frozen = copy.deepcopy(agent).to(config.collect_device).eval() if enable_snapshots else None
    collect_device = torch.device(config.collect_device)
    collect_rng = np.random.default_rng(config.seed + 202)

    def _collect(agent: PolicyNet, *, opponent_entry: SnapshotEntry | None, update_idx: int) -> RolloutBatch:
        agent.to(collect_device).eval()
        if opponent_entry is not None and frozen is not None:
            load_snapshot(frozen, opponent_entry)
            frozen.to(collect_device).eval()
            snap_cfg = RolloutCollectorConfig(
                num_envs=config.num_envs,
                seed=config.seed + 10_000 + update_idx,
                collect_device=config.collect_device,
                precision=config.precision,
                native_workers=config.native_workers,
            )
            return collect_snapshot_rollout(
                agent,
                frozen,
                obs_spec=obs_space,
                deck_source=deck_source,
                cfg=snap_cfg,
                steps_per_env=config.steps_per_env,
                rng=collect_rng,
            )
        return collector.collect(agent, steps_per_env=config.steps_per_env)

    return collector, _collect


def update_step(
    agent: PolicyNet,
    optimizer: Optimizer,
    *,
    batch: RolloutBatch,
    credit: CreditFn,
    select: SelectFn,
    loss: LossFn,
    config: UpdateConfig,
    rng: np.random.Generator,
    learning_seats: Literal["both", "one"] = "both",
    aux_loss: AuxLossFn | None = None,
    grad_tracker: GradientAgreementTracker | None = None,
) -> UpdateStats:
    """Run one on-policy RL update over a collected complete-game `RolloutBatch`.

    Computes advantages and value targets with `credit`, selects policy rows with
    `select` while keeping every row for critic supervision, leaves advantages at their
    raw win-probability scale unless `config.normalize_advantages` is set, and runs
    `config.epochs` length-bucketed minibatch passes with once-per-epoch semantic
    catalog encoding.
    """
    device = torch.device(config.device)
    _apply_precision(config.precision, device)
    agent.to(device)
    targets = credit(
        Trajectory(
            rewards=torch.as_tensor(batch.rewards, dtype=torch.float32),
            values=torch.as_tensor(batch.values, dtype=torch.float32),
            dones=torch.as_tensor(batch.dones, dtype=torch.bool),
            next_value=torch.zeros(1, dtype=torch.float32),
            outcome_probs=torch.as_tensor(batch.outcome_probabilities, dtype=torch.float32),
            next_outcome_probs=torch.zeros((1, 3), dtype=torch.float32),
        )
    )
    raw_flat = targets.raw_advantages.reshape(-1)
    selected_mask = select(raw_flat).bool()
    adv_flat = standardize_advantages(raw_flat, mask=selected_mask) if config.normalize_advantages else raw_flat
    value_targets = (
        targets.value_targets.reshape(-1)
        if targets.value_targets.ndim == _SCALAR_TARGET_NDIM
        else targets.value_targets.reshape(raw_flat.shape[0], -1)
    )
    total_rows = int(batch.actions.size)
    active_indexes = training_row_indexes(selected_mask, filter_scope=config.filter_scope)
    all_row_sizes = observation_row_sizes(batch.observations)
    row_sizes = all_row_sizes[active_indexes]
    flat_actions = batch.actions.reshape(-1)
    totals = dict.fromkeys(_METRIC_KEYS, 0.0)
    steps = 0
    if grad_tracker is not None:
        grad_tracker.begin_update()
    agent.train()
    for _ in range(config.epochs):
        rel_order = bucketed_minibatch_order(
            len(active_indexes), minibatch_size=config.minibatch_size, row_sizes=row_sizes, rng=rng
        )
        order = active_indexes[rel_order]
        with _epoch_catalog_cache(agent, optimizer, max_grad_norm=config.max_grad_norm) as catalog_pair:
            for start in range(0, len(order), config.minibatch_size):
                idx = order[start : start + config.minibatch_size]
                mb_obs = batch.observations.gather([(batch.observations, int(i)) for i in idx.tolist()])
                obs_t = _attach_rollout_memory(
                    move_to_device(agent.prepare(mb_obs, include_programs=False), device),
                    batch=batch,
                    idx=idx,
                    device=device,
                )
                with _forward_autocast(config.precision, device):
                    logits, value_output = agent.forward_distribution(obs_t)
                logits, value_output = logits.float(), value_output.float()
                width = int(logits.shape[-1])
                ref = reference_distribution(mb_obs, config.reference, width=width)
                beh_logs = batch.behavior_log_prob_matrix(idx, width=width)
                policy_batch = PolicyBatch(
                    logits=logits,
                    value_output=value_output,
                    actions=torch.as_tensor(flat_actions[idx], dtype=torch.long, device=device),
                    advantages=adv_flat[idx].to(device),
                    value_targets=value_targets[idx].to(device),
                    behavior_logs=torch.as_tensor(beh_logs, dtype=torch.float32, device=device),
                    reference_probs=torch.as_tensor(ref, dtype=torch.float32, device=device),
                    legal_mask=obs_t.legal.bool(),
                    policy_mask=selected_mask[idx],
                )
                metrics, grad_norm = _minibatch_step(
                    agent,
                    optimizer,
                    batch=policy_batch,
                    loss_fn=loss,
                    max_grad_norm=config.max_grad_norm,
                    catalog_pair=catalog_pair,
                    aux_loss=aux_loss,
                    grad_tracker=grad_tracker,
                )
                for key, value in metrics.items():
                    totals[key] += value
                totals["grad_norm"] += grad_norm
                steps += 1
    critic_value_loss, critic_kl = _run_critic_phase(
        agent,
        optimizer,
        batch=batch,
        value_targets=value_targets,
        all_row_sizes=all_row_sizes,
        config=config,
        device=device,
        rng=rng,
    )
    if device.type == "mps":
        torch.mps.empty_cache()
    denom = max(steps, 1)
    seats_per_game = 2 if learning_seats == "both" else 1
    return UpdateStats(
        rows=total_rows,
        selected_rows=int(selected_mask.sum().item()),
        completed_games=int(batch.dones.sum()) // seats_per_game,
        policy_loss=totals["policy_loss"] / denom,
        value_loss=totals["value_loss"] / denom,
        collection_kl=totals["collection_kl"] / denom,
        magnet_kl=totals["magnet_kl"] / denom,
        entropy=totals["entropy"] / denom,
        clip_fraction=totals["clip_fraction"] / denom,
        grad_norm=totals["grad_norm"] / denom,
        mean_advantage_abs=float(raw_flat.abs().mean().item()),
        z_loss=totals["z_loss"] / denom,
        critic_value_loss=critic_value_loss,
        critic_kl=critic_kl,
    )


def _resolve_update_loss(
    update_idx: int, *, optimizer: Optimizer, default_loss: LossFn, loss_schedule: LossScheduleFn | None
) -> tuple[float, float, LossFn]:
    if loss_schedule is None:
        return current_optimizer_lr(optimizer), 0.0, default_loss
    lr, tau, scheduled_loss = loss_schedule(update_idx)
    set_optimizer_lr(optimizer, lr)
    return lr, tau, scheduled_loss


def train_self_play(
    agent: PolicyNet,
    optimizer: Optimizer,
    *,
    obs_space: ObservationSpec,
    deck_source: DeckSource,
    credit: CreditFn,
    select: SelectFn,
    loss: LossFn,
    config: TrainConfig,
    loss_schedule: LossScheduleFn | None = None,
    collect_fn: CollectFn | None = None,
    prepare_aux: PrepareAuxFn | None = None,
    on_update: UpdateCallback | None = None,
    snapshot_pool: SnapshotPool | None = None,
    ema_weights: EmaWeights | None = None,
) -> list[UpdateStats]:
    """Run complete-game self-play training over `deck_source` using Jace's RL pipeline.

    Collects both seats under the current frozen policy (or via an injected `collect_fn`),
    supports optional 1-update async prefetching (`config.async_collect`), mixes optional
    1-seat snapshot updates (uniform or even-odds), advances optional EMA shadow weights
    after each update, logs optional gradient cosine agreement across consecutive updates,
    and invokes `on_update` per step.
    """
    deck_source.check()
    rng = np.random.default_rng(config.seed + 101)
    pool = resolve_snapshot_pool(snapshot_pool, config=config)
    ema = resolve_ema_weights(ema_weights, agent, config=config)
    grad_tracker = GradientAgreementTracker() if config.log_grad_agreement else None
    collector: RolloutCollector | None = None
    if collect_fn is None:
        collector, active_collect = _open_local_collector(
            agent, obs_space=obs_space, deck_source=deck_source, config=config, enable_snapshots=pool is not None
        )
    else:
        active_collect = collect_fn
    history: list[UpdateStats] = []
    try:
        with RolloutScheduler(
            active_collect, agent, collect_device=config.collect_device, async_mode=config.async_collect
        ) as scheduler:
            scheduler.prime(
                agent,
                pool=pool,
                rng=rng,
                start_update=config.start_update,
                total_updates=config.updates,
                snapshot_fraction=config.snapshot_fraction,
            )
            for update_idx in range(config.start_update, config.updates + 1):
                lr, tau, step_loss = _resolve_update_loss(
                    update_idx, optimizer=optimizer, default_loss=loss, loss_schedule=loss_schedule
                )
                batch, entry, collect_s = scheduler.next_batch(
                    agent,
                    pool=pool,
                    rng=rng,
                    update_idx=update_idx,
                    total_updates=config.updates,
                    snapshot_fraction=config.snapshot_fraction,
                )
                snap_wr = snapshot_win_rate(batch.rewards, batch.dones) if entry is not None else None
                aux_loss = prepare_aux(agent, update_idx) if prepare_aux is not None else None
                t_learn = time.perf_counter()
                stats = update_step(
                    agent,
                    optimizer,
                    batch=batch,
                    credit=credit,
                    select=select,
                    loss=step_loss,
                    config=config.update,
                    rng=rng,
                    learning_seats="one" if entry is not None else "both",
                    aux_loss=aux_loss,
                    grad_tracker=grad_tracker,
                )
                learn_s = time.perf_counter() - t_learn
                if ema is not None:
                    ema.update(agent)
                grad_cosine = grad_tracker.finish_update() if grad_tracker is not None else None
                update_snapshot_pool(
                    pool,
                    agent,
                    entry=entry,
                    snap_wr=snap_wr,
                    update_idx=update_idx,
                    snapshot_every=config.snapshot_every,
                )
                history.append(stats)
                if on_update is not None:
                    opp = f"snapshot@u{entry.update}" if entry is not None else "self"
                    on_update(StepRecord(update_idx, stats, collect_s, learn_s, lr, tau, opp, grad_cosine, snap_wr))
    finally:
        if collector is not None:
            collector.close()
    return history

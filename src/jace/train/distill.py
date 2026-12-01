"""Expert Iteration (ExIt) search-guided policy distillation CLI for Jace.

Collects closed-decklist `managym` self-play games where both seats act via
belief-conditioned multi-world search (`jace.forks.arena.SearchPlayer`), builds
temperature-scaled soft Q-value targets and WDL value targets on searched
multi-action states (plus a configurable anchor fraction of confidence-skipped
states to preserve distribution coverage), and fine-tunes a copy of the init
checkpoint with soft cross-entropy, a reverse-KL anchor to frozen teacher
logits, logit z-loss (`mean(logsumexp(valid_logits)^2)`) to cure policy logit
saturation, and categorical WDL value loss.

Saves the distilled `.safetensors` + `.policy.json` checkpoint, logs per-epoch
metrics and before/after `top1_prob >= 0.999` saturation to `metrics.jsonl`,
and runs mirrored held-out evaluations against both frozen `heuristic` and
`--init-checkpoint` while recording Academy/Studio replay files under
`games/eval-iter-*.jsonl`.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import multiprocessing as mp
import random
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import managym
import torch
from torch import Tensor

from jace.belief import FormatPrior, load_belief_net, load_format_prior
from jace.collect.decks import elemental_decks, load_human_deck_catalog
from jace.eval.deals import Deal, build_deals, build_human_deals, play_match
from jace.eval.parallel import PairedDealResult, PairedMatchScore, paired_score_metrics, summarize_paired_deals
from jace.eval.players import PlayerSpec, open_player
from jace.forks.arena import SearchPlayer, fit_arena_format_prior
from jace.forks.batch import engine_error_types
from jace.forks.collect import concat_observation_batches
from jace.forks.search import SearchConfig, SearchResult
from jace.modules import default_device_name
from jace.policy import ObservationSpec, PolicyNet, PolicyScope, encode_observations, load_policy, move_to_device
from jace.rl.losses import categorical_value_loss, policy_log_probs, reverse_kl
from jace.storage.gameplay import RunLayout, append_metric, save_policy_checkpoint

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from jace.belief import BeliefNet

__all__ = (
    "DistillConfig",
    "DistillEpochStats",
    "DistillExample",
    "DistillLossBreakdown",
    "DistillSummary",
    "SaturationStats",
    "collect_search_dataset",
    "distill_policy",
    "distillation_loss",
    "evaluate_dataset_stats",
    "main",
    "run_distillation",
    "soft_q_targets",
    "wdl_target",
)

_LOGGER = logging.getLogger(__name__)
_MIN_MULTI_ACTIONS = 2
_WIN_THRESH = 0.75
_LOSS_THRESH = 0.25
_SAT_999 = 0.999
_SAT_980 = 0.98
_PROGRESS_INTERVAL = 25
_FIRST_PROGRESS_STEPS = frozenset({1, 5, 10})
_SEAT1_SEED_OFFSET = 100_000
_EVAL_INIT_SEED_OFFSET = 50_000


@dataclass(frozen=True, slots=True)
class DistillConfig:
    init_checkpoint: Path
    out_dir: Path
    decks_path: Path | None = None
    belief_dir: Path | None = None
    format_id: str = "FIN"
    collect_games: int = 600
    worlds: int = 16
    horizon: int | None = 24
    confidence_skip_prob: float | None = 0.98
    anchor_keep_prob: float = 0.25
    target_temperature: float = 0.1
    epochs: int = 6
    batch_size: int = 64
    lr: float = 3e-5
    weight_decay: float = 1e-4
    kl_anchor: float = 0.05
    z_loss_coef: float = 1e-4
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    eval_deals: int = 100
    eval_workers: int = 8
    max_actions: int = 1200
    collect_seed: int = 1001
    seed: int = 9901
    device: str = default_device_name()


@dataclass(frozen=True, slots=True)
class DistillExample:
    encoded_obs: managym.ObservationBatch
    num_actions: int
    target_probs: tuple[float, ...]
    wdl_target: tuple[float, float, float]
    was_searched: bool


@dataclass(frozen=True, slots=True)
class DistillLossBreakdown:
    total: Tensor
    ce_loss: float
    kl_loss: float
    z_loss: float
    value_loss: float


@dataclass(frozen=True, slots=True)
class SaturationStats:
    rows: int
    top1_ge_999: float
    top1_ge_980: float
    mean_top1: float
    mean_entropy: float
    mean_lse_sq: float


@dataclass(frozen=True, slots=True)
class DistillEpochStats:
    epoch: int
    rows: int
    total_loss: float
    ce_loss: float
    kl_loss: float
    z_loss: float
    value_loss: float
    grad_norm: float
    elapsed_s: float
    saturation: SaturationStats


@dataclass(frozen=True, slots=True)
class DistillSummary:
    checkpoint: str
    policy_spec: str
    collected_games: int
    collected_rows: int
    searched_rows: int
    anchor_rows: int
    saturation_before: dict[str, float | int]
    saturation_after: dict[str, float | int]
    eval_vs_heuristic: dict[str, object] | None
    eval_vs_init: dict[str, object] | None


@dataclass(slots=True)
class _PendingStep:
    seat: int
    encoded_obs: managym.ObservationBatch
    num_actions: int
    target_probs: tuple[float, ...]
    search_value: float | None
    was_searched: bool


def soft_q_targets(action_values: Sequence[float], *, temperature: float = 0.1) -> tuple[float, ...]:
    if not action_values:
        msg = "action_values must be non-empty"
        raise ValueError(msg)
    if temperature <= 0.0:
        msg = f"temperature must be positive, got {temperature}"
        raise ValueError(msg)
    probs = torch.softmax(torch.tensor(action_values, dtype=torch.float32) / temperature, dim=-1)
    return tuple(float(p) for p in probs.tolist())


def _outcome_wdl(outcome: float) -> tuple[float, float, float]:
    if outcome > _WIN_THRESH:
        return (0.0, 0.0, 1.0)
    if outcome < _LOSS_THRESH:
        return (1.0, 0.0, 0.0)
    return (0.0, 1.0, 0.0)


def wdl_target(search_value: float | None, *, outcome: float | None = None) -> tuple[float, float, float]:
    if search_value is None and outcome is None:
        return (0.0, 1.0, 0.0)
    if search_value is None:
        return _outcome_wdl(0.5 if outcome is None else outcome)
    clamped = max(0.0, min(1.0, float(search_value)))
    s_wdl = (1.0 - clamped, 0.0, clamped)
    if outcome is None:
        return s_wdl
    g_wdl = _outcome_wdl(outcome)
    return (0.5 * (s_wdl[0] + g_wdl[0]), 0.5 * (s_wdl[1] + g_wdl[1]), 0.5 * (s_wdl[2] + g_wdl[2]))


def distillation_loss(
    logits: Tensor,
    value_logits: Tensor,
    *,
    target_probs: Tensor,
    teacher_logs: Tensor,
    value_targets: Tensor,
    legal_mask: Tensor,
    kl_anchor: float = 0.05,
    z_loss_coef: float = 1e-4,
    value_coef: float = 0.5,
) -> DistillLossBreakdown:
    valid = legal_mask.bool()
    student_logs = policy_log_probs(logits, valid)
    safe_logs = student_logs.masked_fill(~valid, 0.0)
    ce_loss = -(target_probs.detach() * safe_logs).sum(dim=-1).mean()
    kl_loss = reverse_kl(student_logs, teacher_logs, legal_mask=valid).mean()
    lse = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1)
    z_loss = lse.square().mean()
    val_loss = categorical_value_loss(value_logits, value_targets).mean()
    total = ce_loss + kl_anchor * kl_loss + z_loss_coef * z_loss + value_coef * val_loss
    return DistillLossBreakdown(
        total=total,
        ce_loss=float(ce_loss.detach().item()),
        kl_loss=float(kl_loss.detach().item()),
        z_loss=float(z_loss.detach().item()),
        value_loss=float(val_loss.detach().item()),
    )


def _normalize_priors(priors: Sequence[float], *, count: int) -> tuple[float, ...]:
    trimmed = [max(0.0, float(p)) for p in priors[:count]]
    total = sum(trimmed)
    if total <= 0.0 or len(trimmed) < count:
        return tuple([1.0 / count] * count)
    return tuple(p / total for p in trimmed)


def _maybe_record_step(
    obs: managym.Observation,
    res: SearchResult,
    *,
    seat: int,
    obs_space: ObservationSpec,
    cfg: DistillConfig,
    rng: random.Random,
) -> _PendingStep | None:
    n_act = len(obs.action_space.actions)
    if n_act < _MIN_MULTI_ACTIONS or n_act > obs_space.max_actions:
        return None
    if res.worlds_sampled > 0:
        probs = soft_q_targets(res.action_values, temperature=cfg.target_temperature)
        sv = sum(p * q for p, q in zip(probs, res.action_values, strict=True))
        return _PendingStep(seat, encode_observations([obs], obs_space), n_act, probs, sv, was_searched=True)
    if rng.random() < cfg.anchor_keep_prob:
        probs = _normalize_priors(res.policy_priors, count=n_act)
        return _PendingStep(seat, encode_observations([obs], obs_space), n_act, probs, None, was_searched=False)
    return None


def _play_search_collection_game(
    deal: Deal,
    *,
    seat0: SearchPlayer,
    seat1: SearchPlayer,
    obs_space: ObservationSpec,
    cfg: DistillConfig,
    rng: random.Random,
) -> list[DistillExample]:
    use_mem = seat0.needs_decision_memory or seat1.needs_decision_memory
    env = managym.Env(seed=deal.seed, skip_trivial=True, decision_memory=use_mem)
    pending: list[_PendingStep] = []
    winner: int | None = None
    try:
        obs, _ = env.reset(deal.game_setup(swapped=False))
        term = trunc = False
        steps = 0
        while not term and not trunc and steps < cfg.max_actions:
            seat = int(env.current_agent_index() or 0)
            action, res = (seat0 if seat == 0 else seat1).choose(env, obs)
            rec = _maybe_record_step(obs, res, seat=seat, obs_space=obs_space, cfg=cfg, rng=rng)
            if rec is not None:
                pending.append(rec)
            obs, _, term, trunc, _ = env.step(action)
            steps += 1
        winner = int(w) if term and (w := env.winner_index()) is not None else None
    except engine_error_types() as exc:
        _LOGGER.warning("distill collect game seed=%d aborted (%s): %s", deal.seed, type(exc).__name__, exc)
    return [
        DistillExample(
            encoded_obs=step.encoded_obs,
            num_actions=step.num_actions,
            target_probs=step.target_probs,
            wdl_target=wdl_target(
                step.search_value,
                outcome=0.5 if winner is None else (1.0 if winner == step.seat else 0.0),
            ),
            was_searched=step.was_searched,
        )
        for step in pending
    ]


def _load_belief_assets(cfg: DistillConfig, *, deals: Sequence[Deal]) -> tuple[FormatPrior, BeliefNet | None]:
    if cfg.belief_dir is None:
        return fit_arena_format_prior(format_id=cfg.format_id, decks_path=cfg.decks_path, deals=deals), None
    prior_path, net_path = cfg.belief_dir / "prior.pt", cfg.belief_dir / "belief_net.pt"
    prior = (
        load_format_prior(prior_path)
        if prior_path.is_file()
        else fit_arena_format_prior(format_id=cfg.format_id, decks_path=cfg.decks_path, deals=deals)
    )
    return prior, (load_belief_net(net_path) if net_path.is_file() else None)


def _log_collect_progress(done_games: int, *, total_games: int, examples: Sequence[DistillExample], t0: float) -> None:
    if done_games not in _FIRST_PROGRESS_STEPS and done_games % _PROGRESS_INTERVAL != 0 and done_games != total_games:
        return
    elapsed = max(1e-3, time.perf_counter() - t0)
    searched = sum(1 for ex in examples if ex.was_searched)
    rate_pm = 60.0 * done_games / elapsed
    eta_m = (total_games - done_games) / max(rate_pm, 1e-6)
    sys.stdout.write(
        f"[collect] {done_games}/{total_games} games | rows={len(examples)} "
        f"(searched={searched}, anchor={len(examples) - searched}) | "
        f"{rate_pm:.1f} games/min | eta={eta_m:.1f}m\n"
    )
    sys.stdout.flush()


def collect_search_dataset(
    teacher: PolicyNet,
    obs_space: ObservationSpec,
    *,
    deals: Sequence[Deal],
    prior: FormatPrior,
    belief_net: BeliefNet | None,
    cfg: DistillConfig,
) -> list[DistillExample]:
    search_cfg = SearchConfig(
        worlds=cfg.worlds,
        horizon_plies=cfg.horizon,
        prior_only=belief_net is None,
        confidence_skip_prob=cfg.confidence_skip_prob,
    )
    rng = random.Random(cfg.collect_seed + 7919)
    examples: list[DistillExample] = []
    t0 = time.perf_counter()
    with ExitStack() as stack:
        seat0 = stack.enter_context(
            SearchPlayer(
                teacher, obs_space, prior=prior, config=search_cfg, belief_net=belief_net, seed=cfg.collect_seed
            )
        )
        seat1 = stack.enter_context(
            SearchPlayer(
                teacher,
                obs_space,
                prior=prior,
                config=search_cfg,
                belief_net=belief_net,
                seed=cfg.collect_seed + _SEAT1_SEED_OFFSET,
            )
        )
        for idx, deal in enumerate(deals, start=1):
            examples.extend(
                _play_search_collection_game(deal, seat0=seat0, seat1=seat1, obs_space=obs_space, cfg=cfg, rng=rng)
            )
            _log_collect_progress(idx, total_games=len(deals), examples=examples, t0=t0)
    return examples


def _pad_row_vectors(
    vectors: Sequence[Sequence[float] | Tensor], *, width: int, fill: float, device: torch.device
) -> Tensor:
    out = torch.full((len(vectors), width), fill, dtype=torch.float32, device=device)
    for row_idx, vec in enumerate(vectors):
        if isinstance(vec, Tensor):
            length = min(int(vec.shape[0]), width)
            out[row_idx, :length] = vec[:length].to(device=device, dtype=torch.float32)
        else:
            length = min(len(vec), width)
            out[row_idx, :length] = torch.tensor(vec[:length], dtype=torch.float32, device=device)
    return out


def evaluate_dataset_stats(
    net: PolicyNet, examples: Sequence[DistillExample], *, batch_size: int = 64
) -> tuple[list[Tensor], SaturationStats]:
    if not examples:
        return [], SaturationStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    net.eval()
    per_row_logs: list[Tensor] = []
    ge_999 = ge_980 = top1_sum = ent_sum = lse_sq_sum = 0.0
    total_rows = 0
    step = max(1, batch_size)
    with PolicyScope(net) as scope, torch.no_grad():
        for start in range(0, len(examples), step):
            chunk = examples[start : start + step]
            prepared = scope.prepare(concat_observation_batches([ex.encoded_obs for ex in chunk]))
            logits, _ = net.forward_distribution(prepared)
            valid = prepared.legal.bool()
            logs = policy_log_probs(logits, valid)
            probs = logs.exp()
            top1 = probs.max(dim=-1).values
            ge_999 += float((top1 >= _SAT_999).float().sum().item())
            ge_980 += float((top1 >= _SAT_980).float().sum().item())
            top1_sum += float(top1.sum().item())
            ent_sum += float((-(probs * logs.masked_fill(~valid, 0.0)).sum(dim=-1)).sum().item())
            lse_sq_sum += float(torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1).square().sum().item())
            total_rows += len(chunk)
            logs_cpu = logs.detach().cpu()
            per_row_logs.extend(logs_cpu[i, : ex.num_actions].clone() for i, ex in enumerate(chunk))
    return per_row_logs, SaturationStats(
        total_rows,
        ge_999 / total_rows,
        ge_980 / total_rows,
        top1_sum / total_rows,
        ent_sum / total_rows,
        lse_sq_sum / total_rows,
    )


@contextmanager
def _epoch_catalog_cache(
    agent: PolicyNet, optimizer: torch.optim.Optimizer, *, max_grad_norm: float
) -> Generator[tuple[Tensor, Tensor]]:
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


def _distill_minibatch(
    student: PolicyNet,
    optimizer: torch.optim.Optimizer,
    *,
    chunk: Sequence[DistillExample],
    chunk_teacher_logs: Sequence[Tensor],
    catalog_pair: tuple[Tensor, Tensor],
    cfg: DistillConfig,
    device: torch.device,
) -> tuple[DistillLossBreakdown, float]:
    prepared = move_to_device(
        student.prepare(concat_observation_batches([ex.encoded_obs for ex in chunk]), include_programs=False),
        device,
    )
    logits, value_logits = student.forward_distribution(prepared)
    width = int(logits.shape[-1])
    breakdown = distillation_loss(
        logits,
        value_logits,
        target_probs=_pad_row_vectors([ex.target_probs for ex in chunk], width=width, fill=0.0, device=device),
        teacher_logs=_pad_row_vectors(chunk_teacher_logs, width=width, fill=-1e9, device=device),
        value_targets=torch.tensor([ex.wdl_target for ex in chunk], dtype=torch.float32, device=device),
        legal_mask=prepared.legal,
        kl_anchor=cfg.kl_anchor,
        z_loss_coef=cfg.z_loss_coef,
        value_coef=cfg.value_coef,
    )
    catalog_pair[0].grad = None
    optimizer.zero_grad(set_to_none=True)
    breakdown.total.backward()
    if catalog_pair[0].grad is not None:
        catalog_pair[1].add_(catalog_pair[0].grad)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm).item())
    optimizer.step()
    return breakdown, grad_norm


def _record_epoch_metrics(stats: DistillEpochStats, *, layout: RunLayout | None) -> None:
    if layout is not None:
        append_metric(
            layout,
            {
                "kind": "train",
                "update": stats.epoch,
                "rows": stats.rows,
                "total_loss": round(stats.total_loss, 5),
                "ce_loss": round(stats.ce_loss, 5),
                "kl_loss": round(stats.kl_loss, 5),
                "z_loss": round(stats.z_loss, 5),
                "value_loss": round(stats.value_loss, 5),
                "grad_norm": round(stats.grad_norm, 4),
                "top1_ge_999": round(stats.saturation.top1_ge_999, 4),
                "top1_ge_980": round(stats.saturation.top1_ge_980, 4),
                "mean_entropy": round(stats.saturation.mean_entropy, 4),
                "mean_lse_sq": round(stats.saturation.mean_lse_sq, 4),
                "elapsed_s": round(stats.elapsed_s, 2),
                "tps": round(stats.rows / max(stats.elapsed_s, 1e-6), 1),
            },
        )
    sys.stdout.write(
        f"[distill] epoch={stats.epoch} loss={stats.total_loss:.4f} ce={stats.ce_loss:.4f} "
        f"kl={stats.kl_loss:.4f} z={stats.z_loss:.3f} val={stats.value_loss:.4f} "
        f"sat999={stats.saturation.top1_ge_999:.3f} ent={stats.saturation.mean_entropy:.3f} ({stats.elapsed_s:.1f}s)\n"
    )
    sys.stdout.flush()


def distill_policy(
    student: PolicyNet,
    examples: Sequence[DistillExample],
    *,
    teacher_logs: Sequence[Tensor],
    cfg: DistillConfig,
    layout: RunLayout | None = None,
) -> list[DistillEpochStats]:
    if not examples:
        msg = "cannot distill on an empty example dataset"
        raise ValueError(msg)
    device = student.device
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng, order, batch_size = random.Random(cfg.seed), list(range(len(examples))), max(1, cfg.batch_size)
    history: list[DistillEpochStats] = []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        rng.shuffle(order)
        student.train()
        tot_s = ce_s = kl_s = z_s = val_s = gn_s = 0.0
        seen = steps = 0
        with _epoch_catalog_cache(student, optimizer, max_grad_norm=cfg.max_grad_norm) as cat_pair:
            for start in range(0, len(order), batch_size):
                idxs = order[start : start + batch_size]
                chunk = [examples[i] for i in idxs]
                bd, gn = _distill_minibatch(
                    student,
                    optimizer,
                    chunk=chunk,
                    chunk_teacher_logs=[teacher_logs[i] for i in idxs],
                    catalog_pair=cat_pair,
                    cfg=cfg,
                    device=device,
                )
                n_rows = len(chunk)
                tot_s += float(bd.total.detach().item()) * n_rows
                ce_s += bd.ce_loss * n_rows
                kl_s += bd.kl_loss * n_rows
                z_s += bd.z_loss * n_rows
                val_s += bd.value_loss * n_rows
                gn_s += gn
                seen += n_rows
                steps += 1
        _, sat = evaluate_dataset_stats(student, examples, batch_size=batch_size)
        row_denom = max(1, seen)
        stats = DistillEpochStats(
            epoch,
            len(examples),
            tot_s / row_denom,
            ce_s / row_denom,
            kl_s / row_denom,
            z_s / row_denom,
            val_s / row_denom,
            gn_s / max(1, steps),
            time.perf_counter() - t0,
            sat,
        )
        history.append(stats)
        _record_epoch_metrics(stats, layout=layout)
    return history


def _replay_eval_worker(
    args: tuple[PlayerSpec, PlayerSpec, list[tuple[int, Deal]], Path, str, int, int],
) -> list[PairedDealResult]:
    spec_a, spec_b, indexed, shard_path, opp_name, seed, max_actions = args
    torch.set_num_threads(1)
    results: list[PairedDealResult] = []
    with ExitStack() as stack:
        pa = stack.enter_context(open_player(spec_a, seed=seed, deterministic=True))
        pb = stack.enter_context(open_player(spec_b, seed=seed + 10_000, deterministic=True))
        for deal_idx, deal in indexed:
            score = play_match(
                pa, pb, deals=(deal,), games_path=shard_path, player_names=("agent", opp_name), max_actions=max_actions
            )
            results.append(
                PairedDealResult(
                    deal_idx,
                    score.wins,
                    score.losses,
                    score.draws,
                    round(score.mean_decisions * score.games),
                    round(score.mean_turns * score.games),
                )
            )
    return results


def _merge_jsonl_shards(shards: Sequence[Path], *, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as out:
        for shard in shards:
            if shard.is_file():
                out.write(shard.read_text(encoding="utf-8"))


def _evaluate_with_replays(
    ckpt_path: Path,
    opponent: PlayerSpec,
    *,
    deals: Sequence[Deal],
    games_path: Path,
    opponent_name: str,
    num_workers: int,
    seed: int,
    max_actions: int,
) -> PairedMatchScore:
    if not deals:
        return summarize_paired_deals(())
    workers = max(1, min(num_workers, len(deals)))
    shards: list[list[tuple[int, Deal]]] = [[] for _ in range(workers)]
    for idx, deal in enumerate(deals):
        shards[idx % workers].append((idx, deal))
    with tempfile.TemporaryDirectory(prefix="jace-distill-eval-") as tmp_dir:
        shard_paths = [Path(tmp_dir) / f"shard-{rank}.jsonl" for rank in range(workers)]
        tasks = [
            (ckpt_path, opponent, shard, shard_paths[rank], opponent_name, seed + rank * 1000, max_actions)
            for rank, shard in enumerate(shards)
            if shard
        ]
        if len(tasks) == 1:
            combined = _replay_eval_worker(tasks[0])
        else:
            with mp.get_context("spawn").Pool(len(tasks)) as pool:
                combined = [item for part in pool.map(_replay_eval_worker, tasks) for item in part]
        _merge_jsonl_shards(shard_paths, dest=games_path)
    combined.sort(key=lambda item: item.deal_index)
    return summarize_paired_deals(combined)


def _build_deal_sets(cfg: DistillConfig) -> tuple[list[Deal], list[Deal]]:
    if cfg.decks_path is not None:
        cat = load_human_deck_catalog(cfg.decks_path)
        c_deals = build_human_deals(cat, split="train", count=cfg.collect_games, seed=cfg.collect_seed)
        e_deals = (
            build_human_deals(cat, split="held_out", count=cfg.eval_deals, seed=cfg.seed) if cfg.eval_deals > 0 else []
        )
        return c_deals, e_deals
    decks = elemental_decks()
    c_deals = build_deals(decks, count=cfg.collect_games, seed=cfg.collect_seed, decklists="closed")
    e_deals = build_deals(decks, count=cfg.eval_deals, seed=cfg.seed, decklists="closed") if cfg.eval_deals > 0 else []
    return c_deals, e_deals


def _write_run_config(layout: RunLayout, cfg: DistillConfig, *, net: PolicyNet) -> None:
    raw = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    raw.update(
        {
            "kind": "exit_distill",
            "updates": cfg.epochs,
            "hidden_dim": net.policy_spec.hidden_dim,
            "attention_layers": net.policy_spec.attention_layers,
        }
    )
    layout.config_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_held_out_evals(
    ckpt_path: Path,
    *,
    cfg: DistillConfig,
    eval_deals: Sequence[Deal],
    layout: RunLayout,
    sat_before: SaturationStats,
    sat_after: SaturationStats,
    collected_rows: int,
    searched_rows: int,
) -> tuple[PairedMatchScore | None, PairedMatchScore | None]:
    eval_heur: PairedMatchScore | None = None
    eval_init: PairedMatchScore | None = None
    eval_row: dict[str, object] = {
        "kind": "eval",
        "update": cfg.epochs,
        "iteration": cfg.epochs,
        "collected_rows": collected_rows,
        "searched_rows": searched_rows,
        "saturation_999_before": round(sat_before.top1_ge_999, 4),
        "saturation_999_after": round(sat_after.top1_ge_999, 4),
        "saturation_980_before": round(sat_before.top1_ge_980, 4),
        "saturation_980_after": round(sat_after.top1_ge_980, 4),
        "mean_entropy_before": round(sat_before.mean_entropy, 4),
        "mean_entropy_after": round(sat_after.mean_entropy, 4),
        "mean_lse_sq_before": round(sat_before.mean_lse_sq, 4),
        "mean_lse_sq_after": round(sat_after.mean_lse_sq, 4),
    }
    if eval_deals:
        games_path = layout.eval_games_path(cfg.epochs)
        if games_path.exists():
            games_path.unlink()
        eval_heur = _evaluate_with_replays(
            ckpt_path,
            "heuristic",
            deals=eval_deals,
            games_path=games_path,
            opponent_name="heuristic",
            num_workers=cfg.eval_workers,
            seed=cfg.seed,
            max_actions=cfg.max_actions,
        )
        eval_row.update(paired_score_metrics(eval_heur, prefix="held_out_det"))
        eval_init = _evaluate_with_replays(
            ckpt_path,
            cfg.init_checkpoint,
            deals=eval_deals,
            games_path=games_path,
            opponent_name="init_checkpoint",
            num_workers=cfg.eval_workers,
            seed=cfg.seed + _EVAL_INIT_SEED_OFFSET,
            max_actions=cfg.max_actions,
        )
        eval_row.update(paired_score_metrics(eval_init, prefix="held_out_det_vs_init"))
        sys.stdout.write(
            f"[eval] vs heuristic: {eval_heur.win_rate:.1%} ({eval_heur.wins}-{eval_heur.losses}-{eval_heur.draws}) "
            f"| vs init: {eval_init.win_rate:.1%} ({eval_init.wins}-{eval_init.losses}-{eval_init.draws})\n"
        )
        sys.stdout.flush()
    append_metric(layout, eval_row)
    return eval_heur, eval_init


def run_distillation(cfg: DistillConfig) -> DistillSummary:
    layout = RunLayout.for_root(cfg.out_dir).ensure_dirs()
    device = torch.device(cfg.device)
    teacher, obs_space = load_policy(cfg.init_checkpoint, bucketed_shapes=True)
    teacher = teacher.to(device).eval()
    _write_run_config(layout, cfg, net=teacher)

    collect_deals, eval_deals = _build_deal_sets(cfg)
    prior, belief_net = _load_belief_assets(cfg, deals=collect_deals)
    examples = collect_search_dataset(
        teacher, obs_space, deals=collect_deals, prior=prior, belief_net=belief_net, cfg=cfg
    )
    searched_rows = sum(1 for ex in examples if ex.was_searched)

    teacher_logs, sat_before = evaluate_dataset_stats(teacher, examples, batch_size=cfg.batch_size)
    sys.stdout.write(
        f"[pre-distill] rows={sat_before.rows} top1>=0.999={sat_before.top1_ge_999:.3f} "
        f"ent={sat_before.mean_entropy:.3f} lse2={sat_before.mean_lse_sq:.3f}\n"
    )
    sys.stdout.flush()

    student = copy.deepcopy(teacher).to(device)
    epoch_history = distill_policy(student, examples, teacher_logs=teacher_logs, cfg=cfg, layout=layout)
    sat_after = epoch_history[-1].saturation if epoch_history else sat_before

    ckpt_path, spec_path = save_policy_checkpoint(
        copy.deepcopy(student).to("cpu").eval(),
        obs_space=obs_space,
        layout=layout,
        iteration=cfg.epochs,
        deterministic=True,
        extra={
            "method": "exit_distill",
            "init_checkpoint": str(cfg.init_checkpoint),
            "collect_games": cfg.collect_games,
            "worlds": cfg.worlds,
            "horizon": cfg.horizon,
            "epochs": cfg.epochs,
            "saturation_999_before": round(sat_before.top1_ge_999, 4),
            "saturation_999_after": round(sat_after.top1_ge_999, 4),
        },
    )
    eval_heur, eval_init = _run_held_out_evals(
        ckpt_path,
        cfg=cfg,
        eval_deals=eval_deals,
        layout=layout,
        sat_before=sat_before,
        sat_after=sat_after,
        collected_rows=len(examples),
        searched_rows=searched_rows,
    )
    return DistillSummary(
        checkpoint=str(ckpt_path),
        policy_spec=str(spec_path),
        collected_games=len(collect_deals),
        collected_rows=len(examples),
        searched_rows=searched_rows,
        anchor_rows=len(examples) - searched_rows,
        saturation_before={k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(sat_before).items()},
        saturation_after={k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(sat_after).items()},
        eval_vs_heuristic=None if eval_heur is None else asdict(eval_heur),
        eval_vs_init=None if eval_init is None else asdict(eval_init),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jace.train.distill",
        description="ExIt search-guided policy distillation with KL anchor and logit z-loss.",
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--decks-path", type=Path, default=None)
    parser.add_argument("--belief-dir", type=Path, default=None)
    parser.add_argument("--format", dest="format_id", default="FIN")
    parser.add_argument("--collect-games", type=int, default=600)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--confidence-skip-prob", type=float, default=0.98)
    parser.add_argument("--anchor-keep-prob", type=float, default=0.25)
    parser.add_argument("--target-temperature", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-anchor", type=float, default=0.05)
    parser.add_argument("--z-loss-coef", type=float, default=1e-4)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-deals", type=int, default=100)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--max-actions", type=int, default=1200)
    parser.add_argument("--collect-seed", type=int, default=1001)
    parser.add_argument("--seed", type=int, default=9901)
    parser.add_argument("--device", default=default_device_name())
    return parser


def _parse_config(argv: Sequence[str] | None = None) -> DistillConfig:
    ns = _build_parser().parse_args(list(argv) if argv is not None else None)
    opts = vars(ns)
    opts["horizon"] = ns.horizon if ns.horizon > 0 else None
    opts["confidence_skip_prob"] = ns.confidence_skip_prob if 0.0 < ns.confidence_skip_prob < 1.0 else None
    return DistillConfig(**opts)


def main(argv: Sequence[str] | None = None) -> int:
    summary = run_distillation(_parse_config(argv))
    sys.stdout.write(json.dumps(asdict(summary), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

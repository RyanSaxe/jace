"""Slim Jace-native complete-game rollout collector directly on `managym.VectorEnv`.

Replaces upstream `manabot` rollout collection, `UniformDecks`, and `GameErrorPolicy`
with a compact, strictly layered collector built on `managym.recording.RecordedVectorEnv`
and `jace.policy.PolicyNet`. Supports native multi-threaded Rust stepping, rotating
deck rosters, cross-balanced frozen-snapshot opponents, optional recurrent memory
providers (`RolloutMemoryProvider`), slot-level panic and capacity isolation, and
native `managym.ObservationBatch` gathering for zero-copy IPC.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, Self

import managym
import numpy as np
import torch
from managym.recording import RecordedVectorEnv
from torch.nn import functional

from jace.policy.model import PolicyNet, PolicyScope

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from managym.disclosure import DecklistDisclosure, DecklistSampling

    from jace.policy.spec import ObservationSpec
    from jace.rl.pool import PrecisionKind

__all__ = (
    "DeckSource",
    "GameErrorPolicy",
    "RolloutBatch",
    "RolloutCollector",
    "RolloutCollectorConfig",
    "RolloutMemoryProvider",
    "collect_snapshot_rollout",
    "concat_observation_batches",
)


class RolloutMemoryProvider(Protocol):
    def step_batch(
        self,
        obs_batch: managym.ObservationBatch,
        *,
        slot_keys: Sequence[tuple[int, int]],
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...

    def reset(self, env_row: int | None = None) -> None: ...


_LOGGER = logging.getLogger(__name__)
_CROSS_BALANCED_STRIDE = 4
_MIN_DISTINCT_DECKS = 2
_NEG_INF = -1e9


def concat_observation_batches(batches: Sequence[managym.ObservationBatch]) -> managym.ObservationBatch:
    if not batches:
        msg = "batches must contain at least one ObservationBatch"
        raise ValueError(msg)
    if len(batches) == 1:
        return batches[0]
    coords = [(batch, row) for batch in batches for row in range(batch.batch_size)]
    return batches[0].gather(coords)


@dataclass(frozen=True, slots=True)
class DeckSource:
    decks: tuple[managym.Deck, ...]
    decklists: DecklistSampling = "closed"
    sampling: Literal["uniform-distinct-v1", "uniform-independent-v1"] = "uniform-independent-v1"
    entry_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.decks:
            msg = "DeckSource requires at least one deck"
            raise ValueError(msg)
        if self.sampling == "uniform-distinct-v1" and (
            len(self.decks) < _MIN_DISTINCT_DECKS or len({deck.identity for deck in self.decks}) != len(self.decks)
        ):
            msg = "uniform-distinct-v1 requires at least two distinct decks"
            raise ValueError(msg)
        if self.entry_ids is not None and (
            len(self.entry_ids) != len(self.decks)
            or len(set(self.entry_ids)) != len(self.entry_ids)
            or any(not name.strip() for name in self.entry_ids)
        ):
            msg = "DeckSource entry_ids must be unique, non-empty, and aligned with decks"
            raise ValueError(msg)

    @property
    def digest(self) -> str:
        payload = {
            "decklists": self.decklists,
            "sampling": self.sampling,
            "decks": [deck.identity for deck in self.decks],
            "entry_ids": list(self.entry_ids) if self.entry_ids is not None else None,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def disclosure(self) -> DecklistDisclosure:
        return "open" if self.decklists == "open" else "closed"

    def players(self) -> list[managym.PlayerConfig]:
        configs = [deck.player() for deck in self.decks]
        if self.entry_ids is not None:
            for cfg, name in zip(configs, self.entry_ids, strict=True):
                cfg.name = name
        return configs

    def check(self) -> None:
        issues = managym.check_decks(list(self.decks))
        bad = [(idx, errs) for idx, errs in enumerate(issues) if errs]
        if bad:
            idx, errs = bad[0]
            msg = f"deck {idx} failed managym admission: {errs}"
            raise ValueError(msg)

    def representative_setup(self) -> managym.GameSetup:
        configs = self.players()
        second = configs[1] if len(configs) > 1 else configs[0]
        return managym.GameSetup([configs[0], second], decklists=self.disclosure())


@dataclass(frozen=True, slots=True)
class GameErrorPolicy:
    threshold: float = 0.05
    window: int = 200
    warmup: int = 100
    max_game_actions: int = 40_000
    recover_capacity: bool = True

    def __post_init__(self) -> None:
        if self.warmup > self.window:
            msg = f"game error warmup ({self.warmup}) must not exceed window ({self.window})"
            raise ValueError(msg)


class _GameErrorTracker:
    def __init__(self, policy: GameErrorPolicy, *, label: str) -> None:
        self._policy = policy
        self._label = label
        self._window: deque[bool] = deque(maxlen=policy.window)
        self.completed = 0
        self.failed = 0

    def record(self, *, failed: bool, seed: int = 0, outcome: str = "completed", error: str = "") -> None:
        if failed:
            self.failed += 1
            _LOGGER.warning("%s isolated %s (seed=%d): %s", self._label, outcome, seed, error)
        else:
            self.completed += 1
        self._window.append(failed)
        if len(self._window) >= self._policy.warmup:
            rate = sum(self._window) / len(self._window)
            if rate > self._policy.threshold:
                msg = (
                    f"{self._label} exceeded game error threshold "
                    f"({rate:.3f} > {self._policy.threshold:.3f} over {len(self._window)} games)"
                )
                raise RuntimeError(msg)


def _concat_optional_arrays(arrays: Sequence[np.ndarray | None], *, name: str) -> np.ndarray | None:
    present = [arr for arr in arrays if arr is not None]
    if not present:
        return None
    if len(present) != len(arrays):
        msg = f"cannot concatenate RolloutBatches with mixed presence of {name}"
        raise ValueError(msg)
    return np.concatenate(present, axis=0)


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    observations: managym.ObservationBatch
    actions: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    dones: np.ndarray
    outcome_probabilities: np.ndarray
    action_counts: np.ndarray
    behavior_log_probs: np.ndarray
    belief_hidden: np.ndarray | None = None
    expected_hand_vec: np.ndarray | None = None

    def behavior_log_prob_matrix(self, indexes: np.ndarray, *, width: int) -> np.ndarray:
        offsets = np.empty(len(self.action_counts) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(self.action_counts, out=offsets[1:])
        out = np.full((len(indexes), width), -np.inf, dtype=np.float32)
        for pos, row_idx in enumerate(indexes.tolist()):
            start = int(offsets[row_idx])
            count = int(self.action_counts[row_idx])
            out[pos, :count] = self.behavior_log_probs[start : start + count]
        return out

    @classmethod
    def concatenate(cls, parts: Sequence[RolloutBatch]) -> RolloutBatch:
        if not parts:
            msg = "cannot concatenate empty RolloutBatch sequence"
            raise ValueError(msg)
        if len(parts) == 1:
            return parts[0]
        return cls(
            observations=concat_observation_batches([part.observations for part in parts]),
            actions=np.concatenate([part.actions for part in parts], axis=0),
            rewards=np.concatenate([part.rewards for part in parts], axis=0),
            values=np.concatenate([part.values for part in parts], axis=0),
            dones=np.concatenate([part.dones for part in parts], axis=0),
            outcome_probabilities=np.concatenate([part.outcome_probabilities for part in parts], axis=0),
            action_counts=np.concatenate([part.action_counts for part in parts], axis=0),
            behavior_log_probs=np.concatenate([part.behavior_log_probs for part in parts], axis=0),
            belief_hidden=_concat_optional_arrays([part.belief_hidden for part in parts], name="belief_hidden"),
            expected_hand_vec=_concat_optional_arrays(
                [part.expected_hand_vec for part in parts], name="expected_hand_vec"
            ),
        )


@dataclass(frozen=True, slots=True)
class RolloutCollectorConfig:
    num_envs: int
    seed: int = 1
    collect_device: str = "cpu"
    precision: PrecisionKind = "float32"
    native_workers: Literal[1, 2, 4] = 1
    games_path: Path | None = None
    record_fraction: float = 0.0
    error_policy: GameErrorPolicy = GameErrorPolicy()
    label: str = "rollout collector"


@dataclass(slots=True)
class _StepRecord:
    coord: tuple[managym.ObservationBatch, int]
    action: int
    value: float
    outcome_probs: np.ndarray
    log_probs: np.ndarray
    reward: float = 0.0
    done: bool = False
    belief_hidden: np.ndarray | None = None
    expected_hand_vec: np.ndarray | None = None


def _autocast(precision: PrecisionKind, device: torch.device) -> AbstractContextManager[object]:
    if precision == "bf16" and device.type in ("cuda", "mps"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _gather_active_batch(
    all_rows: list[tuple[managym.ObservationBatch, int]], selected: list[int]
) -> managym.ObservationBatch:
    if len(selected) == len(all_rows):
        first_batch = all_rows[0][0]
        if all(b is first_batch and idx == pos for pos, (b, idx) in enumerate(all_rows)):
            return first_batch
    return all_rows[selected[0]][0].gather([all_rows[row] for row in selected])


@torch.no_grad()
def _sample_policy(
    scope: PolicyScope,
    obs_batch: managym.ObservationBatch,
    *,
    rng: torch.Generator,
    precision: PrecisionKind,
    belief_hidden: torch.Tensor | None = None,
    expected_hand_vec: torch.Tensor | None = None,
) -> tuple[list[int], list[float], np.ndarray, list[np.ndarray]]:
    prepared = scope.prepare(obs_batch, belief_hidden=belief_hidden, expected_hand_vec=expected_hand_vec)
    with _autocast(precision, scope.device):
        logits, wdl_logits = scope.net.forward_distribution(prepared)
    logits_f = logits.float()
    legal = prepared.legal.bool()
    masked = logits_f.masked_fill(~legal, _NEG_INF)
    log_probs = functional.log_softmax(masked, dim=-1)
    probs = log_probs.exp() * legal.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    chosen = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
    wdl_probs = wdl_logits.float().softmax(dim=-1)
    signed_v = wdl_probs[:, 2] - wdl_probs[:, 0]

    counts = legal.sum(dim=-1).cpu().tolist()
    log_probs_np = log_probs.cpu().numpy().astype(np.float32, copy=False)
    ragged_logs = [log_probs_np[row, : int(cnt)].copy() for row, cnt in enumerate(counts)]
    return (
        [int(a) for a in chosen.cpu().tolist()],
        [float(v) for v in signed_v.cpu().tolist()],
        wdl_probs.cpu().numpy().astype(np.float32, copy=False),
        ragged_logs,
    )


def _reset_memory(
    row: int | None,
    *providers: RolloutMemoryProvider | None,
) -> None:
    for provider in providers:
        if provider is not None:
            provider.reset(row)


def _seat_reward(winner: int | None, seat: int) -> float:
    if winner is None:
        return 0.0
    return 1.0 if winner == seat else -1.0


def _build_rollout_batch(streams: list[list[_StepRecord]]) -> RolloutBatch:
    flat = [rec for stream in streams for rec in stream]
    if not flat:
        msg = "rollout collection completed with zero valid learner transitions"
        raise RuntimeError(msg)
    coords = [rec.coord for rec in flat]
    obs_batch = coords[0][0].gather(coords)
    n_rows = len(flat)
    actions = np.fromiter((rec.action for rec in flat), dtype=np.int64, count=n_rows).reshape(n_rows, 1)
    rewards = np.fromiter((rec.reward for rec in flat), dtype=np.float32, count=n_rows).reshape(n_rows, 1)
    values = np.fromiter((rec.value for rec in flat), dtype=np.float32, count=n_rows).reshape(n_rows, 1)
    dones = np.fromiter((rec.done for rec in flat), dtype=np.bool_, count=n_rows).reshape(n_rows, 1)
    outcome_probs = np.stack([rec.outcome_probs for rec in flat], axis=0).reshape(n_rows, 1, 3)
    action_counts = np.fromiter((len(rec.log_probs) for rec in flat), dtype=np.int32, count=n_rows)
    behavior_log_probs = np.concatenate([rec.log_probs for rec in flat], axis=0).astype(np.float32, copy=False)
    belief_hidden = (
        np.stack([rec.belief_hidden for rec in flat if rec.belief_hidden is not None], axis=0).astype(
            np.float32, copy=False
        )
        if flat[0].belief_hidden is not None
        else None
    )
    expected_hand_vec = (
        np.stack([rec.expected_hand_vec for rec in flat if rec.expected_hand_vec is not None], axis=0).astype(
            np.float32, copy=False
        )
        if flat[0].expected_hand_vec is not None
        else None
    )
    return RolloutBatch(
        observations=obs_batch,
        actions=actions,
        rewards=rewards,
        values=values,
        dones=dones,
        outcome_probabilities=outcome_probs,
        action_counts=action_counts,
        behavior_log_probs=behavior_log_probs,
        belief_hidden=belief_hidden,
        expected_hand_vec=expected_hand_vec,
    )


def _cross_balanced_setups(
    hero: managym.PlayerConfig,
    villain: managym.PlayerConfig,
    *,
    num_envs: int,
    disclosure: DecklistDisclosure,
) -> tuple[list[managym.GameSetup], list[int]]:
    cross = num_envs % _CROSS_BALANCED_STRIDE == 0
    setups: list[managym.GameSetup] = []
    learner_seats: list[int] = []
    for row in range(num_envs):
        swapped = cross and ((row // 2) % 2 == 1)
        pair = [villain, hero] if swapped else [hero, villain]
        setups.append(managym.GameSetup(pair, decklists=disclosure))
        learner_seats.append(row % 2)
    return setups, learner_seats


class RolloutCollector:
    def __init__(
        self,
        obs_spec: ObservationSpec,
        cfg: RolloutCollectorConfig,
        *,
        deck_source: DeckSource | None = None,
        match_setups: Sequence[managym.GameSetup] | None = None,
        learner_seats: Sequence[int] | None = None,
    ) -> None:
        if (deck_source is None) == (match_setups is None):
            msg = "RolloutCollector requires exactly one of deck_source or match_setups"
            raise ValueError(msg)
        self._obs_spec = obs_spec
        self._cfg = cfg
        self._device = torch.device(cfg.collect_device)
        self._tracker = _GameErrorTracker(cfg.error_policy, label=cfg.label)
        self._rng = torch.Generator(device=self._device)
        self._rng.manual_seed(cfg.seed)
        self._state: dict[str, np.ndarray] = {
            "rewards": np.zeros(cfg.num_envs, dtype=np.float64),
            "terminated": np.zeros(cfg.num_envs, dtype=np.uint8),
            "truncated": np.zeros(cfg.num_envs, dtype=np.uint8),
        }
        self._env = RecordedVectorEnv(
            num_envs=cfg.num_envs,
            seed=cfg.seed,
            skip_trivial=True,
            threads=cfg.native_workers,
            games_path=cfg.games_path,
            record_fraction=cfg.record_fraction,
        )
        self._env.set_observation_layout(self._state, obs_spec.action_overflow, layout=obs_spec.layout)
        self._learner_seats: list[int] | None = None if learner_seats is None else list(learner_seats)
        if deck_source is not None:
            self._env.set_training_decks(deck_source.players(), deck_source.digest, deck_source.sampling)
            self._env.reset_all_into_buffers(deck_source.representative_setup())
        elif match_setups is not None:
            self._env.reset_each_into_buffers(list(match_setups))
        self._needs_refill: set[int] = set()
        self._closed = False

    def _refill_active(self, completed: list[bool], *, memory_provider: RolloutMemoryProvider | None = None) -> None:
        refill = [row for row in sorted(self._needs_refill) if not completed[row]]
        if not refill:
            return
        self._env.load_slots_into_buffers([managym.SlotLoad.fresh(row) for row in refill])
        self._needs_refill.difference_update(refill)
        if memory_provider is not None:
            for row in refill:
                memory_provider.reset(row)

    def _route_actions(
        self,
        active_rows: list[int],
        *,
        all_rows: list[tuple[managym.ObservationBatch, int]],
        acting: list[int],
        learner_scope: PolicyScope,
        opponent_scope: PolicyScope | None,
        current_game: list[list[list[_StepRecord]]],
        memory_provider: RolloutMemoryProvider | None = None,
        opponent_memory_provider: RolloutMemoryProvider | None = None,
    ) -> list[int]:
        actions = [0] * self._cfg.num_envs
        if opponent_scope is None or self._learner_seats is None:
            learner_rows = active_rows
            opp_rows: list[int] = []
        else:
            learner_rows = [row for row in active_rows if acting[row] == self._learner_seats[row]]
            opp_rows = [row for row in active_rows if acting[row] != self._learner_seats[row]]
        if learner_rows:
            obs_batch = _gather_active_batch(all_rows, learner_rows)
            h_t, eh_t = (
                memory_provider.step_batch(
                    obs_batch,
                    slot_keys=[(row, acting[row]) for row in learner_rows],
                    device=learner_scope.device,
                )
                if memory_provider is not None
                else (None, None)
            )
            acts, vals, wdls, logs = _sample_policy(
                learner_scope,
                obs_batch,
                rng=self._rng,
                precision=self._cfg.precision,
                belief_hidden=h_t,
                expected_hand_vec=eh_t,
            )
            h_np = None if h_t is None else h_t.detach().cpu().numpy().astype(np.float32, copy=False)
            eh_np = None if eh_t is None else eh_t.detach().cpu().numpy().astype(np.float32, copy=False)
            for idx, row in enumerate(learner_rows):
                actions[row] = acts[idx]
                seat = acting[row]
                current_game[row][seat].append(
                    _StepRecord(
                        all_rows[row],
                        acts[idx],
                        vals[idx],
                        wdls[idx],
                        logs[idx],
                        belief_hidden=None if h_np is None else h_np[idx].copy(),
                        expected_hand_vec=None if eh_np is None else eh_np[idx].copy(),
                    )
                )
        if opp_rows and opponent_scope is not None:
            opp_batch = _gather_active_batch(all_rows, opp_rows)
            opp_mem = (
                opponent_memory_provider
                if opponent_memory_provider is not None
                else (memory_provider if opponent_scope.net.policy_spec.memory_mode != "none" else None)
            )
            opp_h, opp_eh = (
                opp_mem.step_batch(
                    opp_batch,
                    slot_keys=[(row, acting[row]) for row in opp_rows],
                    device=opponent_scope.device,
                )
                if opp_mem is not None
                else (None, None)
            )
            opp_acts, _, _, _ = _sample_policy(
                opponent_scope,
                opp_batch,
                rng=self._rng,
                precision=self._cfg.precision,
                belief_hidden=opp_h,
                expected_hand_vec=opp_eh,
            )
            for idx, row in enumerate(opp_rows):
                actions[row] = opp_acts[idx]
        return actions

    def _settle_active(
        self,
        active_rows: list[int],
        *,
        seeds: list[int],
        game_steps: list[int],
        game_decisions: list[int],
        current_game: list[list[list[_StepRecord]]],
        committed: list[list[_StepRecord]],
        completed: list[bool],
        steps_per_env: int,
        memory_provider: RolloutMemoryProvider | None = None,
        opponent_memory_provider: RolloutMemoryProvider | None = None,
    ) -> None:
        infos = self._env.get_last_info()
        terminated = self._state["terminated"]
        truncated = self._state["truncated"]
        max_acts = self._cfg.error_policy.max_game_actions
        for row in active_rows:
            game_steps[row] += 1
            info = infos[row] if row < len(infos) else {}
            err_kind = _failure_outcome(info, truncated=bool(truncated[row]), steps=game_steps[row], max_acts=max_acts)
            if err_kind is not None:
                current_game[row][0].clear()
                current_game[row][1].clear()
                game_steps[row] = 0
                self._needs_refill.add(row)
                _reset_memory(row, memory_provider, opponent_memory_provider)
                self._tracker.record(
                    failed=True,
                    seed=seeds[row],
                    outcome=err_kind,
                    error=str(info.get("game_error", err_kind)),
                )
            elif terminated[row]:
                raw_winner = info.get("winner_index")
                winner = int(raw_winner) if raw_winner is not None else None
                for seat in (0, 1):
                    seat_rows = current_game[row][seat]
                    if seat_rows:
                        seat_rows[-1].reward = _seat_reward(winner, seat)
                        seat_rows[-1].done = True
                        committed[2 * row + seat].extend(seat_rows)
                        seat_rows.clear()
                game_decisions[row] += game_steps[row]
                game_steps[row] = 0
                self._needs_refill.add(row)
                _reset_memory(row, memory_provider, opponent_memory_provider)
                self._tracker.record(failed=False)
                completed[row] = game_decisions[row] >= steps_per_env

    def _active_rows(self, completed: list[bool], acting: list[int]) -> list[int]:
        active_rows: list[int] = []
        for row, done in enumerate(completed):
            if done:
                continue
            if acting[row] < 0:
                self._needs_refill.add(row)
            else:
                active_rows.append(row)
        return active_rows

    def collect(
        self,
        agent: PolicyNet,
        *,
        steps_per_env: int,
        opponent: PolicyNet | None = None,
        memory_provider: RolloutMemoryProvider | None = None,
        opponent_memory_provider: RolloutMemoryProvider | None = None,
    ) -> RolloutBatch:
        if self._closed:
            msg = "RolloutCollector is closed"
            raise RuntimeError(msg)
        if memory_provider is not None:
            memory_provider.reset()
        if opponent_memory_provider is not None:
            opponent_memory_provider.reset()
        n_envs = self._cfg.num_envs
        completed = [False] * n_envs
        game_steps = [0] * n_envs
        game_decisions = [0] * n_envs
        current_game: list[list[list[_StepRecord]]] = [[[], []] for _ in range(n_envs)]
        committed: list[list[_StepRecord]] = [[] for _ in range(2 * n_envs)]
        agent.to(self._device).eval()
        with PolicyScope(agent) as learner_scope:
            opp_ctx: AbstractContextManager[PolicyScope | None] = (
                PolicyScope(opponent.to(self._device).eval()) if opponent is not None else nullcontext(None)
            )
            with opp_ctx as opp_scope:
                while not all(completed):
                    self._refill_active(completed, memory_provider=memory_provider)
                    all_rows = list(self._env.observation_rows())
                    acting = [int(a) for a in self._env.current_agent_indices()]
                    active_rows = self._active_rows(completed, acting)
                    if not active_rows:
                        continue
                    active_mask = [row in active_rows for row in range(n_envs)]
                    seeds = [int(s) for s in self._env.current_game_seeds()]
                    actions = self._route_actions(
                        active_rows,
                        all_rows=all_rows,
                        acting=acting,
                        learner_scope=learner_scope,
                        opponent_scope=opp_scope,
                        current_game=current_game,
                        memory_provider=memory_provider,
                        opponent_memory_provider=opponent_memory_provider,
                    )
                    self._env.step_isolated_into_buffers(actions, active_mask, self._cfg.error_policy.recover_capacity)
                    self._settle_active(
                        active_rows,
                        seeds=seeds,
                        game_steps=game_steps,
                        game_decisions=game_decisions,
                        current_game=current_game,
                        committed=committed,
                        completed=completed,
                        steps_per_env=steps_per_env,
                        memory_provider=memory_provider,
                        opponent_memory_provider=opponent_memory_provider,
                    )
        return _build_rollout_batch(committed)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._env.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()


def _failure_outcome(info: dict[str, object], *, truncated: bool, steps: int, max_acts: int) -> str | None:
    if "game_error" in info:
        return "resource_limit" if info.get("game_error_kind") == "resource_limit" else "engine_error"
    if truncated:
        return "truncated"
    if steps >= max_acts:
        return "action_limit"
    return None


def collect_snapshot_rollout(
    agent: PolicyNet,
    opponent: PolicyNet,
    *,
    obs_spec: ObservationSpec,
    deck_source: DeckSource,
    cfg: RolloutCollectorConfig,
    steps_per_env: int,
    rng: np.random.Generator,
    memory_provider: RolloutMemoryProvider | None = None,
    opponent_memory_provider: RolloutMemoryProvider | None = None,
) -> RolloutBatch:
    players = deck_source.players()
    hero = players[int(rng.integers(0, len(players)))]
    villain = players[int(rng.integers(0, len(players)))]
    setups, learner_seats = _cross_balanced_setups(
        hero, villain, num_envs=cfg.num_envs, disclosure=deck_source.disclosure()
    )
    with RolloutCollector(obs_spec, cfg, match_setups=setups, learner_seats=learner_seats) as collector:
        return collector.collect(
            agent,
            steps_per_env=steps_per_env,
            opponent=opponent,
            memory_provider=memory_provider,
            opponent_memory_provider=opponent_memory_provider,
        )

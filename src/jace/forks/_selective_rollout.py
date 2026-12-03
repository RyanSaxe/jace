"""Lockstep selective multi-ply splitting rollouts under a per-(world, root_action) leaf cap.

Steps every active leaf across all worlds and root actions in one batched `PolicyNet` forward pass
per ply. During the first `split_plies` plies, leaves with multiple filter-surviving actions split
up to `max_leaves` per `(world, root_action)` via exact snapshot restores while single-action or
cap-exhausted leaves fast-forward in place with zero cloning. Surviving leaves then roll straight
ahead using argmax policy actions to `limit` and back up through recorded `SplitNode` trees.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import managym

from jace.forks._search_select import (
    ActionFilterKind,
    SelectiveBackupKind,
    SplitNode,
    backup_selective_tree,
    filter_actions,
)
from jace.forks.batch import (
    batched_eval,
    engine_error_types,
    hero_win_prob,
    safe_step,
    terminal_score,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from jace.policy import ObservationSpec, PolicyScope

__all__ = (
    "SearchBranch",
    "SelectiveBranchInput",
    "SelectiveLeaf",
    "SelectiveRolloutOps",
    "SelectiveRolloutSettings",
    "run_flat_rollouts",
    "run_selective_rollouts",
    "run_selective_trees",
    "spawn_search_branches",
)

_WORLD_STRIDE = 9973
_BRANCH_MULT = 1_000_003


@dataclass(slots=True)
class SearchBranch:
    world_idx: int
    action_idx: int
    hero_idx: int
    env: managym.Env
    obs: managym.Observation | None
    rng: random.Random
    done: bool = False
    failed: bool = False
    steps: int = 0
    leaf_value: float | None = None


def _safe_restore_reseed(snap: managym.GameSnapshot, *, reseed: int) -> managym.Env | None:
    try:
        return snap.restore(managym.RestoreOptions.exact(reseed=reseed))
    except engine_error_types():
        return None


def spawn_search_branches(
    worlds: Sequence[managym.Env],
    *,
    action_indices: Sequence[int],
    hero_idx: int,
    seed: int,
    world_offset: int = 0,
) -> list[SearchBranch]:
    branches: list[SearchBranch] = []
    for w_idx, world_env in enumerate(worlds):
        pseed = seed * _BRANCH_MULT + (world_offset + w_idx) * _WORLD_STRIDE
        snap = world_env.snapshot()
        for a_idx in action_indices:
            b_env = _safe_restore_reseed(snap, reseed=pseed)
            if b_env is not None:
                nobs, done, failed = safe_step(b_env, a_idx)
                br = SearchBranch(
                    world_offset + w_idx, a_idx, hero_idx, b_env, nobs, random.Random(pseed), done, failed, 1
                )
            else:
                br = SearchBranch(
                    world_offset + w_idx,
                    a_idx,
                    hero_idx,
                    world_env,
                    None,
                    random.Random(pseed),
                    done=True,
                    failed=True,
                )
            branches.append(br)
    return branches


def run_flat_rollouts(
    branches: Sequence[SearchBranch],
    *,
    limit: int,
    scope: PolicyScope,
    obs_space: ObservationSpec,
) -> list[tuple[int, float]]:
    for _ in range(limit + 1):
        active = [b for b in branches if not b.done and b.obs is not None]
        if not active:
            break
        probs_b, vals_b, _ = batched_eval(scope, obs_space=obs_space, observations=[b.obs for b in active if b.obs])
        for b, probs, val in zip(active, probs_b, vals_b, strict=True):
            if not probs:
                b.done, b.failed = True, True
            elif b.steps >= limit:
                b.leaf_value = hero_win_prob(b.env, hero_idx=b.hero_idx, active_value=val)
                b.done = True
            else:
                b.obs, b.done, b.failed = safe_step(b.env, b.rng.choices(range(len(probs)), weights=probs, k=1)[0])
                b.steps += 1
    return [
        (b.action_idx, terminal_score(b.env, hero_idx=b.hero_idx, leaf_value=b.leaf_value))
        for b in branches
        if not b.failed
    ]


@dataclass(frozen=True, slots=True)
class SelectiveRolloutSettings:
    limit: int
    split_plies: int
    max_leaves: int
    split_filter: ActionFilterKind
    split_param: float
    backup: SelectiveBackupKind


@dataclass(frozen=True, slots=True)
class SelectiveBranchInput[EnvT, ObsT]:
    world_idx: int
    action_idx: int
    hero_idx: int
    env: EnvT
    obs: ObsT | None
    done: bool
    failed: bool
    steps: int
    leaf_value: float | None = None


@dataclass(slots=True)
class SelectiveLeaf[EnvT, ObsT]:
    tree_idx: int
    node_id: int
    hero_idx: int
    env: EnvT
    obs: ObsT | None
    done: bool = False
    failed: bool = False
    steps: int = 1
    leaf_value: float | None = None


@dataclass(slots=True)
class _SplitTree:
    world_idx: int
    action_idx: int
    nodes: dict[int, SplitNode] = field(default_factory=dict)
    leaf_count: int = 1
    next_node_id: int = 1


@dataclass(frozen=True, slots=True)
class SelectiveRolloutOps[EnvT, ObsT]:
    eval_batch: Callable[[Sequence[ObsT]], tuple[list[tuple[float, ...]], list[float]]]
    clone_many: Callable[[EnvT, int], list[EnvT | None] | None]
    step_env: Callable[[EnvT, int], tuple[ObsT | None, bool, bool]]
    horizon_value: Callable[[EnvT, int, float], float]
    terminal_value: Callable[[EnvT, int, float | None], float]
    is_hero_turn: Callable[[ObsT, int], bool]


def _clone_exact_many(env: managym.Env, count: int) -> list[managym.Env | None] | None:
    try:
        snap = env.snapshot()
    except engine_error_types():
        return None
    clones: list[managym.Env | None] = []
    for _ in range(count):
        try:
            clones.append(snap.restore(managym.RestoreOptions.exact()))
        except engine_error_types():
            clones.append(None)
    return clones


def _step_in_place[EnvT, ObsT](
    leaf: SelectiveLeaf[EnvT, ObsT],
    action: int,
    *,
    ops: SelectiveRolloutOps[EnvT, ObsT],
) -> None:
    leaf.obs, leaf.done, leaf.failed = ops.step_env(leaf.env, action)
    leaf.steps += 1


def _spawn_split_children[EnvT, ObsT](
    leaf: SelectiveLeaf[EnvT, ObsT],
    tree: _SplitTree,
    *,
    kept: tuple[int, ...],
    probs: Sequence[float],
    acting_is_hero: bool,
    ops: SelectiveRolloutOps[EnvT, ObsT],
) -> list[SelectiveLeaf[EnvT, ObsT]]:
    clones = ops.clone_many(leaf.env, len(kept) - 1)
    if clones is None:
        _step_in_place(leaf, max(kept, key=probs.__getitem__), ops=ops)
        return []
    child_ids = tuple(range(tree.next_node_id, tree.next_node_id + len(kept)))
    tree.next_node_id += len(kept)
    tree.leaf_count += len(kept) - 1
    tree.nodes[leaf.node_id] = SplitNode(
        acting_is_hero=acting_is_hero,
        child_probs=tuple(float(probs[a]) for a in kept),
        child_ids=child_ids,
    )
    next_steps = leaf.steps + 1
    spawned: list[SelectiveLeaf[EnvT, ObsT]] = []
    for action, child_id, child_env in zip(kept[1:], child_ids[1:], clones, strict=True):
        if child_env is None:
            spawned.append(
                SelectiveLeaf(
                    leaf.tree_idx,
                    child_id,
                    leaf.hero_idx,
                    leaf.env,
                    None,
                    done=True,
                    failed=True,
                    steps=next_steps,
                )
            )
        else:
            c_obs, c_done, c_failed = ops.step_env(child_env, action)
            spawned.append(
                SelectiveLeaf(leaf.tree_idx, child_id, leaf.hero_idx, child_env, c_obs, c_done, c_failed, next_steps)
            )
    leaf.node_id = child_ids[0]
    _step_in_place(leaf, kept[0], ops=ops)
    return spawned


def _advance_leaf[EnvT, ObsT](
    leaf: SelectiveLeaf[EnvT, ObsT],
    tree: _SplitTree,
    *,
    probs: Sequence[float],
    val: float,
    allow_split: bool,
    settings: SelectiveRolloutSettings,
    ops: SelectiveRolloutOps[EnvT, ObsT],
) -> list[SelectiveLeaf[EnvT, ObsT]]:
    if not probs:
        leaf.done, leaf.failed = True, True
        return []
    if leaf.steps >= settings.limit:
        leaf.leaf_value = ops.horizon_value(leaf.env, leaf.hero_idx, val)
        leaf.done = True
        return []
    rem = settings.max_leaves - tree.leaf_count
    if allow_split and rem > 0 and leaf.obs is not None:
        kept = filter_actions(probs, kind=settings.split_filter, param=settings.split_param, max_actions=rem + 1)
        if len(kept) > 1:
            hero_turn = ops.is_hero_turn(leaf.obs, leaf.hero_idx)
            return _spawn_split_children(leaf, tree, kept=kept, probs=probs, acting_is_hero=hero_turn, ops=ops)
        _step_in_place(leaf, kept[0], ops=ops)
        return []
    _step_in_place(leaf, max(range(len(probs)), key=probs.__getitem__), ops=ops)
    return []


def run_selective_trees[EnvT, ObsT](
    branches: Sequence[SelectiveBranchInput[EnvT, ObsT]],
    *,
    settings: SelectiveRolloutSettings,
    ops: SelectiveRolloutOps[EnvT, ObsT],
) -> list[tuple[int, float | None]]:
    trees = [_SplitTree(b.world_idx, b.action_idx) for b in branches]
    leaves = [
        SelectiveLeaf(idx, 0, b.hero_idx, b.env, b.obs, b.done, b.failed, b.steps, b.leaf_value)
        for idx, b in enumerate(branches)
    ]
    for ply in range(settings.limit + 1):
        active = [leaf for leaf in leaves if not leaf.done and leaf.obs is not None]
        if not active:
            break
        probs_batch, vals_batch = ops.eval_batch([leaf.obs for leaf in active if leaf.obs is not None])
        allow_split = ply < settings.split_plies
        spawned: list[SelectiveLeaf[EnvT, ObsT]] = []
        for leaf, probs, val in zip(active, probs_batch, vals_batch, strict=True):
            spawned.extend(
                _advance_leaf(
                    leaf,
                    trees[leaf.tree_idx],
                    probs=probs,
                    val=val,
                    allow_split=allow_split,
                    settings=settings,
                    ops=ops,
                )
            )
        leaves.extend(spawned)

    per_tree_leaves: list[dict[int, float | None]] = [{} for _ in trees]
    for leaf in leaves:
        per_tree_leaves[leaf.tree_idx][leaf.node_id] = (
            None if leaf.failed else ops.terminal_value(leaf.env, leaf.hero_idx, leaf.leaf_value)
        )
    return [
        (tree.action_idx, backup_selective_tree(tree.nodes, leaf_vals, root_id=0, backup=settings.backup))
        for tree, leaf_vals in zip(trees, per_tree_leaves, strict=True)
    ]


def run_selective_rollouts(
    branches: Sequence[SelectiveBranchInput[managym.Env, managym.Observation]],
    *,
    scope: PolicyScope,
    obs_space: ObservationSpec,
    settings: SelectiveRolloutSettings,
) -> list[tuple[int, float | None]]:
    def _eval(observations: Sequence[managym.Observation]) -> tuple[list[tuple[float, ...]], list[float]]:
        probs_b, vals_b, _ = batched_eval(scope, obs_space=obs_space, observations=observations)
        return probs_b, vals_b

    ops: SelectiveRolloutOps[managym.Env, managym.Observation] = SelectiveRolloutOps(
        eval_batch=_eval,
        clone_many=_clone_exact_many,
        step_env=safe_step,
        horizon_value=lambda env, hero_idx, val: hero_win_prob(env, hero_idx=hero_idx, active_value=val),
        terminal_value=lambda env, hero_idx, leaf_val: terminal_score(env, hero_idx=hero_idx, leaf_value=leaf_val),
        is_hero_turn=lambda obs, hero_idx: int(obs.agent.player_index) == hero_idx,
    )
    return run_selective_trees(branches, settings=settings, ops=ops)

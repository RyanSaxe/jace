"""Batched 2-to-4 ply tactical combat/stack tree search over determinized worlds.

Expands the top-`M` actions by policy prior at each decision node across `K`
sampled opponent worlds, auto-advances single-action forced passes without
consuming a branching ply, optionally extends depth when combat or the stack is
active, evaluates all non-terminal leaves either directly in one batched forward
pass (`leaf_horizon=0`) or via batched lockstep policy rollouts of up to
`leaf_horizon` plies followed by a single batched WDL value-head pass, and backs
up exact minimax or policy-weighted opponent expectation values to the root.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, Self

import managym
from managym.enums import ActionSpaceEnum, PhaseEnum

from jace.forks.batch import engine_error_types

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = (
    "TacticalTreeConfig",
    "TreeBackupMode",
    "TreeEnv",
    "TreeNode",
    "TreeObs",
    "backup_tree_value",
    "evaluate_tactical_tree_worlds",
    "is_tactical_state",
    "top_action_indices",
)

type TreeBackupMode = Literal["minimax", "expected"]

_WORLD_STRIDE = 9973
_BRANCH_MULT = 1_000_003
_DEPTH_STRIDE = 1009
_NODE_STRIDE = 31
_MIN_BRANCH_ACTIONS = 2
_TACTICAL_ACTION_SPACES = frozenset(
    int(action_type)
    for action_type in (
        ActionSpaceEnum.DECLARE_ATTACKER,
        ActionSpaceEnum.DECLARE_BLOCKER,
        ActionSpaceEnum.CHOOSE_TARGET,
    )
)


class _TreeTurn(Protocol):
    @property
    def phase(self) -> int: ...


class _TreeActionSpace(Protocol):
    @property
    def action_space_type(self) -> int: ...
    @property
    def actions(self) -> Sequence[object]: ...


class _TreeAgent(Protocol):
    @property
    def player_index(self) -> int: ...


class TreeObs(Protocol):
    @property
    def turn(self) -> _TreeTurn: ...
    @property
    def action_space(self) -> _TreeActionSpace: ...
    @property
    def agent(self) -> _TreeAgent: ...
    @property
    def stack_objects(self) -> Sequence[object]: ...


class _TreeSnapshot[E](Protocol):
    def restore(self, options: managym.RestoreOptions) -> E: ...


class TreeEnv[O: TreeObs](Protocol):
    def snapshot(self) -> _TreeSnapshot[Self]: ...
    def step(self, action: int) -> tuple[O, float, bool, bool, dict[str, object]]: ...
    def is_game_over(self) -> bool: ...
    def winner_index(self) -> int | None: ...
    def current_agent_index(self) -> int | None: ...


@dataclass(frozen=True, slots=True)
class TacticalTreeConfig:
    branch_width: int = 4
    max_plies: int = 2
    tactical_max_plies: int | None = None
    opp_backup: TreeBackupMode = "minimax"
    max_forced_steps: int = 64
    leaf_horizon: int = 0

    def __post_init__(self) -> None:
        if self.leaf_horizon < 0:
            msg = f"leaf_horizon must be >= 0, got {self.leaf_horizon}"
            raise ValueError(msg)

    def effective_tactical_plies(self) -> int:
        if self.tactical_max_plies is None:
            return self.max_plies
        return max(self.max_plies, self.tactical_max_plies)


@dataclass(slots=True)
class _LeafRollout[O: TreeObs]:
    leaf: TreeNode[O]
    env: TreeEnv[O]
    obs: O
    rng: random.Random


@dataclass(slots=True)
class TreeNode[O: TreeObs]:
    world_idx: int
    root_action: int
    prior: float
    depth: int
    env: TreeEnv[O] | None
    obs: O | None
    done: bool = False
    failed: bool = False
    actor_seat: int | None = None
    value: float | None = None
    children: list[TreeNode[O]] = field(default_factory=list)


def is_tactical_state(obs: TreeObs) -> bool:
    if bool(obs.stack_objects):
        return True
    if int(obs.turn.phase) == int(PhaseEnum.COMBAT):
        return True
    return int(obs.action_space.action_space_type) in _TACTICAL_ACTION_SPACES


def top_action_indices(priors: Sequence[float], *, branch_width: int) -> list[int]:
    limit = min(len(priors), max(1, branch_width))
    return sorted(range(len(priors)), key=lambda idx: (-priors[idx], idx))[:limit]


def _hero_win_prob(actor_seat: int | None, *, hero_seat: int, active_value: float) -> float:
    signed = active_value if actor_seat is None or actor_seat == hero_seat else -active_value
    return float(min(1.0, max(0.0, 0.5 * (signed + 1.0))))


def _terminal_score[O: TreeObs](env: TreeEnv[O], *, hero_seat: int) -> float:
    winner = env.winner_index()
    if winner is None:
        return 0.5
    return 1.0 if int(winner) == hero_seat else 0.0


def _safe_restore_reseed[E](snap: _TreeSnapshot[E], *, reseed: int) -> E | None:
    try:
        return snap.restore(managym.RestoreOptions.exact(reseed=reseed))
    except engine_error_types():
        return None


def _safe_tree_step[O: TreeObs](env: TreeEnv[O], action: int) -> tuple[O | None, bool, bool]:
    try:
        obs, _, terminated, truncated, _ = env.step(action)
    except engine_error_types():
        return None, True, True
    return obs, bool(terminated or truncated or env.is_game_over()), False


def _step_and_advance_forced[O: TreeObs](
    env: TreeEnv[O],
    action: int,
    *,
    max_forced_steps: int,
) -> tuple[O | None, bool, bool]:
    obs, done, failed = _safe_tree_step(env, action)
    forced = 0
    while (
        not done and not failed and obs is not None and len(obs.action_space.actions) == 1 and forced < max_forced_steps
    ):
        obs, done, failed = _safe_tree_step(env, 0)
        forced += 1
    if not done and not failed and obs is not None and len(obs.action_space.actions) == 0:
        done = True
    return obs, done, failed


def _actor_seat[O: TreeObs](env: TreeEnv[O], obs: O) -> int:
    seat = env.current_agent_index()
    return int(seat) if seat is not None else int(obs.agent.player_index)


def _build_child_node[O: TreeObs](
    snap: _TreeSnapshot[TreeEnv[O]],
    action: int,
    *,
    world_idx: int,
    root_action: int,
    prior: float,
    depth: int,
    hero_seat: int,
    reseed: int,
    max_forced_steps: int,
) -> TreeNode[O]:
    b_env = _safe_restore_reseed(snap, reseed=reseed)
    if b_env is None:
        return TreeNode(world_idx, root_action, prior, depth, None, None, done=True, failed=True)
    obs, done, failed = _step_and_advance_forced(b_env, action, max_forced_steps=max_forced_steps)
    if failed:
        return TreeNode(world_idx, root_action, prior, depth, None, None, done=True, failed=True)
    if done or obs is None:
        score = _terminal_score(b_env, hero_seat=hero_seat)
        return TreeNode(world_idx, root_action, prior, depth, None, None, done=True, value=score)
    return TreeNode(
        world_idx,
        root_action,
        prior,
        depth,
        b_env,
        obs,
        actor_seat=_actor_seat(b_env, obs),
    )


def _spawn_root_nodes[O: TreeObs](
    worlds: Sequence[TreeEnv[O]],
    *,
    root_actions: Sequence[int],
    priors: Sequence[float],
    hero_seat: int,
    seed: int,
    world_offset: int,
    max_forced_steps: int,
) -> list[TreeNode[O]]:
    nodes: list[TreeNode[O]] = []
    for w_idx, world_env in enumerate(worlds):
        global_world = world_offset + w_idx
        pseed = seed * _BRANCH_MULT + global_world * _WORLD_STRIDE
        snap = world_env.snapshot()
        nodes.extend(
            _build_child_node(
                snap,
                a_idx,
                world_idx=global_world,
                root_action=a_idx,
                prior=float(priors[a_idx]),
                depth=1,
                hero_seat=hero_seat,
                reseed=pseed,
                max_forced_steps=max_forced_steps,
            )
            for a_idx in root_actions
        )
    return nodes


def _should_expand[O: TreeObs](node: TreeNode[O], *, base_max_plies: int, tactical_max_plies: int) -> bool:
    if node.done or node.failed or node.obs is None or node.env is None:
        return False
    if len(node.obs.action_space.actions) < _MIN_BRANCH_ACTIONS:
        return False
    if node.depth < base_max_plies:
        return True
    return node.depth < tactical_max_plies and is_tactical_state(node.obs)


def _split_frontier[O: TreeObs](
    frontier: Sequence[TreeNode[O]],
    *,
    base_max_plies: int,
    tactical_max_plies: int,
) -> tuple[list[TreeNode[O]], list[TreeNode[O]]]:
    expandable: list[TreeNode[O]] = []
    leaves: list[TreeNode[O]] = []
    for node in frontier:
        if _should_expand(node, base_max_plies=base_max_plies, tactical_max_plies=tactical_max_plies):
            expandable.append(node)
        elif not node.done and not node.failed and node.obs is not None:
            leaves.append(node)
    return expandable, leaves


def _expand_node_children[O: TreeObs](
    node: TreeNode[O],
    *,
    probs: Sequence[float],
    val: float,
    hero_seat: int,
    config: TacticalTreeConfig,
    reseed: int,
) -> list[TreeNode[O]]:
    if not probs or node.env is None:
        node.failed = True
        node.env, node.obs = None, None
        return []
    node.value = _hero_win_prob(node.actor_seat, hero_seat=hero_seat, active_value=val)
    snap = node.env.snapshot()
    top_acts = top_action_indices(probs, branch_width=config.branch_width)
    children = [
        _build_child_node(
            snap,
            act,
            world_idx=node.world_idx,
            root_action=node.root_action,
            prior=float(probs[act]),
            depth=node.depth + 1,
            hero_seat=hero_seat,
            reseed=reseed,
            max_forced_steps=config.max_forced_steps,
        )
        for act in top_acts
    ]
    node.children = children
    node.env, node.obs = None, None
    return children


def _evaluate_leaves[O: TreeObs](
    leaves: Sequence[TreeNode[O]],
    *,
    eval_fn: Callable[[Sequence[O]], tuple[list[tuple[float, ...]], list[float]]],
    hero_seat: int,
) -> None:
    valid = [leaf for leaf in leaves if not leaf.done and not leaf.failed and leaf.obs is not None]
    if not valid:
        return
    obs_batch = [leaf.obs for leaf in valid if leaf.obs is not None]
    probs_b, vals_b = eval_fn(obs_batch)
    for leaf, probs, val in zip(valid, probs_b, vals_b, strict=True):
        if not probs:
            leaf.failed = True
        else:
            leaf.value = _hero_win_prob(leaf.actor_seat, hero_seat=hero_seat, active_value=val)
        leaf.env, leaf.obs = None, None


def _sample_rollout_action(probs: Sequence[float], rng: random.Random) -> int | None:
    if not probs:
        return None
    if len(probs) == 1:
        return 0
    if sum(probs) <= 0.0:
        return None
    return rng.choices(range(len(probs)), weights=probs, k=1)[0]


def _init_leaf_rollouts[O: TreeObs](leaves: Sequence[TreeNode[O]], *, seed: int) -> list[_LeafRollout[O]]:
    rollouts: list[_LeafRollout[O]] = []
    for leaf in leaves:
        if not leaf.done and not leaf.failed and leaf.env is not None and leaf.obs is not None:
            pseed = seed * _BRANCH_MULT + leaf.world_idx * _WORLD_STRIDE
            rollouts.append(_LeafRollout(leaf=leaf, env=leaf.env, obs=leaf.obs, rng=random.Random(pseed)))
    return rollouts


def _advance_rollout_item[O: TreeObs](item: _LeafRollout[O], *, probs: Sequence[float], hero_seat: int) -> bool:
    action = _sample_rollout_action(probs, item.rng)
    if action is None:
        item.leaf.done, item.leaf.failed = True, True
        item.leaf.env, item.leaf.obs = None, None
        return False
    next_obs, done, failed = _safe_tree_step(item.env, action)
    if failed:
        item.leaf.done, item.leaf.failed = True, True
        item.leaf.env, item.leaf.obs = None, None
        return False
    if done or next_obs is None or len(next_obs.action_space.actions) == 0:
        item.leaf.value = _terminal_score(item.env, hero_seat=hero_seat)
        item.leaf.done = True
        item.leaf.env, item.leaf.obs = None, None
        return False
    item.obs = next_obs
    return True


def _step_rollout_ply[O: TreeObs](
    active: Sequence[_LeafRollout[O]],
    *,
    eval_fn: Callable[[Sequence[O]], tuple[list[tuple[float, ...]], list[float]]],
    hero_seat: int,
) -> list[_LeafRollout[O]]:
    probs_b, _ = eval_fn([item.obs for item in active])
    return [
        item
        for item, probs in zip(active, probs_b, strict=True)
        if _advance_rollout_item(item, probs=probs, hero_seat=hero_seat)
    ]


def _score_rollout_survivors[O: TreeObs](
    active: Sequence[_LeafRollout[O]],
    *,
    eval_fn: Callable[[Sequence[O]], tuple[list[tuple[float, ...]], list[float]]],
    hero_seat: int,
) -> None:
    if not active:
        return
    probs_b, vals_b = eval_fn([item.obs for item in active])
    for item, probs, val in zip(active, probs_b, vals_b, strict=True):
        if not probs:
            item.leaf.failed = True
        else:
            seat = _actor_seat(item.env, item.obs)
            item.leaf.value = _hero_win_prob(seat, hero_seat=hero_seat, active_value=val)
        item.leaf.env, item.leaf.obs = None, None


def _rollout_leaves[O: TreeObs](
    leaves: Sequence[TreeNode[O]],
    *,
    eval_fn: Callable[[Sequence[O]], tuple[list[tuple[float, ...]], list[float]]],
    hero_seat: int,
    leaf_horizon: int,
    seed: int,
) -> None:
    active = _init_leaf_rollouts(leaves, seed=seed)
    for _ in range(leaf_horizon):
        if not active:
            return
        active = _step_rollout_ply(active, eval_fn=eval_fn, hero_seat=hero_seat)
    _score_rollout_survivors(active, eval_fn=eval_fn, hero_seat=hero_seat)


def _backup_opponent(valid_children: Sequence[tuple[float, float]], *, opp_backup: TreeBackupMode) -> float:
    if opp_backup == "minimax":
        return min(val for _, val in valid_children)
    weights = [max(0.0, prior) for prior, _ in valid_children]
    total_w = sum(weights)
    if total_w > 0.0:
        return sum(w * val for w, (_, val) in zip(weights, valid_children, strict=True)) / total_w
    return sum(val for _, val in valid_children) / len(valid_children)


def backup_tree_value[O: TreeObs](
    node: TreeNode[O], *, hero_seat: int, opp_backup: TreeBackupMode = "minimax"
) -> float | None:
    if node.failed:
        return None
    valid_children = [
        (child.prior, val)
        for child in node.children
        if (val := backup_tree_value(child, hero_seat=hero_seat, opp_backup=opp_backup)) is not None
    ]
    if not valid_children:
        return node.value
    if node.actor_seat in {None, hero_seat}:
        return max(val for _, val in valid_children)
    return _backup_opponent(valid_children, opp_backup=opp_backup)


def _expand_levels[O: TreeObs](
    root_nodes: Sequence[TreeNode[O]],
    *,
    eval_fn: Callable[[Sequence[O]], tuple[list[tuple[float, ...]], list[float]]],
    hero_seat: int,
    config: TacticalTreeConfig,
    seed: int,
) -> list[TreeNode[O]]:
    base_max_plies = max(1, config.max_plies)
    tactical_max_plies = config.effective_tactical_plies()
    frontier: list[TreeNode[O]] = list(root_nodes)
    eval_leaves: list[TreeNode[O]] = []

    for depth in range(1, tactical_max_plies):
        expandable, stopped = _split_frontier(
            frontier, base_max_plies=base_max_plies, tactical_max_plies=tactical_max_plies
        )
        eval_leaves.extend(stopped)
        if not expandable:
            frontier = []
            break
        obs_batch = [node.obs for node in expandable if node.obs is not None]
        probs_b, vals_b = eval_fn(obs_batch)
        next_frontier: list[TreeNode[O]] = []
        for ordinal, (node, probs, val) in enumerate(zip(expandable, probs_b, vals_b, strict=True)):
            reseed = (
                seed * _BRANCH_MULT
                + node.world_idx * _WORLD_STRIDE
                + (depth + 1) * _DEPTH_STRIDE
                + ordinal * _NODE_STRIDE
            )
            next_frontier.extend(
                _expand_node_children(node, probs=probs, val=val, hero_seat=hero_seat, config=config, reseed=reseed)
            )
        frontier = next_frontier

    eval_leaves.extend(node for node in frontier if not node.done and not node.failed and node.obs is not None)
    return eval_leaves


def evaluate_tactical_tree_worlds[O: TreeObs](
    worlds: Sequence[TreeEnv[O]],
    *,
    root_priors: Sequence[float],
    hero_seat: int,
    eval_fn: Callable[[Sequence[O]], tuple[list[tuple[float, ...]], list[float]]],
    config: TacticalTreeConfig,
    seed: int,
    world_offset: int = 0,
) -> tuple[list[int], dict[int, list[float]]]:
    root_actions = top_action_indices(root_priors, branch_width=config.branch_width)
    root_nodes = _spawn_root_nodes(
        worlds,
        root_actions=root_actions,
        priors=root_priors,
        hero_seat=hero_seat,
        seed=seed,
        world_offset=world_offset,
        max_forced_steps=config.max_forced_steps,
    )
    eval_leaves = _expand_levels(root_nodes, eval_fn=eval_fn, hero_seat=hero_seat, config=config, seed=seed)
    if config.leaf_horizon > 0:
        _rollout_leaves(
            eval_leaves,
            eval_fn=eval_fn,
            hero_seat=hero_seat,
            leaf_horizon=config.leaf_horizon,
            seed=seed,
        )
    else:
        _evaluate_leaves(eval_leaves, eval_fn=eval_fn, hero_seat=hero_seat)

    per_action: dict[int, list[float]] = {act: [] for act in root_actions}
    for root_node in root_nodes:
        backed = backup_tree_value(root_node, hero_seat=hero_seat, opp_backup=config.opp_backup)
        if backed is not None:
            per_action[root_node.root_action].append(backed)
    return root_actions, per_action

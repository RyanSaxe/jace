"""Selective 1-ply ``env.clone_env()`` evaluator for ambiguous prompts.

Used on contested main-phase plays (with optional 2nd-spell curve follow-up),
modal choices, multi-target prompts, and combat instants/tricks (rolling
through combat damage resolution) so ``jace.heuristic`` resolves novel set
mechanics through true engine transitions instead of brittle per-card tables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import managym

from jace.heuristic.board_eval import evaluate_board

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_MAX_CANDIDATES = 8
_MAX_FOLLOWUP_STEPS = 28
_COMBAT_SPACES = (managym.ActionSpaceEnum.DECLARE_ATTACKER, managym.ActionSpaceEnum.DECLARE_BLOCKER)
_MAIN_PHASES = (managym.PhaseEnum.PRECOMBAT_MAIN, managym.PhaseEnum.POSTCOMBAT_MAIN)


def _pass_idx(obs: managym.Observation) -> int | None:
    return next(
        (
            idx
            for idx, act in enumerate(obs.action_space.actions)
            if act.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
        ),
        None,
    )


def _maybe_followup_main_cast(
    obs: managym.Observation,
    *,
    viewer_id: int,
    fast_choose: Callable[[managym.Observation], int],
    followup_main_casts: list[int],
) -> int | None:
    if (
        followup_main_casts[0] <= 0
        or int(obs.agent.id) != viewer_id
        or int(obs.turn.active_player_id) != viewer_id
        or obs.turn.phase not in _MAIN_PHASES
    ):
        return None
    choice = fast_choose(obs)
    if choice == _pass_idx(obs):
        return None
    followup_main_casts[0] -= 1
    return choice


def _next_followup_action(
    obs: managym.Observation,
    *,
    viewer_id: int,
    fast_choose: Callable[[managym.Observation], int],
    resolve_combat_damage: bool,
    followup_main_casts: list[int],
) -> int | None:
    if obs.game_over:
        return None
    space = obs.action_space.action_space_type
    if space in _COMBAT_SPACES:
        return None
    if space != managym.ActionSpaceEnum.PRIORITY:
        return fast_choose(obs)
    in_blockers_step = obs.turn.step == managym.StepEnum.COMBAT_DECLARE_BLOCKERS
    if obs.stack_objects or (resolve_combat_damage and in_blockers_step):
        return _pass_idx(obs)
    return _maybe_followup_main_cast(
        obs, viewer_id=viewer_id, fast_choose=fast_choose, followup_main_casts=followup_main_casts
    )


def _rollout_candidate(
    env: managym.Env,
    action_idx: int,
    *,
    viewer_id: int,
    fast_choose: Callable[[managym.Observation], int],
    resolve_combat_damage: bool,
    followup_main_casts: int,
) -> float:
    clone = env.clone_env()
    obs, _, _, _, _ = clone.step(action_idx)
    rem_casts = [followup_main_casts]
    for _ in range(_MAX_FOLLOWUP_STEPS):
        next_idx = _next_followup_action(
            obs,
            viewer_id=viewer_id,
            fast_choose=fast_choose,
            resolve_combat_damage=resolve_combat_damage,
            followup_main_casts=rem_casts,
        )
        if next_idx is None:
            break
        obs, _, _, _, _ = clone.step(next_idx)
    return evaluate_board(obs, viewer_id=viewer_id)


def choose_via_1ply(
    env: managym.Env,
    obs: managym.Observation,
    *,
    candidates: Sequence[int],
    fast_choose: Callable[[managym.Observation], int],
    resolve_combat_damage: bool = False,
    followup_main_casts: int = 0,
) -> int:
    viewer_id = int(obs.agent.id)
    limited = list(candidates[:_MAX_CANDIDATES])
    return max(
        limited,
        key=lambda act_idx: _rollout_candidate(
            env,
            act_idx,
            viewer_id=viewer_id,
            fast_choose=fast_choose,
            resolve_combat_damage=resolve_combat_damage,
            followup_main_casts=followup_main_casts,
        ),
    )


__all__ = ["choose_via_1ply"]

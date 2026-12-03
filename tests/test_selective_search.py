from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import managym
import pytest
from managym.enums import ZoneEnum

from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.arena import (
    SearchConfigSummary,
    append_match_record,
    ledger_path_for,
    load_match_records,
    player_id_for,
)
from jace.eval.deals import Deal, build_deals
from jace.forks import search as search_mod
from jace.forks._search_select import (
    SplitNode,
    _select_action,
    backup_selective_tree,
    filter_actions,
    parse_action_filter,
    parse_selective_backup,
)
from jace.forks._selective_rollout import (
    SelectiveBranchInput,
    SelectiveRolloutOps,
    SelectiveRolloutSettings,
    run_selective_trees,
)
from jace.forks.arena import fit_arena_format_prior, resolve_search_player_spec
from jace.forks.arena import main as search_arena_main
from jace.forks.search import (
    SearchConfig,
    build_belief_from_obs,
    run_local_search,
)
from jace.policy import ObservationSpec, PolicyScope, save_policy

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _advance_to_min_actions(deal: Deal, *, min_actions: int = 3) -> tuple[managym.Env, managym.Observation]:
    env = managym.Env(seed=deal.seed, skip_trivial=True)
    obs, _ = env.reset(deal.game_setup())
    for _ in range(120):
        if env.is_game_over():
            break
        if len(obs.action_space.actions) >= min_actions and int(obs.opponent.zone_counts[int(ZoneEnum.HAND)]) >= 2:
            return env, obs
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    return env, obs


def _find_multi_action_state(*, min_actions: int = 3) -> tuple[managym.Env, managym.Observation]:
    for seed in (19, 11, 23, 31, 42, 57, 73):
        deal = build_deals(elemental_decks()[:2], count=1, seed=seed, decklists="closed")[0]
        env, obs = _advance_to_min_actions(deal, min_actions=min_actions)
        if not env.is_game_over() and len(obs.action_space.actions) >= min_actions:
            return env, obs
    msg = f"could not find a closed-decklist state with at least {min_actions} legal actions"
    raise AssertionError(msg)


def test_filter_actions_all_four_rules_and_edge_cases() -> None:
    assert filter_actions((), kind="all") == ()
    assert filter_actions((1.0,), kind="all") == (0,)
    assert filter_actions((1.0,), kind="uniform_scaled", param=0.5) == (0,)
    assert filter_actions((0.0,), kind="uniform_scaled", param=0.5) == (0,)
    assert filter_actions((1.0,), kind="min_p", param=0.1) == (0,)
    assert filter_actions((1.0,), kind="nucleus", param=0.95) == (0,)

    # N=2 boundary checks.
    assert filter_actions((0.8, 0.2), kind="all") == (0, 1)
    assert filter_actions((0.8, 0.2), kind="uniform_scaled", param=0.5) == (0,)
    assert filter_actions((0.8, 0.2), kind="uniform_scaled", param=0.3) == (0, 1)
    assert filter_actions((0.8, 0.2), kind="min_p", param=0.25) == (0, 1)
    assert filter_actions((0.8, 0.2), kind="min_p", param=0.30) == (0,)
    assert filter_actions((0.8, 0.2), kind="nucleus", param=0.80) == (0,)
    assert filter_actions((0.8, 0.2), kind="nucleus", param=0.81) == (0, 1)

    # Uniform ties: strict > vs >= and deterministic index tie-breaking.
    uniform = (0.25, 0.25, 0.25, 0.25)
    assert filter_actions(uniform, kind="uniform_scaled", param=0.5) == (0, 1, 2, 3)
    assert filter_actions(uniform, kind="uniform_scaled", param=1.0) == (0,)
    assert filter_actions(uniform, kind="min_p", param=1.0) == (0, 1, 2, 3)
    assert filter_actions(uniform, kind="min_p", param=1.1) == (0,)
    assert filter_actions(uniform, kind="nucleus", param=0.50) == (0, 1)
    assert filter_actions(uniform, kind="all", max_actions=2) == (0, 1)

    # Extreme skew always preserves argmax and drops tail noise.
    skewed = (1e-9, 1.0 - 2e-9, 1e-9)
    assert filter_actions(skewed, kind="uniform_scaled", param=0.5) == (1,)
    assert filter_actions(skewed, kind="min_p", param=0.1) == (1,)
    assert filter_actions(skewed, kind="nucleus", param=0.95) == (1,)

    # IEEE-754 decimal sum boundary (0.7 + 0.2 == 0.8999999999999999) stops at prefix {0, 1}.
    assert filter_actions((0.7, 0.2, 0.1), kind="nucleus", param=0.9) == (0, 1)
    # Tie-break by lowest index in nucleus.
    assert filter_actions((0.1, 0.8, 0.1), kind="nucleus", param=0.9) == (0, 1)

    # max_actions cap applied after filtering keeps highest-prior survivors.
    priors = (0.05, 0.35, 0.40, 0.20)
    assert filter_actions(priors, kind="uniform_scaled", param=0.5) == (1, 2, 3)
    assert filter_actions(priors, kind="uniform_scaled", param=0.5, max_actions=2) == (1, 2)
    assert filter_actions(priors, kind="all", max_actions=1) == (2,)

    with pytest.raises(ValueError, match="max_actions"):
        filter_actions(priors, kind="all", max_actions=0)
    with pytest.raises(ValueError, match="unknown action filter"):
        parse_action_filter("top_k")
    with pytest.raises(ValueError, match="unknown selective backup"):
        parse_selective_backup("softmax")


def test_select_action_never_chooses_pruned_action() -> None:
    # Even if pruned slot 0 has a higher value or higher prior, candidates=(1, 2) excludes it.
    values = (0.0, 0.01, 0.02)
    priors = (0.90, 0.06, 0.04)
    assert _select_action(values, priors=priors, temperature=0.0, seed=1, candidates=(1, 2)) == 2
    assert _select_action((0.99, 0.01, 0.02), priors=priors, temperature=0.0, seed=1, candidates=(1, 2)) == 2
    assert _select_action((0.0, 0.0, 0.0), priors=priors, temperature=0.0, seed=1, candidates=(1, 2)) == 1
    for seed in range(20):
        chosen = _select_action(values, priors=priors, temperature=1.0, seed=seed, prior_alpha=0.5, candidates=(1, 2))
        assert chosen in {1, 2}


def test_s1_root_pruning_skip_partial_rollout_never_picks_pruned_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, obs = _find_multi_action_state(min_actions=3)
    hero_seat = int(obs.agent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-s1-test")
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    n_act = len(obs.action_space.actions)

    with PolicyScope(agent) as scope:
        # Exact parity between default config and explicit root_filter="all".
        default_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(worlds=2, horizon_plies=4, max_plies=16, prior_only=True),
            seed=41,
            revealed_counts=revealed,
        )
        explicit_all = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=2,
                horizon_plies=4,
                max_plies=16,
                prior_only=True,
                root_filter="all",
                root_max_actions=None,
                selective_split_plies=0,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        assert explicit_all.chosen_action == default_res.chosen_action
        assert explicit_all.action_values == default_res.action_values
        assert explicit_all.action_ci95 == default_res.action_ci95
        assert explicit_all.policy_priors == default_res.policy_priors

        # When only 1 move survives root filtering, skip world sampling immediately.
        best_prior = max(range(n_act), key=lambda i: default_res.policy_priors[i])
        single_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=4,
                horizon_plies=4,
                prior_only=True,
                root_filter="all",
                root_max_actions=1,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        assert single_res.worlds_sampled == 0
        assert single_res.chosen_action == best_prior

        # Only kept actions are spawned and rolled out; pruned actions get JSON-safe 0.0 and are never picked.
        spawned_action_lists: list[tuple[int, ...]] = []
        real_spawn = search_mod.spawn_search_branches

        def _spy_spawn(
            worlds: Sequence[managym.Env],
            *,
            action_indices: Sequence[int],
            hero_idx: int,
            seed: int,
            world_offset: int = 0,
        ) -> list[search_mod.SearchBranch]:
            spawned_action_lists.append(tuple(action_indices))
            return real_spawn(
                worlds,
                action_indices=action_indices,
                hero_idx=hero_idx,
                seed=seed,
                world_offset=world_offset,
            )

        # ast-grep-ignore: python.question-monkeypatch -- run_local_search owns branch spawning internally
        monkeypatch.setattr(search_mod, "spawn_search_branches", _spy_spawn)

        # Force low win-probability (< 0.05) on all kept actions to verify pruned actions can never beat them.
        real_batched_eval = search_mod.batched_eval

        def _low_value_eval(
            eval_scope: PolicyScope,
            *,
            obs_space: ObservationSpec,
            observations: Sequence[managym.Observation],
        ) -> tuple[list[tuple[float, ...]], list[float], list[managym.ObservationBatch | None]]:
            probs_b, _vals_b, enc_b = real_batched_eval(eval_scope, obs_space=obs_space, observations=observations)
            low_vals = [-0.96 if int(o.agent.player_index) == hero_seat else 0.96 for o in observations]
            return probs_b, low_vals, enc_b

        # ast-grep-ignore: python.question-monkeypatch -- run_local_search calls batched_eval internally
        monkeypatch.setattr(search_mod, "batched_eval", _low_value_eval)
        # ast-grep-ignore: python.question-monkeypatch -- run_flat_rollouts calls batched_eval internally
        monkeypatch.setattr("jace.forks._selective_rollout.batched_eval", _low_value_eval)

        pruned_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=2,
                horizon_plies=2,
                max_plies=8,
                prior_only=True,
                root_filter="all",
                root_max_actions=2,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        expected_kept = filter_actions(pruned_res.policy_priors, kind="all", max_actions=2)
        assert len(expected_kept) == 2
        assert spawned_action_lists == [expected_kept]
        assert pruned_res.worlds_sampled == 2
        assert pruned_res.chosen_action in expected_kept
        assert len(pruned_res.action_values) == n_act
        assert all(math.isfinite(v) for v in pruned_res.action_values)
        assert json.dumps(pruned_res.action_values)
        for idx in range(n_act):
            if idx in expected_kept:
                assert pruned_res.action_values[idx] < 0.05
            else:
                assert pruned_res.action_values[idx] == 0.0
                assert pruned_res.action_ci95[idx] == (0.0, 0.0)


def test_backup_selective_tree_expectimax_minimax_and_failed_leaves() -> None:
    # Tree:
    #   root 0 (opponent): probs (0.75, 0.25) -> children (1, 2)
    #   node 1 (hero): probs (0.5, 0.5) -> leaves (3: 0.2, 4: 0.8)  => hero max = 0.8
    #   leaf 2: 0.4
    nodes = {
        0: SplitNode(acting_is_hero=False, child_probs=(0.75, 0.25), child_ids=(1, 2)),
        1: SplitNode(acting_is_hero=True, child_probs=(0.5, 0.5), child_ids=(3, 4)),
    }
    leaves: dict[int, float | None] = {2: 0.4, 3: 0.2, 4: 0.8}
    assert backup_selective_tree(nodes, leaves, backup="expectimax") == pytest.approx(0.75 * 0.8 + 0.25 * 0.4)
    assert backup_selective_tree(nodes, leaves, backup="minimax") == pytest.approx(0.4)

    # Dropped failed child renormalizes remaining opponent probabilities.
    nodes_opp = {0: SplitNode(acting_is_hero=False, child_probs=(0.2, 0.6, 0.2), child_ids=(1, 2, 3))}
    leaves_partial: dict[int, float | None] = {1: 0.1, 2: None, 3: 0.9}
    assert backup_selective_tree(nodes_opp, leaves_partial, backup="expectimax") == pytest.approx(0.5)
    assert backup_selective_tree(nodes_opp, leaves_partial, backup="minimax") == pytest.approx(0.1)

    # All-failed children propagate None.
    assert backup_selective_tree(nodes_opp, {1: None, 2: None, 3: None}, backup="expectimax") is None

    # Zero-prob opponent fallback averages uniformly over valid children.
    nodes_zero = {0: SplitNode(acting_is_hero=False, child_probs=(0.0, 0.0), child_ids=(1, 2))}
    assert backup_selective_tree(nodes_zero, {1: 0.2, 2: 0.8}, backup="expectimax") == pytest.approx(0.5)


@dataclass
class _FakeState:
    path: tuple[int, ...]
    hero_turns: tuple[bool, ...]
    probs_by_path: dict[tuple[int, ...], tuple[float, ...]]
    leaf_scores: dict[tuple[int, ...], float]


@dataclass
class _FakeEnv:
    state: _FakeState
    done: bool = False


def _run_fake_selective_tree(
    *,
    probs_by_path: dict[tuple[int, ...], tuple[float, ...]],
    leaf_scores: dict[tuple[int, ...], float],
    hero_turns: tuple[bool, ...],
    settings: SelectiveRolloutSettings,
) -> tuple[float | None, list[int], list[int]]:
    clone_counts: list[int] = []
    batch_sizes: list[int] = []

    def _eval_batch(obs_list: Sequence[_FakeState]) -> tuple[list[tuple[float, ...]], list[float]]:
        batch_sizes.append(len(obs_list))
        return [o.probs_by_path[o.path] for o in obs_list], [0.0 for _ in obs_list]

    def _clone_many(env: _FakeEnv, count: int) -> list[_FakeEnv | None]:
        clone_counts.append(count)
        s = env.state
        return [_FakeEnv(_FakeState(s.path, s.hero_turns, s.probs_by_path, s.leaf_scores)) for _ in range(count)]

    def _step_env(env: _FakeEnv, action: int) -> tuple[_FakeState, bool, bool]:
        next_path = (*env.state.path, action)
        env.state = _FakeState(next_path, env.state.hero_turns, env.state.probs_by_path, env.state.leaf_scores)
        env.done = next_path in env.state.leaf_scores
        return env.state, env.done, False

    root_state = _FakeState((), hero_turns, probs_by_path, leaf_scores)
    ops = SelectiveRolloutOps(
        eval_batch=_eval_batch,
        clone_many=_clone_many,
        step_env=_step_env,
        horizon_value=lambda env, _h, _v: env.state.leaf_scores[env.state.path],
        terminal_value=lambda env, _h, lv: lv if lv is not None else env.state.leaf_scores[env.state.path],
        is_hero_turn=lambda obs, _h: obs.hero_turns[len(obs.path)],
    )
    results = run_selective_trees(
        [SelectiveBranchInput(0, 0, 0, _FakeEnv(root_state), root_state, done=False, failed=False, steps=1)],
        settings=settings,
        ops=ops,
    )
    assert len(results) == 1
    return results[0][1], clone_counts, batch_sizes


def test_s2_selective_rollout_cap_zero_clone_fast_forward_lockstep_and_backup() -> None:
    # Ply 0 (path=(), hero): 1 obvious move (0.95, 0.05) -> MUST fast-forward with 0 clones!
    # Ply 1 (path=(0,), opp): 3 ambiguous moves (0.5, 0.3, 0.2) -> with max_leaves=2, caps split to top-2 (0, 1).
    # Ply 2 (post-split, path=(0, 0) & (0, 1)): rolls straight ahead with argmax (1 for (0, 0), 0 for (0, 1)).
    probs_by_path: dict[tuple[int, ...], tuple[float, ...]] = {
        (): (0.95, 0.05),
        (0,): (0.50, 0.30, 0.20),
        (0, 0): (0.10, 0.90),
        (0, 1): (0.80, 0.20),
        (0, 0, 1): (1.0,),
        (0, 1, 0): (1.0,),
    }
    leaf_scores: dict[tuple[int, ...], float] = {(0, 0, 1): 0.80, (0, 1, 0): 0.20}
    hero_turns = (True, False, True, True)

    exp_val, exp_clones, exp_batches = _run_fake_selective_tree(
        probs_by_path=probs_by_path,
        leaf_scores=leaf_scores,
        hero_turns=hero_turns,
        settings=SelectiveRolloutSettings(4, 2, 2, "uniform_scaled", 0.5, "expectimax"),
    )
    min_val, min_clones, min_batches = _run_fake_selective_tree(
        probs_by_path=probs_by_path,
        leaf_scores=leaf_scores,
        hero_turns=hero_turns,
        settings=SelectiveRolloutSettings(4, 2, 2, "uniform_scaled", 0.5, "minimax"),
    )

    # Ply 0 fast-forwarded with 0 clones; ply 1 cloned exactly 1 sibling (2 leaves total, respecting max_leaves=2).
    assert exp_clones == [1]
    assert min_clones == [1]
    # Lockstep batches: ply 0 has 1 leaf, ply 1 has 1 leaf, ply 2 has 2 leaves (one batched eval per ply).
    assert exp_batches == [1, 1, 2]
    assert min_batches == [1, 1, 2]
    # Opponent split normalized probs over top-2 (0.50, 0.30) => 5/8 * 0.80 + 3/8 * 0.20 = 0.575.
    assert exp_val == pytest.approx((0.5 * 0.80 + 0.3 * 0.20) / 0.8)
    assert min_val == pytest.approx(0.20)


def test_s2_multi_ply_cap_exhausted_mid_ply_fast_forwards_sibling() -> None:
    # Ply 0 (hero): 2 moves (0.6, 0.4) -> splits into 2 leaves (budget 2/3).
    # Ply 1 (opp): both leaves have 2 moves, but max_leaves=3 allows only 1 more clone:
    #   leaf (0,) splits into (0, 0) & (0, 1) (budget 3/3); leaf (1,) MUST fast-forward in place to (1, 0) (0 clones).
    val, clone_counts, batch_sizes = _run_fake_selective_tree(
        probs_by_path={(): (0.60, 0.40), (0,): (0.50, 0.50), (1,): (0.60, 0.40)},
        leaf_scores={(0, 0): 0.90, (0, 1): 0.10, (1, 0): 0.70, (1, 1): 0.05},
        hero_turns=(True, False, True),
        settings=SelectiveRolloutSettings(3, 2, 3, "uniform_scaled", 0.5, "expectimax"),
    )
    # Exactly 2 clones total (1 at ply 0 + 1 at ply 1 for leaf (0,)); leaf (1,) fast-forwarded with 0 clones.
    assert clone_counts == [1, 1]
    assert batch_sizes == [1, 2]
    # Node (0,) expectimax = 0.5*0.9 + 0.5*0.1 = 0.5; node (1,) fast-forwarded to argmax (1, 0) = 0.7; hero max = 0.7.
    assert val == pytest.approx(0.70)


def test_s2_real_managym_closed_decklist_smoke_and_validation() -> None:
    env, obs = _find_multi_action_state(min_actions=2)
    hero_seat = int(obs.agent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-s2-smoke")
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    n_act = len(obs.action_space.actions)

    with PolicyScope(agent) as scope:
        for backup in ("expectimax", "minimax"):
            res = run_local_search(
                env,
                obs,
                scope=scope,
                obs_space=obs_space,
                belief=belief,
                config=SearchConfig(
                    worlds=2,
                    horizon_plies=4,
                    max_plies=16,
                    prior_only=True,
                    root_filter="uniform_scaled",
                    root_filter_param=0.5,
                    selective_split_plies=2,
                    selective_max_leaves=3,
                    selective_split_filter="uniform_scaled",
                    selective_split_param=0.5,
                    selective_backup=parse_selective_backup(backup),
                ),
                seed=101,
                revealed_counts=revealed,
            )
            assert 0 <= res.chosen_action < n_act
            assert len(res.action_values) == n_act
            assert all(0.0 <= v <= 1.0 for v in res.action_values)
            assert res.elapsed_ms > 0.0

        with pytest.raises(ValueError, match="selective_split_plies"):
            run_local_search(
                env,
                obs,
                scope=scope,
                obs_space=obs_space,
                belief=belief,
                config=SearchConfig(worlds=1, horizon_plies=2, selective_split_plies=-1),
                seed=1,
            )
        with pytest.raises(ValueError, match="selective_max_leaves"):
            run_local_search(
                env,
                obs,
                scope=scope,
                obs_space=obs_space,
                belief=belief,
                config=SearchConfig(worlds=1, horizon_plies=2, selective_max_leaves=0),
                seed=1,
            )


def test_arena_selective_search_spec_player_id_and_cli(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    ckpt_path = tmp_path / "tiny-policy.safetensors"
    save_policy(agent, obs_space, path=ckpt_path)

    spec = resolve_search_player_spec(
        ckpt_path,
        worlds=4,
        horizon_plies=6,
        belief_id="prior-only",
        runs_dir=tmp_path,
        format_id="elemental-sel-test",
        root_filter="min_p",
        root_filter_param=0.1,
        root_max_actions=3,
        selective_split_plies=2,
        selective_max_leaves=4,
        selective_split_filter="nucleus",
        selective_split_param=0.9,
        selective_backup="minimax",
    )
    assert spec.search.root_filter == "min_p"
    assert spec.search.root_filter_param == pytest.approx(0.1)
    assert spec.search.root_max_actions == 3
    assert spec.search.selective_split_plies == 2
    assert spec.search.selective_max_leaves == 4
    assert spec.search.selective_split_filter == "nucleus"
    assert spec.search.selective_split_param == pytest.approx(0.9)
    assert spec.search.selective_backup == "minimax"

    default_summary = SearchConfigSummary(worlds=4, horizon=6, belief_id="prior-only")
    assert player_id_for("m", default_summary) == "m[search:w4,h6,prior-only]"

    selective_summary = SearchConfigSummary(
        worlds=4,
        horizon=6,
        belief_id="prior-only",
        root_filter="uniform_scaled",
        root_filter_param=0.5,
        root_max_actions=3,
        selective_split_plies=2,
        selective_max_leaves=4,
        selective_split_filter="min_p",
        selective_split_param=0.1,
        selective_backup="minimax",
    )
    assert (
        player_id_for("m", selective_summary)
        == "m[search:w4,h6,prior-only,rf=uniform_scaled(0.5),rmax=3,s2=2x4:min_p(0.1):minimax]"
    )

    rc = search_arena_main(
        [
            "match",
            "--runs-dir",
            str(tmp_path),
            "--format",
            "elemental-sel-cli",
            "--model-a",
            str(ckpt_path),
            "--model-b",
            "random",
            "--deals",
            "1",
            "--seed",
            "37",
            "--num-workers",
            "1",
            "--search-worlds",
            "2",
            "--horizon",
            "2",
            "--belief-prior-only",
            "--root-filter",
            "uniform_scaled",
            "--root-filter-param",
            "0.5",
            "--root-max-actions",
            "3",
            "--selective-split-plies",
            "1",
            "--selective-max-leaves",
            "2",
            "--selective-split-filter",
            "min_p",
            "--selective-split-param",
            "0.15",
            "--selective-backup",
            "minimax",
        ]
    )
    assert rc == 0
    records = load_match_records(ledger_path_for(tmp_path), format_id="elemental-sel-cli")
    assert len(records) == 1
    assert records[0].search_config_a == SearchConfigSummary(
        worlds=2,
        horizon=2,
        belief_id="prior-only",
        root_filter="uniform_scaled",
        root_filter_param=0.5,
        root_max_actions=3,
        selective_split_plies=1,
        selective_max_leaves=2,
        selective_split_filter="min_p",
        selective_split_param=0.15,
        selective_backup="minimax",
    )

    # Confirm legacy JSONL ledger entries lacking S1/S2 keys still decode with backwards-compatible defaults.
    legacy_dir = tmp_path / "legacy"
    legacy_ledger = ledger_path_for(legacy_dir)
    append_match_record(legacy_ledger, records[0])
    raw = json.loads(legacy_ledger.read_text(encoding="utf-8").strip())
    raw["search_config_a"] = {"worlds": 2, "horizon": 2, "belief_id": "prior-only"}
    legacy_ledger.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    reloaded = load_match_records(legacy_ledger)
    assert reloaded[0].search_config_a == SearchConfigSummary(worlds=2, horizon=2, belief_id="prior-only")

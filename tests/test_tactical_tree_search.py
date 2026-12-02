from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import managym
import pytest
from managym.enums import ActionSpaceEnum, PhaseEnum, ZoneEnum

from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.arena import SearchConfigSummary, ledger_path_for, load_match_records, player_id_for
from jace.eval.deals import Deal, build_deals
from jace.eval.players import open_player, register_player, unregister_player
from jace.forks._tactical_tree import (
    TacticalTreeConfig,
    evaluate_tactical_tree_worlds,
    is_tactical_state,
)
from jace.forks.arena import (
    main as search_arena_main,
)
from jace.forks.arena import (
    make_search_player_factory,
    resolve_search_player_spec,
)
from jace.forks.batch import batched_eval
from jace.forks.search import (
    SearchConfig,
    _spawn_branches,
    _step_branches,
    _summarize_and_select,
    build_belief_from_obs,
    run_local_search,
    sample_opponent_worlds,
)
from jace.policy import PolicyScope, save_policy

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True)
class _FakeTurn:
    phase: int


@dataclass(frozen=True)
class _FakeActionSpace:
    action_space_type: int
    actions: tuple[int, ...]


@dataclass(frozen=True)
class _FakeAgent:
    player_index: int


@dataclass(frozen=True)
class _FakeObs:
    state_id: str
    turn: _FakeTurn
    action_space: _FakeActionSpace
    agent: _FakeAgent
    stack_objects: tuple[str, ...] = ()


@dataclass(frozen=True)
class _FakeNodeSpec:
    actor: int
    transitions: tuple[str, ...]
    phase: int = int(PhaseEnum.PRECOMBAT_MAIN)
    action_space_type: int = int(ActionSpaceEnum.PRIORITY)
    stack_objects: tuple[str, ...] = ()
    winner: int | None = None
    terminal: bool = False


class _FakeTreeEnv:
    def __init__(self, graph: Mapping[str, _FakeNodeSpec], state_id: str) -> None:
        self._graph = graph
        self._state_id = state_id

    def snapshot(self) -> _FakeTreeEnv:
        saved_state = self._state_id
        return _FakeTreeEnv(self._graph, saved_state)

    def restore(self, options: managym.RestoreOptions) -> _FakeTreeEnv:
        _ = options
        return _FakeTreeEnv(self._graph, self._state_id)

    def obs_for(self, state_id: str) -> _FakeObs:
        spec = self._graph[state_id]
        actions = () if spec.terminal else tuple(range(len(spec.transitions)))
        return _FakeObs(
            state_id=state_id,
            turn=_FakeTurn(phase=spec.phase),
            action_space=_FakeActionSpace(action_space_type=spec.action_space_type, actions=actions),
            agent=_FakeAgent(player_index=spec.actor),
            stack_objects=spec.stack_objects,
        )

    def step(self, action: int) -> tuple[_FakeObs, float, bool, bool, dict[str, object]]:
        spec = self._graph[self._state_id]
        nxt = spec.transitions[action]
        self._state_id = nxt
        nxt_spec = self._graph[nxt]
        return self.obs_for(nxt), 0.0, nxt_spec.terminal, False, {}

    def is_game_over(self) -> bool:
        return self._graph[self._state_id].terminal

    def winner_index(self) -> int | None:
        return self._graph[self._state_id].winner

    def current_agent_index(self) -> int | None:
        spec = self._graph[self._state_id]
        return None if spec.terminal else spec.actor


def _advance_to_branchable_state(deal: Deal) -> tuple[managym.Env, managym.Observation]:
    env = managym.Env(seed=deal.seed, skip_trivial=True)
    obs, _ = env.reset(deal.game_setup())
    for _ in range(100):
        if env.is_game_over():
            break
        if len(obs.action_space.actions) >= 2 and int(obs.opponent.zone_counts[int(ZoneEnum.HAND)]) >= 2:
            return env, obs
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    return env, obs


def _build_minimax_and_forced_graph() -> dict[str, _FakeNodeSpec]:
    # Hero is seat 0, opponent is seat 1.
    # Action 0 -> forced pass f0a -> forced pass f0b -> opp node o0 (2 replies: l00=+0.8, l01=-0.6)
    #   Hero win probs at leaves (seat 0 active): l00 -> 0.9, l01 -> 0.2.
    #   Under minimax: min(0.9, 0.2) = 0.2.
    #   Under expected (opp priors 0.75, 0.25): 0.75*0.9 + 0.25*0.2 = 0.725.
    # Action 1 -> opp node o1 (2 replies: l10=+0.4, l11=+0.2)
    #   Hero win probs at leaves (seat 0 active): l10 -> 0.7, l11 -> 0.6.
    #   Under minimax: min(0.7, 0.6) = 0.6 (beats Action 0!).
    #   Under expected (opp priors 0.5, 0.5): 0.65 (loses to Action 0!).
    # Action 2 -> forced pass f2 -> terminal hero win (1.0) without needing leaf NN eval.
    return {
        "root": _FakeNodeSpec(actor=0, transitions=("f0a", "o1", "f2")),
        "f0a": _FakeNodeSpec(actor=1, transitions=("f0b",)),
        "f0b": _FakeNodeSpec(actor=0, transitions=("o0",)),
        "o0": _FakeNodeSpec(actor=1, transitions=("l00", "l01")),
        "o1": _FakeNodeSpec(actor=1, transitions=("l10", "l11")),
        "f2": _FakeNodeSpec(actor=1, transitions=("win",)),
        "win": _FakeNodeSpec(actor=0, transitions=(), winner=0, terminal=True),
        "l00": _FakeNodeSpec(actor=0, transitions=("win", "win")),
        "l01": _FakeNodeSpec(actor=0, transitions=("win", "win")),
        "l10": _FakeNodeSpec(actor=0, transitions=("win", "win")),
        "l11": _FakeNodeSpec(actor=0, transitions=("win", "win")),
    }


def test_tactical_tree_exact_minimax_expected_and_forced_auto_advance() -> None:
    graph = _build_minimax_and_forced_graph()
    priors_table: dict[str, tuple[float, ...]] = {
        "o0": (0.75, 0.25),
        "o1": (0.50, 0.50),
        "l00": (0.5, 0.5),
        "l01": (0.5, 0.5),
        "l10": (0.5, 0.5),
        "l11": (0.5, 0.5),
    }
    signed_values: dict[str, float] = {
        "o0": 0.0,
        "o1": 0.0,
        "l00": 0.8,
        "l01": -0.6,
        "l10": 0.4,
        "l11": 0.2,
    }
    batch_sizes: list[int] = []
    evaluated_ids: list[list[str]] = []

    def _eval(obs_list: Sequence[_FakeObs]) -> tuple[list[tuple[float, ...]], list[float]]:
        batch_sizes.append(len(obs_list))
        evaluated_ids.append([obs.state_id for obs in obs_list])
        return (
            [priors_table[obs.state_id] for obs in obs_list],
            [signed_values[obs.state_id] for obs in obs_list],
        )

    worlds = [_FakeTreeEnv(graph, "root"), _FakeTreeEnv(graph, "root")]
    # Run 2-ply minimax across 2 worlds.
    actions, scores_minimax = evaluate_tactical_tree_worlds(
        worlds,
        root_priors=(0.5, 0.3, 0.2),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=3, max_plies=2, opp_backup="minimax"),
        seed=7,
    )
    assert actions == [0, 1, 2]
    # Forced passes f0a/f0b were auto-advanced without burning a ply, so o0 expanded to leaves l00/l01.
    # Forced pass f2 auto-advanced straight to terminal win (1.0) without NN evaluation.
    assert scores_minimax[0] == pytest.approx([0.2, 0.2])
    assert scores_minimax[1] == pytest.approx([0.6, 0.6])
    assert scores_minimax[2] == pytest.approx([1.0, 1.0])
    # Exactly 2 batched eval calls: (1) depth-1 internal nodes [o0, o1] x 2 worlds = 4,
    # and (2) ONE batched forward pass over ALL 8 leaves across both worlds!
    assert batch_sizes == [4, 8]
    assert all(sid in {"o0", "o1"} for sid in evaluated_ids[0])
    assert all(sid in {"l00", "l01", "l10", "l11"} for sid in evaluated_ids[1])

    # Under policy-weighted opponent expectation backup, o0 becomes 0.75*0.9 + 0.25*0.2 = 0.725 > o1 = 0.65.
    _, scores_expected = evaluate_tactical_tree_worlds(
        worlds,
        root_priors=(0.5, 0.3, 0.2),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=3, max_plies=2, opp_backup="expected"),
        seed=7,
    )
    assert scores_expected[0] == pytest.approx([0.725, 0.725])
    assert scores_expected[1] == pytest.approx([0.65, 0.65])
    assert scores_expected[2] == pytest.approx([1.0, 1.0])


def test_tactical_tree_extends_only_combat_stack_nodes_and_batches_all_leaves_once() -> None:
    # Action 0 leads to quiet Main Phase at depth 2 -> stops at depth 2 (value 0.55).
    # Action 1 leads to active stack/combat at depth 2 -> extends to depth 3 (hero counterplay) -> depth 4 (opp reply).
    # All leaves across depth 2 (quiet) and depth 4 (tactical) must be evaluated in ONE final batched forward pass!
    combat = int(PhaseEnum.COMBAT)
    main = int(PhaseEnum.PRECOMBAT_MAIN)
    graph = {
        "root": _FakeNodeSpec(actor=0, transitions=("opp_quiet", "opp_combat"), phase=combat),
        "opp_quiet": _FakeNodeSpec(actor=1, transitions=("quiet_leaf_a", "quiet_leaf_b"), phase=main),
        "quiet_leaf_a": _FakeNodeSpec(actor=0, transitions=("d_end", "d_end"), phase=main),
        "quiet_leaf_b": _FakeNodeSpec(actor=0, transitions=("d_end", "d_end"), phase=main),
        "opp_combat": _FakeNodeSpec(
            actor=1, transitions=("hero_trick", "hero_pass"), phase=combat, stack_objects=("Bolt",)
        ),
        "hero_trick": _FakeNodeSpec(actor=0, transitions=("opp_fin_a", "opp_fin_b"), phase=combat),
        "hero_pass": _FakeNodeSpec(actor=0, transitions=("quiet_d3", "quiet_d3"), phase=main),
        "opp_fin_a": _FakeNodeSpec(actor=1, transitions=("leaf_good", "leaf_bad"), phase=combat),
        "opp_fin_b": _FakeNodeSpec(actor=1, transitions=("leaf_mid", "leaf_mid"), phase=combat),
        "quiet_d3": _FakeNodeSpec(actor=0, transitions=("d_end", "d_end"), phase=main),
        "leaf_good": _FakeNodeSpec(actor=0, transitions=("d_end", "d_end"), phase=combat),
        "leaf_bad": _FakeNodeSpec(actor=0, transitions=("d_end", "d_end"), phase=combat),
        "leaf_mid": _FakeNodeSpec(actor=0, transitions=("d_end", "d_end"), phase=combat),
        "d_end": _FakeNodeSpec(actor=0, transitions=(), winner=0, terminal=True),
    }
    # Active-player signed values (hero is seat 0, so seat-0 value v -> 0.5*(v+1)):
    # quiet_leaf_a -> 0.55, quiet_leaf_b -> 0.60 => opp_quiet min = 0.55
    # hero_trick (MAX): opp_fin_a min(0.9, 0.2)=0.2, opp_fin_b min(0.8, 0.8)=0.8 => max = 0.8
    # hero_pass (quiet at depth 2, stops at depth 2): value = 0.7
    # opp_combat (MIN over hero_trick=0.8, hero_pass=0.7) => 0.7 (> 0.55!)
    signed_vals = {
        "opp_quiet": 0.0,
        "opp_combat": 0.0,
        "quiet_leaf_a": 0.1,
        "quiet_leaf_b": 0.2,
        "hero_trick": -0.5,
        "hero_pass": 0.4,
        "opp_fin_a": 0.0,
        "opp_fin_b": 0.0,
        "leaf_good": 0.8,
        "leaf_bad": -0.6,
        "leaf_mid": 0.6,
    }
    batches: list[list[str]] = []

    def _eval(obs_list: Sequence[_FakeObs]) -> tuple[list[tuple[float, ...]], list[float]]:
        batches.append([obs.state_id for obs in obs_list])
        return [(0.5, 0.5) for _ in obs_list], [signed_vals[obs.state_id] for obs in obs_list]

    assert is_tactical_state(_FakeTreeEnv(graph, "opp_combat").obs_for("opp_combat")) is True
    assert is_tactical_state(_FakeTreeEnv(graph, "quiet_leaf_a").obs_for("quiet_leaf_a")) is False

    _, scores = evaluate_tactical_tree_worlds(
        [_FakeTreeEnv(graph, "root")],
        root_priors=(0.6, 0.4),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=2, max_plies=2, tactical_max_plies=4, opp_backup="minimax"),
        seed=13,
    )
    assert scores[0] == pytest.approx([0.55])
    assert scores[1] == pytest.approx([0.70])
    # Final batch contains BOTH depth-2 quiet leaves (quiet_leaf_a, quiet_leaf_b, hero_pass)
    # AND depth-4 tactical leaves (leaf_good, leaf_bad, leaf_mid, leaf_mid) in ONE forward pass!
    assert set(batches[-1]) == {"quiet_leaf_a", "quiet_leaf_b", "hero_pass", "leaf_good", "leaf_bad", "leaf_mid"}


def test_run_local_search_tactical_tree_contract_and_zero_root_mutation() -> None:
    deal = build_deals(elemental_decks()[:2], count=1, seed=19, decklists="closed")[0]
    env, obs = _advance_to_branchable_state(deal)
    digest_before = env.snapshot().state_digest
    hero_seat = int(obs.agent.player_index)
    prior = build_belief_from_obs(
        obs,
        prior=resolve_search_player_spec(
            Path("unused.safetensors"),
            worlds=2,
            horizon_plies=2,
            belief_id="prior-only",
            runs_dir=Path(),
            format_id="elemental-test",
        ).prior,
        hero_seat=hero_seat,
        prior_only=True,
    )
    belief, revealed = prior

    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    n_act = len(obs.action_space.actions)
    assert n_act >= 2

    with PolicyScope(agent) as scope:
        # Invalid tactical_tree configs must fail fast.
        with pytest.raises(ValueError, match="tree_branch_width"):
            run_local_search(
                env,
                obs,
                scope=scope,
                obs_space=obs_space,
                belief=belief,
                config=SearchConfig(worlds=2, search_mode="tactical_tree", tree_branch_width=0, prior_only=True),
                seed=7,
            )
        with pytest.raises(ValueError, match="tree_tactical_max_plies"):
            run_local_search(
                env,
                obs,
                scope=scope,
                obs_space=obs_space,
                belief=belief,
                config=SearchConfig(
                    worlds=2,
                    search_mode="tactical_tree",
                    tree_max_plies=3,
                    tree_tactical_max_plies=2,
                    prior_only=True,
                ),
                seed=7,
            )

        res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=3,
                search_mode="tactical_tree",
                tree_branch_width=2,
                tree_max_plies=2,
                tree_tactical_max_plies=3,
                prior_only=True,
            ),
            seed=123,
            revealed_counts=revealed,
        )

    assert env.snapshot().state_digest == digest_before
    assert 0 <= res.chosen_action < n_act
    assert len(res.action_values) == n_act
    assert len(res.action_ci95) == n_act
    assert len(res.policy_priors) == n_act
    assert res.worlds_sampled == 3
    assert res.rollout_horizon == 2
    assert res.elapsed_ms > 0.0
    for val, (lo, hi) in zip(res.action_values, res.action_ci95, strict=True):
        assert math.isfinite(val)
        assert 0.0 <= val <= 1.0
        assert math.isfinite(lo)
        assert math.isfinite(hi)
        assert 0.0 <= lo <= hi <= 1.0

    # Pruned root actions outside top-M must get finite 0.0 values and never be chosen even in losing positions.
    chosen, vals, ci95 = _summarize_and_select(
        [[0.22, 0.24], [0.31, 0.29], [], []],
        priors=(0.50, 0.35, 0.10, 0.05),
        expanded_actions=[0, 1],
        config=SearchConfig(search_mode="tactical_tree", tree_branch_width=2, temperature=0.0),
        seed=9,
    )
    assert chosen == 1
    assert vals[2] == 0.0
    assert vals[3] == 0.0
    assert ci95[2] == (0.0, 1.0)


class _CountingSnapshot:
    def __init__(self, inner: managym.GameSnapshot, counter: list[int]) -> None:
        self._inner = inner
        self._counter = counter

    def restore(self, options: managym.RestoreOptions) -> _CountingManagymEnv:
        return _CountingManagymEnv(self._inner.restore(options), self._counter)


class _CountingManagymEnv:
    def __init__(self, inner: managym.Env, counter: list[int]) -> None:
        self._inner = inner
        self._counter = counter

    def snapshot(self) -> _CountingSnapshot:
        return _CountingSnapshot(self._inner.snapshot(), self._counter)

    def step(self, action: int) -> tuple[managym.Observation, float, bool, bool, dict[str, object]]:
        self._counter[0] += 1
        return self._inner.step(action)

    def is_game_over(self) -> bool:
        return self._inner.is_game_over()

    def winner_index(self) -> int | None:
        return self._inner.winner_index()

    def current_agent_index(self) -> int | None:
        return self._inner.current_agent_index()


def test_tactical_tree_uses_fewer_engine_steps_and_evals_than_24ply_rollout() -> None:
    deal = build_deals(elemental_decks()[:2], count=1, seed=19, decklists="closed")[0]
    env, obs = _advance_to_branchable_state(deal)
    hero_seat, opp_seat = int(obs.agent.player_index), int(obs.opponent.player_index)
    prior = resolve_search_player_spec(
        Path("unused.safetensors"),
        worlds=2,
        horizon_plies=2,
        belief_id="prior-only",
        runs_dir=Path(),
        format_id="elemental-test",
    ).prior
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    n_act = len(obs.action_space.actions)

    worlds_rollout = sample_opponent_worlds(env, belief, opp_seat=opp_seat, k=3, seed=55, revealed_counts=revealed)
    worlds_tree = sample_opponent_worlds(env, belief, opp_seat=opp_seat, k=3, seed=55, revealed_counts=revealed)

    with PolicyScope(agent) as scope:
        probs_root, _, _ = batched_eval(scope, obs_space=obs_space, observations=[obs])
        priors = probs_root[0]

        # Measure 24-ply rollout total engine steps.
        rollout_cfg = SearchConfig(worlds=3, horizon_plies=24, max_plies=240, prior_only=True)
        rollout_branches = _spawn_branches(worlds_rollout, num_actions=n_act, hero_idx=hero_seat, seed=55)
        _step_branches(rollout_branches, scope=scope, obs_space=obs_space, config=rollout_cfg)
        rollout_steps = sum(branch.steps for branch in rollout_branches)

        # Measure 2-ply tactical tree total engine steps and NN eval batch calls.
        tree_step_counter = [0]
        tree_eval_calls = [0]

        def _counting_eval(
            obs_batch: Sequence[managym.Observation],
        ) -> tuple[list[tuple[float, ...]], list[float]]:
            tree_eval_calls[0] += 1
            probs_b, vals_b, _ = batched_eval(scope, obs_space=obs_space, observations=obs_batch)
            return probs_b, vals_b

        wrapped_worlds = [_CountingManagymEnv(w, tree_step_counter) for w in worlds_tree]
        evaluate_tactical_tree_worlds(
            wrapped_worlds,
            root_priors=priors,
            hero_seat=hero_seat,
            eval_fn=_counting_eval,
            config=TacticalTreeConfig(branch_width=4, max_plies=2),
            seed=55,
        )

    assert tree_step_counter[0] > 0
    assert tree_step_counter[0] < rollout_steps
    assert tree_eval_calls[0] <= 2


def test_tactical_tree_player_registry_and_arena_cli_vs_rollout(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    ckpt_path = tmp_path / "tiny-policy.safetensors"
    save_policy(agent, obs_space, path=ckpt_path)

    # Verify PlayerHandle integration through jace.eval.players registry.
    spec = resolve_search_player_spec(
        ckpt_path,
        worlds=2,
        horizon_plies=None,
        belief_id="prior-only",
        runs_dir=tmp_path,
        format_id="elemental-tree-test",
        search_mode="tactical_tree",
        tree_branch_width=3,
        tree_max_plies=2,
        tree_tactical_max_plies=4,
    )
    player_slug = "tactical-tree-unit-test"
    register_player(player_slug, make_search_player_factory(spec, label="TacticalTree"))
    try:
        deal = build_deals(elemental_decks()[:2], count=1, seed=11, decklists="closed")[0]
        env, obs = _advance_to_branchable_state(deal)
        with open_player(player_slug, seed=7) as handle:
            assert handle.label == "TacticalTree"
            with pytest.raises(ValueError, match="requires env"):
                handle.select_action(obs)
            action = handle.select_action(obs, env=env)
            assert 0 <= action < len(obs.action_space.actions)
            probs, wdl = handle.evaluate(obs, env=env)
            assert len(probs) == len(obs.action_space.actions)
            assert sum(probs) == pytest.approx(1.0)
            assert wdl is None
    finally:
        unregister_player(player_slug)

    # Verify Arena CLI runs tactical_tree directly against 1-ply rollout and records both configs cleanly.
    rc = search_arena_main(
        [
            "match",
            "--runs-dir",
            str(tmp_path),
            "--format",
            "elemental-tree-vs-rollout",
            "--model-a",
            str(ckpt_path),
            "--model-b",
            str(ckpt_path),
            "--deals",
            "1",
            "--seed",
            "31",
            "--num-workers",
            "1",
            "--search-worlds",
            "2",
            "--search-mode",
            "tactical_tree",
            "--tree-branch-width",
            "3",
            "--tree-max-plies",
            "2",
            "--tree-tactical-max-plies",
            "4",
            "--belief-prior-only",
            "--search-worlds-b",
            "2",
            "--search-mode-b",
            "rollout",
            "--horizon-b",
            "1",
            "--belief-prior-only-b",
        ]
    )
    assert rc == 0
    records = load_match_records(ledger_path_for(tmp_path), format_id="elemental-tree-vs-rollout")
    assert len(records) == 1
    rec = records[0]
    expected_a = SearchConfigSummary(
        worlds=2,
        horizon=None,
        belief_id="prior-only",
        search_mode="tactical_tree",
        tree_branch_width=3,
        tree_max_plies=2,
        tree_tactical_max_plies=4,
    )
    expected_b = SearchConfigSummary(
        worlds=2,
        horizon=1,
        belief_id="prior-only",
        search_mode="rollout",
    )
    assert rec.search_config_a == expected_a
    assert rec.search_config_b == expected_b
    assert player_id_for("Stage2B", rec.search_config_a) == "Stage2B[tree:w2,m3,d2-4,prior-only]"
    assert player_id_for("Stage2B", rec.search_config_b) == "Stage2B[search:w2,h1,prior-only]"


def test_arena_cli_confidence_skip_and_prior_alpha_wiring(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    ckpt_path = tmp_path / "tiny-policy.safetensors"
    save_policy(agent, obs_space, path=ckpt_path)

    spec = resolve_search_player_spec(
        ckpt_path,
        worlds=2,
        horizon_plies=None,
        belief_id="prior-only",
        runs_dir=tmp_path,
        format_id="elemental-gated-test",
        search_mode="tactical_tree",
        confidence_skip_prob=0.85,
        prior_alpha=0.05,
    )
    assert spec.search.confidence_skip_prob == pytest.approx(0.85)
    assert spec.search.prior_alpha == pytest.approx(0.05)

    rc = search_arena_main(
        [
            "match",
            "--runs-dir",
            str(tmp_path),
            "--format",
            "elemental-gated-cli",
            "--model-a",
            str(ckpt_path),
            "--model-b",
            str(ckpt_path),
            "--deals",
            "1",
            "--seed",
            "37",
            "--num-workers",
            "1",
            "--search-worlds",
            "2",
            "--search-mode",
            "tactical_tree",
            "--tree-branch-width",
            "3",
            "--tree-max-plies",
            "2",
            "--confidence-skip-prob",
            "0.85",
            "--prior-alpha",
            "0.05",
            "--belief-prior-only",
            "--search-worlds-b",
            "2",
            "--search-mode-b",
            "rollout",
            "--horizon-b",
            "1",
            "--confidence-skip-prob-b",
            "0.9",
            "--prior-alpha-b",
            "0.02",
            "--belief-prior-only-b",
        ]
    )
    assert rc == 0
    records = load_match_records(ledger_path_for(tmp_path), format_id="elemental-gated-cli")
    assert len(records) == 1
    rec = records[0]
    assert rec.search_config_a == SearchConfigSummary(
        worlds=2,
        horizon=None,
        belief_id="prior-only",
        search_mode="tactical_tree",
        tree_branch_width=3,
        tree_max_plies=2,
        confidence_skip_prob=0.85,
        prior_alpha=0.05,
    )
    assert rec.search_config_b == SearchConfigSummary(
        worlds=2,
        horizon=1,
        belief_id="prior-only",
        search_mode="rollout",
        confidence_skip_prob=0.9,
        prior_alpha=0.02,
    )
    assert player_id_for("Stage2B", rec.search_config_a) == "Stage2B[tree:w2,m3,d2,skip0.85,a0.05,prior-only]"
    assert player_id_for("Stage2B", rec.search_config_b) == "Stage2B[search:w2,h1,skip0.9,a0.02,prior-only]"

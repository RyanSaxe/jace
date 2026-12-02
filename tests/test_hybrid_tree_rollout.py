from __future__ import annotations

import json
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
from jace.forks._tactical_tree import TacticalTreeConfig, evaluate_tactical_tree_worlds
from jace.forks.arena import main as search_arena_main
from jace.forks.arena import resolve_search_player_spec
from jace.forks.batch import batched_eval
from jace.forks.search import (
    SearchConfig,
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
    truncated: bool = False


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
        return self.obs_for(nxt), 0.0, nxt_spec.terminal, nxt_spec.truncated, {}

    def is_game_over(self) -> bool:
        return self._graph[self._state_id].terminal

    def winner_index(self) -> int | None:
        return self._graph[self._state_id].winner

    def current_agent_index(self) -> int | None:
        spec = self._graph[self._state_id]
        return None if spec.terminal else spec.actor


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


def _build_hybrid_rollout_graph() -> dict[str, _FakeNodeSpec]:
    # Hero is seat 0, opponent is seat 1.
    # Action 0 -> o0 (opp) -> l00 (1 rollout ply -> hero win 1.0), l01 (2 rollout plies -> truncated draw 0.5)
    # Action 1 -> o1 (opp) -> l10 (1 rollout ply -> hero loss 0.0), l11 (3 rollout plies -> live opp node r3)
    return {
        "root": _FakeNodeSpec(actor=0, transitions=("o0", "o1")),
        "o0": _FakeNodeSpec(actor=1, transitions=("l00", "l01")),
        "o1": _FakeNodeSpec(actor=1, transitions=("l10", "l11")),
        "l00": _FakeNodeSpec(actor=0, transitions=("win", "loss")),
        "l01": _FakeNodeSpec(actor=0, transitions=("l01_1", "loss")),
        "l01_1": _FakeNodeSpec(actor=1, transitions=("draw_trunc", "loss")),
        "l10": _FakeNodeSpec(actor=0, transitions=("loss", "win")),
        "l11": _FakeNodeSpec(actor=0, transitions=("r1", "loss")),
        "r1": _FakeNodeSpec(actor=1, transitions=("r2", "loss")),
        "r2": _FakeNodeSpec(actor=0, transitions=("r3", "loss")),
        "r3": _FakeNodeSpec(actor=1, transitions=("win", "loss")),
        "win": _FakeNodeSpec(actor=0, transitions=(), winner=0, terminal=True),
        "loss": _FakeNodeSpec(actor=0, transitions=(), winner=1, terminal=True),
        "draw_trunc": _FakeNodeSpec(actor=0, transitions=("win", "loss"), winner=None, truncated=True),
    }


def test_hybrid_leaf_rollout_batches_lockstep_stops_early_and_flips_perspective() -> None:
    graph = _build_hybrid_rollout_graph()
    priors_table: dict[str, tuple[float, ...]] = {
        "o0": (0.75, 0.25),
        "o1": (0.25, 0.75),
        "l00": (1.0, 0.0),
        "l01": (1.0, 0.0),
        "l01_1": (1.0, 0.0),
        "l10": (1.0, 0.0),
        "l11": (1.0, 0.0),
        "r1": (1.0, 0.0),
        "r2": (1.0, 0.0),
        "r3": (0.5, 0.5),
    }
    # r3 has actor=1 (opponent) with active value +0.6 -> hero win prob = 0.5 * (-0.6 + 1.0) = 0.2.
    signed_vals: dict[str, float] = {
        "o0": 0.0,
        "o1": 0.0,
        "l00": -0.4,
        "l01": -0.2,
        "l01_1": 0.0,
        "l10": 0.8,
        "l11": 0.6,
        "r1": 0.0,
        "r2": 0.0,
        "r3": 0.6,
    }
    batches: list[list[str]] = []

    def _eval(obs_list: Sequence[_FakeObs]) -> tuple[list[tuple[float, ...]], list[float]]:
        batches.append([obs.state_id for obs in obs_list])
        return (
            [priors_table[obs.state_id] for obs in obs_list],
            [signed_vals[obs.state_id] for obs in obs_list],
        )

    worlds = [_FakeTreeEnv(graph, "root"), _FakeTreeEnv(graph, "root")]
    # leaf_horizon=0 preserves exact direct value-head leaf evaluation (no rollout steps).
    _, scores_direct = evaluate_tactical_tree_worlds(
        worlds,
        root_priors=(0.5, 0.5),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=2, max_plies=2, opp_backup="minimax", leaf_horizon=0),
        seed=17,
    )
    assert [len(b) for b in batches] == [4, 8]
    assert scores_direct[0] == pytest.approx([0.3, 0.3])
    assert scores_direct[1] == pytest.approx([0.8, 0.8])

    # leaf_horizon=3 rolls out all 8 leaves in lockstep, stops early on terminal/truncated states,
    # and scores surviving r3 leaves in one final batched value pass with opponent perspective flip.
    batches.clear()
    _, scores_minimax = evaluate_tactical_tree_worlds(
        worlds,
        root_priors=(0.5, 0.5),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=2, max_plies=2, opp_backup="minimax", leaf_horizon=3),
        seed=17,
    )
    assert [len(b) for b in batches] == [4, 8, 4, 2, 2]
    assert set(batches[1]) == {"l00", "l01", "l10", "l11"}
    assert set(batches[2]) == {"l01_1", "r1"}
    assert set(batches[3]) == {"r2"}
    assert set(batches[4]) == {"r3"}
    assert scores_minimax[0] == pytest.approx([0.5, 0.5])
    assert scores_minimax[1] == pytest.approx([0.0, 0.0])

    # Expected opponent backup mixes rolled-out terminal + value-bootstrapped leaves by opp prior.
    _, scores_expected = evaluate_tactical_tree_worlds(
        worlds,
        root_priors=(0.5, 0.5),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=2, max_plies=2, opp_backup="expected", leaf_horizon=3),
        seed=17,
    )
    assert scores_expected[0] == pytest.approx([0.875, 0.875])
    assert scores_expected[1] == pytest.approx([0.15, 0.15])

    # When every leaf terminates before leaf_horizon, rollout stops early with no final value pass.
    batches.clear()
    _, scores_all_term = evaluate_tactical_tree_worlds(
        worlds,
        root_priors=(0.5, 0.5),
        hero_seat=0,
        eval_fn=_eval,
        config=TacticalTreeConfig(branch_width=2, max_plies=2, opp_backup="minimax", leaf_horizon=10),
        seed=17,
    )
    assert [len(b) for b in batches] == [4, 8, 4, 2, 2]
    assert scores_all_term[0] == pytest.approx([0.5, 0.5])
    assert scores_all_term[1] == pytest.approx([0.0, 0.0])


def test_hybrid_run_local_search_parity_gating_mmd_and_validation() -> None:
    with pytest.raises(ValueError, match="leaf_horizon"):
        TacticalTreeConfig(leaf_horizon=-1)

    deal = build_deals(elemental_decks()[:2], count=1, seed=19, decklists="closed")[0]
    env, obs = _advance_to_branchable_state(deal)
    digest_before = env.snapshot().state_digest
    hero_seat, opp_seat = int(obs.agent.player_index), int(obs.opponent.player_index)
    prior = resolve_search_player_spec(
        Path("unused.safetensors"),
        worlds=2,
        horizon_plies=2,
        belief_id="prior-only",
        runs_dir=Path(),
        format_id="elemental-hybrid-test",
    ).prior
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()

    with pytest.raises(ValueError, match="tree_leaf_horizon"):
        resolve_search_player_spec(
            Path("unused.safetensors"),
            worlds=2,
            horizon_plies=None,
            belief_id="prior-only",
            runs_dir=Path(),
            format_id="elemental-hybrid-test",
            search_mode="tactical_tree",
            tree_leaf_horizon=-1,
        )

    with PolicyScope(agent) as scope:
        for mode in ("tactical_tree", "rollout"):
            with pytest.raises(ValueError, match="tree_leaf_horizon"):
                run_local_search(
                    env,
                    obs,
                    scope=scope,
                    obs_space=obs_space,
                    belief=belief,
                    config=SearchConfig(worlds=2, search_mode=mode, tree_leaf_horizon=-1, prior_only=True),
                    seed=7,
                )

        # tree_leaf_horizon=0 must match default tactical_tree bit-for-bit.
        base_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=2,
                search_mode="tactical_tree",
                tree_branch_width=2,
                tree_max_plies=2,
                tree_opp_backup="expected",
                prior_only=True,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        zero_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=2,
                search_mode="tactical_tree",
                tree_branch_width=2,
                tree_max_plies=2,
                tree_opp_backup="expected",
                tree_leaf_horizon=0,
                prior_only=True,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        assert zero_res.chosen_action == base_res.chosen_action
        assert zero_res.action_values == base_res.action_values
        assert zero_res.action_ci95 == base_res.action_ci95
        assert zero_res.policy_priors == base_res.policy_priors
        assert zero_res.rollout_horizon == 2

        # Hybrid tree_leaf_horizon=3 runs cleanly without mutating root state and advances leaves further.
        hybrid_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=2,
                search_mode="tactical_tree",
                tree_branch_width=2,
                tree_max_plies=2,
                tree_opp_backup="expected",
                tree_leaf_horizon=3,
                prior_alpha=0.05,
                prior_only=True,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        assert env.snapshot().state_digest == digest_before
        assert hybrid_res.worlds_sampled == 2
        assert hybrid_res.rollout_horizon == 5
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in hybrid_res.action_values)

        # confidence_skip_prob skips hybrid search completely when prior exceeds threshold.
        skipped = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=2,
                search_mode="tactical_tree",
                tree_branch_width=2,
                tree_max_plies=2,
                tree_leaf_horizon=3,
                confidence_skip_prob=0.0,
                prior_only=True,
            ),
            seed=41,
            revealed_counts=revealed,
        )
        assert skipped.worlds_sampled == 0
        assert skipped.chosen_action == max(range(len(skipped.policy_priors)), key=lambda i: skipped.policy_priors[i])

        # Verify leaf_horizon > 0 advances real managym leaves beyond leaf_horizon == 0.
        worlds_0 = sample_opponent_worlds(env, belief, opp_seat=opp_seat, k=2, seed=41, revealed_counts=revealed)
        worlds_h = sample_opponent_worlds(env, belief, opp_seat=opp_seat, k=2, seed=41, revealed_counts=revealed)
        probs_root, _, _ = batched_eval(scope, obs_space=obs_space, observations=[obs])
        steps_0, steps_h = [0], [0]

        def _eval_batch(obs_batch: Sequence[managym.Observation]) -> tuple[list[tuple[float, ...]], list[float]]:
            probs_b, vals_b, _ = batched_eval(scope, obs_space=obs_space, observations=obs_batch)
            return probs_b, vals_b

        evaluate_tactical_tree_worlds(
            [_CountingManagymEnv(w, steps_0) for w in worlds_0],
            root_priors=probs_root[0],
            hero_seat=hero_seat,
            eval_fn=_eval_batch,
            config=TacticalTreeConfig(branch_width=2, max_plies=2, leaf_horizon=0),
            seed=41,
        )
        evaluate_tactical_tree_worlds(
            [_CountingManagymEnv(w, steps_h) for w in worlds_h],
            root_priors=probs_root[0],
            hero_seat=hero_seat,
            eval_fn=_eval_batch,
            config=TacticalTreeConfig(branch_width=2, max_plies=2, leaf_horizon=3),
            seed=41,
        )
        assert steps_h[0] > steps_0[0]

    # prior_alpha MMD pull still overrides small value differences in hybrid tree selection.
    chosen_no_alpha, _, _ = _summarize_and_select(
        [[0.50, 0.50], [0.52, 0.52]],
        priors=(0.90, 0.10),
        expanded_actions=[0, 1],
        config=SearchConfig(search_mode="tactical_tree", tree_leaf_horizon=3, prior_alpha=0.0),
        seed=5,
    )
    chosen_with_alpha, _, _ = _summarize_and_select(
        [[0.50, 0.50], [0.52, 0.52]],
        priors=(0.90, 0.10),
        expanded_actions=[0, 1],
        config=SearchConfig(search_mode="tactical_tree", tree_leaf_horizon=3, prior_alpha=0.05),
        seed=5,
    )
    assert chosen_no_alpha == 1
    assert chosen_with_alpha == 0


def test_hybrid_arena_cli_wiring_and_ledger_roundtrip(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    ckpt_path = tmp_path / "tiny-policy.safetensors"
    save_policy(agent, obs_space, path=ckpt_path)

    rc = search_arena_main(
        [
            "match",
            "--runs-dir",
            str(tmp_path),
            "--format",
            "elemental-hybrid-cli",
            "--model-a",
            str(ckpt_path),
            "--model-b",
            str(ckpt_path),
            "--deals",
            "1",
            "--seed",
            "43",
            "--num-workers",
            "1",
            "--search-worlds",
            "2",
            "--search-mode",
            "tactical_tree",
            "--tree-branch-width",
            "2",
            "--tree-max-plies",
            "2",
            "--tree-tactical-max-plies",
            "3",
            "--tree-opp-backup",
            "expected",
            "--tree-leaf-horizon",
            "2",
            "--confidence-skip-prob",
            "0.98",
            "--prior-alpha",
            "0.05",
            "--belief-prior-only",
            "--search-worlds-b",
            "2",
            "--search-mode-b",
            "tactical_tree",
            "--tree-branch-width-b",
            "2",
            "--tree-max-plies-b",
            "2",
            "--tree-leaf-horizon-b",
            "1",
            "--belief-prior-only-b",
        ]
    )
    assert rc == 0
    ledger = ledger_path_for(tmp_path)
    records = load_match_records(ledger, format_id="elemental-hybrid-cli")
    assert len(records) == 1
    rec = records[0]
    assert rec.search_config_a == SearchConfigSummary(
        worlds=2,
        horizon=None,
        belief_id="prior-only",
        search_mode="tactical_tree",
        tree_branch_width=2,
        tree_max_plies=2,
        tree_tactical_max_plies=3,
        tree_opp_backup="expected",
        tree_leaf_horizon=2,
        confidence_skip_prob=0.98,
        prior_alpha=0.05,
    )
    assert rec.search_config_b == SearchConfigSummary(
        worlds=2,
        horizon=None,
        belief_id="prior-only",
        search_mode="tactical_tree",
        tree_branch_width=2,
        tree_max_plies=2,
        tree_leaf_horizon=1,
    )
    assert (
        player_id_for("Stage2B", rec.search_config_a)
        == "Stage2B[tree:w2,m2,d2-3,h2,expected,skip0.98,a0.05,prior-only]"
    )
    assert player_id_for("Stage2B", rec.search_config_b) == "Stage2B[tree:w2,m2,d2,h1,prior-only]"

    # Older ledger lines without tree_leaf_horizon decode cleanly to 0 with unchanged player_id.
    raw = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    del raw["search_config_a"]["tree_leaf_horizon"]
    raw["match_id"] = "legacy-record"
    legacy_ledger = tmp_path / "legacy.jsonl"
    legacy_ledger.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    legacy_rec = load_match_records(legacy_ledger)[0]
    assert legacy_rec.search_config_a is not None
    assert legacy_rec.search_config_a.tree_leaf_horizon == 0
    assert (
        player_id_for("Stage2B", legacy_rec.search_config_a)
        == "Stage2B[tree:w2,m2,d2-3,expected,skip0.98,a0.05,prior-only]"
    )

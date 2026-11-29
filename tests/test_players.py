"""Behavior tests for the unified `jace.eval.players` registry across eval, Arena, train, and Studio."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import managym
import pytest

from jace.eval import (
    AdaptiveEvalConfig,
    build_deals,
    elemental_decks,
    is_registered_player,
    open_player,
    parse_opponent_specs,
    play_deals_parallel,
    play_match,
    register_player,
    registered_players,
    resolve_player_spec,
    unregister_player,
)
from jace.eval.arena import run_arena_match
from jace.studio.analysis import run_action_playouts
from jace.studio.inference import InferenceEngine
from jace.train.full_data import _parse_args as parse_full_data_args
from jace.train.harness import evaluate_checkpoints

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


class _FirstLegalEnvCheckingHandle:
    label = "First Legal"
    needs_decision_memory = False

    def __init__(self, *, env_seen: list[bool]) -> None:
        self._env_seen = env_seen

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        self._env_seen.append(env is not None)
        if not obs.action_space.actions:
            msg = "no legal actions"
            raise RuntimeError(msg)
        return 0

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        env: managym.Env | None = None,
    ) -> tuple[list[float], dict[str, float] | None]:
        count = len(obs.action_space.actions)
        if count <= 0:
            return [], None
        chosen = self.select_action(obs, env=env)
        probs = [0.0] * count
        probs[chosen] = 1.0
        return probs, None


def test_registry_builtins_custom_registration_and_fail_fast(tmp_path: Path) -> None:
    assert "heuristic" in registered_players()
    assert "random" in registered_players()
    assert resolve_player_spec("heuristic") == "heuristic"
    assert resolve_player_spec("RANDOM") == "random"
    assert parse_opponent_specs("heuristic, random") == ("heuristic", "random")
    assert parse_opponent_specs("none") == ()
    assert parse_opponent_specs("") == ()

    with pytest.raises(FileNotFoundError, match="unknown player or missing checkpoint"):
        resolve_player_spec("does-not-exist", runs_dir=tmp_path)

    with pytest.raises(ValueError, match="non-empty"):
        resolve_player_spec("   ")

    with pytest.raises(ValueError, match="invalid player name"):
        register_player("bad name!", lambda **_: open_player("heuristic"))


def test_custom_registered_player_works_across_eval_arena_and_studio(tmp_path: Path) -> None:
    env_seen: list[bool] = []
    name = "test-first-legal"

    @contextmanager
    def _factory(*, seed: int = 0, deterministic: bool = True) -> Generator[_FirstLegalEnvCheckingHandle]:
        _ = seed, deterministic
        yield _FirstLegalEnvCheckingHandle(env_seen=env_seen)

    register_player(name, _factory)
    try:
        assert is_registered_player(name)
        assert resolve_player_spec(name) == name

        # 1. Direct play_match passes the live managym.Env to PlayerHandle.select_action.
        deals = build_deals(elemental_decks()[:2], count=1, seed=19, decklists="closed")
        with open_player(name) as custom, open_player("heuristic") as heur:
            score = play_match(custom, heur, deals=deals, max_actions=200)
        assert score.games == 2
        assert env_seen
        assert all(env_seen)

        # 2. Parallel evaluator + Arena run directly on the registered custom player (in-process worker).
        results = play_deals_parallel(name, "heuristic", deals=deals, num_workers=1, seed=19, max_actions=200)
        assert len(results) == 1
        assert results[0].decisions_a > 0

        rec = run_arena_match(
            tmp_path,
            format_id="registry-test",
            model_a=name,
            model_b="heuristic",
            deals=1,
            seed=19,
            num_workers=1,
            max_actions=200,
        )
        assert rec.model_a == name
        assert rec.wins_a + rec.losses_a + rec.draws == 2

        # 3. Studio InferenceEngine and action playouts resolve the registered player with no WDL fabrication.
        setup = deals[0].game_setup(swapped=False)
        env = managym.Env(seed=19, skip_trivial=True)
        obs, _ = env.reset(setup)
        engine = InferenceEngine(tmp_path)
        probs, wdls, device, warn = engine.evaluate_batch_full(
            [obs], run_id="unused-run", checkpoint_name=name, hero_seats=[0]
        )
        assert device == "cpu"
        assert warn is None
        assert len(probs) == 1
        assert probs[0][0] == pytest.approx(1.0)
        assert wdls == [None]

        env_seen.clear()
        playout = run_action_playouts(
            engine,
            env,
            obs=obs,
            run_id="unused-run",
            hero_seat=0,
            model_ref=name,
            deals=1,
            action_indices=[0],
            seed=19,
            max_plies=8,
        )
        assert playout["model_ref"] == name
        assert env_seen
        assert all(env_seen)
    finally:
        unregister_player(name)
    assert not is_registered_player(name)


def test_train_cli_eval_opponents_and_harness_fail_fast(tmp_path: Path) -> None:
    base_args = [
        "--run-id",
        "smoke",
        "--runs-dir",
        str(tmp_path / "runs"),
        "--decks-path",
        str(tmp_path / "decks.parquet"),
    ]
    cfg = parse_full_data_args([*base_args, "--eval-opponents", "heuristic,random"])
    assert cfg.eval_opponents == ("heuristic", "random")

    cfg_none = parse_full_data_args([*base_args, "--eval-opponents", "none"])
    assert cfg_none.eval_opponents == ()

    fake_ckpt = tmp_path / "missing.safetensors"
    with pytest.raises(FileNotFoundError, match="unknown player or missing checkpoint"):
        evaluate_checkpoints(
            fake_ckpt,
            fake_ckpt,
            eval_opponents=("nonexistent-bot",),
            num_workers=1,
            config=AdaptiveEvalConfig(stages=(1,)),
        )

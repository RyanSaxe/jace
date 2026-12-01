import copy
import pickle

import numpy as np
import pytest

from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.rl.rollout import (
    DeckSource,
    GameErrorPolicy,
    RolloutBatch,
    RolloutCollector,
    RolloutCollectorConfig,
    _GameErrorTracker,
    collect_snapshot_rollout,
)


def test_deck_source_validates_population_and_admits_decks() -> None:
    decks = tuple(deck for _, deck in elemental_decks()[:3])
    source = DeckSource(decks=decks, decklists="closed", sampling="uniform-distinct-v1")
    source.check()
    assert len(source.players()) == 3
    assert len(source.digest) == 64

    with pytest.raises(ValueError, match="at least one deck"):
        DeckSource(decks=())
    with pytest.raises(ValueError, match="distinct decks"):
        DeckSource(decks=(decks[0], decks[0]), sampling="uniform-distinct-v1")
    with pytest.raises(ValueError, match="aligned with decks"):
        DeckSource(decks=decks, entry_ids=("only-one",))


def test_rollout_collector_self_play_snapshot_and_error_tracker() -> None:
    agent, obs_spec = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    opp = copy.deepcopy(agent)
    decks = tuple(deck for _, deck in elemental_decks()[:4])
    source = DeckSource(decks=decks, decklists="closed", sampling="uniform-independent-v1")

    cfg = RolloutCollectorConfig(num_envs=4, seed=19, native_workers=2)
    with RolloutCollector(obs_spec, cfg, deck_source=source) as collector:
        first = collector.collect(agent, steps_per_env=8)
        second = collector.collect(agent, steps_per_env=8)
    assert bool(first.dones[-1, 0])
    assert bool(second.dones[-1, 0])
    assert int(first.dones.sum()) >= 8
    assert float(first.rewards.sum()) == pytest.approx(0.0)

    merged = RolloutBatch.concatenate([first, second])
    restored = pickle.loads(pickle.dumps(merged))  # noqa: S301 -- verifies multiprocessing IPC pickle round-trip
    assert restored.observations.batch_size == merged.actions.shape[0]
    np.testing.assert_array_equal(restored.actions, merged.actions)

    snap = collect_snapshot_rollout(
        agent,
        opp,
        obs_spec=obs_spec,
        deck_source=source,
        cfg=cfg,
        steps_per_env=8,
        rng=np.random.default_rng(7),
    )
    assert bool(snap.dones[-1, 0])
    assert int(snap.dones.sum()) >= 4

    tracker = _GameErrorTracker(GameErrorPolicy(threshold=0.25, window=4, warmup=4), label="test")
    tracker.record(failed=False)
    tracker.record(failed=False)
    tracker.record(failed=True, seed=1, outcome="engine_error", error="boom")
    with pytest.raises(RuntimeError, match="exceeded game error threshold"):
        tracker.record(failed=True, seed=2, outcome="engine_error", error="boom2")

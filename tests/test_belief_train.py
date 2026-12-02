"""Smoke tests for real-game `BeliefNet` and `DeckScorer` training CLI (`jace.train.belief`)."""

from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest
import torch

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    HISTORY_EVENT_DIM,
    MAX_HISTORY_STEPS,
    BeliefNet,
    fit_format_prior,
    load_belief_net,
)
from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks, load_human_deck_catalog
from jace.eval.deals import build_human_deals
from jace.storage.gameplay import RunLayout
from jace.train._belief_data import _merge_shards, _pack_shard, _worker_collect, collect_belief_dataset
from jace.train.belief import BeliefExperimentConfig, run_belief_experiment
from jace.train.belief_stream import BeliefStreamSpec, BeliefStreamTrainer
from jace.train.full_data import FullDataConfig, run_full_data_training


def _write_tiny_deck_catalog(path: Path) -> None:
    decks = [deck.main for _, deck in elemental_decks()[:4]]
    names = tuple(sorted({name for d in decks for name in d}))
    idx = {name: i for i, name in enumerate(names)}
    mat = torch.zeros((len(decks), len(names)), dtype=torch.uint8)
    for r, deck in enumerate(decks):
        for name, qty in deck.items():
            mat[r, idx[name]] = int(qty)
    split_key = torch.tensor([0, 1, 5000, 6000], dtype=torch.int64)
    payload = {
        "names": list(names),
        "tensors": {"decks": mat, "pools": mat.clone(), "split_key": split_key},
    }
    torch.save(payload, path)


def test_run_belief_experiment_trains_and_saves_artifacts(tmp_path: Path) -> None:
    decks_path = tmp_path / "tiny_decks.pt"
    _write_tiny_deck_catalog(decks_path)
    out_dir = tmp_path / "out"
    summary = run_belief_experiment(
        BeliefExperimentConfig(
            decks_path=decks_path,
            out_dir=out_dir,
            format_id="tiny-test",
            checkpoint=None,
            train_games=2,
            val_games=2,
            collect_workers=1,
            sample_stride=3,
            max_actions=60,
            hidden_dim=16,
            epochs=2,
            batch_size=16,
            deck_scorer_epochs=2,
            device="cpu",
            seed=17,
            arena_deals=0,
        )
    )
    belief_dir = out_dir / "belief" / "tiny-test"
    assert (belief_dir / "prior.pt").is_file()
    assert (belief_dir / "belief_net.pt").is_file()
    assert (belief_dir / "deck_scorer.pt").is_file()
    assert (out_dir / "experiment_summary.json").is_file()
    assert isinstance(summary["train_rows"], int)
    assert summary["train_rows"] > 0
    assert isinstance(summary["val_rows"], int)
    assert summary["val_rows"] > 0
    belief_val = summary["belief_val"]
    assert isinstance(belief_val, dict)
    assert {"unconditioned_mean_prior", "bayesian_pool_prior", "trained_belief_net"} <= set(belief_val)


def test_run_belief_experiment_gru_mode_saves_and_restores_gru_checkpoint(tmp_path: Path) -> None:
    decks_path = tmp_path / "tiny_decks.pt"
    _write_tiny_deck_catalog(decks_path)
    out_dir = tmp_path / "out_gru"
    summary = run_belief_experiment(
        BeliefExperimentConfig(
            decks_path=decks_path,
            out_dir=out_dir,
            format_id="tiny-gru",
            checkpoint=None,
            train_games=2,
            val_games=2,
            collect_workers=1,
            sample_stride=3,
            max_actions=60,
            hidden_dim=16,
            belief_history_mode="gru",
            epochs=2,
            batch_size=16,
            deck_scorer_epochs=1,
            device="cpu",
            seed=29,
            arena_deals=0,
        )
    )
    assert summary["belief_history_mode"] == "gru"
    ckpt = out_dir / "belief" / "tiny-gru" / "belief_net.pt"
    reloaded = load_belief_net(ckpt)
    assert reloaded.history_mode == "gru"
    assert reloaded.use_history is True


def test_full_data_live_belief_stream_and_policy_aux_memory(tmp_path: Path) -> None:
    decks_path = tmp_path / "tiny_decks.pt"
    _write_tiny_deck_catalog(decks_path)
    layout = run_full_data_training(
        FullDataConfig(
            runs_dir=tmp_path / "runs",
            experiment="test-belief-stream",
            run_id="smoke-aux",
            decks_path=decks_path,
            updates=2,
            num_envs=4,
            steps_per_env=8,
            minibatch_size=16,
            hidden_dim=16,
            attention_layers=1,
            collect_workers=0,
            native_workers=2,
            collect_device="cpu",
            learn_device="cpu",
            eval_every=2,
            eval_deals=1,
            eval_workers=1,
            forensics_deals=1,
            probe_count=2,
            record_train_fraction=1.0,
            snapshot_fraction=0.0,
            dense_early_checkpoints=False,
            belief_stream=BeliefStreamSpec(
                enabled=True,
                every=1,
                steps_per_update=2,
                batch_size=16,
                hidden_dim=16,
                eval_games=2,
                policy_aux_weight=0.1,
                policy_aux_batch_size=8,
            ),
            seed=23,
        )
    )
    belief_dir = layout.root / "belief"
    assert (belief_dir / "prior.pt").is_file()
    assert (belief_dir / "belief_net.pt").is_file()
    assert (belief_dir / "deck_scorer.pt").is_file()
    metrics_lines = layout.metrics_path.read_text(encoding="utf-8").splitlines()
    assert any('"kind": "belief_stream"' in line for line in metrics_lines)
    assert any('"deck_scorer_stream_train_loss"' in line for line in metrics_lines)
    assert any('"belief_policy_aux_loss"' in line for line in metrics_lines)
    assert any('"kind": "belief_eval"' in line for line in metrics_lines)
    assert any('"deck_scorer_val_bce"' in line for line in metrics_lines)


def _count_tensors(obj: object) -> int:
    if isinstance(obj, torch.Tensor):
        return 1
    if is_dataclass(obj) and not isinstance(obj, type):
        return sum(_count_tensors(getattr(obj, f.name)) for f in fields(obj))
    if isinstance(obj, (list, tuple)):
        return sum(_count_tensors(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_count_tensors(val) for val in obj.values())
    return 0


def test_worker_collect_packs_constant_tensor_count_shard(tmp_path: Path) -> None:
    decks_path = tmp_path / "tiny_decks.pt"
    _write_tiny_deck_catalog(decks_path)
    catalog = load_human_deck_catalog(decks_path)
    deals = build_human_deals(catalog, split="train", count=3, seed=11, decklists="closed")

    shard_one = _worker_collect((None, deals[:1], catalog.card_names, 11, 60, 2, MAX_HISTORY_STEPS, True))
    shard_three = _worker_collect((None, deals, catalog.card_names, 11, 60, 2, MAX_HISTORY_STEPS, True))

    assert shard_three.turns.numel() > shard_one.turns.numel() > 0
    assert _count_tensors(shard_one) == _count_tensors(shard_three)
    assert _count_tensors(shard_three) <= 16


def test_collect_belief_dataset_multiworker_merges_valid_packed_shards(tmp_path: Path) -> None:
    decks_path = tmp_path / "tiny_decks.pt"
    _write_tiny_deck_catalog(decks_path)
    catalog = load_human_deck_catalog(decks_path)
    prior = fit_format_prior("tiny-test", catalog.card_names, catalog.train_decks)

    ds = collect_belief_dataset(
        catalog=catalog,
        prior=prior,
        split="train",
        num_games=4,
        seed=19,
        num_workers=2,
        max_actions=60,
        sample_stride=2,
        deterministic=True,
    )
    ds_repeat = collect_belief_dataset(
        catalog=catalog,
        prior=prior,
        split="train",
        num_games=4,
        seed=19,
        num_workers=2,
        max_actions=60,
        sample_stride=2,
        deterministic=True,
    )

    n_rows = int(ds.turns.numel())
    n_cards = len(prior.card_names)
    assert n_rows > 0
    assert ds.deck_priors.shape == (n_rows, n_cards)
    assert ds.revealed_counts.shape == (n_rows, n_cards)
    assert ds.target_deck_copies.shape == (n_rows, n_cards)
    assert ds.target_hand_copies.shape == (n_rows, n_cards)
    assert ds.gameplay_signals.shape == (n_rows, GAMEPLAY_SIGNAL_DIM)
    assert ds.opp_hand_sizes.shape == (n_rows,)
    assert ds.opp_library_sizes.shape == (n_rows,)
    assert ds.opp_hand_sizes.dtype == torch.int64
    assert ds.opp_library_sizes.dtype == torch.int64
    assert ds.turns.dtype == torch.int64
    assert ds.history is not None
    assert ds.history.events.shape == (n_rows, MAX_HISTORY_STEPS, HISTORY_EVENT_DIM)
    assert ds.history.card_ids.shape == (n_rows, MAX_HISTORY_STEPS)
    assert ds.history.mask.shape == (n_rows, MAX_HISTORY_STEPS)
    assert ds.history.mask.dtype == torch.bool
    assert ds.history.earlier_deck is None
    assert ds.matchup_my_decks.shape == (8, n_cards)
    assert ds.matchup_opp_decks.shape == (8, n_cards)
    assert ds.matchup_outcomes.shape == (8,)

    assert torch.equal(ds.revealed_counts, ds_repeat.revealed_counts)
    assert torch.equal(ds.turns, ds_repeat.turns)
    assert ds_repeat.history is not None
    assert torch.equal(ds.history.events, ds_repeat.history.events)

    model = BeliefNet(signal_dim=GAMEPLAY_SIGNAL_DIM, hidden_dim=16)
    pred_deck, pred_hand = model(
        ds.deck_priors[:4],
        ds.revealed_counts[:4],
        ds.gameplay_signals[:4],
        ds.opp_hand_sizes[:4],
        ds.opp_library_sizes[:4],
        copy_limits=prior.copy_limits,
        history=ds.history.slice_rows(torch.arange(4)),
    )
    assert pred_deck.shape == (4, n_cards)
    assert pred_hand.shape == (4, n_cards)

    # Empty worker shards merge cleanly alongside non-empty shards; all-empty raises.
    deals = build_human_deals(catalog, split="train", count=1, seed=19, decklists="closed")
    non_empty = _worker_collect((None, deals, catalog.card_names, 19, 60, 2, MAX_HISTORY_STEPS, True))
    empty = _pack_shard((), (), num_cards=n_cards)
    merged = _merge_shards((empty, non_empty), prior=prior, seed=19)
    assert merged.turns.numel() == non_empty.turns.numel()
    assert merged.history is not None
    with pytest.raises(RuntimeError, match="zero decision rows"):
        _merge_shards((empty,), prior=prior, seed=19)


def _assert_state_close(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    *,
    skip_prefix: str | None = None,
) -> None:
    for key, val in expected.items():
        if skip_prefix is not None and key.startswith(skip_prefix):
            continue
        assert torch.allclose(actual[key], val), f"mismatch at {key}"


def test_belief_stream_trainer_persists_weights_across_resume(tmp_path: Path) -> None:
    decks_path = tmp_path / "tiny_decks.pt"
    _write_tiny_deck_catalog(decks_path)
    catalog = load_human_deck_catalog(decks_path)
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1)
    layout = RunLayout.for_root(tmp_path / "runs" / "resume-test" / "r1").ensure_dirs()
    spec = BeliefStreamSpec(enabled=True, hidden_dim=16, eval_games=0)

    torch.manual_seed(11)
    trainer = BeliefStreamTrainer(
        spec,
        catalog=catalog,
        obs_space=obs_space,
        agent=agent,
        layout=layout,
        device="cpu",
        seed=11,
    )
    with torch.no_grad():
        for param in (*trainer.belief_net.parameters(), *trainer.deck_scorer.parameters()):
            param.add_(0.37)
    saved_belief = {k: v.detach().clone() for k, v in trainer.belief_net.state_dict().items()}
    saved_deck_scorer = {k: v.detach().clone() for k, v in trainer.deck_scorer.state_dict().items()}
    trainer.save_checkpoints()

    # Fresh seed with resume=True reloads exact saved belief_net and deck_scorer weights (including program encoder).
    torch.manual_seed(999)
    resumed = BeliefStreamTrainer(
        spec,
        catalog=catalog,
        obs_space=obs_space,
        agent=agent,
        layout=layout,
        device="cpu",
        seed=999,
        resume=True,
    )
    _assert_state_close(resumed.belief_net.state_dict(), saved_belief)
    _assert_state_close(resumed.deck_scorer.state_dict(), saved_deck_scorer)

    # Legacy checkpoints without program_encoder_state still reload all non-embedding weights cleanly.
    belief_ckpt = layout.root / "belief" / "belief_net.pt"
    legacy_payload = torch.load(belief_ckpt, map_location="cpu", weights_only=True)
    legacy_payload.pop("program_encoder_state", None)
    torch.save(legacy_payload, belief_ckpt)
    legacy_resumed = BeliefStreamTrainer(
        spec,
        catalog=catalog,
        obs_space=obs_space,
        agent=agent,
        layout=layout,
        device="cpu",
        seed=555,
        resume=True,
    )
    _assert_state_close(legacy_resumed.belief_net.state_dict(), saved_belief, skip_prefix="embedding.")

    # Without resume=True, startup initializes fresh weights rather than reloading.
    fresh = BeliefStreamTrainer(
        spec,
        catalog=catalog,
        obs_space=obs_space,
        agent=agent,
        layout=layout,
        device="cpu",
        seed=777,
        resume=False,
    )
    assert not torch.allclose(
        fresh.belief_net.state_dict()["scalar_encoder.0.weight"],
        saved_belief["scalar_encoder.0.weight"],
    )

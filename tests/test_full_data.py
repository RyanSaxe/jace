"""Unit tests for 17Lands human-deck loading, even-odds matching, gradient agreement, and resume.

Verifies deterministic held-out splitting, card-pool subset filtering, mirrored deal
building, and AlphaStar-style even-odds snapshot weights on synthetic decks without
touching production datasets. Also exercises cosine gradient-agreement tracking and
atomic checkpoint-resume round-trips on tiny models.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from torch import nn

from jace.collect.agent import build_agent
from jace.collect.decks import (
    build_curriculum_deck_source,
    build_human_deck_source,
    curriculum_blend_spec,
    load_human_deck_catalog,
    needs_curriculum_refresh,
    nested_card_pools,
    parse_curriculum_stages,
    row_to_deck,
    sample_human_decks,
    top_card_pool,
)
from jace.collect.pool import MultiProcessCollector, WorkerPoolConfig
from jace.eval.cross_set import CrossSetEvalResult
from jace.eval.deals import build_deals, build_human_deals, elemental_decks
from jace.modules import default_device_name, device_named
from jace.policy import load_policy
from jace.rl.diagnostics import GradientAgreementTracker, snapshot_win_rate
from jace.rl.ema import EmaWeights
from jace.rl.pool import SnapshotPool
from jace.storage.gameplay import create_run, load_resume_state, save_policy_checkpoint, save_resume_state
from jace.train.full_data import (
    FullDataConfig,
    _evaluate_full_data,
    _handle_eval_or_resume,
    _parse_args,
    _run_cross_set_eval,
    should_run_cross_set_eval,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_synthetic_decks_pt(path: Path) -> Path:
    names = ["Plains", "Mountain", "CardA", "CardB", "CardC"]
    decks = torch.tensor(
        [
            [8, 9, 4, 0, 0],
            [9, 8, 3, 1, 0],
            [8, 9, 2, 2, 0],
            [9, 8, 1, 0, 3],
            [8, 9, 4, 0, 0],
            [9, 8, 0, 2, 2],
            [8, 9, 3, 1, 0],
            [9, 8, 2, 0, 2],
            [8, 9, 4, 0, 0],
            [9, 8, 1, 3, 0],
        ],
        dtype=torch.uint8,
    )
    pools = decks.clone()
    pools[:, 4] += 1
    split_key = torch.tensor([10, 50, 150, 200, 300, 400, 500, 600, 700, 800], dtype=torch.int16)
    torch.save(
        {
            "names": names,
            "tensors": {
                "decks": decks,
                "pools": pools,
                "wins": torch.zeros(10, dtype=torch.int16),
                "losses": torch.zeros(10, dtype=torch.int16),
                "split_key": split_key,
            },
        },
        path,
    )
    return path


def test_human_deck_catalog_split_filter_and_deals(tmp_path: Path) -> None:
    cache = _write_synthetic_decks_pt(tmp_path / "decks.pt")
    catalog = load_human_deck_catalog(cache, held_out_share=0.1)
    assert catalog.card_names == ("Plains", "Mountain", "CardA", "CardB", "CardC")
    assert catalog.held_out_decks.shape == (2, 5)
    assert catalog.train_decks.shape == (8, 5)

    first = row_to_deck(catalog.train_decks[0], catalog.train_sideboards[0], card_names=catalog.card_names)
    assert first.main["Plains"] == 8
    assert first.sideboard["CardC"] == 1

    top3 = top_card_pool(catalog, card_count=3)
    assert {"Plains", "Mountain", "CardA"} == top3
    filtered = sample_human_decks(catalog, split="train", count=2, seed=7, allowed_cards=top3)
    assert len(filtered) == 2
    for _, deck in filtered:
        assert set(deck.main).issubset(top3)

    deals = build_human_deals(catalog, split="held_out", count=1, seed=42)
    assert len(deals) == 1
    assert deals[0].decklists == "closed"
    assert deals[0].deck_a_name != deals[0].deck_b_name

    source = build_human_deck_source(catalog, count=4, seed=9)
    assert len(source.decks) == 4
    assert source.decklists == "closed"


def test_even_odds_snapshot_pool_weighting_and_state_roundtrip() -> None:
    pool = SnapshotPool(max_size=4, matching="even_odds", ema_alpha=1.0)
    m1 = nn.Linear(2, 2)
    m2 = nn.Linear(2, 2)
    pool.add(m1, update=10)
    pool.add(m2, update=20)

    # Mark snapshot 10 as a 95% blowout and snapshot 20 as an even 50% match.
    pool.record_outcome(10, win_rate=0.95)
    pool.record_outcome(20, win_rate=0.50)
    weights = pool.sampling_weights()
    assert weights[1] > 4.0 * weights[0]
    assert np.isclose(weights.sum(), 1.0)

    exported = pool.export_state()
    restored = SnapshotPool(max_size=4, matching="even_odds", ema_alpha=1.0)
    restored.restore_state(exported)
    assert restored.updates == (10, 20)
    assert restored.win_rates == pytest.approx({10: 0.95, 20: 0.50})


def test_gradient_agreement_tracker_and_snapshot_win_rate() -> None:
    tracker = GradientAgreementTracker()
    param = nn.Parameter(torch.zeros(4))

    tracker.begin_update()
    unused = nn.Parameter(torch.zeros(2))
    param.grad = torch.tensor([1.0, 0.0, 0.0, 0.0])
    tracker.accumulate([param, unused])
    assert tracker.finish_update() is None

    tracker.begin_update()
    param.grad = torch.tensor([2.0, 0.0, 0.0, 0.0])
    unused.grad = torch.zeros(2)
    tracker.accumulate([param, unused])
    assert tracker.finish_update() == pytest.approx(1.0)

    tracker.begin_update()
    param.grad = torch.tensor([-3.0, 0.0, 0.0, 0.0])
    unused.grad = None
    tracker.accumulate([param, unused])
    assert tracker.finish_update() == pytest.approx(-1.0)

    rewards = np.array([0.0, 1.0, 0.0, -1.0, 0.0], dtype=np.float32)
    dones = np.array([False, True, False, True, True], dtype=bool)
    assert snapshot_win_rate(rewards, dones) == pytest.approx(0.5)


def test_resume_state_roundtrip(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    pool = SnapshotPool(max_size=4, matching="even_odds")
    pool.add(agent, update=10)
    pool.record_outcome(10, win_rate=0.6)

    layout = create_run(runs_dir=tmp_path, experiment="exp", run_id="r1", config={"ok": True})
    save_policy_checkpoint(agent, obs_space=obs_space, layout=layout, iteration=20)
    save_resume_state(layout, iteration=20, optimizer=optimizer, snapshot_pool=pool)

    fresh_agent, _ = build_agent(hidden_dim=16, attention_layers=1)
    fresh_opt = torch.optim.Adam(fresh_agent.parameters(), lr=5e-4)
    fresh_pool = SnapshotPool(max_size=4, matching="even_odds")
    completed = load_resume_state(layout, agent=fresh_agent, optimizer=fresh_opt, snapshot_pool=fresh_pool)

    assert completed == 20
    assert fresh_pool.updates == (10,)
    assert fresh_pool.win_rates[10] == pytest.approx(0.52)
    for key, val in agent.state_dict().items():
        assert torch.allclose(fresh_agent.state_dict()[key], val)


def test_multiprocess_collector_surfaces_worker_error(tmp_path: Path) -> None:
    cfg = WorkerPoolConfig(
        num_workers=1,
        envs_per_worker=1,
        steps_per_env=4,
        hidden_dim=16,
        attention_layers=1,
        human_decks_path=tmp_path / "missing-decks.pt",
    )
    with pytest.raises(RuntimeError, match="FileNotFoundError"):
        MultiProcessCollector(cfg)


def test_nested_curriculum_pools_and_smooth_blending(tmp_path: Path) -> None:
    cache = _write_synthetic_decks_pt(tmp_path / "decks.pt")
    catalog = load_human_deck_catalog(cache, held_out_share=0.1)
    stages = parse_curriculum_stages("3:0,4:10,5:25")
    assert stages == ((3, 0), (4, 10), (5, 25))
    pools = nested_card_pools(catalog, sizes=(3, 4, 5))
    assert pools[3] <= pools[4] <= pools[5]

    assert curriculum_blend_spec(10, stages=stages, blend_updates=10) == (3, 3, 1.0)
    assert curriculum_blend_spec(15, stages=stages, blend_updates=10) == (3, 4, pytest.approx(0.5))
    assert curriculum_blend_spec(20, stages=stages, blend_updates=10) == (3, 4, pytest.approx(1.0))
    assert needs_curriculum_refresh(15, stages=stages, blend_updates=10)
    assert not needs_curriculum_refresh(21, stages=stages, blend_updates=10)

    stage_pools = tuple((size, start_u, pools[size]) for size, start_u in stages)
    blended = build_curriculum_deck_source(
        catalog, count=10, seed=3, update_idx=15, stage_pools=stage_pools, blend_updates=10
    )
    assert len(blended.decks) == 10


def test_default_device_prefers_cuda_then_mps_then_cpu() -> None:
    assert default_device_name(cuda_available=lambda: True, mps_available=lambda: True) == "cuda"
    assert device_named("auto", cuda_available=lambda: True, mps_available=lambda: True) == torch.device("cuda")

    assert default_device_name(cuda_available=lambda: False, mps_available=lambda: True) == "mps"
    assert device_named("auto", cuda_available=lambda: False, mps_available=lambda: True) == torch.device("mps")

    assert default_device_name(cuda_available=lambda: False, mps_available=lambda: False) == "cpu"
    assert device_named("auto", cuda_available=lambda: False, mps_available=lambda: False) == torch.device("cpu")
    assert device_named("cpu", cuda_available=lambda: True, mps_available=lambda: True) == torch.device("cpu")


def test_evaluate_full_data_logs_live_scores_only_when_ema_active(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    deals = build_deals(elemental_decks(), count=1, seed=7)
    cfg = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="dual-eval",
        decks_path=tmp_path / "unused.pt",
        eval_workers=1,
        seed=7,
    )
    layout = create_run(runs_dir=tmp_path, experiment="exp", run_id="dual-eval", config={"ok": True})

    plain_payload = _evaluate_full_data(
        agent,
        agent,
        obs_space=obs_space,
        layout=layout,
        iteration=0,
        held_out_deals=deals,
        forensics_deals=deals,
        probes=(),
        cfg=cfg,
        optimizer=optimizer,
        snapshot_pool=None,
        ema_weights=None,
        record_games=False,
    )
    assert "live_held_out_det" not in plain_payload
    assert "ensemble_held_out_det" not in plain_payload

    ema_payload = _evaluate_full_data(
        agent,
        agent,
        obs_space=obs_space,
        layout=layout,
        iteration=1,
        held_out_deals=deals,
        forensics_deals=deals,
        probes=(),
        cfg=cfg,
        optimizer=optimizer,
        snapshot_pool=None,
        ema_weights=EmaWeights(agent, decay=0.99),
        record_games=False,
    )
    assert "live_held_out_det" in ema_payload
    assert "ensemble_held_out_det" in ema_payload

    rows = [json.loads(line) for line in layout.metrics_path.read_text().splitlines()]
    assert "live_held_out_det_win_rate" not in rows[0]
    assert "ensemble_held_out_det_win_rate" not in rows[0]
    assert "live_held_out_det_win_rate" in rows[1]
    assert "ensemble_held_out_det_win_rate" in rows[1]
    assert 0.0 <= rows[1]["live_held_out_det_win_rate"] <= 1.0
    assert 0.0 <= rows[1]["ensemble_held_out_det_win_rate"] <= 1.0


def test_cross_set_eval_config_defaults_and_cli_overrides(tmp_path: Path) -> None:
    base_argv = [
        "--runs-dir",
        str(tmp_path / "runs"),
        "--run-id",
        "r-fdn",
        "--decks-path",
        str(tmp_path / "decks.pt"),
    ]
    default_cfg = _parse_args(base_argv)
    assert default_cfg.cross_set_eval_set == "FDN"
    assert default_cfg.cross_set_eval_every == 200
    assert default_cfg.cross_set_eval_deals == 100
    assert default_cfg.cross_set_eval_deck_count == 40
    assert default_cfg.cross_set_eval_seed == 9901
    assert default_cfg.backbone == "modern"
    assert default_cfg.hidden_dim == 384
    assert default_cfg.attention_layers == 6
    assert default_cfg.stream_norm is True
    assert default_cfg.focus_film is True
    assert default_cfg.z_loss_coef == pytest.approx(1e-4)
    assert default_cfg.minibatch_size == 512
    assert default_cfg.learning_rate == pytest.approx(1e-4)
    assert default_cfg.schedule_kind == "damped"
    assert default_cfg.magnet_kl == pytest.approx(0.1)
    assert default_cfg.ema == pytest.approx(0.996)
    assert default_cfg.snapshot_every == 5
    assert default_cfg.updates == 2500
    assert default_cfg.eval_every == 100
    assert default_cfg.belief_stream.encoder_kind == "gru"
    assert default_cfg.memory_mode == "none"

    no_ema_cfg = _parse_args([*base_argv, "--no-ema"])
    assert no_ema_cfg.ema is None

    disabled_cfg = _parse_args([*base_argv, "--cross-set-eval-every", "0"])
    assert disabled_cfg.cross_set_eval_every == 0

    custom_cfg = _parse_args(
        [
            *base_argv,
            "--cross-set-eval-set",
            "ECL",
            "--cross-set-eval-every",
            "50",
            "--cross-set-eval-deals",
            "25",
            "--cross-set-eval-deck-count",
            "20",
            "--cross-set-eval-seed",
            "1234",
        ]
    )
    assert custom_cfg.cross_set_eval_set == "ECL"
    assert custom_cfg.cross_set_eval_every == 50
    assert custom_cfg.cross_set_eval_deals == 25
    assert custom_cfg.cross_set_eval_deck_count == 20
    assert custom_cfg.cross_set_eval_seed == 1234


def test_should_run_cross_set_eval_schedule(tmp_path: Path) -> None:
    base = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="sched",
        decks_path=tmp_path / "decks.pt",
        updates=500,
    )
    assert not should_run_cross_set_eval(0, cfg=base)
    assert not should_run_cross_set_eval(1, cfg=base)
    assert not should_run_cross_set_eval(199, cfg=base)
    assert should_run_cross_set_eval(200, cfg=base)
    assert should_run_cross_set_eval(400, cfg=base)
    assert should_run_cross_set_eval(500, cfg=base)

    # Short smoke runs (< cross_set_eval_every) never trigger unless every divides them.
    smoke = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="smoke",
        decks_path=tmp_path / "decks.pt",
        updates=2,
    )
    assert not should_run_cross_set_eval(0, cfg=smoke)
    assert not should_run_cross_set_eval(1, cfg=smoke)
    assert not should_run_cross_set_eval(2, cfg=smoke)

    # Disable via every=0 or empty set code.
    disabled_every = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="dis-every",
        decks_path=tmp_path / "decks.pt",
        updates=400,
        cross_set_eval_every=0,
    )
    assert not should_run_cross_set_eval(200, cfg=disabled_every)
    assert not should_run_cross_set_eval(400, cfg=disabled_every)

    disabled_set = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="dis-set",
        decks_path=tmp_path / "decks.pt",
        updates=400,
        cross_set_eval_set="  ",
    )
    assert not should_run_cross_set_eval(200, cfg=disabled_set)
    assert not should_run_cross_set_eval(400, cfg=disabled_set)


_SAMPLE_CROSS_SET_RESULT = CrossSetEvalResult(
    set_code="FDN",
    unique_set_cards=145,
    deck_count=40,
    model_a="fake",
    model_b="heuristic",
    deals=100,
    seed=9901,
    wins_a=116,
    losses_a=84,
    draws=0,
    games=200,
    sweeps_a=38,
    sweeps_b=22,
    splits=40,
    win_rate_a=0.58,
    ci95_low=0.5123,
    ci95_high=0.6477,
    los_a=0.9876,
    paired_diff=0.16,
    ms_per_decision_a=1.2346,
    ms_per_decision_b=0.456,
)


def test_cross_set_eval_reuses_ckpt_and_falls_back_to_temp_ema_ckpt(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1)
    ema = EmaWeights(agent, decay=0.99)
    # Diverge live weights from EMA so we can verify the temp checkpoint carries EMA weights.
    with torch.no_grad():
        for param in agent.parameters():
            param.add_(1.5)
    expected_ema_agent = build_agent(hidden_dim=16, attention_layers=1)[0]
    ema.copy_to(expected_ema_agent)

    layout = create_run(runs_dir=tmp_path, experiment="exp", run_id="cross-set", config={"ok": True})
    cfg = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="cross-set",
        decks_path=tmp_path / "decks.pt",
        updates=250,
        eval_every=40,
        eval_workers=3,
        ema=0.99,
        cross_set_eval_set="FDN",
        cross_set_eval_every=50,
        cross_set_eval_deals=100,
        cross_set_eval_deck_count=40,
        cross_set_eval_seed=9901,
    )

    calls: list[dict[str, object]] = []
    temp_weight_matches_ema: list[bool] = []

    def fake_eval(model_a: str, **kwargs: object) -> CrossSetEvalResult:
        ckpt = tmp_path.__class__(model_a)
        assert ckpt.is_file()
        loaded, _ = load_policy(ckpt)
        first_key = next(iter(expected_ema_agent.state_dict()))
        temp_weight_matches_ema.append(
            bool(torch.allclose(loaded.state_dict()[first_key], expected_ema_agent.state_dict()[first_key]))
        )
        calls.append({"model_a": model_a, **kwargs})
        return replace(
            _SAMPLE_CROSS_SET_RESULT,
            model_a=model_a,
            set_code=str(kwargs["set_code"]),
            deals=int(str(kwargs["deals"])),
            deck_count=int(str(kwargs["deck_count"])),
            seed=int(str(kwargs["seed"])),
        )

    # Case 1: unaligned iteration 50 uses a temp EMA checkpoint without polluting checkpoints/.
    _run_cross_set_eval(
        agent,
        obs_space=obs_space,
        layout=layout,
        iteration=50,
        cfg=cfg,
        ema_weights=ema,
        ckpt_path=None,
        eval_fn=fake_eval,
    )
    assert not layout.checkpoint_path(50).exists()
    assert temp_weight_matches_ema == [True]
    assert not tmp_path.__class__(str(calls[0]["model_a"])).exists()

    # Case 2: aligned iteration 200 reuses the existing saved checkpoint directly.
    saved_ckpt, _ = save_policy_checkpoint(expected_ema_agent, obs_space=obs_space, layout=layout, iteration=200)
    _run_cross_set_eval(
        agent,
        obs_space=obs_space,
        layout=layout,
        iteration=200,
        cfg=cfg,
        ema_weights=ema,
        ckpt_path=saved_ckpt,
        eval_fn=fake_eval,
    )
    assert calls[1]["model_a"] == str(saved_ckpt)
    assert calls[1]["model_b"] == "heuristic"
    assert calls[1]["num_workers"] == 3
    assert calls[1]["deterministic"] is True

    rows = [json.loads(line) for line in layout.metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[1] == {
        "kind": "cross_set_eval",
        "update": 200,
        "set_code": "FDN",
        "win_rate_vs_heuristic": 0.58,
        "ci95_low": 0.5123,
        "ci95_high": 0.6477,
        "sweeps_won": 38,
        "sweeps_lost": 22,
        "splits": 40,
        "los": 0.9876,
        "deals": 100,
        "deck_count": 40,
        "unique_set_cards": 145,
        "ms_per_decision": 1.235,
    }


def test_handle_eval_or_resume_wires_cross_set_eval_schedule(tmp_path: Path) -> None:
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    layout = create_run(runs_dir=tmp_path, experiment="exp", run_id="wire", config={"ok": True})
    cfg = FullDataConfig(
        runs_dir=tmp_path,
        experiment="exp",
        run_id="wire",
        decks_path=tmp_path / "decks.pt",
        updates=250,
        eval_every=40,
        resume_save_every=0,
        cross_set_eval_every=200,
    )
    eval_iters: list[int] = []
    cross_calls: list[tuple[int, Path | None]] = []

    def fake_run_eval(*, iteration: int, record_games: bool) -> dict[str, object]:
        _ = record_games
        eval_iters.append(iteration)
        save_policy_checkpoint(agent, obs_space=obs_space, layout=layout, iteration=iteration)
        return {"iteration": iteration}

    def fake_cross_set(*, iteration: int, ckpt_path: Path | None) -> CrossSetEvalResult:
        cross_calls.append((iteration, ckpt_path))
        return _SAMPLE_CROSS_SET_RESULT

    for step in (40, 100, 200, 250):
        _handle_eval_or_resume(
            step,
            cfg=cfg,
            layout=layout,
            agent=agent,
            optimizer=optimizer,
            pool=None,
            ema_weights=None,
            run_eval=partial(fake_run_eval),
            run_cross_set_eval=fake_cross_set,
            belief_trainer=None,
        )

    assert eval_iters == [40, 200, 250]
    assert cross_calls == [
        (200, layout.checkpoint_path(200)),
        (250, layout.checkpoint_path(250)),
    ]

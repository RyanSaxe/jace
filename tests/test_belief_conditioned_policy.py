from __future__ import annotations

from typing import TYPE_CHECKING

import managym
import numpy as np
import pytest
import torch

from jace.belief import BeliefNet, fit_format_prior, save_belief_net, save_format_prior
from jace.collect import (
    BeliefConditioningSpec,
    DeckSource,
    FrozenBeliefTracker,
    build_agent,
    build_frozen_belief_tracker,
    elemental_decks,
    extract_public_belief_inputs_from_batch,
)
from jace.collect.belief import _build_catalog_card_maps
from jace.eval import BeliefPolicySpec, build_deals, open_player, play_match
from jace.forks.search import extract_public_belief_inputs
from jace.policy import (
    BackboneKind,
    ObservationSpec,
    PolicyNet,
    PolicyScope,
    PolicySpec,
    encode_observations,
    load_policy,
    move_to_device,
    save_policy,
)
from jace.rl import UpdateConfig, all_rows, damped_policy_loss, gae_wdl, update_step
from jace.rl.rollout import RolloutCollector, RolloutCollectorConfig
from jace.storage.gameplay import RunLayout
from jace.train._full_data_cli import parse_full_data_args
from jace.train.full_data import _init_training_state, run_preflight

if TYPE_CHECKING:
    from pathlib import Path


def _sample_observations(*, count: int = 8, seed: int = 31) -> list[managym.Observation]:
    deals = build_deals(elemental_decks()[:4], count=4, seed=seed, decklists="closed")
    heuristic = managym.Heuristic()
    observations: list[managym.Observation] = []
    for deal in deals:
        env = managym.Env(seed=deal.seed, skip_trivial=True)
        obs, _ = env.reset(deal.game_setup())
        heuristic.reset()
        for _ in range(30):
            if len(observations) >= count or env.is_game_over():
                break
            observations.append(obs)
            obs, _, done, trunc, _ = env.step(int(heuristic.select_action(obs)))
            if done or trunc:
                break
    return observations[:count]


def _make_synthetic_belief_artifacts(tmp_path: Path, *, hidden_dim: int = 32) -> tuple[Path, Path, tuple[str, ...]]:
    named = elemental_decks()[:4]
    card_names = tuple(sorted({name for _, deck in named for name in deck.main}))
    name_to_idx = {name: idx for idx, name in enumerate(card_names)}
    deck_rows = []
    for _, deck in named:
        vec = torch.zeros(len(card_names), dtype=torch.float32)
        for name, cnt in deck.main.items():
            vec[name_to_idx[name]] = float(cnt)
        deck_rows.append(vec)
    prior = fit_format_prior("test-elemental", card_names, torch.stack(deck_rows, dim=0))
    model = BeliefNet(hidden_dim=hidden_dim, use_history=True, history_layers=1, history_heads=2)
    prior_path = tmp_path / "prior.pt"
    ckpt_path = tmp_path / "belief_net.pt"
    save_format_prior(prior_path, prior)
    save_belief_net(ckpt_path, model)
    return ckpt_path, prior_path, card_names


def _make_fake_belief_inputs(net: PolicyNet, *, batch_size: int, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    valid_rows = np.flatnonzero(net.lookup_tables().definition_rows > 0)
    chosen = valid_rows[:top_k]
    rows = np.tile(chosen[None, :], (batch_size, 1)).astype(np.int64)
    probs = np.zeros((batch_size, top_k, 2), dtype=np.float32)
    probs[..., 0] = np.linspace(0.6, 0.05, top_k, dtype=np.float32)[None, :]
    probs[..., 1] = np.linspace(0.25, 0.02, top_k, dtype=np.float32)[None, :]
    return rows, probs


@pytest.mark.parametrize("backbone", ["legacy", "modern"])
def test_zero_init_belief_conditioning_matches_baseline_exactly(backbone: BackboneKind) -> None:
    observations = _sample_observations(count=6, seed=41)
    torch.manual_seed(123)
    base_net, obs_spec = build_agent(hidden_dim=32, attention_layers=2, backbone=backbone, belief_top_k=0)
    cond_net, _ = build_agent(hidden_dim=32, attention_layers=2, backbone=backbone, belief_top_k=12)
    incompatible = cond_net.load_state_dict(base_net.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert all(key.startswith("belief_encoder.") for key in incompatible.missing_keys)
    base_net.eval()
    cond_net.eval()

    enc = encode_observations(observations, obs_spec)
    b_rows, b_probs = _make_fake_belief_inputs(cond_net, batch_size=len(observations), top_k=12)
    with torch.no_grad(), PolicyScope(base_net) as base_scope, PolicyScope(cond_net) as cond_scope:
        l_base, w_base = base_net.forward_distribution(base_scope.prepare(enc))
        l_with, w_with = cond_net.forward_distribution(
            cond_scope.prepare(enc, belief_card_rows=b_rows, belief_probs=b_probs)
        )
        l_absent, w_absent = cond_net.forward_distribution(cond_scope.prepare(enc))

    for row, obs in enumerate(observations):
        n_act = len(obs.action_space.actions)
        assert float((l_base[row, :n_act] - l_with[row, :n_act]).abs().max().item()) == 0.0
        assert float((l_base[row, :n_act] - l_absent[row, :n_act]).abs().max().item()) == 0.0
    assert float((w_base - w_with).abs().max().item()) == 0.0
    assert float((w_base - w_absent).abs().max().item()) == 0.0


def test_belief_conditioning_gradients_flow_to_belief_encoder_policy_and_value_heads() -> None:
    observations = _sample_observations(count=6, seed=53)
    net, obs_spec = build_agent(hidden_dim=32, attention_layers=2, backbone="modern", belief_top_k=12)
    assert net.belief_encoder is not None
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    enc = encode_observations(observations, obs_spec)
    b_rows, b_probs = _make_fake_belief_inputs(net, batch_size=len(observations), top_k=12)

    # Step 1: zero-init output_gate receives non-zero gradient and moves off zero.
    net.train()
    optimizer.zero_grad(set_to_none=True)
    prepared = move_to_device(net.prepare(enc, belief_card_rows=b_rows, belief_probs=b_probs), torch.device("cpu"))
    logits, wdl = net.forward_distribution(prepared)
    policy_term = sum(logits[i, : len(obs.action_space.actions)].mean() for i, obs in enumerate(observations))
    value_term = wdl.pow(2).mean()
    (policy_term + value_term).backward()
    gate_grad = net.belief_encoder.output_gate.weight.grad
    assert gate_grad is not None
    assert float(gate_grad.abs().max().item()) > 0.0
    optimizer.step()

    # Step 2: once gate is non-zero, gradients flow through all belief encoder layers and both heads.
    optimizer.zero_grad(set_to_none=True)
    logits_2, wdl_2 = net.forward_distribution(prepared)
    policy_term_2 = sum(logits_2[i, : len(obs.action_space.actions)].mean() for i, obs in enumerate(observations))
    value_term_2 = wdl_2.pow(2).mean()
    (policy_term_2 + value_term_2).backward()

    for name, param in net.belief_encoder.named_parameters():
        assert param.grad is not None, f"missing grad on belief_encoder.{name}"
        assert bool(torch.isfinite(param.grad).all()), f"non-finite grad on belief_encoder.{name}"
        assert float(param.grad.abs().max().item()) > 0.0, f"zero grad on belief_encoder.{name}"
    for head_name, head in (("policy_head", net.policy_head), ("value_head", net.value_head)):
        head_grads = [p.grad for p in head.parameters() if p.grad is not None]
        assert head_grads, head_name
        assert max(float(g.abs().max().item()) for g in head_grads) > 0.0, head_name

    # Confirm different belief inputs now change BOTH policy logits and WDL values.
    net.eval()
    alt_probs = b_probs.copy()
    alt_probs[..., 0] = alt_probs[:, ::-1, 0] * 2.5
    with torch.no_grad(), PolicyScope(net) as scope:
        l_a, w_a = net.forward_distribution(scope.prepare(enc, belief_card_rows=b_rows, belief_probs=b_probs))
        l_b, w_b = net.forward_distribution(scope.prepare(enc, belief_card_rows=b_rows, belief_probs=alt_probs))
    assert float((l_a - l_b).abs().max().item()) > 1e-6
    assert float((w_a - w_b).abs().max().item()) > 1e-6


def test_belief_conditioned_checkpoint_save_load_roundtrip_and_live_tokens(tmp_path: Path) -> None:
    assert PolicySpec().belief_top_k == 0
    assert PolicySpec.from_hypers({"hidden_dim": 64}).belief_top_k == 0
    with pytest.raises(ValueError, match="non-negative"):
        PolicySpec(belief_top_k=-1)

    observations = _sample_observations(count=6, seed=67)
    net, obs_spec = build_agent(hidden_dim=32, attention_layers=2, backbone="modern", belief_top_k=12)
    assert net.belief_encoder is not None
    with torch.no_grad():
        net.belief_encoder.output_gate.weight.fill_(0.05)
    net.eval()

    ckpt = tmp_path / "belief-policy.safetensors"
    save_policy(net, obs_spec, path=ckpt)
    reloaded, loaded_spec = load_policy(ckpt, bucketed_shapes=True, live_tokens=False)
    live_net, _ = load_policy(ckpt, bucketed_shapes=True, live_tokens=True)
    assert reloaded.policy_spec.belief_top_k == 12
    assert live_net.policy_spec.belief_top_k == 12

    enc = encode_observations(observations, loaded_spec)
    b_rows, b_probs = _make_fake_belief_inputs(reloaded, batch_size=len(observations), top_k=12)
    with (
        torch.no_grad(),
        PolicyScope(net) as s0,
        PolicyScope(reloaded) as s1,
        PolicyScope(live_net) as s2,
    ):
        l0, w0 = net.forward_distribution(s0.prepare(enc, belief_card_rows=b_rows, belief_probs=b_probs))
        l1, w1 = reloaded.forward_distribution(s1.prepare(enc, belief_card_rows=b_rows, belief_probs=b_probs))
        l2, w2 = live_net.forward_distribution(s2.prepare(enc, belief_card_rows=b_rows, belief_probs=b_probs))

    for row, obs in enumerate(observations):
        n_act = len(obs.action_space.actions)
        assert float((l0[row, :n_act] - l1[row, :n_act]).abs().max().item()) == 0.0
        assert float((l0[row, :n_act] - l2[row, :n_act]).abs().max().item()) < 1e-4
    assert float((w0 - w1).abs().max().item()) == 0.0
    assert float((w0 - w2).abs().max().item()) < 1e-4


def test_public_batch_belief_extraction_matches_scalar_and_has_zero_private_leakage(tmp_path: Path) -> None:
    obs_spec = ObservationSpec()
    ckpt_path, prior_path, card_names = _make_synthetic_belief_artifacts(tmp_path)
    def_to_card_idx, _, basic_def_slot = _build_catalog_card_maps(card_names)

    # 1. Exact parity against `extract_public_belief_inputs` on closed-decklist gameplay steps.
    observations = _sample_observations(count=16, seed=71)
    batch = encode_observations(observations, obs_spec)
    rev_b, sig_b, hand_b, lib_b = extract_public_belief_inputs_from_batch(
        batch,
        spec=obs_spec,
        card_names=card_names,
        def_to_card_idx=def_to_card_idx,
        basic_def_slot=basic_def_slot,
    )
    for row, obs in enumerate(observations):
        ref_rev, ref_sig, ref_h, ref_l = extract_public_belief_inputs(
            obs, card_names=card_names, hero_seat=int(obs.agent.player_index)
        )
        np.testing.assert_allclose(rev_b[row], ref_rev.numpy(), atol=1e-6)
        np.testing.assert_allclose(sig_b[row], ref_sig.numpy(), atol=1e-6)
        assert int(hand_b[row]) == ref_h
        assert int(lib_b[row]) == ref_l

    # 2. Zero opponent private-zone leakage: identical public state with two completely different
    # opponent decks/hands produces bit-for-bit identical public features and tracker outputs.
    named = elemental_decks()[:3]
    hero_player = named[0][1].player()
    env_a = managym.Env(seed=101, skip_trivial=True)
    env_b = managym.Env(seed=101, skip_trivial=True)
    obs_a, _ = env_a.reset(managym.GameSetup(players=[hero_player, named[1][1].player()], decklists="closed"))
    obs_b, _ = env_b.reset(managym.GameSetup(players=[hero_player, named[2][1].player()], decklists="closed"))
    assert int(obs_a.agent.player_index) == int(obs_b.agent.player_index)
    assert env_a.hand_snapshot(1 - int(obs_a.agent.player_index)).cards != (
        env_b.hand_snapshot(1 - int(obs_b.agent.player_index)).cards
    )

    spec = BeliefConditioningSpec(checkpoint=ckpt_path, prior_path=prior_path, top_k=8)
    tracker_a = build_frozen_belief_tracker(spec, num_envs=1, obs_spec=obs_spec, device="cpu")
    tracker_b = build_frozen_belief_tracker(spec, num_envs=1, obs_spec=obs_spec, device="cpu")
    assert tracker_a is not None
    assert tracker_b is not None
    enc_a = encode_observations([obs_a], obs_spec)
    enc_b = encode_observations([obs_b], obs_spec)
    rows_a, probs_a = tracker_a.predict_batch(enc_a, env_indices=(0,), acting_seats=(0,))
    rows_b, probs_b = tracker_b.predict_batch(enc_b, env_indices=(0,), acting_seats=(0,))
    np.testing.assert_array_equal(rows_a, rows_b)
    np.testing.assert_array_equal(probs_a, probs_b)


def test_per_env_belief_history_resets_cleanly_and_rollout_trains_end_to_end(tmp_path: Path) -> None:
    ckpt_path, prior_path, _ = _make_synthetic_belief_artifacts(tmp_path)
    agent, obs_spec = build_agent(hidden_dim=32, attention_layers=1, backbone="modern", belief_top_k=8)
    spec = BeliefConditioningSpec(checkpoint=ckpt_path, prior_path=prior_path, top_k=8)
    tracker = build_frozen_belief_tracker(
        spec,
        num_envs=2,
        obs_spec=obs_spec,
        device="cpu",
        definition_rows=agent.lookup_tables().definition_rows,
    )
    assert isinstance(tracker, FrozenBeliefTracker)

    # Verify history accumulates on predict_batch and resets cleanly per env on reset_envs.
    observations = _sample_observations(count=4, seed=83)
    pair_batch = encode_observations(observations[:2], obs_spec)
    tracker.predict_batch(pair_batch, env_indices=(0, 1), acting_seats=(0, 1))
    assert bool(tracker.buffers[0][0].snapshot_tensors()[2].any())
    assert bool(tracker.buffers[1][1].snapshot_tensors()[2].any())
    tracker.reset_envs((0,))
    assert not bool(tracker.buffers[0][0].snapshot_tensors()[2].any())
    assert not bool(tracker.buffers[0][1].snapshot_tensors()[2].any())
    assert bool(tracker.buffers[1][1].snapshot_tensors()[2].any())

    # End-to-end RolloutCollector -> RolloutBatch -> update_step (with PPG critic epoch) + BeliefPolicySpec eval.
    deck_source = DeckSource(decks=tuple(d for _, d in elemental_decks()[:2]), decklists="closed")
    cfg = RolloutCollectorConfig(num_envs=2, seed=19, collect_device="cpu", native_workers=1)
    with RolloutCollector(obs_spec, cfg, deck_source=deck_source, belief_tracker=tracker) as collector:
        rollout = collector.collect(agent, steps_per_env=8)

    # Every completed episode resets its per-env history buffers cleanly at episode done.
    for env_idx in range(2):
        for seat in (0, 1):
            assert not bool(tracker.buffers[env_idx][seat].snapshot_tensors()[2].any())

    assert rollout.belief_card_rows is not None
    assert rollout.belief_probs is not None
    n_rows = int(rollout.actions.size)
    assert rollout.belief_card_rows.shape == (n_rows, 8)
    assert rollout.belief_probs.shape == (n_rows, 8, 2)
    assert bool(np.isfinite(rollout.belief_probs).all())

    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    stats = update_step(
        agent,
        optimizer,
        batch=rollout,
        credit=gae_wdl(gamma=1.0, lam_policy=0.5, lam_value=0.8),
        select=all_rows,
        loss=damped_policy_loss(z_loss_coef=1e-4),
        config=UpdateConfig(epochs=1, minibatch_size=16, device="cpu", critic_epochs=1, ppg_kl_coef=1.0),
        rng=np.random.default_rng(7),
    )
    assert stats.rows == n_rows
    assert np.isfinite(stats.policy_loss)
    assert np.isfinite(stats.value_loss)

    policy_ckpt = tmp_path / "trained-belief-policy.safetensors"
    save_policy(agent, obs_spec, path=policy_ckpt)
    deals = build_deals(elemental_decks()[:2], count=1, seed=29, decklists="closed")
    belief_player_spec = BeliefPolicySpec(checkpoint=policy_ckpt, belief_cond=spec)
    with open_player(belief_player_spec, seed=1, deterministic=True) as hero, open_player("heuristic", seed=2) as opp:
        score = play_match(hero, opp, deals=deals, max_actions=200)
    assert score.games == 2


def test_full_data_belief_cond_cli_validation_warmstart_and_preflight(tmp_path: Path) -> None:
    ckpt_path, prior_path, card_names = _make_synthetic_belief_artifacts(tmp_path)
    decks_path = tmp_path / "decks.pt"
    named = elemental_decks()[:4]
    name_to_idx = {name: idx for idx, name in enumerate(card_names)}
    mat = torch.zeros((10, len(card_names)), dtype=torch.uint8)
    for row in range(10):
        _, deck = named[row % len(named)]
        for name, cnt in deck.main.items():
            mat[row, name_to_idx[name]] = cnt
    split_key = torch.tensor([10, 50, 150, 200, 300, 400, 500, 600, 700, 800], dtype=torch.int16)
    torch.save(
        {
            "names": list(card_names),
            "tensors": {
                "decks": mat,
                "pools": mat.clone(),
                "wins": torch.zeros(10, dtype=torch.int16),
                "losses": torch.zeros(10, dtype=torch.int16),
                "split_key": split_key,
            },
        },
        decks_path,
    )

    # CLI parses default top_k=12 when checkpoint+prior are supplied, and explicit top_k=8.
    base_argv = [
        "--runs-dir",
        str(tmp_path / "runs"),
        "--run-id",
        "bc-cli",
        "--decks-path",
        str(decks_path),
    ]
    cfg_default = parse_full_data_args(base_argv)
    assert not cfg_default.belief_cond.enabled
    assert cfg_default.belief_cond.top_k == 0

    cfg_enabled = parse_full_data_args(
        [
            *base_argv,
            "--belief-cond-checkpoint",
            str(ckpt_path),
            "--belief-cond-prior",
            str(prior_path),
            "--belief-cond-top-k",
            "8",
        ]
    )
    assert cfg_enabled.belief_cond.enabled
    assert cfg_enabled.belief_cond.top_k == 8

    # Missing companion flag fails fast.
    with pytest.raises(ValueError, match="requires both"):
        parse_full_data_args([*base_argv, "--belief-cond-checkpoint", str(ckpt_path)])
    with pytest.raises(ValueError, match="requires both"):
        parse_full_data_args([*base_argv, "--belief-cond-top-k", "12"])

    # Warm-starting belief_top_k=8 from a belief_top_k=0 init checkpoint succeeds cleanly.
    init_agent, obs_spec = build_agent(hidden_dim=32, attention_layers=1, backbone="modern", belief_top_k=0)
    init_ckpt = tmp_path / "baseline-init.safetensors"
    save_policy(init_agent, obs_spec, path=init_ckpt)
    cond_agent, _ = build_agent(hidden_dim=32, attention_layers=1, backbone="modern", belief_top_k=8)
    opt = torch.optim.Adam(cond_agent.parameters(), lr=1e-3)

    warm_cfg = parse_full_data_args(
        [
            *base_argv,
            "--hidden-dim",
            "32",
            "--attention-layers",
            "1",
            "--backbone",
            "modern",
            "--init-checkpoint",
            str(init_ckpt),
            "--belief-cond-checkpoint",
            str(ckpt_path),
            "--belief-cond-prior",
            str(prior_path),
            "--belief-cond-top-k",
            "8",
        ]
    )
    start_u = _init_training_state(
        warm_cfg,
        layout=RunLayout.for_root(tmp_path / "dummy"),
        agent=cond_agent,
        optimizer=opt,
        pool=None,
        ema_weights=None,
    )
    assert start_u == 1

    # End-to-end 2-update preflight smoke gate passes with belief conditioning + modern backbone!
    preflight_cfg = parse_full_data_args(
        [
            *base_argv,
            "--hidden-dim",
            "32",
            "--attention-layers",
            "1",
            "--backbone",
            "modern",
            "--z-loss-coef",
            "1e-4",
            "--num-envs",
            "2",
            "--steps-per-env",
            "8",
            "--minibatch-size",
            "16",
            "--collect-device",
            "cpu",
            "--learn-device",
            "cpu",
            "--snapshot-fraction",
            "0.0",
            "--belief-cond-checkpoint",
            str(ckpt_path),
            "--belief-cond-prior",
            str(prior_path),
            "--belief-cond-top-k",
            "8",
            "--preflight",
        ]
    )
    report = run_preflight(preflight_cfg)
    assert report.passed, f"preflight failed: {report.failures}"
    assert report.checkpoint_reload_ok

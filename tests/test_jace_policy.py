import json
from pathlib import Path

import managym
import numpy as np
import pytest
import torch
from managym.policy import PolicyRegistry
from managym.policy import PolicySpec as AcademyPolicySpec
from torch import nn

from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.deals import build_deals
from jace.policy import (
    ObservationSpec,
    PolicyNet,
    PolicyScope,
    PolicySpec,
    encode_observations,
    evaluate_observation,
    load_policy,
    move_to_device,
    observation_row_sizes,
    reference_distribution,
    save_policy,
)
from jace.storage.gameplay import create_run, save_policy_checkpoint


def _sample_observations(*, count: int = 24, seed: int = 41) -> list[managym.Observation]:
    deals = build_deals(elemental_decks()[:4], count=4, seed=seed, decklists="closed")
    heuristic = managym.Heuristic()
    observations: list[managym.Observation] = []
    for deal in deals:
        env = managym.Env(seed=deal.seed, skip_trivial=True)
        obs, _ = env.reset(deal.game_setup())
        heuristic.reset()
        for _ in range(40):
            if len(observations) >= count or env.is_game_over():
                break
            observations.append(obs)
            obs, _, done, trunc, _ = env.step(int(heuristic.select_action(obs)))
            if done or trunc:
                break
    return observations[:count]


def test_jace_policy_forward_backward_and_helpers_on_default_and_norm_film(tmp_path: Path) -> None:
    observations = _sample_observations(count=12, seed=41)
    for stream_norm, focus_film in ((False, False), (True, True)):
        net, obs_spec = build_agent(
            hidden_dim=32,
            attention_layers=2,
            stream_norm=stream_norm,
            focus_film=focus_film,
            bucketed_shapes=True,
            live_tokens=False,
        )
        net.eval()
        ckpt = tmp_path / f"roundtrip_{int(stream_norm)}_{int(focus_film)}.safetensors"
        save_policy(net, obs_spec, path=ckpt)
        reloaded, loaded_spec = load_policy(ckpt, bucketed_shapes=True, live_tokens=False)
        enc = encode_observations(observations, loaded_spec)
        with torch.no_grad(), PolicyScope(net) as orig_scope, PolicyScope(reloaded) as load_scope:
            l0, w0 = net.forward_distribution(orig_scope.prepare(enc))
            l1, w1 = reloaded.forward_distribution(load_scope.prepare(enc))
            probs0, val0 = evaluate_observation(load_scope, observations[0], obs_spec=loaded_spec)

        for row, obs in enumerate(observations):
            n_act = len(obs.action_space.actions)
            assert float((l0[row, :n_act] - l1[row, :n_act]).abs().max().item()) == 0.0
        assert float((w0 - w1).abs().max().item()) == 0.0
        assert len(probs0) == len(observations[0].action_space.actions)
        assert sum(probs0) == pytest.approx(1.0, abs=1e-5)
        assert -1.0 <= val0 <= 1.0

        # Verify training forward + backward populates gradients cleanly across all trainable parameters.
        net.train()
        net.zero_grad()
        sub_obs = observations[:6]
        sub_enc = encode_observations(sub_obs, obs_spec)
        logits, wdl = net.forward_distribution(move_to_device(net.prepare(sub_enc), torch.device("cpu")))
        loss = sum(logits[i, : len(o.action_space.actions)].sum() for i, o in enumerate(sub_obs)) + wdl.sum()
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(bool(torch.isfinite(g).all()) for g in grads)

    enc_all = encode_observations(observations, ObservationSpec())
    sizes = observation_row_sizes(enc_all)
    assert sizes.shape == (len(observations),)
    assert (sizes > 0).all()
    for kind in ("uniform", "action_type_uniform"):
        ref = reference_distribution(enc_all, kind)
        assert ref.shape[0] == len(observations)
        np.testing.assert_allclose(ref.sum(axis=-1), np.ones(len(observations), dtype=np.float32), atol=1e-5)


def test_jace_policy_save_load_roundtrip_and_live_tokens_and_scope_guards(tmp_path: Path) -> None:
    obs_spec = ObservationSpec()
    policy_spec = PolicySpec(hidden_dim=24, attention_layers=2, num_attention_heads=4, policy_film=True)
    net = PolicyNet(obs_spec, policy_spec, bucketed_shapes=True)
    net.eval()

    ckpt = tmp_path / "jace-native.safetensors"
    save_policy(net, obs_spec, path=ckpt, extra={"value_semantic": "signed_outcome"})
    loaded, loaded_spec = load_policy(ckpt, bucketed_shapes=True)
    live_net, _ = load_policy(ckpt, bucketed_shapes=True, live_tokens=True)

    observations = _sample_observations(count=8, seed=77)
    enc = encode_observations(observations, loaded_spec)
    with (
        torch.no_grad(),
        PolicyScope(net) as orig_scope,
        PolicyScope(loaded) as load_scope,
        PolicyScope(live_net) as live_scope,
    ):
        l0, w0 = net.forward_distribution(orig_scope.prepare(enc))
        l1, w1 = loaded.forward_distribution(load_scope.prepare(enc))
        l2, w2 = live_net.forward_distribution(live_scope.prepare(enc))
        _, signed_v = loaded(load_scope.prepare(enc))

    for row, obs in enumerate(observations):
        n_act = len(obs.action_space.actions)
        assert float((l0[row, :n_act] - l1[row, :n_act]).abs().max().item()) == 0.0
        assert float((l0[row, :n_act] - l2[row, :n_act]).abs().max().item()) < 1e-4
    assert float((w0 - w1).abs().max().item()) == 0.0
    assert float((w0 - w2).abs().max().item()) < 1e-4
    probs = w1.softmax(dim=-1)
    assert torch.allclose(signed_v, probs[:, 2] - probs[:, 0], atol=1e-6)

    # PolicyScope rejects reuse after closing and rejects autograd calls.
    with PolicyScope(loaded) as scope:
        prepared = scope.prepare(enc)
        with pytest.raises(RuntimeError, match="autograd"):
            loaded.forward_distribution(prepared)
    with pytest.raises(RuntimeError, match="closed"):
        scope.prepare(enc)


def test_modern_backbone_forward_backward_live_tokens_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    # Default PolicySpec and legacy checkpoints missing "backbone" resolve to "legacy".
    default_spec = PolicySpec()
    assert default_spec.backbone == "legacy"
    assert PolicySpec.from_hypers({"hidden_dim": 64, "attention_layers": 2}).backbone == "legacy"
    legacy_net, _ = build_agent(hidden_dim=32, attention_layers=2)
    assert isinstance(legacy_net.attention.norm1, nn.LayerNorm)
    assert legacy_net.value_pool is None

    observations = _sample_observations(count=8, seed=91)
    for stream_norm, focus_film in ((False, False), (True, True)):
        net, obs_spec = build_agent(
            hidden_dim=32,
            attention_layers=2,
            stream_norm=stream_norm,
            focus_film=focus_film,
            backbone="modern",
            bucketed_shapes=True,
            live_tokens=False,
        )
        assert net.policy_spec.backbone == "modern"
        assert net.policy_spec.effective_feedforward_dim % 64 == 0
        assert net.attention.pre_norm is True
        assert isinstance(net.attention.norm1, nn.RMSNorm)
        assert isinstance(net.attention.norm2, nn.RMSNorm)
        assert isinstance(net.final_norm, nn.RMSNorm)
        assert net.value_pool is not None

        net.eval()
        layout = create_run(
            runs_dir=tmp_path,
            experiment="modern-test",
            run_id=f"r-{int(stream_norm)}-{int(focus_film)}",
            config={"backbone": "modern"},
        )
        ckpt, spec_path = save_policy_checkpoint(net, obs_space=obs_spec, layout=layout, iteration=1)
        spec_json = json.loads(spec_path.read_text())
        assert spec_json["config"]["backbone"] == "modern"
        registry = PolicyRegistry()
        registry.register(AcademyPolicySpec.read(spec_path), name=spec_path.stem)

        reloaded, loaded_spec = load_policy(ckpt, bucketed_shapes=True, live_tokens=False)
        live_net, _ = load_policy(ckpt, bucketed_shapes=True, live_tokens=True)
        assert reloaded.policy_spec.backbone == "modern"
        assert live_net.policy_spec.backbone == "modern"

        enc = encode_observations(observations, loaded_spec)
        with (
            torch.no_grad(),
            PolicyScope(net) as orig_scope,
            PolicyScope(reloaded) as load_scope,
            PolicyScope(live_net) as live_scope,
        ):
            l0, w0 = net.forward_distribution(orig_scope.prepare(enc))
            l1, w1 = reloaded.forward_distribution(load_scope.prepare(enc))
            l2, w2 = live_net.forward_distribution(live_scope.prepare(enc))

        for row, obs in enumerate(observations):
            n_act = len(obs.action_space.actions)
            assert float((l0[row, :n_act] - l1[row, :n_act]).abs().max().item()) == 0.0
            assert float((l0[row, :n_act] - l2[row, :n_act]).abs().max().item()) < 1e-4
        assert float((w0 - w1).abs().max().item()) == 0.0
        assert float((w0 - w2).abs().max().item()) < 1e-4

        net.train()
        net.zero_grad()
        sub_obs = observations[:4]
        sub_enc = encode_observations(sub_obs, obs_spec)
        logits, wdl = net.forward_distribution(move_to_device(net.prepare(sub_enc), torch.device("cpu")))
        loss = sum(logits[i, : len(o.action_space.actions)].sum() for i, o in enumerate(sub_obs)) + wdl.sum()
        loss.backward()
        assert net.value_pool.query.grad is not None
        assert bool(torch.isfinite(net.value_pool.query.grad).all())
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(bool(torch.isfinite(g).all()) for g in grads)

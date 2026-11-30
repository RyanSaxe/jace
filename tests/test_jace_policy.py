from pathlib import Path

import managym
import pytest
import torch

from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.deals import build_deals
from jace.manabot_seam import on_device, save_checkpoint
from jace.policy import (
    ObservationSpec,
    PolicyNet,
    PolicyScope,
    PolicySpec,
    encode_observations,
    load_policy,
    move_to_device,
    save_policy,
)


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


def test_jace_policy_matches_manabot_forward_and_backward_on_default_and_norm_film(tmp_path: Path) -> None:
    observations = _sample_observations(count=16, seed=41)
    for stream_norm, focus_film in ((False, False), (True, True)):
        mb_agent, mb_space = build_agent(
            hidden_dim=32,
            attention_layers=2,
            decision_memory="none",
            stream_norm=stream_norm,
            focus_film=focus_film,
            bucketed_shapes=True,
            live_tokens=False,
        )
        mb_agent.eval()
        ckpt = tmp_path / f"parity_{int(stream_norm)}_{int(focus_film)}.safetensors"
        save_checkpoint(mb_agent, mb_space, ckpt, player_configs=None)

        jc_net, jc_spec = load_policy(ckpt, bucketed_shapes=True, live_tokens=False)
        enc = encode_observations(observations, jc_spec)
        with torch.no_grad(), mb_agent.inference_scope() as mb_scope, PolicyScope(jc_net) as jc_scope:
            mb_logits, mb_wdl = mb_agent.forward_distribution(mb_scope.prepare(enc))
            jc_logits, jc_wdl = jc_net.forward_distribution(jc_scope.prepare(enc))

        for row, obs in enumerate(observations):
            n_act = len(obs.action_space.actions)
            assert float((mb_logits[row, :n_act] - jc_logits[row, :n_act]).abs().max().item()) < 1e-5
        assert float((mb_wdl - jc_wdl).abs().max().item()) < 1e-5

        # Verify training forward + backward gradient parity.
        mb_agent.train()
        jc_net.train()
        mb_agent.zero_grad()
        jc_net.zero_grad()
        sub_obs = observations[:6]
        sub_enc = encode_observations(sub_obs, jc_spec)
        ml, mw = mb_agent.forward_distribution(on_device(mb_agent.prepare(sub_enc), torch.device("cpu")))
        jl, jw = jc_net.forward_distribution(move_to_device(jc_net.prepare(sub_enc), torch.device("cpu")))
        m_loss = sum(ml[i, : len(o.action_space.actions)].sum() for i, o in enumerate(sub_obs)) + mw.sum()
        j_loss = sum(jl[i, : len(o.action_space.actions)].sum() for i, o in enumerate(sub_obs)) + jw.sum()
        m_loss.backward()
        j_loss.backward()
        for name, param in mb_agent.named_parameters():
            if param.grad is not None:
                jc_grad = jc_net.get_parameter(name).grad
                assert jc_grad is not None
                assert float((param.grad - jc_grad).abs().max().item()) < 1e-4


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

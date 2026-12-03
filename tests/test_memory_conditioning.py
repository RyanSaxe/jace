"""Unit and smoke tests for set-agnostic GRU BeliefNet memory conditioning (M1 & M2)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import managym
import pytest
import torch

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    HISTORY_EVENT_DIM,
    PUBLIC_ZONE_GRAVEYARD,
    PUBLIC_ZONE_HERO_PERMANENTS,
    PUBLIC_ZONE_OPP_PERMANENTS,
    PUBLIC_ZONE_STACK,
    BayesianDeckPoolPrior,
    BeliefNet,
    FormatPrior,
    PublicStepInput,
    compute_expected_hand_vec,
    fit_format_prior,
)
from jace.belief.prior import _hypergeometric_pool_posterior
from jace.cards import PackedProgramEncoder
from jace.collect._belief_extract import build_def_lookup_tables, extract_single_obs_inputs
from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.collect.memory import (
    LiveBeliefMemory,
    extract_batch_public_belief_inputs,
    load_live_belief_memory_for_checkpoint,
)
from jace.data import FIRST_PROGRAM_TOKEN, PADDING_TOKEN
from jace.eval.deals import PolicyPlayer
from jace.forks.search import extract_public_belief_inputs, extract_public_zone_tokens
from jace.policy import (
    MemoryMode,
    ObservationSpec,
    PolicyScope,
    PolicySpec,
    encode_observations,
    load_policy,
    move_to_device,
    save_policy,
)
from jace.train.full_data import _parse_args, run_full_data_training

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ()


def _sample_real_observations(count: int = 2, *, seed: int = 17) -> list[managym.Observation]:
    decks = [deck for _, deck in elemental_decks()[:2]]
    env = managym.Env(seed=seed, skip_trivial=True)
    obs, _ = env.reset(managym.GameSetup([decks[0].player(), decks[1].player()], decklists="closed"))
    collected: list[managym.Observation] = []
    for _ in range(40):
        if len(obs.action_space.actions) > 1:
            collected.append(obs)
            if len(collected) >= count:
                break
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    assert len(collected) == count
    return collected


def _make_program_encoder(
    num_cards: int, *, vocab_size: int = 32, width: int = 12, seed: int = 11
) -> PackedProgramEncoder:
    gen = torch.Generator().manual_seed(seed)
    max_len = 6
    programs = torch.full((num_cards, max_len), PADDING_TOKEN, dtype=torch.int64)
    for row in range(num_cards):
        length = int(torch.randint(2, max_len + 1, (1,), generator=gen).item())
        programs[row, :length] = torch.randint(FIRST_PROGRAM_TOKEN, vocab_size, (length,), generator=gen)
    return PackedProgramEncoder(programs, vocabulary_size=vocab_size, width=width)


def _write_real_decks_pt(path: Path) -> Path:
    named = elemental_decks()[:4]
    names = sorted({card for _, deck in named for card in deck.main})
    idx = {name: i for i, name in enumerate(names)}
    rows = []
    for rep in range(12):
        _, deck = named[rep % len(named)]
        vec = torch.zeros(len(names), dtype=torch.uint8)
        for card, cnt in deck.main.items():
            vec[idx[card]] = cnt
        rows.append(vec)
    decks_tensor = torch.stack(rows, dim=0)
    split_key = torch.tensor([10, 20, 150, 200, 300, 400, 500, 600, 700, 800, 850, 900], dtype=torch.int16)
    torch.save(
        {
            "names": names,
            "tensors": {
                "decks": decks_tensor,
                "pools": decks_tensor.clone(),
                "wins": torch.zeros(len(rows), dtype=torch.int16),
                "losses": torch.zeros(len(rows), dtype=torch.int16),
                "split_key": split_key,
            },
        },
        path,
    )
    return path


@pytest.mark.parametrize("memory_mode", ["gru_film", "expected_hand", "both"])
def test_zero_init_exact_parity_with_baseline_policy(memory_mode: MemoryMode) -> None:
    torch.manual_seed(7)
    obs_list = _sample_real_observations(count=2)
    base, obs_spec = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=False)
    mem_dim = 20 if memory_mode in ("gru_film", "both") else 0
    eh_dim = 12 if memory_mode in ("expected_hand", "both") else 0
    cond, _ = build_agent(
        hidden_dim=16,
        attention_layers=1,
        memory_mode=memory_mode,
        memory_dim=mem_dim,
        expected_hand_dim=eh_dim,
        bucketed_shapes=False,
    )
    missing, unexpected = cond.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith(("memory_film.", "expected_hand_film.")) for k in missing)

    base.eval()
    cond.eval()
    encoded = encode_observations(obs_list, obs_spec)
    prepared = move_to_device(base.prepare(encoded), torch.device("cpu"))
    gen = torch.Generator().manual_seed(123)
    h_t = torch.randn((2, mem_dim), generator=gen) * 5.0 if mem_dim > 0 else None
    eh_t = torch.randn((2, eh_dim), generator=gen) * 5.0 if eh_dim > 0 else None
    prepared_cond = replace(prepared, belief_hidden=h_t, expected_hand_vec=eh_t)

    with torch.no_grad():
        base_logits, base_wdl = base.forward_distribution(prepared)
        cond_logits, cond_wdl = cond.forward_distribution(prepared_cond)

    assert torch.allclose(cond_logits, base_logits, atol=1e-6)
    assert torch.allclose(cond_wdl, base_wdl, atol=1e-6)


def test_memory_policy_fails_clearly_when_conditioning_missing_or_wrong_shape() -> None:
    with pytest.raises(ValueError, match="memory_dim"):
        PolicySpec(hidden_dim=16, memory_mode="gru_film", memory_dim=0)
    with pytest.raises(ValueError, match="expected_hand_dim"):
        PolicySpec(hidden_dim=16, memory_mode="expected_hand", expected_hand_dim=0)

    obs_list = _sample_real_observations(count=1)
    net, obs_spec = build_agent(
        hidden_dim=16, attention_layers=1, memory_mode="both", memory_dim=12, expected_hand_dim=8
    )
    prepared = move_to_device(net.prepare(encode_observations(obs_list, obs_spec)), torch.device("cpu"))

    with pytest.raises(ValueError, match="belief_hidden"):
        net.forward_distribution(prepared)
    with pytest.raises(ValueError, match="expected_hand_vec"):
        net.forward_distribution(replace(prepared, belief_hidden=torch.zeros((1, 12))))
    with pytest.raises(ValueError, match="shape"):
        net.forward_distribution(
            replace(prepared, belief_hidden=torch.zeros((1, 10)), expected_hand_vec=torch.zeros((1, 8)))
        )


def _assert_film_grad_nonzero(film: object, *, attr: str) -> None:
    if film is None:
        return
    layer = getattr(film, attr)
    assert layer.weight.grad is not None
    assert float(layer.weight.grad.abs().sum().item()) > 0.0


@pytest.mark.parametrize("memory_mode", ["gru_film", "expected_hand", "both"])
def test_gradient_flow_into_film_and_zero_grad_into_detached_belief(memory_mode: MemoryMode) -> None:
    torch.manual_seed(11)
    obs_list = _sample_real_observations(count=2)
    mem_dim = 16 if memory_mode in ("gru_film", "both") else 0
    eh_dim = 10 if memory_mode in ("expected_hand", "both") else 0
    net, obs_spec = build_agent(
        hidden_dim=16,
        attention_layers=1,
        memory_mode=memory_mode,
        memory_dim=mem_dim,
        expected_hand_dim=eh_dim,
        bucketed_shapes=False,
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)

    # Simulate upstream belief tensors detached before entering PPO.
    raw_h = torch.randn((2, mem_dim), requires_grad=True) if mem_dim > 0 else None
    raw_eh = torch.randn((2, eh_dim), requires_grad=True) if eh_dim > 0 else None
    prepared = replace(
        move_to_device(net.prepare(encode_observations(obs_list, obs_spec)), torch.device("cpu")),
        belief_hidden=None if raw_h is None else raw_h.detach(),
        expected_hand_vec=None if raw_eh is None else raw_eh.detach(),
    )

    # Step 1: zero-init output projection immediately receives non-zero gradient.
    opt.zero_grad(set_to_none=True)
    logits, wdl = net.forward_distribution(prepared)
    (logits[prepared.legal.bool()].sum() + wdl.sum()).backward()
    _assert_film_grad_nonzero(net.memory_film, attr="out_proj")
    _assert_film_grad_nonzero(net.expected_hand_film, attr="out_proj")
    assert raw_h is None or raw_h.grad is None
    assert raw_eh is None or raw_eh.grad is None

    # Step 2: after one optimizer step un-zeroes out_proj, in_proj & LayerNorm receive non-zero grads too.
    opt.step()
    opt.zero_grad(set_to_none=True)
    logits2, wdl2 = net.forward_distribution(prepared)
    (logits2[prepared.legal.bool()].sum() + wdl2.sum()).backward()
    _assert_film_grad_nonzero(net.memory_film, attr="in_proj")
    _assert_film_grad_nonzero(net.expected_hand_film, attr="in_proj")


def test_checkpoint_save_load_roundtrip_preserves_memory_conditioning(tmp_path: Path) -> None:
    torch.manual_seed(29)
    obs_list = _sample_real_observations(count=2)
    net, obs_spec = build_agent(
        hidden_dim=16,
        attention_layers=1,
        memory_mode="both",
        memory_dim=14,
        expected_hand_dim=10,
        bucketed_shapes=False,
    )
    # Perturb FiLM weights away from zero so conditioning actively changes logits/values.
    with torch.no_grad():
        assert net.memory_film is not None
        assert net.expected_hand_film is not None
        net.memory_film.out_proj.weight.fill_(0.15)
        net.memory_film.out_proj.bias.fill_(0.05)
        net.expected_hand_film.out_proj.weight.fill_(-0.12)
        net.expected_hand_film.out_proj.bias.fill_(0.03)
    net.eval()

    ckpt = tmp_path / "memory_policy.safetensors"
    save_policy(net, obs_spec, path=ckpt)
    reloaded, reloaded_obs = load_policy(ckpt, bucketed_shapes=False)

    assert reloaded.policy_spec.memory_mode == "both"
    assert reloaded.policy_spec.memory_dim == 14
    assert reloaded.policy_spec.expected_hand_dim == 10
    assert PolicySpec.from_hypers({"hidden_dim": 64}).memory_mode == "none"

    encoded = encode_observations(obs_list, reloaded_obs)
    h_t = torch.randn((2, 14))
    eh_t = torch.randn((2, 10))
    with torch.no_grad(), PolicyScope(net) as scope_a, PolicyScope(reloaded) as scope_b:
        la, wa = net.forward_distribution(scope_a.prepare(encoded, belief_hidden=h_t, expected_hand_vec=eh_t))
        lb, wb = reloaded.forward_distribution(scope_b.prepare(encoded, belief_hidden=h_t, expected_hand_vec=eh_t))
    assert torch.allclose(la, lb, atol=1e-6)
    assert torch.allclose(wa, wb, atol=1e-6)


def test_expected_hand_vec_is_set_agnostic_across_rebound_catalogs() -> None:
    torch.manual_seed(41)
    vocab_size = 32
    emb_dim = 12
    enc = _make_program_encoder(20, vocab_size=vocab_size, width=emb_dim, seed=5)
    model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=16,
        embedding=enc,
        use_history=True,
        history_mode="gru",
        history_layers=1,
    ).eval()

    step_20 = PublicStepInput(
        event=torch.randn((2, HISTORY_EVENT_DIM)),
        card_id=torch.tensor([3, -1], dtype=torch.int64),
    )
    with torch.no_grad():
        out_20 = model.step_belief(
            step_20,
            deck_prior=torch.rand((2, 20)) + 0.5,
            revealed_counts=torch.zeros((2, 20)),
            gameplay_signals=torch.randn((2, GAMEPLAY_SIGNAL_DIM)),
            opp_hand_size=torch.tensor([5, 3], dtype=torch.int64),
            opp_library_size=torch.tensor([20, 17], dtype=torch.int64),
        )
        assert out_20.belief_hidden.shape == (2, 16)
        assert out_20.hand_probs.shape == (2, 20)
        assert out_20.expected_hand_vec is not None
        assert out_20.expected_hand_vec.shape == (2, emb_dim)
        manual_20 = compute_expected_hand_vec(out_20.hand_probs, enc.encode_catalog())
        assert torch.allclose(out_20.expected_hand_vec, manual_20, atol=1e-6)

        # Rebind the exact same PackedProgramEncoder weights to an unseen 75-card set (e.g., FDN).
        gen = torch.Generator().manual_seed(99)
        new_programs = torch.full((75, 6), PADDING_TOKEN, dtype=torch.int64)
        for row in range(75):
            length = int(torch.randint(2, 7, (1,), generator=gen).item())
            new_programs[row, :length] = torch.randint(FIRST_PROGRAM_TOKEN, vocab_size, (length,), generator=gen)
        enc.rebind_program(new_programs)

        out_75 = model.step_belief(
            step_20,
            deck_prior=torch.rand((2, 75)) + 0.5,
            revealed_counts=torch.zeros((2, 75)),
            gameplay_signals=torch.randn((2, GAMEPLAY_SIGNAL_DIM)),
            opp_hand_size=torch.tensor([6, 0], dtype=torch.int64),
            opp_library_size=torch.tensor([24, 15], dtype=torch.int64),
        )
        assert out_75.belief_hidden.shape == (2, 16)
        assert out_75.hand_probs.shape == (2, 75)
        assert out_75.expected_hand_vec is not None
        assert out_75.expected_hand_vec.shape == (2, emb_dim)
        assert torch.isfinite(out_75.expected_hand_vec).all()
        # Empty hand (row 1) yields exact zero expected-hand vector.
        assert torch.allclose(out_75.expected_hand_vec[1], torch.zeros(emb_dim), atol=1e-6)


def test_csr_batch_belief_extractor_matches_observation_extractor_and_slot_reset() -> None:
    decks = [deck for _, deck in elemental_decks()[:2]]
    card_names = tuple(sorted({name for d in decks for name in d.main}))
    name_to_idx = {name: i for i, name in enumerate(card_names)}
    obs_list = _sample_real_observations(count=2, seed=23)
    obs_spec = ObservationSpec()
    batch = encode_observations(obs_list, obs_spec)
    csr = extract_batch_public_belief_inputs(batch, card_names=card_names)

    for row_idx, obs in enumerate(obs_list):
        acting = int(obs.agent.player_index)
        ref_rev, ref_sig, ref_hand, ref_lib = extract_public_belief_inputs(obs, card_names=card_names, hero_seat=acting)
        ref_zc, ref_zi, ref_zn = extract_public_zone_tokens(
            obs, card_names=card_names, hero_seat=acting, name_to_idx=name_to_idx
        )
        assert torch.allclose(csr.revealed[row_idx], ref_rev, atol=1e-5)
        assert torch.allclose(csr.signals[row_idx], ref_sig, atol=1e-4)
        assert int(csr.hand_sizes[row_idx].item()) == ref_hand
        assert int(csr.lib_sizes[row_idx].item()) == ref_lib
        # Zone tallies contain identical (zone_id, card_id) -> count multisets.
        ref_set = {(int(ref_zi[i]), int(ref_zc[i])): int(ref_zn[i]) for i in range(len(ref_zc)) if int(ref_zc[i]) >= 0}
        csr_set = {
            (int(csr.zone_ids[row_idx, i]), int(csr.zone_card_ids[row_idx, i])): int(csr.zone_counts[row_idx, i])
            for i in range(csr.zone_card_ids.shape[1])
            if int(csr.zone_card_ids[row_idx, i]) >= 0
        }
        assert csr_set == ref_set

    # Verify per-env reset isolation and detached no-grad outputs on LiveBeliefMemory.
    enc = _make_program_encoder(len(card_names), width=12, seed=7)
    bnet = BeliefNet(signal_dim=GAMEPLAY_SIGNAL_DIM, hidden_dim=16, embedding=enc, use_history=True, history_mode="gru")
    prior = fit_format_prior("TEST", card_names, torch.ones((4, len(card_names))))
    memory = LiveBeliefMemory(bnet, memory_mode="both", card_names=card_names, prior=prior, device="cpu")

    h1, eh1 = memory.step_batch(batch, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    assert h1 is not None
    assert eh1 is not None
    assert not h1.requires_grad
    assert not eh1.requires_grad
    h2, _ = memory.step_batch(batch, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    assert h2 is not None
    assert not torch.allclose(h1[0], h2[0], atol=1e-6)

    # Reset env 0 only: env 0 repeats initial step h1[0], env 1 keeps advancing!
    memory.reset(0)
    h3, _ = memory.step_batch(batch, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    assert h3 is not None
    assert torch.allclose(h3[0], h1[0], atol=1e-6)
    assert not torch.allclose(h3[1], h1[1], atol=1e-6)


def test_full_data_cli_memory_mode_fail_fast_validation() -> None:
    base = ["--runs-dir", "runs", "--run-id", "r1", "--decks-path", "decks.pt"]
    default_cfg = _parse_args(base)
    assert default_cfg.memory_mode == "none"
    assert default_cfg.belief_stream.encoder_kind == "transformer"

    with pytest.raises(ValueError, match="requires --belief-stream"):
        _parse_args([*base, "--memory-mode", "gru_film"])

    with pytest.raises(ValueError, match="requires --belief-encoder gru"):
        _parse_args([*base, "--memory-mode", "gru_film", "--belief-stream"])

    with pytest.raises(ValueError, match="requires --belief-encoder gru"):
        _parse_args([*base, "--memory-mode", "expected_hand", "--belief-stream", "--belief-encoder", "transformer"])

    ok_cfg = _parse_args([*base, "--memory-mode", "both", "--belief-stream", "--belief-encoder", "gru"])
    assert ok_cfg.memory_mode == "both"
    assert ok_cfg.belief_stream.enabled is True
    assert ok_cfg.belief_stream.encoder_kind == "gru"


@pytest.mark.parametrize("memory_mode", ["gru_film", "expected_hand", "both"])
def test_full_data_two_update_cpu_smoke_with_gru_memory(tmp_path: Path, memory_mode: MemoryMode) -> None:
    decks_path = _write_real_decks_pt(tmp_path / "decks.pt")
    runs_dir = tmp_path / "runs"
    cfg = _parse_args(
        [
            "--runs-dir",
            str(runs_dir),
            "--experiment",
            "memory-smoke",
            "--run-id",
            f"smoke-{memory_mode}",
            "--decks-path",
            str(decks_path),
            "--updates",
            "2",
            "--num-envs",
            "2",
            "--steps-per-env",
            "8",
            "--minibatch-size",
            "32",
            "--hidden-dim",
            "16",
            "--attention-layers",
            "1",
            "--collect-workers",
            "0",
            "--eval-workers",
            "1",
            "--eval-every",
            "2",
            "--eval-deals",
            "1",
            "--forensics-deals",
            "1",
            "--probe-count",
            "2",
            "--cross-set-eval-every",
            "0",
            "--snapshot-fraction",
            "0.0",
            "--collect-device",
            "cpu",
            "--learn-device",
            "cpu",
            "--no-live-tokens",
            "--memory-mode",
            memory_mode,
            "--belief-stream",
            "--belief-encoder",
            "gru",
            "--belief-stream-hidden-dim",
            "16",
            "--belief-stream-steps",
            "1",
            "--belief-stream-batch-size",
            "16",
            "--belief-stream-eval-games",
            "0",
            "--seed",
            "7",
        ]
    )
    layout = run_full_data_training(cfg)

    ckpt_path = layout.checkpoint_path(2)
    assert ckpt_path.is_file()
    spec_payload = json.loads(layout.policy_spec_path(2).read_text(encoding="utf-8"))
    assert spec_payload["config"]["memory_mode"] == memory_mode
    assert (layout.root / "belief" / "belief_net.pt").is_file()
    assert (layout.root / "belief" / "prior.pt").is_file()

    # Reload checkpoint and companion LiveBeliefMemory and run a real PolicyPlayer step.
    reloaded, obs_spec = load_policy(ckpt_path, bucketed_shapes=True)
    assert reloaded.policy_spec.memory_mode == memory_mode
    memory = load_live_belief_memory_for_checkpoint(ckpt_path, memory_mode=memory_mode, device="cpu")
    obs = _sample_real_observations(count=1, seed=31)[0]
    with PolicyPlayer(reloaded, obs_spec, deterministic=True, memory_provider=memory) as player:
        action, probs, value = player.evaluate(obs)
        wdl = player.evaluate_wdl(obs)
    assert 0 <= action < len(obs.action_space.actions)
    assert len(probs) == len(obs.action_space.actions)
    assert -1.0 <= value <= 1.0
    assert wdl is not None


class _CountingPriorBackend:
    def __init__(self) -> None:
        self._inner = BayesianDeckPoolPrior()
        self.call_batch_sizes: list[int] = []

    def posterior_deck(self, revealed_counts: torch.Tensor, prior: FormatPrior) -> torch.Tensor:
        self.call_batch_sizes.append(1 if revealed_counts.ndim == 1 else int(revealed_counts.shape[0]))
        return self._inner.posterior_deck(revealed_counts, prior)


def _build_elemental_prior() -> tuple[tuple[str, ...], FormatPrior]:
    named = elemental_decks()[:4]
    card_names = tuple(sorted({card for _, deck in named for card in deck.main}))
    idx = {name: i for i, name in enumerate(card_names)}
    rows = []
    for _, deck in named:
        vec = torch.zeros(len(card_names), dtype=torch.float32)
        for card, count in deck.main.items():
            vec[idx[card]] = float(count)
        rows.append(vec)
    limits = torch.full((len(card_names),), 4.0, dtype=torch.float32)
    for basic in ("Plains", "Island", "Swamp", "Mountain", "Forest"):
        if basic in idx:
            limits[idx[basic]] = 40.0
    return card_names, fit_format_prior("ELEM", card_names, torch.stack(rows, dim=0), copy_limits=limits)


def _collect_seat0_observations(steps: int = 12, *, seed: int = 17) -> list[managym.Observation]:
    decks = [deck for _, deck in elemental_decks()[:2]]
    env = managym.Env(seed=seed, skip_trivial=True)
    obs, _ = env.reset(managym.GameSetup([decks[0].player(), decks[1].player()], decklists="closed"))
    out: list[managym.Observation] = []
    for _ in range(steps):
        if int(obs.agent.player_index) == 0:
            out.append(obs)
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    return out


def _step_uncached_single_reference(
    bnet: BeliefNet,
    obs: managym.Observation,
    *,
    name_to_idx: dict[str, int],
    prior: FormatPrior,
    state: tuple[torch.Tensor | None, torch.Tensor | None, float],
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, float]]:
    hidden, prev_rev, prev_spells = state
    inp = extract_single_obs_inputs(obs, name_to_idx=name_to_idx, num_cards=len(prior.card_names))
    rev, sig = inp.revealed[0], inp.signals[0]
    delta_rev = rev if prev_rev is None else (rev - prev_rev).clamp_min(0.0)
    newly = float(delta_rev.sum().item())
    cur_spells = float(sig[12].item())
    extra = torch.tensor(
        [
            math.log1p(max(0, int(inp.hand_sizes[0].item()))),
            math.log1p(max(0, int(inp.lib_sizes[0].item()))),
            math.log1p(max(0.0, newly)),
            max(0.0, cur_spells - prev_spells),
        ],
        dtype=torch.float32,
    )
    step_in = PublicStepInput(
        event=torch.cat((sig[:GAMEPLAY_SIGNAL_DIM], extra), dim=0).unsqueeze(0),
        card_id=torch.tensor([int(delta_rev.argmax().item()) if newly > 0.0 else -1], dtype=torch.int64),
        zone_card_ids=inp.zone_card_ids,
        zone_ids=inp.zone_ids,
        zone_counts=inp.zone_counts,
    )
    with torch.no_grad():
        out = bnet.step_belief(
            step_in,
            deck_prior=BayesianDeckPoolPrior().posterior_deck(inp.revealed, prior),
            revealed_counts=inp.revealed,
            gameplay_signals=inp.signals,
            opp_hand_size=inp.hand_sizes,
            opp_library_size=inp.lib_sizes,
            hidden=hidden,
            copy_limits=prior.copy_limits,
        )
    assert out.expected_hand_vec is not None
    return out.belief_hidden, out.expected_hand_vec, (out.hidden, rev.clone(), cur_spells)


def test_live_belief_memory_prior_cache_exact_parity_and_skips_unchanged() -> None:
    torch.manual_seed(53)
    card_names, prior = _build_elemental_prior()
    name_to_idx = {name: i for i, name in enumerate(card_names)}
    seat0_obs = _collect_seat0_observations()
    rev_sums = [
        int(extract_single_obs_inputs(o, name_to_idx=name_to_idx, num_cards=len(card_names)).revealed.sum().item())
        for o in seat0_obs
    ]
    obs_zero, obs_high = seat0_obs[rev_sums.index(0)], seat0_obs[rev_sums.index(max(rev_sums))]
    assert max(rev_sums) > 0
    # Covers unchanged plies, newly revealed cards, a decrease edge case, and an episode reset.
    sequence = [*((o, False) for o in seat0_obs), (obs_high, False), (obs_zero, False), (obs_zero, True)]

    enc = _make_program_encoder(len(card_names), width=12, seed=13)
    bnet = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM, hidden_dim=16, embedding=enc, use_history=True, history_mode="gru"
    ).eval()
    counter = _CountingPriorBackend()
    memory = LiveBeliefMemory(
        bnet, memory_mode="both", card_names=card_names, prior=prior, prior_backend=counter, device="cpu"
    )
    ref_state: tuple[torch.Tensor | None, torch.Tensor | None, float] = (None, None, 0.0)
    skipped, recomputed = 0, 0
    for ply_obs, do_reset in sequence:
        if do_reset:
            memory.reset(0)
            ref_state = (None, None, 0.0)
        cur_rev = extract_single_obs_inputs(ply_obs, name_to_idx=name_to_idx, num_cards=len(card_names)).revealed[0]
        expect_call = ref_state[1] is None or not torch.equal(cur_rev, ref_state[1])
        before = len(counter.call_batch_sizes)
        got_h, got_eh = memory.step_observation(ply_obs, slot_key=(0, 0), device=torch.device("cpu"))
        ref_h, ref_eh, ref_state = _step_uncached_single_reference(
            bnet, ply_obs, name_to_idx=name_to_idx, prior=prior, state=ref_state
        )
        assert got_h is not None
        assert got_eh is not None
        assert torch.allclose(got_h, ref_h, atol=1e-6)
        assert torch.allclose(got_eh, ref_eh, atol=1e-6)
        assert len(counter.call_batch_sizes) == before + int(expect_call)
        recomputed += int(expect_call)
        skipped += int(not expect_call)
    assert skipped >= 2
    assert recomputed >= 4

    # Batched step_batch skips unchanged slots and recomputes only changed or reset slots.
    batch_counter = _CountingPriorBackend()
    batch_mem = LiveBeliefMemory(
        bnet, memory_mode="expected_hand", card_names=card_names, prior=prior, prior_backend=batch_counter, device="cpu"
    )
    batch = encode_observations([obs_zero, obs_high], ObservationSpec())
    batch_changed0 = encode_observations([obs_high, obs_high], ObservationSpec())
    _, eh1 = batch_mem.step_batch(batch, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    _, eh2 = batch_mem.step_batch(batch, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    _, eh_changed = batch_mem.step_batch(batch_changed0, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    batch_mem.reset(0)
    _, eh3 = batch_mem.step_batch(batch, slot_keys=[(0, 0), (1, 0)], device=torch.device("cpu"))
    assert batch_counter.call_batch_sizes == [2, 1, 1]
    assert eh1 is not None
    assert eh2 is not None
    assert eh_changed is not None
    assert eh3 is not None
    assert torch.allclose(eh3[0], eh1[0], atol=1e-6)


def test_csr_belief_extractor_matches_observation_across_multiturn_zones() -> None:
    decks = [deck for _, deck in elemental_decks()[:2]]
    card_names = tuple(sorted({name for d in decks for name in d.main}))
    name_to_idx = {name: i for i, name in enumerate(card_names)}
    def_to_idx, basic_color = build_def_lookup_tables(card_names)
    assert int(def_to_idx[0]) == -1
    assert int(basic_color[0]) == -1

    env = managym.Env(seed=17, skip_trivial=False)
    obs, _ = env.reset(managym.GameSetup([decks[0].player(), decks[1].player()], decklists="closed"))
    obs_list: list[managym.Observation] = []
    for _ in range(120):
        obs_list.append(obs)
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break

    batch = encode_observations(obs_list, ObservationSpec())
    csr = extract_batch_public_belief_inputs(
        batch, card_names=card_names, def_to_idx=def_to_idx, basic_color=basic_color
    )
    zones_seen: set[int] = set()
    saw_revealed = False
    saw_basic_color_signal = False
    for row_idx, step_obs in enumerate(obs_list):
        ref = extract_single_obs_inputs(step_obs, name_to_idx=name_to_idx, num_cards=len(card_names))
        assert torch.equal(csr.revealed[row_idx], ref.revealed[0])
        assert torch.allclose(csr.signals[row_idx], ref.signals[0], atol=1e-5)
        assert int(csr.hand_sizes[row_idx].item()) == int(ref.hand_sizes[0].item())
        assert int(csr.lib_sizes[row_idx].item()) == int(ref.lib_sizes[0].item())
        csr_tallies = {
            (int(csr.zone_ids[row_idx, i]), int(csr.zone_card_ids[row_idx, i])): int(csr.zone_counts[row_idx, i])
            for i in range(csr.zone_card_ids.shape[1])
            if int(csr.zone_card_ids[row_idx, i]) >= 0
        }
        ref_tallies = {
            (int(ref.zone_ids[0, i]), int(ref.zone_card_ids[0, i])): int(ref.zone_counts[0, i])
            for i in range(ref.zone_card_ids.shape[1])
            if int(ref.zone_card_ids[0, i]) >= 0
        }
        assert csr_tallies == ref_tallies
        zones_seen.update(zone_id for zone_id, _ in csr_tallies)
        saw_revealed = saw_revealed or float(csr.revealed[row_idx].sum().item()) > 0.0
        saw_basic_color_signal = saw_basic_color_signal or float(csr.signals[row_idx, :5].sum().item()) > 0.0

    assert saw_revealed
    assert saw_basic_color_signal
    assert {
        PUBLIC_ZONE_OPP_PERMANENTS,
        PUBLIC_ZONE_HERO_PERMANENTS,
        PUBLIC_ZONE_STACK,
        PUBLIC_ZONE_GRAVEYARD,
    }.issubset(zones_seen)


def test_bayesian_deck_pool_prior_caches_pool_stats_without_staleness() -> None:
    names = ("Plains", "Mountain", "Forest", "Swamp")
    priors = [
        fit_format_prior("P0", names, torch.tensor([[10, 0, 2, 0], [8, 0, 4, 0]], dtype=torch.float32)),
        fit_format_prior("P1", names, torch.tensor([[0, 10, 0, 2], [0, 7, 0, 5]], dtype=torch.float32)),
        fit_format_prior("P2", names, torch.tensor([[3, 3, 3, 3], [6, 0, 6, 0]], dtype=torch.float32)),
    ]
    revealed = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    shared = BayesianDeckPoolPrior()
    for prior in (*priors, *priors):
        got = shared.posterior_deck(revealed, prior)
        ref = BayesianDeckPoolPrior().posterior_deck(revealed, prior)
        assert torch.equal(got, ref)
    pool = priors[0].deck_pool
    assert pool is not None
    direct = _hypergeometric_pool_posterior(revealed, pool=pool, temperature=1.0)
    cached = _hypergeometric_pool_posterior(
        revealed,
        pool=pool,
        temperature=1.0,
        pool_totals=pool.sum(dim=-1, dtype=torch.float32),
        pool_mean=pool.sum(dim=0, dtype=torch.float32) / float(pool.shape[0]),
    )
    assert all(torch.equal(a, b) for a, b in zip(direct, cached, strict=True))

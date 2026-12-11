"""Unit tests for O(1) recurrent GRU `BeliefNet` over public board & action embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import managym
import pytest
import torch
from torch import Tensor

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    HISTORY_EVENT_DIM,
    MAX_PUBLIC_ZONE_SLOTS,
    NUM_PUBLIC_ZONES,
    PUBLIC_ZONE_EXILE,
    PUBLIC_ZONE_GRAVEYARD,
    PUBLIC_ZONE_HERO_PERMANENTS,
    PUBLIC_ZONE_OPP_PERMANENTS,
    PUBLIC_ZONE_STACK,
    BeliefHistoryBatch,
    BeliefHistoryBuffer,
    BeliefNet,
    CardTable,
    belief_loss,
    fit_format_prior,
    infer_belief_state,
    load_belief_net,
    pack_history_batches,
    save_belief_net,
)
from jace.cards import PackedProgramEncoder
from jace.collect.decks import elemental_decks
from jace.data import FIRST_PROGRAM_TOKEN, PADDING_TOKEN
from jace.forks.search import extract_public_belief_inputs, extract_public_zone_tokens
from jace.train.belief import _parse_args

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ()


def _make_card_names(count: int, *, prefix: str = "Card") -> tuple[str, ...]:
    return tuple(f"{prefix}_{i}" for i in range(count))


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


def _make_random_history(
    *,
    batch: int,
    seq_len: int,
    num_cards: int,
    lengths: list[int],
    seed: int = 19,
) -> BeliefHistoryBatch:
    gen = torch.Generator().manual_seed(seed)
    events = torch.randn((batch, seq_len, HISTORY_EVENT_DIM), generator=gen)
    card_ids = torch.randint(-1, num_cards, (batch, seq_len), generator=gen, dtype=torch.int64)
    mask = torch.zeros((batch, seq_len), dtype=torch.bool)
    zone_card_ids = torch.full((batch, seq_len, MAX_PUBLIC_ZONE_SLOTS), -1, dtype=torch.int32)
    zone_ids = torch.zeros((batch, seq_len, MAX_PUBLIC_ZONE_SLOTS), dtype=torch.uint8)
    zone_counts = torch.zeros((batch, seq_len, MAX_PUBLIC_ZONE_SLOTS), dtype=torch.uint8)
    for b, length in enumerate(lengths):
        mask[b, :length] = True
        for t in range(length):
            slots = int(torch.randint(1, 8, (1,), generator=gen).item())
            zone_card_ids[b, t, :slots] = torch.randint(0, num_cards, (slots,), generator=gen, dtype=torch.int32)
            zone_ids[b, t, :slots] = torch.randint(0, NUM_PUBLIC_ZONES, (slots,), generator=gen, dtype=torch.uint8)
            zone_counts[b, t, :slots] = torch.randint(1, 5, (slots,), generator=gen, dtype=torch.uint8)
    return BeliefHistoryBatch(
        events=events,
        card_ids=card_ids,
        mask=mask,
        zone_card_ids=zone_card_ids,
        zone_ids=zone_ids,
        zone_counts=zone_counts,
    )


def _activate_gru_heads(model: BeliefNet, *, seed: int = 7) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            if bool((param == 0).all()):
                param.copy_(torch.randn(param.shape, generator=gen) * 0.25)


@pytest.mark.parametrize("hand_size", [0, 3, 7, 12])
def test_gru_belief_net_enforces_exact_conservation_and_copy_limits(hand_size: int) -> None:
    num_cards = 16
    names = _make_card_names(num_cards)
    encoder = _make_program_encoder(num_cards, width=10)
    model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=24,
        embedding=encoder,
        use_history=True,
        history_mode="gru",
        history_layers=2,
    )
    _activate_gru_heads(model)
    model.eval()

    decks = torch.ones((4, num_cards), dtype=torch.float32) * 2.5
    copy_limits = torch.full((num_cards,), 4.0, dtype=torch.float32)
    copy_limits[0] = 20.0
    prior = fit_format_prior("GRU-TEST", names, decks, copy_limits=copy_limits)

    revealed = torch.zeros(num_cards, dtype=torch.float32)
    revealed[1] = 4.0  # Exhausted card: remaining copies == 0.
    revealed[2] = 4.0  # Exhausted card: remaining copies == 0.
    revealed[0] = 2.0

    hist = _make_random_history(batch=1, seq_len=6, num_cards=num_cards, lengths=[6], seed=3)
    library_size = 22
    state = infer_belief_state(
        model,
        prior=prior,
        revealed_counts=revealed,
        gameplay_signals=torch.randn(GAMEPLAY_SIGNAL_DIM),
        opp_hand_size=hand_size,
        opp_library_size=library_size,
        history=hist,
    )

    assert torch.isclose(state.deck_copies.sum(), torch.tensor(float(hand_size + library_size)), atol=1e-3)
    assert torch.isclose(state.hand_probs.sum(), torch.tensor(float(hand_size)), atol=1e-3)
    assert bool((state.hand_probs >= -1e-6).all())
    assert bool((state.hand_probs <= state.deck_copies + 1e-4).all())
    assert float(state.deck_copies[1].item()) == 0.0
    assert float(state.hand_probs[1].item()) == 0.0
    assert float(state.deck_copies[2].item()) == 0.0
    assert float(state.hand_probs[2].item()) == 0.0


@pytest.mark.parametrize("history_layers", [1, 2])
def test_gru_step_by_step_recurrence_matches_batched_sequence_forward(history_layers: int) -> None:
    torch.manual_seed(42)
    num_cards = 20
    batch = 4
    seq_len = 10
    lengths = [10, 7, 3, 0]
    encoder = _make_program_encoder(num_cards, width=12)
    model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=24,
        embedding=encoder,
        dropout=0.1,
        use_history=True,
        history_mode="gru",
        history_layers=history_layers,
    )
    _activate_gru_heads(model, seed=99)
    model.eval()

    history = _make_random_history(batch=batch, seq_len=seq_len, num_cards=num_cards, lengths=lengths, seed=21)
    deck_prior = torch.rand((batch, num_cards)) + 0.5
    revealed = torch.zeros((batch, num_cards))
    signals = torch.randn((batch, GAMEPLAY_SIGNAL_DIM))
    hand_sz = torch.tensor([5, 4, 6, 3], dtype=torch.int64)
    lib_sz = torch.tensor([20, 18, 25, 15], dtype=torch.int64)

    with torch.no_grad():
        seq_out, seq_final = model.encode_history_sequence(history)
        batched_deck, batched_hand = model(deck_prior, revealed, signals, hand_sz, lib_sz, history=history)

        # Step-by-step stateful recurrence for each row in the batch independently (unbatched O(1) inference).
        step_finals: list[Tensor] = []
        for b, length in enumerate(lengths):
            row_hist = history.slice_rows(torch.tensor([b]))
            h_cur: Tensor | None = None
            for t in range(length):
                step_t = row_hist.step_at(t)
                unbatched_step = type(step_t)(
                    event=step_t.event.squeeze(0),
                    card_id=step_t.card_id.squeeze(0),
                    zone_card_ids=None if step_t.zone_card_ids is None else step_t.zone_card_ids.squeeze(0),
                    zone_ids=None if step_t.zone_ids is None else step_t.zone_ids.squeeze(0),
                    zone_counts=None if step_t.zone_counts is None else step_t.zone_counts.squeeze(0),
                )
                h_cur = model.step_history(unbatched_step, hidden=h_cur)
                assert torch.allclose(h_cur[-1], seq_out[b, t], atol=1e-5)
            if h_cur is None:
                h_cur = torch.zeros((history_layers, model.hidden_dim))
            step_finals.append(h_cur)

        stacked_hidden = torch.stack(step_finals, dim=1)
        assert torch.allclose(stacked_hidden, seq_final, atol=1e-5)

        step_deck, step_hand = model(deck_prior, revealed, signals, hand_sz, lib_sz, hidden_state=stacked_hidden)
        assert torch.allclose(step_deck, batched_deck, atol=1e-5)
        assert torch.allclose(step_hand, batched_hand, atol=1e-5)


def test_gru_belief_net_zero_shot_set_agnostic_across_catalog_sizes() -> None:
    torch.manual_seed(13)
    vocab_size = 32
    width = 12
    enc_50 = _make_program_encoder(50, vocab_size=vocab_size, width=width, seed=5)
    enc_145 = _make_program_encoder(145, vocab_size=vocab_size, width=width, seed=8)
    # Transfer the exact same PackedProgramEncoder weights to an unseen 145-card set.
    enc_145.load_state_dict(enc_50.state_dict())

    model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=32,
        embedding=enc_50,
        use_history=True,
        history_mode="gru",
        history_layers=2,
    )
    _activate_gru_heads(model, seed=17)
    model.eval()

    with torch.no_grad():
        # Forward pass on 50-card catalog using model's attached encoder.
        hist_50 = _make_random_history(batch=2, seq_len=5, num_cards=50, lengths=[5, 3], seed=31)
        d50, h50 = model(
            torch.rand((2, 50)) + 0.1,
            torch.zeros((2, 50)),
            torch.randn((2, GAMEPLAY_SIGNAL_DIM)),
            torch.tensor([4, 6], dtype=torch.int64),
            torch.tensor([20, 18], dtype=torch.int64),
            history=hist_50,
        )
        assert d50.shape == (2, 50)
        assert h50.shape == (2, 50)
        assert torch.allclose(d50.sum(dim=-1), torch.tensor([24.0, 24.0]), atol=1e-3)
        assert torch.allclose(h50.sum(dim=-1), torch.tensor([4.0, 6.0]), atol=1e-3)

        # Exact same BeliefNet weights evaluated zero-shot on a 145-card catalog via card_embeddings override.
        table_145 = enc_145.encode_catalog()
        hist_145 = _make_random_history(batch=2, seq_len=8, num_cards=145, lengths=[8, 4], seed=37)
        d145, h145 = model(
            torch.rand((2, 145)) + 0.1,
            torch.zeros((2, 145)),
            torch.randn((2, GAMEPLAY_SIGNAL_DIM)),
            torch.tensor([5, 7], dtype=torch.int64),
            torch.tensor([25, 21], dtype=torch.int64),
            history=hist_145,
            card_embeddings=table_145,
        )
        assert d145.shape == (2, 145)
        assert h145.shape == (2, 145)
        assert torch.isfinite(d145).all()
        assert torch.isfinite(h145).all()
        assert torch.allclose(d145.sum(dim=-1), torch.tensor([30.0, 28.0]), atol=1e-3)
        assert torch.allclose(h145.sum(dim=-1), torch.tensor([5.0, 7.0]), atol=1e-3)

        # Single-step O(1) GRU recurrence also transfers zero-shot with card_embeddings.
        h_zero_shot = model.step_history(hist_145.step_at(0), card_embeddings=table_145)
        assert h_zero_shot.shape == (2, 2, 32)
        assert torch.isfinite(h_zero_shot).all()

    # Embedding-less GRU BeliefNet also runs zero-shot across arbitrary catalog sizes.
    no_emb_model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=16,
        embedding=None,
        use_history=True,
        history_mode="gru",
        history_layers=1,
    )
    no_emb_model.eval()
    with torch.no_grad():
        for num_cards in (50, 145):
            hist = _make_random_history(batch=2, seq_len=4, num_cards=num_cards, lengths=[4, 2], seed=num_cards)
            d_out, h_out = no_emb_model(
                torch.full((2, num_cards), 1.0),
                torch.zeros((2, num_cards)),
                torch.zeros((2, GAMEPLAY_SIGNAL_DIM)),
                torch.tensor([3, 5], dtype=torch.int64),
                torch.tensor([17, 15], dtype=torch.int64),
                history=hist,
            )
            assert d_out.shape == (2, num_cards)
            assert h_out.shape == (2, num_cards)
            assert torch.allclose(h_out.sum(dim=-1), torch.tensor([3.0, 5.0]), atol=1e-3)


def test_gru_belief_net_save_load_roundtrip_and_gradient_flow(tmp_path: Path) -> None:
    torch.manual_seed(5)
    num_cards = 12
    encoder = _make_program_encoder(num_cards, width=10, seed=12)
    model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=20,
        embedding=encoder,
        use_history=True,
        history_mode="gru",
        history_layers=2,
    )

    hist = _make_random_history(batch=4, seq_len=6, num_cards=num_cards, lengths=[6, 5, 4, 2], seed=41)
    prior = torch.full((4, num_cards), 2.0)
    revealed = torch.zeros((4, num_cards))
    signals = torch.randn((4, GAMEPLAY_SIGNAL_DIM))
    hand_sz = torch.tensor([4, 4, 4, 4], dtype=torch.int64)
    lib_sz = torch.tensor([16, 16, 16, 16], dtype=torch.int64)
    target_deck = torch.zeros((4, num_cards))
    target_deck[:, :4] = 5.0
    target_hand = torch.zeros((4, num_cards))
    target_hand[:, :2] = 2.0

    # Three optimizer steps un-zero both residual heads and verify gradients flow through GRU and program encoder.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        pd, ph = model(prior, revealed, signals, hand_sz, lib_sz, history=hist)
        loss = belief_loss(pd, ph, target_deck=target_deck, target_hand=target_hand)
        loss.backward()
        opt.step()

    assert model.recurrent_history is not None
    gru_weight = model.recurrent_history.gru.get_parameter("weight_ih_l0")
    assert gru_weight.grad is not None
    assert float(gru_weight.grad.abs().sum().item()) > 0.0
    assert encoder.token_embedding.weight.grad is not None
    assert float(encoder.token_embedding.weight.grad.abs().sum().item()) > 0.0

    model.eval()
    ckpt = tmp_path / "gru_belief_net.pt"
    save_belief_net(ckpt, model)
    reloaded = load_belief_net(ckpt)
    assert reloaded.use_history is True
    assert reloaded.history_mode == "gru"
    assert reloaded.history_layers == 2
    assert isinstance(reloaded.embedding, CardTable)

    with torch.no_grad():
        d_orig, h_orig = model(prior, revealed, signals, hand_sz, lib_sz, history=hist)
        d_load, h_load = reloaded(prior, revealed, signals, hand_sz, lib_sz, history=hist)
        assert torch.allclose(d_orig, d_load, atol=1e-5)
        assert torch.allclose(h_orig, h_load, atol=1e-5)

        h_step_orig = model.step_history(hist.step_at(0))
        h_step_load = reloaded.step_history(hist.step_at(0))
        assert torch.allclose(h_step_orig, h_step_load, atol=1e-5)


def test_extract_public_zone_tokens_and_cli_history_mode_flag() -> None:
    decks = [deck.main for _, deck in elemental_decks()[:2]]
    card_names = tuple(sorted({name for d in decks for name in d}))
    name_to_idx = {name: i for i, name in enumerate(card_names)}
    env = managym.Env(seed=7, skip_trivial=True)
    obs, _ = env.reset(
        managym.GameSetup(
            players=[
                managym.PlayerConfig(name="Hero", decklist=decks[0]),
                managym.PlayerConfig(name="Opp", decklist=decks[1]),
            ],
            decklists="closed",
        )
    )
    buf = BeliefHistoryBuffer(len(card_names), max_steps=16)
    seen_zones: set[int] = set()
    for _ in range(40):
        acting = int(obs.agent.player_index)
        revealed, signals, hand_sz, lib_sz = extract_public_belief_inputs(obs, card_names=card_names, hero_seat=acting)
        z_cards, z_ids, z_counts = extract_public_zone_tokens(
            obs, card_names=card_names, hero_seat=acting, name_to_idx=name_to_idx
        )
        valid = z_cards >= 0
        assert bool((z_ids[valid] < NUM_PUBLIC_ZONES).all())
        assert bool((z_counts[valid] > 0).all())
        seen_zones.update(int(z) for z in z_ids[valid].tolist())
        buf.record_step(
            revealed_counts=revealed,
            gameplay_signals=signals,
            opp_hand_size=hand_sz,
            opp_library_size=lib_sz,
            public_zones=(z_cards, z_ids, z_counts),
        )
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break

    batch = pack_history_batches([buf.snapshot_tensors()])
    assert batch.zone_card_ids is not None
    assert batch.zone_ids is not None
    assert batch.zone_counts is not None
    assert seen_zones <= {
        PUBLIC_ZONE_OPP_PERMANENTS,
        PUBLIC_ZONE_HERO_PERMANENTS,
        PUBLIC_ZONE_STACK,
        PUBLIC_ZONE_GRAVEYARD,
        PUBLIC_ZONE_EXILE,
    }
    assert len(seen_zones) > 0

    cfg_default = _parse_args(["--decks-path", "d.pt", "--out-dir", "o", "--format", "TLA"])
    assert cfg_default.belief_history_mode == "gru"
    cfg_tx = _parse_args(
        ["--decks-path", "d.pt", "--out-dir", "o", "--format", "TLA", "--belief-history-mode", "transformer"]
    )
    assert cfg_tx.belief_history_mode == "transformer"


def test_gru_belief_net_learns_from_public_zone_history() -> None:
    torch.manual_seed(101)
    num_cards = 8
    encoder = _make_program_encoder(num_cards, width=8, seed=3)
    model = BeliefNet(
        signal_dim=GAMEPLAY_SIGNAL_DIM,
        hidden_dim=24,
        embedding=encoder,
        use_history=True,
        history_mode="gru",
        history_layers=1,
    )

    def make_batch(
        size: int, seed: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, BeliefHistoryBatch]:
        gen = torch.Generator().manual_seed(seed)
        archetype = torch.randint(0, 2, (size,), generator=gen).bool()
        prior = torch.full((size, num_cards), 2.5)
        revealed = torch.zeros((size, num_cards))
        signals = torch.zeros((size, GAMEPLAY_SIGNAL_DIM))
        hand_sz = torch.full((size,), 4, dtype=torch.int64)
        lib_sz = torch.full((size,), 16, dtype=torch.int64)

        # Identical scalars & revealed counts; the ONLY tell is an earlier card on the stack / opp permanents.
        events = torch.zeros((size, 3, HISTORY_EVENT_DIM))
        card_ids = torch.full((size, 3), -1, dtype=torch.int64)
        mask = torch.ones((size, 3), dtype=torch.bool)
        z_cards = torch.full((size, 3, 4), -1, dtype=torch.int32)
        z_ids = torch.zeros((size, 3, 4), dtype=torch.uint8)
        z_cnt = torch.zeros((size, 3, 4), dtype=torch.uint8)
        z_cards[archetype, 0, 0] = 0
        z_ids[archetype, 0, 0] = PUBLIC_ZONE_STACK
        z_cnt[archetype, 0, 0] = 1
        z_cards[~archetype, 0, 0] = 4
        z_ids[~archetype, 0, 0] = PUBLIC_ZONE_OPP_PERMANENTS
        z_cnt[~archetype, 0, 0] = 1

        target_deck = torch.zeros((size, num_cards))
        target_hand = torch.zeros((size, num_cards))
        target_deck[archetype, :4] = 5.0
        target_hand[archetype, :4] = 1.0
        target_deck[~archetype, 4:] = 5.0
        target_hand[~archetype, 4:] = 1.0
        hist = BeliefHistoryBatch(
            events=events,
            card_ids=card_ids,
            mask=mask,
            zone_card_ids=z_cards,
            zone_ids=z_ids,
            zone_counts=z_cnt,
        )
        return prior, revealed, signals, hand_sz, lib_sz, target_deck, target_hand, hist

    tr = make_batch(64, seed=1)
    va = make_batch(32, seed=2)
    with torch.no_grad():
        init_d, init_h = model(va[0], va[1], va[2], va[3], va[4], history=va[7])
        init_loss = float(belief_loss(init_d, init_h, target_deck=va[5], target_hand=va[6]).item())

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        pd, ph = model(tr[0], tr[1], tr[2], tr[3], tr[4], history=tr[7])
        loss = belief_loss(pd, ph, target_deck=tr[5], target_hand=tr[6])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        final_d, final_h = model(va[0], va[1], va[2], va[3], va[4], history=va[7])
        final_loss = float(belief_loss(final_d, final_h, target_deck=va[5], target_hand=va[6]).item())

    assert final_loss < init_loss * 0.75

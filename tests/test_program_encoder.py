"""Behavior tests for `jace.cards.PackedProgramEncoder` and its integration with `jace.belief`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    BeliefNet,
    MatchupPredictor,
    SetTransformerPrior,
    belief_loss,
    load_belief_net,
    save_belief_net,
)
from jace.cards import CardTable, PackedProgramEncoder, pack_programs
from jace.cards.program_encoder import _unrolled_packed_gru, packed_gru
from jace.data import (
    FIRST_PROGRAM_TOKEN,
    NO_PROGRAM_TOKEN,
    PADDING_TOKEN,
    UNKNOWN_TOKEN,
    program_tokens_for_names,
)
from jace.data.catalog import engine_cards, program_vocabulary

if TYPE_CHECKING:
    from pathlib import Path

_PROGRAMS = (
    (FIRST_PROGRAM_TOKEN, FIRST_PROGRAM_TOKEN + 1, FIRST_PROGRAM_TOKEN + 2),
    (NO_PROGRAM_TOKEN,),
    (FIRST_PROGRAM_TOKEN + 3, UNKNOWN_TOKEN),
    tuple(range(FIRST_PROGRAM_TOKEN, FIRST_PROGRAM_TOKEN + 7)),
    (FIRST_PROGRAM_TOKEN + 4,),
)
_VOCABULARY = FIRST_PROGRAM_TOKEN + 8


def _pad(programs: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    out = torch.full((len(programs), max(map(len, programs))), PADDING_TOKEN, dtype=torch.int64)
    for row, seq in enumerate(programs):
        out[row, : len(seq)] = torch.tensor(seq, dtype=torch.int64)
    return out


def test_card_vector_depends_only_on_its_own_program_and_not_pool_padding() -> None:
    torch.manual_seed(0)
    full = PackedProgramEncoder(_pad(_PROGRAMS), vocabulary_size=_VOCABULARY, width=12)
    subset_ids = [4, 0, 2]
    subset = PackedProgramEncoder(_pad(tuple(_PROGRAMS[i] for i in subset_ids)), vocabulary_size=_VOCABULARY, width=12)
    subset.load_state_dict(full.state_dict())

    with torch.no_grad():
        assert torch.allclose(subset.encode_catalog(), full.encode_catalog()[subset_ids], atol=1e-6)


def test_unrolled_mps_packed_gru_matches_pytorch_packed_sequence_forward_and_backward() -> None:
    torch.manual_seed(7)
    schedule = pack_programs(_pad(_PROGRAMS), padding_idx=PADDING_TOKEN)
    emb = torch.nn.Embedding(_VOCABULARY, 10, padding_idx=PADDING_TOKEN)
    gru = torch.nn.GRU(10, 14, num_layers=1)

    x_ref = emb(schedule.packed_tokens).detach().requires_grad_()
    out_ref, hid_ref = packed_gru(gru, x_ref, sizes=schedule.sizes)
    loss_ref = out_ref.square().mean() + hid_ref.square().mean()
    grads_ref = torch.autograd.grad(loss_ref, (x_ref, *gru.parameters()))

    x_alt = x_ref.detach().clone().requires_grad_()
    out_alt, hid_alt = _unrolled_packed_gru(gru, x_alt, sizes=schedule.sizes)
    loss_alt = out_alt.square().mean() + hid_alt.square().mean()
    grads_alt = torch.autograd.grad(loss_alt, (x_alt, *gru.parameters()))

    assert torch.allclose(out_ref, out_alt, atol=1e-5)
    assert torch.allclose(hid_ref, hid_alt, atol=1e-5)
    for g_ref, g_alt in zip(grads_ref, grads_alt, strict=True):
        assert torch.allclose(g_ref, g_alt, atol=1e-5)


def test_freeze_and_belief_checkpoint_roundtrip_preserve_exact_outputs(tmp_path: Path) -> None:
    torch.manual_seed(3)
    encoder = PackedProgramEncoder(_pad(_PROGRAMS), vocabulary_size=_VOCABULARY, width=10)
    cards = torch.tensor([[2, 0], [4, 1]], dtype=torch.int64)
    frozen = encoder.freeze()
    assert isinstance(frozen, CardTable)
    assert not list(frozen.parameters())
    assert torch.allclose(frozen(cards), encoder(cards).detach(), atol=1e-6)

    # Verify gradients flow through PackedProgramEncoder inside BeliefNet, SetTransformerPrior, and MatchupPredictor.
    belief_net = BeliefNet(signal_dim=GAMEPLAY_SIGNAL_DIM, hidden_dim=16, embedding=encoder)
    num_cards = len(_PROGRAMS)
    prior = torch.full((2, num_cards), 2.0)
    revealed = torch.zeros((2, num_cards))
    signals = torch.zeros((2, GAMEPLAY_SIGNAL_DIM))
    hand_sz = torch.tensor([3, 4], dtype=torch.int64)
    lib_sz = torch.tensor([10, 12], dtype=torch.int64)

    target_deck = torch.tensor([[6.0, 2.0, 3.0, 1.0, 1.0], [2.0, 5.0, 4.0, 3.0, 2.0]])
    target_hand = torch.tensor([[2.0, 0.0, 1.0, 0.0, 0.0], [0.0, 2.0, 1.0, 1.0, 0.0]])
    opt = torch.optim.AdamW(belief_net.parameters(), lr=1e-2)
    initial_tokens = encoder.token_embedding.weight.detach().clone()
    # Step 1 updates BeliefNet's zero-init output head; step 2 backpropagates into the packed-GRU encoder.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        deck_pred, hand_pred = belief_net(prior, revealed, signals, hand_sz, lib_sz)
        loss = belief_loss(deck_pred, hand_pred, target_deck=target_deck, target_hand=target_hand)
        loss.backward()
        opt.step()
    assert encoder.token_embedding.weight.grad is not None
    assert float(encoder.token_embedding.weight.grad.abs().sum().item()) > 0.0
    assert not torch.allclose(encoder.token_embedding.weight.detach(), initial_tokens)

    # Saving and reloading BeliefNet freezes the trained program vectors with exact parity.
    belief_net.eval()
    ckpt = tmp_path / "belief_net.pt"
    save_belief_net(ckpt, belief_net)
    reloaded = load_belief_net(ckpt)
    assert isinstance(reloaded.embedding, CardTable)
    with torch.no_grad():
        d0, h0 = belief_net(prior, revealed, signals, hand_sz, lib_sz)
        d1, h1 = reloaded(prior, revealed, signals, hand_sz, lib_sz)
    assert torch.allclose(d0, d1, atol=1e-5)
    assert torch.allclose(h0, h1, atol=1e-5)

    # Verify SetTransformerPrior and MatchupPredictor accept PackedProgramEncoder directly.
    v0 = MatchupPredictor(PackedProgramEncoder(_pad(_PROGRAMS), vocabulary_size=_VOCABULARY, width=10), width=16)
    set_prior = SetTransformerPrior(
        PackedProgramEncoder(_pad(_PROGRAMS), vocabulary_size=_VOCABULARY, width=10), width=16, layers=1, heads=2
    )
    assert v0.predict_equity(prior, prior).shape == (2,)
    assert set_prior(revealed, prior, torch.full((2, num_cards), 1.0)).shape == (2, num_cards)


def test_program_tokens_for_names_and_empty_row_fail_fast() -> None:
    vocab = {(1, 10): 0, (2, 20): 1}
    tokens = program_tokens_for_names(
        ("Bolt", "Missing", "UnknownOp"),
        programs={"Bolt": (1, 10, 2, 20), "UnknownOp": (99, 99)},
        vocabulary=vocab,
    )
    assert tokens.tolist() == [
        [FIRST_PROGRAM_TOKEN, FIRST_PROGRAM_TOKEN + 1],
        [NO_PROGRAM_TOKEN, PADDING_TOKEN],
        [UNKNOWN_TOKEN, PADDING_TOKEN],
    ]

    with pytest.raises(ValueError, match="no non-padding program tokens"):
        pack_programs(torch.zeros((2, 3), dtype=torch.int64), padding_idx=PADDING_TOKEN)


def test_rebind_cards_preserves_weights_and_enables_zero_shot_cross_set_belief() -> None:
    vocab = program_vocabulary()
    vocab_size = FIRST_PROGRAM_TOKEN + len(vocab)
    all_cards = engine_cards()
    tla_names = tuple(card.name for card in all_cards if card.set_code == "TLA")[:12]
    fdn_names = tuple(card.name for card in all_cards if card.set_code == "FDN")[:16]
    assert set(tla_names).isdisjoint(set(fdn_names))

    programs = {card.name: card.program for card in all_cards}
    tla_tokens = program_tokens_for_names(tla_names, programs=programs, vocabulary=vocab)
    torch.manual_seed(42)
    encoder = PackedProgramEncoder(tla_tokens, vocabulary_size=vocab_size, width=16)
    weights_before = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
    belief_net = BeliefNet(signal_dim=GAMEPLAY_SIGNAL_DIM, hidden_dim=16, embedding=encoder, use_history=False)

    # Rebind to unseen FDN cards using managym.catalog_tokens() automatically.
    encoder.rebind_cards(fdn_names)
    assert encoder.cards == len(fdn_names)
    for key, expected in weights_before.items():
        assert torch.equal(encoder.state_dict()[key], expected), f"weight drifted at {key}"

    # Outputs must match a fresh encoder initialized directly on FDN with the same trained weights.
    fdn_tokens = program_tokens_for_names(fdn_names, programs=programs, vocabulary=vocab)
    reference = PackedProgramEncoder(fdn_tokens, vocabulary_size=vocab_size, width=16)
    reference.load_state_dict(weights_before)
    with torch.no_grad():
        assert torch.allclose(encoder.encode_catalog(), reference.encode_catalog(), atol=1e-6)

        num_fdn = len(fdn_names)
        deck_prior = torch.full((2, num_fdn), 1.5)
        revealed = torch.zeros((2, num_fdn))
        signals = torch.zeros((2, GAMEPLAY_SIGNAL_DIM))
        hand_sz = torch.tensor([5, 4], dtype=torch.int64)
        lib_sz = torch.tensor([20, 18], dtype=torch.int64)
        pred_deck, pred_hand = belief_net(deck_prior, revealed, signals, hand_sz, lib_sz)
    assert pred_deck.shape == (2, num_fdn)
    assert pred_hand.shape == (2, num_fdn)
    assert torch.allclose(pred_hand.sum(dim=-1), hand_sz.float(), atol=1e-3)

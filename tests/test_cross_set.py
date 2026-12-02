from __future__ import annotations

import json
from typing import TYPE_CHECKING

from jace.collect.agent import build_agent
from jace.eval.cross_set import (
    build_cross_set_deals,
    build_cross_set_decks,
    evaluate_cross_set,
    main,
    set_card_names,
)
from jace.policy import save_policy

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_BASIC_LANDS = frozenset({"Plains", "Island", "Swamp", "Mountain", "Forest"})


def test_fdn_card_pool_has_zero_overlap_with_tla_and_builds_deterministic_limited_decks() -> None:
    fdn_cards = set_card_names("FDN")
    tla_cards = set_card_names("TLA")
    assert len(fdn_cards) == 145
    assert fdn_cards.isdisjoint(tla_cards)

    decks_a = build_cross_set_decks("FDN", count=10, seed=9901)
    decks_b = build_cross_set_decks("FDN", count=10, seed=9901)
    assert len(decks_a) == 10
    assert [(name, dict(deck.main)) for name, deck in decks_a] == [(name, dict(deck.main)) for name, deck in decks_b]

    seen_non_basics: set[str] = set()
    for _name, deck in decks_a:
        assert sum(deck.main.values()) == 40
        non_basics = {card for card in deck.main if card not in _BASIC_LANDS}
        assert non_basics <= fdn_cards
        assert non_basics.isdisjoint(tla_cards)
        seen_non_basics.update(non_basics)
    assert len(seen_non_basics) >= 60

    deals = build_cross_set_deals("FDN", deals=4, deck_count=10, seed=9901)
    assert len(deals) == 4


def test_evaluate_cross_set_runs_zero_shot_policy_checkpoint_and_cli_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent, obs_spec = build_agent(hidden_dim=16, attention_layers=1)
    ckpt_path = tmp_path / "tiny_policy.safetensors"
    save_policy(agent, obs_spec, path=ckpt_path)

    result = evaluate_cross_set(
        str(ckpt_path),
        model_b="heuristic",
        set_code="FDN",
        deals=1,
        deck_count=4,
        seed=17,
        num_workers=1,
        max_actions=80,
    )
    assert result.set_code == "FDN"
    assert result.unique_set_cards == 145
    assert result.deals == 1
    assert result.games == 2

    out_json = tmp_path / "fdn_eval.json"
    code = main(
        [
            "--model-a",
            str(ckpt_path),
            "--model-b",
            "heuristic",
            "--set",
            "FDN",
            "--deals",
            "1",
            "--decks",
            "4",
            "--seed",
            "17",
            "--num-workers",
            "1",
            "--max-actions",
            "80",
            "--out",
            str(out_json),
        ]
    )
    assert code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["set_code"] == "FDN"
    assert stdout_payload["unique_set_cards"] == 145
    assert stdout_payload["games"] == 2

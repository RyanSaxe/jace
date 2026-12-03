from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import managym
import pytest
import torch
from managym.policy import PolicyRegistry, PolicySpec

from jace.belief import GAMEPLAY_SIGNAL_DIM, BeliefNet, fit_format_prior, save_belief_net, save_format_prior
from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.deals import build_deals, heuristic_player, play_match
from jace.eval.players import resolve_player_spec
from jace.policy import BUNDLE_FORMAT_VERSION, export_bundle, load_bundle, save_policy
from jace.policy.bundle import main
from jace.policy.provider import provider

if TYPE_CHECKING:
    from pathlib import Path


def _create_belief_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    card_names = ("Plains", "Mountain", "Island", "Swamp", "Forest")
    decks = torch.tensor([[10, 10, 0, 0, 0], [0, 0, 10, 10, 0]], dtype=torch.uint8)
    prior = fit_format_prior("bundle-test", card_names, decks)
    save_format_prior(path / "prior.pt", prior)
    net = BeliefNet(signal_dim=GAMEPLAY_SIGNAL_DIM, hidden_dim=16, use_history=False)
    save_belief_net(path / "belief_net.pt", net)
    return path


def test_export_and_load_bundle_with_belief_portability_arena_and_academy_interop(tmp_path: Path) -> None:
    agent, obs_spec = build_agent(hidden_dim=16, attention_layers=1)
    ckpt = tmp_path / "source.safetensors"
    save_policy(agent, obs_spec, path=ckpt)
    belief_dir = _create_belief_dir(tmp_path / "belief_src")

    bundle_dir = export_bundle(
        tmp_path / "exported",
        checkpoint=ckpt,
        belief_dir=belief_dir,
        deterministic=True,
        name="jace-test-bundle",
        extra={"era": "v11"},
    )
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "policy.safetensors").is_file()
    assert (bundle_dir / "policy.json").is_file()
    assert (bundle_dir / "belief" / "belief_net.pt").is_file()
    assert (bundle_dir / "belief" / "prior.pt").is_file()

    # Relocate bundle to another directory to verify relative-path portability.
    relocated = tmp_path / "relocated_bundle"
    shutil.copytree(bundle_dir, relocated)

    with load_bundle(relocated) as bundle:
        assert bundle.manifest.format_version == BUNDLE_FORMAT_VERSION
        assert bundle.label == "jace-test-bundle"
        assert bundle.belief_net is not None
        assert bundle.prior is not None
        assert bundle.prior.format_id == "bundle-test"

        deals = build_deals(elemental_decks()[:2], count=1, seed=7)
        env = managym.Env(seed=deals[0].seed, skip_trivial=True, decision_memory=bundle.needs_decision_memory)
        obs, _ = env.reset(deals[0].game_setup())
        action = bundle.act(obs)
        assert 0 <= action < len(obs.action_space.actions)
        eval_action, probs, _value = bundle.evaluate(obs)
        assert eval_action == action
        assert len(probs) == len(obs.action_space.actions)

        # Direct Arena / play_match adapter.
        score = play_match(bundle, heuristic_player(), deals=deals, max_actions=60)
        assert score.games == 2

        # Academy interop via to_academy_policy() and PolicySpec.read(policy.json).
        academy_policy = bundle.to_academy_policy()
        registry = PolicyRegistry(providers={"jace": provider})
        key = registry.register(academy_policy)
        assert registry.descriptor(key).provider == "jace"

    spec = PolicySpec.read(bundle_dir / "policy.json")
    spec_registry = PolicyRegistry(providers={"jace": provider})
    spec_key = spec_registry.register(spec)
    assert spec_registry.descriptor(spec_key).provider == "jace"

    # Arena resolve_player_spec accepts bundle directories directly.
    assert resolve_player_spec(str(relocated)) == relocated / "policy.safetensors"

    # Corrupting policy.safetensors fails hash verification on load_bundle.
    bad_file = relocated / "policy.safetensors"
    bad_file.write_bytes(bad_file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_bundle(relocated)


def test_export_bundle_policy_only_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    agent, obs_spec = build_agent(hidden_dim=16, attention_layers=1)
    ckpt = tmp_path / "policy_only.safetensors"
    save_policy(agent, obs_spec, path=ckpt)
    out_dir = tmp_path / "cli_bundle"

    code = main(["export", "--checkpoint", str(ckpt), "--out-dir", str(out_dir), "--name", "cli-test"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bundle_dir"] == str(out_dir.resolve())

    with load_bundle(out_dir) as bundle:
        assert bundle.label == "cli-test"
        assert bundle.belief_net is None
        assert bundle.prior is None

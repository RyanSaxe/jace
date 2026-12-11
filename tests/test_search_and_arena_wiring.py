from pathlib import Path
from types import SimpleNamespace

import managym
import pytest
import torch
from managym.enums import ActionSpaceEnum, ZoneEnum

from jace.belief import BeliefOverride, fit_format_prior
from jace.collect.agent import build_agent
from jace.collect.decks import elemental_decks
from jace.eval.arena import (
    SearchConfigSummary,
    ledger_path_for,
    load_match_records,
    player_id_for,
    run_arena_match,
)
from jace.eval.deals import Deal, build_deals
from jace.forks._search_select import _should_expand_probe
from jace.forks.arena import fit_arena_format_prior, run_search_arena_match
from jace.forks.arena import main as search_arena_main
from jace.forks.search import (
    SearchConfig,
    _select_action,
    build_belief_from_obs,
    extract_public_belief_inputs,
    extract_revealed_hand_cards,
    run_local_search,
    sample_opponent_worlds,
)
from jace.policy import PolicyScope, save_policy


def _advance_to_branchable_priority(
    deal: Deal,
) -> tuple[managym.Env, managym.Observation]:
    env = managym.Env(seed=deal.seed, skip_trivial=True)
    obs, _ = env.reset(deal.game_setup())
    for _ in range(80):
        if env.is_game_over():
            break
        if len(obs.action_space.actions) >= 2 and int(obs.opponent.zone_counts[int(ZoneEnum.HAND)]) >= 2:
            return env, obs
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    return env, obs


def _advance_to_priority(env: managym.Env, obs: managym.Observation) -> tuple[managym.Env, managym.Observation]:
    cur_env, cur_obs = env.clone_env(), obs
    for _ in range(20):
        if int(cur_obs.action_space.action_space_type) == int(ActionSpaceEnum.PRIORITY):
            break
        cur_obs, _, done, trunc, _ = cur_env.step(0)
        if done or trunc:
            break
    return cur_env, cur_obs


def test_sample_opponent_worlds_respects_closed_decklists_dynamic_hand_and_overrides() -> None:
    deal = build_deals(elemental_decks()[:2], count=1, seed=11, decklists="closed")[0]
    env, obs = _advance_to_branchable_priority(deal)
    hero_seat = int(obs.agent.player_index)
    opp_seat = int(obs.opponent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-test")

    revealed, signals, opp_hand_size, opp_lib_size = extract_public_belief_inputs(
        obs,
        card_names=prior.card_names,
        hero_seat=hero_seat,
    )
    assert signals.shape == (16,)
    assert opp_hand_size == int(obs.opponent.zone_counts[int(ZoneEnum.HAND)])
    assert opp_lib_size == int(obs.opponent.zone_counts[int(ZoneEnum.LIBRARY)])

    belief, rev_out = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    assert torch.equal(rev_out, revealed)
    assert belief.opp_hand_size == opp_hand_size

    # Choose one card known to exist in opponent's deck to pin and one to exclude.
    opp_deck = deal.deck_a if opp_seat == 0 else deal.deck_b
    deck_cards = [name for name in sorted(opp_deck) if name in prior.card_names]
    pin_card = deck_cards[0]
    exclude_card = deck_cards[1]

    # Materialize worlds with pinned card and excluded card.
    override = BeliefOverride(pinned_in_hand={pin_card: 1}, excluded_cards=frozenset({exclude_card}))
    worlds = sample_opponent_worlds(
        env,
        belief,
        opp_seat=opp_seat,
        k=3,
        seed=42,
        revealed_counts=revealed,
        overrides=override,
    )
    assert len(worlds) == 3
    for world in worlds:
        snap = world.hand_snapshot(opp_seat).cards
        assert sum(snap.values()) == opp_hand_size
        assert snap.get(pin_card, 0) >= 1
        assert snap.get(exclude_card, 0) == 0

    # Verify dynamic hand sizes strictly above 7 cards (no 7-card cap) on a real >7-card Priority state.
    big_env, big_obs = _advance_to_priority(env, obs)
    big_hero, big_opp = int(big_obs.agent.player_index), int(big_obs.opponent.player_index)
    big_opp_deck = deal.deck_a if big_opp == 0 else deal.deck_b
    basic_in_opp = next(name for name in big_opp_deck if name in {"Plains", "Island", "Swamp", "Mountain", "Forest"})
    while int(big_obs.opponent.zone_counts[int(ZoneEnum.HAND)]) <= 7:
        big_env.scenario_force_card_in_hand(big_opp, basic_in_opp)
        big_obs = big_env.scenario_refresh()
    big_hand_size = int(big_obs.opponent.zone_counts[int(ZoneEnum.HAND)])
    assert big_hand_size > 7
    big_belief, _ = build_belief_from_obs(big_obs, prior=prior, hero_seat=big_hero, prior_only=True)
    big_worlds = sample_opponent_worlds(big_env, big_belief, opp_seat=big_opp, k=2, seed=99)
    assert len(big_worlds) == 2
    for world in big_worlds:
        assert sum(world.hand_snapshot(big_opp).cards.values()) == big_hand_size

    # Over-pinning beyond opp_hand_size must raise ValueError.
    over_pinned = BeliefOverride(pinned_in_hand={pin_card: opp_hand_size + 1})
    with pytest.raises(ValueError, match="exceeds opp_hand_size"):
        sample_opponent_worlds(
            env,
            belief,
            opp_seat=opp_seat,
            k=1,
            seed=7,
            revealed_counts=revealed,
            overrides=over_pinned,
        )


def test_run_local_search_truncated_and_terminal() -> None:
    deal = build_deals(elemental_decks()[:2], count=1, seed=19, decklists="closed")[0]
    env, obs = _advance_to_branchable_priority(deal)
    hero_seat = int(obs.agent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-test")
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)

    agent, obs_space = build_agent(
        hidden_dim=16,
        attention_layers=1,
        bucketed_shapes=True,
        live_tokens=False,
    )
    agent.eval()
    num_actions = len(obs.action_space.actions)
    assert num_actions >= 2

    with PolicyScope(agent) as scope:
        trunc_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(worlds=2, horizon_plies=4, max_plies=16, temperature=0.0, prior_only=True),
            seed=123,
            revealed_counts=revealed,
        )
        assert 0 <= trunc_res.chosen_action < num_actions
        assert len(trunc_res.action_values) == num_actions
        assert len(trunc_res.action_ci95) == num_actions
        assert len(trunc_res.policy_priors) == num_actions
        assert trunc_res.worlds_sampled == 2
        assert trunc_res.rollout_horizon == 4
        assert trunc_res.elapsed_ms > 0.0

        term_res = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(worlds=2, horizon_plies=None, max_plies=12, temperature=0.0, prior_only=True),
            seed=123,
            revealed_counts=revealed,
        )
        assert 0 <= term_res.chosen_action < num_actions
        assert len(term_res.action_values) == num_actions
        assert term_res.worlds_sampled == 2
        assert term_res.rollout_horizon is None
        assert term_res.elapsed_ms > 0.0


def test_arena_match_wired_search_and_cli_sweep(tmp_path: Path) -> None:
    agent, obs_space = build_agent(
        hidden_dim=16,
        attention_layers=1,
        bucketed_shapes=True,
        live_tokens=False,
    )
    agent.eval()
    ckpt_path = tmp_path / "tiny-policy.safetensors"
    save_policy(agent, obs_space, path=ckpt_path)

    # Verify search_config_a on pure jace.eval.arena.run_arena_match fails clearly without deal_runner,
    # and run_search_arena_match rejects non-checkpoint specs clearly.
    search_cfg = SearchConfigSummary(worlds=2, horizon=4, belief_id="prior-only")
    with pytest.raises(ValueError, match="deal_runner"):
        run_arena_match(
            tmp_path,
            format_id="elemental-search-test",
            model_a="tiny-policy",
            model_b="random",
            deals=1,
            seed=23,
            num_workers=1,
            max_actions=24,
            search_config_a=search_cfg,
            model_a_spec=ckpt_path,
        )
    with pytest.raises(ValueError, match="Search requires a policy checkpoint"):
        run_search_arena_match(
            tmp_path,
            format_id="elemental-search-test",
            model_a="heuristic",
            model_b="random",
            deals=1,
            seed=23,
            num_workers=1,
            search_config_a=search_cfg,
        )

    record = run_search_arena_match(
        tmp_path,
        format_id="elemental-search-test",
        model_a="tiny-policy",
        model_b="random",
        deals=1,
        seed=23,
        num_workers=1,
        max_actions=24,
        search_config_a=search_cfg,
        model_a_spec=ckpt_path,
    )
    assert record.deals == 1
    assert record.wins_a + record.losses_a + record.draws == 2
    assert record.search_config_a == search_cfg
    assert record.ms_per_decision_a > 0.0
    assert player_id_for(record.model_a, record.search_config_a) == "tiny-policy[search:w2,h4,prior-only]"

    loaded = load_match_records(ledger_path_for(tmp_path), format_id="elemental-search-test")
    assert loaded == [record]

    # Exercise CLI multi-world sweep (`python -m jace.forks.arena match --search-worlds 2,3 ...`).
    rc = search_arena_main(
        [
            "match",
            "--runs-dir",
            str(tmp_path),
            "--format",
            "elemental-cli-sweep",
            "--model-a",
            str(ckpt_path),
            "--model-b",
            "random",
            "--deals",
            "1",
            "--seed",
            "29",
            "--num-workers",
            "1",
            "--search-worlds",
            "2,3",
            "--horizon",
            "2",
            "--belief-prior-only",
        ]
    )
    assert rc == 0
    sweep_records = load_match_records(ledger_path_for(tmp_path), format_id="elemental-cli-sweep")
    assert len(sweep_records) == 2
    assert [r.search_config_a for r in sweep_records] == [
        SearchConfigSummary(worlds=2, horizon=2, belief_id="prior-only"),
        SearchConfigSummary(worlds=3, horizon=2, belief_id="prior-only"),
    ]
    assert all(r.ms_per_decision_a > 0.0 for r in sweep_records)
    assert len({r.match_id for r in sweep_records}) == 2

    # Base Exp2 defaults: SearchConfig & arena CLI default to horizon=24, confidence_skip_prob=0.98, all-root.
    assert SearchConfig().confidence_skip_prob == pytest.approx(0.98)
    assert SearchConfig().horizon_plies == 24
    assert SearchConfig().root_filter == "all"
    assert player_id_for("m", SearchConfigSummary(worlds=16, horizon=24, confidence_skip_prob=None)) == (
        "m[search:w16,h24,cs=none]"
    )
    assert player_id_for("m", SearchConfigSummary(worlds=16, horizon=24, confidence_skip_prob=0.9)) == (
        "m[search:w16,h24,cs=0.9]"
    )


def test_sample_opponent_worlds_materializes_absent_card_and_preserves_graveyard() -> None:
    deal = build_deals(elemental_decks(), count=1, seed=42, decklists="closed")[0]
    env = managym.Env(seed=deal.seed, skip_trivial=True)
    obs, _ = env.reset(deal.game_setup(swapped=False))
    gy_zone = int(ZoneEnum.GRAVEYARD)
    opp_gy_before: list[str] = []
    for _ in range(40):
        if env.is_game_over():
            break
        opp_gy_before = [str(c.characteristics.name) for c in obs.opponent_cards if int(c.zone) == gy_zone]
        if opp_gy_before and int(obs.opponent.zone_counts[int(ZoneEnum.HAND)]) >= 1:
            break
        obs, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    assert opp_gy_before, "expected opponent graveyard card in test game"
    hero_seat, opp_seat = int(obs.agent.player_index), int(obs.opponent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-test")
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)

    # Pin a format-legal card ABSENT from the opponent's true closed deck: 0.2.7 hypothesize_decklist
    # materializes it cleanly in hidden hand while preserving public zones like graveyard.
    opp_deck = deal.deck_a if opp_seat == 0 else deal.deck_b
    absent_card = next(name for name in prior.card_names if name not in opp_deck)
    missing: set[str] = set()
    worlds = sample_opponent_worlds(
        env,
        belief,
        opp_seat=opp_seat,
        k=2,
        seed=77,
        revealed_counts=revealed,
        overrides=BeliefOverride(pinned_in_hand={absent_card: 1}),
        unmaterialized_pins=missing,
    )
    assert missing == set()
    for world in worlds:
        assert world.hand_snapshot(opp_seat).cards.get(absent_card, 0) >= 1
        w_obs = world.observation_for_player(hero_seat)
        opp_gy_after = [str(c.characteristics.name) for c in w_obs.opponent_cards if int(c.zone) == gy_zone]
        assert sorted(opp_gy_after) == sorted(opp_gy_before)

    # On an open-decklist game, pinning a card absent from the disclosed deck still reports unmaterialized_pins.
    open_deal = build_deals(elemental_decks()[:2], count=1, seed=11, decklists="open")[0]
    open_env, open_obs = _advance_to_branchable_priority(open_deal)
    open_hero, open_opp = int(open_obs.agent.player_index), int(open_obs.opponent.player_index)
    open_belief, open_rev = build_belief_from_obs(open_obs, prior=prior, hero_seat=open_hero, prior_only=True)
    open_opp_deck = open_deal.deck_a if open_opp == 0 else open_deal.deck_b
    open_absent = next(name for name in prior.card_names if name not in open_opp_deck)
    open_missing: set[str] = set()
    sample_opponent_worlds(
        open_env,
        open_belief,
        opp_seat=open_opp,
        k=1,
        seed=77,
        revealed_counts=open_rev,
        overrides=BeliefOverride(pinned_in_hand={open_absent: 1}),
        unmaterialized_pins=open_missing,
    )
    assert open_absent in open_missing


def test_live_rng_reseeding_and_closed_library_shuffle_diverge_across_seeds() -> None:
    deal = build_deals(elemental_decks()[:2], count=1, seed=11, decklists="closed")[0]
    env, _obs = _advance_to_branchable_priority(deal)
    snap = env.snapshot()
    r1 = snap.restore(managym.RestoreOptions.exact(reseed=101))
    r2 = snap.restore(managym.RestoreOptions.exact(reseed=202))
    assert r1.snapshot().state_digest != r2.snapshot().state_digest

    def _trace_hands(branch_env: managym.Env) -> list[tuple[dict[str, int], dict[str, int]]]:
        heuristic = managym.Heuristic()
        seat = branch_env.current_agent_index()
        assert seat is not None
        cur_obs = branch_env.observation_for_player(int(seat))
        trace: list[tuple[dict[str, int], dict[str, int]]] = []
        for _ in range(16):
            if branch_env.is_game_over():
                break
            trace.append((dict(branch_env.hand_snapshot(0).cards), dict(branch_env.hand_snapshot(1).cards)))
            cur_obs, _, done, trunc, _ = branch_env.step(int(heuristic.select_action(cur_obs)))
            if done or trunc:
                break
        return trace

    s1 = snap.restore(managym.RestoreOptions.shuffle_libraries(seed=101))
    s2 = snap.restore(managym.RestoreOptions.shuffle_libraries(seed=202))
    assert _trace_hands(s1) != _trace_hands(s2)


def test_fit_format_prior_roundtrip_smoke() -> None:
    decks = torch.tensor([[4.0, 2.0, 10.0], [1.0, 4.0, 10.0]], dtype=torch.float32)
    prior = fit_format_prior("smoke", ("Card A", "Card B", "Forest"), decks)
    assert prior.card_names == ("Card A", "Card B", "Forest")


def test_extract_revealed_hand_cards_and_auto_pin_in_build_belief() -> None:
    deal = build_deals(elemental_decks()[:2], count=1, seed=11, decklists="closed")[0]
    _env, obs = _advance_to_branchable_priority(deal)
    hero_seat = int(obs.agent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-test")
    assert extract_revealed_hand_cards(obs, hero_seat=hero_seat) == {}

    known_card = prior.card_names[0]
    fake_revealed_card = SimpleNamespace(
        is_token=False,
        zone=int(ZoneEnum.HAND),
        characteristics=SimpleNamespace(name=known_card),
    )
    proxy_obs = SimpleNamespace(
        agent=obs.agent,
        agent_cards=obs.agent_cards,
        opponent_cards=[*obs.opponent_cards, fake_revealed_card],
    )
    assert extract_revealed_hand_cards(proxy_obs, hero_seat=hero_seat) == {known_card: 1}
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    assert float(belief.hand_probs.sum().item()) == pytest.approx(float(belief.opp_hand_size), abs=1e-4)
    assert revealed.shape == (len(prior.card_names),)


def test_mmd_regularized_search_action_selection() -> None:
    # Action 0 has a strong policy prior (0.90) vs action 1 (0.10), while noisy search slightly favors action 1.
    values = (0.50, 0.54)
    priors = (0.90, 0.10)
    assert _select_action(values, priors=priors, temperature=0.0, seed=1, prior_alpha=0.0) == 1
    # With MMD KL pull alpha=0.05, 0.05 * log(0.9/0.1) ~= +0.11 > +0.04 noise gap -> keeps strong prior action 0.
    assert _select_action(values, priors=priors, temperature=0.0, seed=1, prior_alpha=0.05) == 0
    # A decisive tactical swing (+0.30 win prob) still overrides the policy prior cleanly.
    assert _select_action((0.40, 0.70), priors=priors, temperature=0.0, seed=1, prior_alpha=0.05) == 1


def test_adaptive_search_gating_and_two_stage_probe_expansion() -> None:
    # Even at 99.99% policy confidence, probe disagreement forces expansion to catch overconfident blunders.
    assert (
        _should_expand_probe(
            (0.60, 0.78), priors=(0.9999, 0.0001), probe_chosen=1, expand_confidence=0.90, expand_margin=0.0
        )
        is True
    )
    # When probe agrees with a confident policy and margin is clear, early-exit without expanding.
    assert (
        _should_expand_probe(
            (0.75, 0.55), priors=(0.96, 0.04), probe_chosen=0, expand_confidence=0.90, expand_margin=0.05
        )
        is False
    )
    # Close probe Q-values within expand_margin still trigger expansion.
    assert (
        _should_expand_probe(
            (0.62, 0.59), priors=(0.96, 0.04), probe_chosen=0, expand_confidence=0.90, expand_margin=0.05
        )
        is True
    )
    # Low policy confidence (<0.90) triggers expansion even if probe tentatively agrees.
    assert (
        _should_expand_probe(
            (0.65, 0.50), priors=(0.70, 0.30), probe_chosen=0, expand_confidence=0.90, expand_margin=0.0
        )
        is True
    )

    deal = build_deals(elemental_decks()[:2], count=1, seed=19, decklists="closed")[0]
    env, obs = _advance_to_branchable_priority(deal)
    hero_seat = int(obs.agent.player_index)
    prior = fit_arena_format_prior(format_id="elemental-test")
    belief, revealed = build_belief_from_obs(obs, prior=prior, hero_seat=hero_seat, prior_only=True)
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    with PolicyScope(agent) as scope:
        skipped = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(worlds=4, horizon_plies=4, prior_only=True, confidence_skip_prob=0.0),
            seed=77,
            revealed_counts=revealed,
        )
        assert skipped.worlds_sampled == 0

        full = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(worlds=4, horizon_plies=4, prior_only=True),
            seed=77,
            revealed_counts=revealed,
        )
        expanded = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=4, horizon_plies=4, prior_only=True, probe_worlds=2, probe_expand_confidence=1.01
            ),
            seed=77,
            revealed_counts=revealed,
        )
        assert expanded.worlds_sampled == 4
        assert expanded.action_values == pytest.approx(full.action_values, abs=1e-6)
        assert expanded.chosen_action == full.chosen_action

        probe_only = run_local_search(
            env,
            obs,
            scope=scope,
            obs_space=obs_space,
            belief=belief,
            config=SearchConfig(
                worlds=4, horizon_plies=4, prior_only=True, probe_worlds=2, probe_expand_confidence=0.0
            ),
            seed=77,
            revealed_counts=revealed,
        )
        assert probe_only.worlds_sampled in {2, 4}

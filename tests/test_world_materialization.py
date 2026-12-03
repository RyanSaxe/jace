import json
from typing import Literal

import managym
import torch
from managym.enums import ActionEnum, ActionSpaceEnum, ZoneEnum

from jace.belief import BeliefOverride, BeliefState
from jace.collect.agent import build_agent
from jace.forks._worlds import _build_full_hand_from_constraints
from jace.forks.arena import fit_arena_format_prior
from jace.forks.search import SearchConfig, build_belief_from_obs, run_local_search, sample_opponent_worlds
from jace.policy import PolicyScope


def _advance_to_hero_priority(env: managym.Env, obs: managym.Observation) -> managym.Observation:
    for _ in range(20):
        in_priority = int(obs.action_space.action_space_type) == int(ActionSpaceEnum.PRIORITY)
        if in_priority and int(obs.agent.player_index) == 0:
            break
        obs, _, _, _, _ = env.step(0)
    return obs


def _cast_first_spell_and_resolve(env: managym.Env, obs: managym.Observation) -> managym.Observation:
    casted = False
    for _ in range(12):
        picked = 0
        if not casted and int(obs.agent.player_index) == 0:
            cast_idxs = [
                i
                for i, action in enumerate(obs.action_space.actions)
                if int(action.action_type) == int(ActionEnum.PRIORITY_CAST_SPELL)
            ]
            if cast_idxs:
                picked, casted = cast_idxs[0], True
        obs, _, _, _, _ = env.step(picked)
        if (
            casted
            and int(obs.agent.player_index) == 0
            and len(obs.stack_objects) == 0
            and int(obs.action_space.action_space_type) == int(ActionSpaceEnum.PRIORITY)
        ):
            break
    return obs


def _setup_duress_known_hand(
    mode: Literal["open", "closed"], *, deck_size_per_card: int = 30, extra_opp_battlefield: int = 0
) -> tuple[managym.Env, managym.Observation]:
    deck_a = {"Swamp": deck_size_per_card, "Duress": deck_size_per_card}
    deck_b = {"Forest": deck_size_per_card, "Llanowar Elves": deck_size_per_card}
    gs = managym.GameSetup(
        players=[managym.PlayerConfig(name="A", decklist=deck_a), managym.PlayerConfig(name="B", decklist=deck_b)],
        decklists=mode,
    )
    env = managym.Env(seed=1, skip_trivial=True)
    obs, _ = env.reset(gs)
    obs = _advance_to_hero_priority(env, obs)
    for _ in range(extra_opp_battlefield):
        env.scenario_force_battlefield(1, "Forest")
        env.scenario_force_battlefield(1, "Llanowar Elves")
    env.scenario_force_battlefield(0, "Swamp")
    env.scenario_force_card_in_hand(0, "Duress")
    obs = env.scenario_refresh()
    return env, _cast_first_spell_and_resolve(env, obs)


def _advance_to_next_hero_turn(env: managym.Env, obs: managym.Observation) -> managym.Observation:
    start_turn = obs.turn.turn_number
    for _ in range(20):
        obs, _, _, _, _ = env.step(0)
        if obs.turn.turn_number > start_turn and int(obs.agent.player_index) == 0:
            break
    return obs


def test_build_full_hand_from_constraints_includes_known_hand_and_respects_pool() -> None:
    belief = BeliefState(
        card_names=("Lightning Bolt", "Mountain", "Plains"),
        deck_copies=torch.tensor([4.0, 2.0, 2.0]),
        hand_probs=torch.tensor([0.99, 0.01, 0.01]),
        opp_hand_size=3,
        opp_library_size=4,
        prior_backend="bayesian_pool",
    )
    # Pool already includes known_hand; Lightning Bolt is exhausted by known_hand so the hidden slot must draw Mountain.
    constraints_json = json.dumps(
        {
            "hand_size": 3,
            "known_hand": {"Lightning Bolt": 2},
            "pool": {"Lightning Bolt": 2, "Mountain": 2},
        }
    )
    missing: set[str] = set()
    full_hand = _build_full_hand_from_constraints(
        constraints_json,
        belief,
        overrides=BeliefOverride(pinned_in_hand={"Lightning Bolt": 3}),
        world_seed=7,
        unmaterialized_pins=missing,
    )
    assert full_hand == {"Lightning Bolt": 2, "Mountain": 1}
    assert missing == {"Lightning Bolt"}

    # Closed-world preferred_hidden that fits hidden_slots and remaining_pool is merged with known_hand.
    merged = _build_full_hand_from_constraints(
        constraints_json,
        belief,
        overrides=None,
        world_seed=7,
        unmaterialized_pins=set(),
        preferred_hidden={"Mountain": 1},
    )
    assert merged == {"Lightning Bolt": 2, "Mountain": 1}

    # Oversized preferred_hidden (e.g. pre-hypothesis missed known_hand) falls back to remaining_pool sampling.
    resampled = _build_full_hand_from_constraints(
        constraints_json,
        belief,
        overrides=None,
        world_seed=7,
        unmaterialized_pins=set(),
        preferred_hidden={"Lightning Bolt": 2, "Mountain": 1},
    )
    assert resampled == {"Lightning Bolt": 2, "Mountain": 1}

    # When all hand slots are already known (hidden_slots == 0), return None and report any unsatisfied pin.
    full_known_json = json.dumps({"hand_size": 2, "known_hand": {"Mountain": 2}, "pool": {"Mountain": 4}})
    unsatisfied: set[str] = set()
    assert (
        _build_full_hand_from_constraints(
            full_known_json,
            belief,
            overrides=BeliefOverride(pinned_in_hand={"Mountain": 2, "Plains": 1}),
            world_seed=7,
            unmaterialized_pins=unsatisfied,
        )
        is None
    )
    assert unsatisfied == {"Plains"}


def test_materialize_known_hand_worlds_open_decklist() -> None:
    prior = fit_arena_format_prior(format_id="known-hand-open")
    env, obs = _setup_duress_known_hand("open")
    revealed_full_hand = dict(env.hand_snapshot(1).cards)

    belief_full, rev_full = build_belief_from_obs(obs, prior=prior, hero_seat=0, prior_only=True)
    worlds_full = sample_opponent_worlds(env, belief_full, opp_seat=1, k=2, seed=42, revealed_counts=rev_full)
    assert [dict(world.hand_snapshot(1).cards) for world in worlds_full] == [revealed_full_hand, revealed_full_hand]

    # Advance a turn so opponent plays/draws, creating a partial known_hand (known > 0 and hidden_slots > 0).
    obs_partial = _advance_to_next_hero_turn(env, obs)
    constraints = json.loads(env.hidden_hand_constraints_json(0))
    known_subset = {str(k): int(v) for k, v in constraints["known_hand"].items() if int(v) > 0}
    partial_hand_size = int(constraints["hand_size"])
    assert known_subset
    assert 0 < sum(known_subset.values()) < partial_hand_size

    belief_part, rev_part = build_belief_from_obs(obs_partial, prior=prior, hero_seat=0, prior_only=True)
    worlds_part = sample_opponent_worlds(env, belief_part, opp_seat=1, k=2, seed=99, revealed_counts=rev_part)
    assert len(worlds_part) == 2
    for world in worlds_part:
        hand = dict(world.hand_snapshot(1).cards)
        assert sum(hand.values()) == partial_hand_size
        assert all(hand.get(name, 0) >= count for name, count in known_subset.items())


def test_materialize_known_hand_worlds_closed_decklist_and_search() -> None:
    prior = fit_arena_format_prior(format_id="known-hand-closed")
    env, obs = _setup_duress_known_hand("closed")
    revealed_full_hand = dict(env.hand_snapshot(1).cards)

    # Full known hand (hidden_slots == 0): returns hypothesized branch directly without failing.
    belief_full, rev_full = build_belief_from_obs(obs, prior=prior, hero_seat=0, prior_only=True)
    unsatisfied: set[str] = set()
    worlds_full = sample_opponent_worlds(
        env,
        belief_full,
        opp_seat=1,
        k=2,
        seed=42,
        revealed_counts=rev_full,
        overrides=BeliefOverride(pinned_in_hand={"Plains": 1}),
        unmaterialized_pins=unsatisfied,
    )
    assert [dict(world.hand_snapshot(1).cards) for world in worlds_full] == [revealed_full_hand, revealed_full_hand]
    assert unsatisfied == {"Plains"}

    # Partial known hand (hidden_slots > 0): preserves known_hand and materializes pinned hidden cards cleanly.
    obs_partial = _advance_to_next_hero_turn(env, obs)
    partial_hand_size = int(obs_partial.opponent.zone_counts[int(ZoneEnum.HAND)])
    belief_part, rev_part = build_belief_from_obs(obs_partial, prior=prior, hero_seat=0, prior_only=True)
    missing: set[str] = set()
    worlds_part = sample_opponent_worlds(
        env,
        belief_part,
        opp_seat=1,
        k=2,
        seed=99,
        revealed_counts=rev_part,
        overrides=BeliefOverride(pinned_in_hand={"Plains": 1}),
        unmaterialized_pins=missing,
    )
    assert missing == set()
    for world in worlds_part:
        hand = dict(world.hand_snapshot(1).cards)
        world_known = json.loads(world.hidden_hand_constraints_json(0))["known_hand"]
        known_subset = {str(k): int(v) for k, v in world_known.items() if int(v) > 0}
        assert known_subset
        assert sum(hand.values()) == partial_hand_size
        assert all(hand.get(name, 0) >= count for name, count in known_subset.items())
        assert hand.get("Plains", 0) >= 1

    # End-to-end local search completes without PyAgentError when opponent holds known cards.
    agent, obs_space = build_agent(hidden_dim=16, attention_layers=1, bucketed_shapes=True, live_tokens=False)
    agent.eval()
    with PolicyScope(agent) as scope:
        res = run_local_search(
            env,
            obs_partial,
            scope=scope,
            obs_space=obs_space,
            belief=belief_part,
            config=SearchConfig(worlds=2, horizon_plies=2, max_plies=8, prior_only=True),
            seed=17,
            revealed_counts=rev_part,
        )
    assert res.worlds_sampled == 2


def test_closed_world_caps_hidden_slots_when_known_main_nearly_full() -> None:
    prior = fit_arena_format_prior(format_id="known-main-cap")
    env, obs = _setup_duress_known_hand("closed", deck_size_per_card=20, extra_opp_battlefield=17)
    obs = _advance_to_next_hero_turn(env, obs)
    known = env.known_decklist(0)
    hand_size = int(obs.opponent.zone_counts[int(ZoneEnum.HAND)])
    assert sum(known.known_main.values()) + hand_size > int(known.main_size)

    belief, rev = build_belief_from_obs(obs, prior=prior, hero_seat=0, prior_only=True)
    worlds = sample_opponent_worlds(env, belief, opp_seat=1, k=2, seed=55, revealed_counts=rev)
    assert len(worlds) == 2
    for world in worlds:
        assert sum(world.hand_snapshot(1).cards.values()) == hand_size

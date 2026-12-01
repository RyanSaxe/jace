"""Unit and integration tests for standalone ``jace.heuristic``."""

from __future__ import annotations

import managym
import pytest

from jace.eval.players import open_player
from jace.heuristic import JaceHeuristic
from jace.heuristic.combat import CreatureStats, simulate_exchange, solve_blocks
from jace.heuristic.knowledge import ManaCostSpec, load_card_knowledge
from jace.heuristic.mana import can_pay_cost


def _creature(
    perm_id: int,
    *,
    power: int,
    toughness: int,
    value: float | None = None,
    flying: bool = False,
    reach: bool = False,
    first_strike: bool = False,
    double_strike: bool = False,
    deathtouch: bool = False,
    lifelink: bool = False,
    menace: bool = False,
    trample: bool = False,
    vigilance: bool = False,
    indestructible: bool = False,
) -> CreatureStats:
    return CreatureStats(
        perm_id=perm_id,
        power=power,
        toughness=toughness,
        damage=0,
        value=(1.45 * power + 0.75 * toughness) if value is None else value,
        flying=flying,
        reach=reach,
        first_strike=first_strike,
        double_strike=double_strike,
        deathtouch=deathtouch,
        lifelink=lifelink,
        menace=menace,
        trample=trample,
        vigilance=vigilance,
        indestructible=indestructible,
        defender=False,
    )


def test_card_knowledge_compiles_tla_polarities_and_flags() -> None:
    knowledge = load_card_knowledge()
    assert len(knowledge) >= 200

    assert knowledge["Earthbending Lesson"].polarity == "proactive"
    assert knowledge["Earthbending Lesson"].targets_own_land is True

    for removal in ("Path to Redemption", "Swampsnare Trap", "Sold Out", "Firebending Lesson", "Lightning Strike"):
        assert knowledge[removal].polarity == "harmful", removal
    assert knowledge["Lightning Strike"].can_target_player is True

    for trick in ("Octopus Form", "Yip Yip!", "Pillar Launch"):
        assert knowledge[trick].polarity == "beneficial", trick
        assert knowledge[trick].is_combat_trick is True

    assert knowledge["Heartless Act"].has_modal is True
    assert knowledge["Heartless Act"].requires_no_counters_target is True

    # Triggered abilities & compiled board_bonus (v2)
    assert knowledge["Invasion Submersible"].trigger_polarity == "harmful"
    assert knowledge["Invasion Submersible"].board_bonus > 0.4
    for engine in ("Sokka, Lateral Strategist", "Earth King's Lieutenant", "Fire Lord Sozin"):
        assert knowledge[engine].board_bonus > 0.5, engine


def test_mana_solver_handles_colors_hybrids_and_pool() -> None:
    # Cost: {W/U}{U}{1} (mana value 3)
    cost = ManaCostSpec(pips=(0, 1, 0, 0, 0, 0), generic=1, mana_value=3, hybrid=((0, 1),))
    w_mask = 1 << 0
    u_mask = 1 << 1
    r_mask = 1 << 3
    any_mask = (1 << 5) - 1

    assert can_pay_cost(cost, source_masks=[w_mask, u_mask, r_mask], pool=(0, 0, 0, 0, 0, 0))
    assert not can_pay_cost(cost, source_masks=[w_mask, w_mask, r_mask], pool=(0, 0, 0, 0, 0, 0))
    assert can_pay_cost(cost, source_masks=[any_mask, w_mask, r_mask], pool=(0, 0, 0, 0, 0, 0))
    # Floating {U} in pool covers the {U} pip; remaining {W/U}{1} paid by W + R.
    assert can_pay_cost(cost, source_masks=[w_mask, r_mask], pool=(0, 1, 0, 0, 0, 0))


def test_combat_exchange_handles_keywords_and_double_blocks() -> None:
    # Double-blocking a 4/4 with two 2/3s kills the 4/4 and loses only one 2/3.
    atk = _creature(1, power=4, toughness=4)
    b1 = _creature(2, power=2, toughness=3)
    b2 = _creature(3, power=2, toughness=3)
    atk_dead, blk_dead, to_player, _, _ = simulate_exchange(atk, [b1, b2])
    assert atk_dead is True
    assert sum(blk_dead) == 1
    assert to_player == 0

    # Double-blocking a 4/4 with two 2/2s deals simultaneous damage: all three die.
    s1 = _creature(8, power=2, toughness=2)
    s2 = _creature(9, power=2, toughness=2)
    atk_dead_s, blk_dead_s, _, _, _ = simulate_exchange(atk, [s1, s2])
    assert atk_dead_s is True
    assert blk_dead_s == [True, True]

    # First strike + deathtouch kills a 5/5 before regular damage without dying.
    fs_dt = _creature(4, power=1, toughness=1, first_strike=True, deathtouch=True)
    big = _creature(5, power=5, toughness=5)
    atk_dead2, blk_dead2, _, _, _ = simulate_exchange(big, [fs_dt])
    assert atk_dead2 is True
    assert blk_dead2 == [False]

    # Trample pushes excess damage past lethal to the defending player.
    trampler = _creature(6, power=5, toughness=5, trample=True)
    chump = _creature(7, power=1, toughness=2)
    _, _, trample_dmg, _, _ = simulate_exchange(trampler, [chump])
    assert trample_dmg == 3


def test_solve_blocks_finds_double_block_and_respects_evasion() -> None:
    # Two 2/3s should double-block an attacking 4/4 for a profitable trade.
    atk = _creature(10, power=4, toughness=4)
    b1 = _creature(11, power=2, toughness=3)
    b2 = _creature(12, power=2, toughness=3)
    plan, score = solve_blocks([atk], [b1, b2], def_life=20, atk_life=20)
    assert plan == {11: 10, 12: 10}
    assert score > 0.0

    # Menace cannot be single-blocked when only one blocker is available.
    menace_atk = _creature(20, power=3, toughness=2, menace=True)
    solo_blk = _creature(21, power=2, toughness=2)
    plan_menace, _ = solve_blocks([menace_atk], [solo_blk], def_life=20, atk_life=20)
    assert plan_menace == {}

    # Ground creature cannot block a flyer.
    flyer = _creature(30, power=2, toughness=2, flying=True)
    ground = _creature(31, power=3, toughness=3)
    plan_fly, _ = solve_blocks([flyer], [ground], def_life=20, atk_life=20)
    assert plan_fly == {}

    # With next-turn lethal on board (counter-lethal), defender double-blocks 5/5 menace to stay safely alive.
    sozin = _creature(40, power=5, toughness=5, menace=True, value=12.5)
    archers = _creature(41, power=3, toughness=1, value=5.0)
    sol1 = _creature(42, power=2, toughness=2, value=4.4)
    sol2 = _creature(43, power=2, toughness=2, value=4.4)
    plan_lethal, _ = solve_blocks([sozin, archers], [sol1, sol2], def_life=9, atk_life=4, def_counter_lethal=True)
    assert plan_lethal == {42: 40, 43: 40}


@pytest.mark.parametrize("use_lookahead", [False, True])
def test_jace_heuristic_plays_complete_live_game(*, use_lookahead: bool) -> None:
    deck_a = {"Plains": 10, "Mountain": 7, "Fire Nation Cadets": 12, "Lightning Strike": 6, "Yip Yip!": 5}
    deck_b = {"Forest": 10, "Island": 7, "Saber-Tooth Moose-Lion": 8, "Octopus Form": 6, "Giant Koi": 9}
    env = managym.Env(seed=42)
    obs, _ = env.reset([managym.PlayerConfig("p0", deck_a), managym.PlayerConfig("p1", deck_b)])

    agent = JaceHeuristic(use_lookahead=use_lookahead)
    opponent = managym.Heuristic()
    steps = 0
    while not obs.game_over and steps < 800:
        if int(obs.agent.id) == 0:
            probs, aux = agent.evaluate(obs, env=env)
            assert aux is None
            assert len(probs) == len(obs.action_space.actions)
            assert sum(probs) == pytest.approx(1.0)
            action = probs.index(max(probs))
        else:
            action = opponent.select_action(obs)
        obs, _, _, _, _ = env.step(action)
        steps += 1
    assert obs.game_over


def test_player_registry_resolves_jace_heuristic() -> None:
    with open_player("jace-heuristic") as player:
        assert isinstance(player, JaceHeuristic)
        assert player.label == "JaceHeuristic"

"""Card definition compiler for ``jace.heuristic``.

Parses ``managym.card_definitions_json()`` once per process with zero hardcoded
card names so mana planning, targeting polarity, combat trick detection, and
activated-ability selection stay set-agnostic across TLA, Elemental, and future
card pools.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from typing import Literal

import managym

type Polarity = Literal["harmful", "beneficial", "proactive", "ambiguous", "neutral"]
type ColorVec = tuple[int, int, int, int, int, int]

_VERB_POLARITY: dict[str, Polarity] = {
    "Airbend": "harmful",
    "CounterSpell": "harmful",
    "CounterUnlessPays": "harmful",
    "DealDamage": "harmful",
    "DealDamageToPlayer": "harmful",
    "Destroy": "harmful",
    "Discard": "harmful",
    "DistributeCountersToTappedOpponentCreatures": "harmful",
    "Fight": "harmful",
    "GainControl": "harmful",
    "LoseLife": "harmful",
    "OwnerPutsIntoLibrary": "harmful",
    "RevealHandDiscardChosen": "harmful",
    "Sacrifice": "harmful",
    "TargetCreaturesDealPowerDamageToLastTarget": "harmful",
    "CreateToken": "proactive",
    "CreateTokenCopy": "proactive",
    "DrawCards": "proactive",
    "Earthbend": "proactive",
    "ExileUntilNonlandCastFree": "proactive",
    "Learn": "proactive",
    "LookAndSelect": "proactive",
    "ManifestDread": "proactive",
    "MillCards": "proactive",
    "Scry": "proactive",
    "SearchDistinctNames": "proactive",
    "SelectCards": "proactive",
    "Surveil": "proactive",
    "AddMana": "beneficial",
    "GainLife": "beneficial",
    "PutCounters": "beneficial",
    "Untap": "beneficial",
    "ChangeTarget": "ambiguous",
    "EachPlayerKeepsCreatures": "ambiguous",
    "EachPlayerSacrifices": "ambiguous",
    "EndTheTurn": "ambiguous",
    "Modal": "ambiguous",
    "OptionalPayment": "ambiguous",
    "WhenYouDo": "ambiguous",
}
_NESTED_VERBS = frozenset({"ForEachTarget", "ForPlayer", "If", "TargetClause", "Simultaneously"})
_NEGATIVE_RESTRICTIONS = frozenset({"CantAttack", "CantAttackOrBlock", "CantBlock", "DoesntUntap"})
_COLOR_SLOTS = 6
_HYBRID_PAIR_LEN = 2
_ZERO_PIPS: ColorVec = (0, 0, 0, 0, 0, 0)
_COLOR_NAME_INDEX: dict[str, int] = {
    "White": 0,
    "Blue": 1,
    "Black": 2,
    "Red": 3,
    "Green": 4,
    "Colorless": 5,
}


@dataclass(frozen=True, slots=True)
class ManaCostSpec:
    pips: ColorVec
    generic: int
    mana_value: int
    hybrid: tuple[tuple[int, int], ...] = ()
    has_x: bool = False


@dataclass(frozen=True, slots=True)
class AbilityProfile:
    index: int
    cost: ManaCostSpec
    own_turn_only: bool
    tap_source: bool
    sacrifice_source: bool
    is_equip: bool
    is_mana_sink: bool
    is_combat_pump: bool
    polarity: Polarity


@dataclass(frozen=True, slots=True)
class CardProfile:
    name: str
    is_land: bool
    is_creature: bool
    is_instant: bool
    is_sorcery: bool
    is_aura: bool
    is_equipment: bool
    enters_tapped: bool
    mana_cost: ManaCostSpec
    mana_outputs: tuple[ColorVec, ...]
    produces_any_color: bool
    polarity: Polarity
    trigger_polarity: Polarity
    board_bonus: float
    is_combat_trick: bool
    requires_in_combat_target: bool
    requires_no_counters_target: bool
    targets_own_land: bool
    can_target_player: bool
    has_modal: bool
    activated_abilities: tuple[AbilityProfile, ...]


def _to_int(value: object, *, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _to_color_vec(values: list[object]) -> ColorVec:
    return (
        _to_int(values[0]),
        _to_int(values[1]),
        _to_int(values[2]),
        _to_int(values[3]),
        _to_int(values[4]),
        _to_int(values[5]),
    )


def _parse_pips_and_generic(raw: dict[str, object]) -> tuple[ColorVec, int]:
    arr = raw.get("cost")
    mv = _to_int(raw.get("mana_value"))
    if isinstance(arr, list) and len(arr) >= _COLOR_SLOTS:
        pips = _to_color_vec(arr)
        generic = _to_int(arr[_COLOR_SLOTS]) if len(arr) > _COLOR_SLOTS else max(0, mv - sum(pips))
        return pips, generic
    return _ZERO_PIPS, mv


def _to_color_index(value: object) -> int:
    if isinstance(value, str):
        return _COLOR_NAME_INDEX.get(value, 5)
    return _to_int(value, default=5)


def _parse_mana_cost(raw: object) -> ManaCostSpec:
    if not isinstance(raw, dict):
        return ManaCostSpec(pips=_ZERO_PIPS, generic=0, mana_value=0)
    pips, generic = _parse_pips_and_generic(raw)
    hybrid_raw = raw.get("hybrid")
    hybrid = tuple(
        (_to_color_index(pair[0]), _to_color_index(pair[1]))
        for pair in (hybrid_raw if isinstance(hybrid_raw, list) else ())
        if isinstance(pair, list) and len(pair) == _HYBRID_PAIR_LEN
    )
    mv = _to_int(raw.get("mana_value"), default=sum(pips) + generic + len(hybrid))
    return ManaCostSpec(pips=pips, generic=generic, mana_value=mv, hybrid=hybrid, has_x=bool(raw.get("x", False)))


def _parse_mana_ability(entry: object) -> tuple[ColorVec | None, bool]:
    if not isinstance(entry, dict):
        return None, False
    mana_obj = entry.get("mana")
    if not isinstance(mana_obj, dict):
        return None, False
    vec = mana_obj.get("mana")
    if isinstance(vec, list) and len(vec) >= _COLOR_SLOTS:
        return _to_color_vec(vec), False
    return None, bool(mana_obj.get("any_color", False))


def _parse_mana_outputs(raw: dict[str, object]) -> tuple[tuple[ColorVec, ...], bool]:
    outputs: list[ColorVec] = []
    statics = raw.get("statics")
    any_color = isinstance(statics, list) and any(
        isinstance(static, dict) and "GrantsAnyColorManaAbility" in static for static in statics
    )
    abilities = raw.get("mana_abilities")
    for entry in abilities if isinstance(abilities, list) else ():
        vec, grants_any = _parse_mana_ability(entry)
        if vec is not None:
            outputs.append(vec)
        any_color = any_color or grants_any
    return tuple(outputs), any_color


def _is_negative_restriction(item: dict[str, object]) -> bool:
    restr = item.get("Restriction")
    if not isinstance(restr, dict):
        return False
    return restr.get("scope") == "Attached" and str(restr.get("kind", "")) in _NEGATIVE_RESTRICTIONS


def _fixed_amount(node: object) -> int:
    if isinstance(node, dict) and "Fixed" in node:
        return _to_int(node["Fixed"])
    return _to_int(node)


def _mod_is_negative(mod: object) -> bool:
    if not isinstance(mod, dict):
        return False
    if "Restriction" in mod:
        return True
    pt = mod.get("ModifyPt") or mod.get("PowerToughness") or mod.get("AddPowerToughness")
    if isinstance(pt, dict):
        return _fixed_amount(pt.get("power")) < 0 or _fixed_amount(pt.get("toughness")) < 0
    return False


def _is_negative_continuous(item: dict[str, object]) -> bool:
    cont = item.get("Continuous")
    if not isinstance(cont, dict) or cont.get("scope") != "Attached":
        return False
    mods = cont.get("modifications")
    if isinstance(mods, list) and any(_mod_is_negative(m) for m in mods):
        return True
    return _mod_is_negative(cont.get("modification"))


def _classify_continuous(payload: object) -> tuple[Polarity, bool]:
    if not isinstance(payload, dict):
        return "ambiguous", False
    duration = str(payload.get("duration", ""))
    is_eot = "EndOfTurn" in duration or "UntilEndOfTurn" in duration
    mods = payload.get("modifications")
    if isinstance(mods, list) and any(_mod_is_negative(m) for m in mods):
        return "harmful", is_eot
    if _mod_is_negative(payload.get("modification")):
        return "harmful", is_eot
    return "beneficial", is_eot


def _classify_move(payload: object) -> Polarity:
    if not isinstance(payload, dict):
        return "ambiguous"
    dest = str(payload.get("to", ""))
    what = payload.get("what")
    is_targeted = isinstance(what, dict) and "Target" in what
    if is_targeted and dest in {"Exile", "Graveyard", "Library", "Hand"}:
        return "harmful"
    return "proactive"


def _classify_nested_effect(payload: object, *, is_negative_aura: bool) -> tuple[Polarity, bool]:
    if not isinstance(payload, dict):
        return "ambiguous", False
    combined: list[object] = []
    for key in ("effects", "then", "otherwise"):
        branch = payload.get(key)
        if isinstance(branch, list):
            combined.extend(branch)
    if combined:
        return _classify_effect_list(combined, is_negative_aura=is_negative_aura)
    if isinstance(payload.get("effect"), dict):
        return _classify_single_effect(payload["effect"], is_negative_aura=is_negative_aura)
    return "ambiguous", False


def _classify_special_verb(verb: str, payload: object, *, is_negative_aura: bool) -> tuple[Polarity, bool]:
    if verb == "AttachSourceTo":
        return ("harmful" if is_negative_aura else "beneficial"), False
    if verb == "ApplyContinuous":
        return _classify_continuous(payload)
    if verb == "Move":
        return _classify_move(payload), False
    if verb in _NESTED_VERBS:
        return _classify_nested_effect(payload, is_negative_aura=is_negative_aura)
    return "ambiguous", False


def _classify_single_effect(effect: object, *, is_negative_aura: bool) -> tuple[Polarity, bool]:
    if not isinstance(effect, dict) or not effect:
        return "neutral", False
    verb, payload = next(iter(effect.items()))
    direct = _VERB_POLARITY.get(verb)
    if direct is not None:
        return direct, False
    return _classify_special_verb(verb, payload, is_negative_aura=is_negative_aura)


def _merge_polarities(pols: set[Polarity]) -> Polarity:
    for candidate in ("harmful", "ambiguous", "proactive", "beneficial"):
        if candidate in pols:
            return candidate
    return "neutral"


def _classify_effect_list(effects: object, *, is_negative_aura: bool) -> tuple[Polarity, bool]:
    if not isinstance(effects, list) or not effects:
        return "neutral", False
    pols: set[Polarity] = set()
    is_trick = False
    for effect in effects:
        pol, eot = _classify_single_effect(effect, is_negative_aura=is_negative_aura)
        pols.add(pol)
        is_trick = is_trick or (eot and pol == "beneficial")
    merged = _merge_polarities(pols)
    return merged, (is_trick and merged == "beneficial")


_PLAYER_TARGET_TAGS = frozenset({"AnyTarget", "Player", "Opponent", "TargetPlayer", "TargetOpponent"})


def _scan_target_predicates(node: object) -> tuple[bool, bool, bool, bool]:
    in_combat = False
    no_counters = False
    own_land = False
    can_player = False
    stack: list[object] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            in_combat = in_combat or bool(cur.get("in_combat", False))
            no_counters = no_counters or bool(cur.get("no_counters", False))
            own_land = own_land or cur.get("Target") == "LandYouControl"
            can_player = can_player or any(k in _PLAYER_TARGET_TAGS for k in cur)
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, str) and cur in _PLAYER_TARGET_TAGS:
            can_player = True
    return in_combat, no_counters, own_land, can_player


def _parse_abilities(raw: dict[str, object], *, is_equipment: bool) -> tuple[AbilityProfile, ...]:
    abilities: list[AbilityProfile] = []
    raw_list = raw.get("activated_abilities")
    for idx, entry in enumerate(raw_list if isinstance(raw_list, list) else ()):
        if not isinstance(entry, dict):
            continue
        effects = entry.get("effects")
        pol, is_eot = _classify_effect_list(effects, is_negative_aura=False)
        is_equip = (
            is_equipment
            and isinstance(effects, list)
            and any(isinstance(item, dict) and "AttachSourceTo" in item for item in effects)
        )
        abilities.append(
            AbilityProfile(
                index=idx,
                cost=_parse_mana_cost(entry.get("mana_cost")),
                own_turn_only=bool(entry.get("own_turn_only", False)),
                tap_source=bool(entry.get("tap_source", False)),
                sacrifice_source=bool(entry.get("sacrifice_source", False)),
                is_equip=is_equip,
                is_mana_sink=pol in {"proactive", "harmful", "beneficial"} and not is_equip and not is_eot,
                is_combat_pump=is_eot and pol == "beneficial",
                polarity=pol,
            )
        )
    return tuple(abilities)


def _is_self_etb_condition(condition: object) -> bool:
    if not isinstance(condition, dict):
        return False
    etb = condition.get("EntersTheBattlefield")
    return isinstance(etb, dict) and etb.get("subject") == "This"


def _parse_triggers(raw: dict[str, object]) -> tuple[Polarity, float]:
    abilities = raw.get("abilities")
    pols: set[Polarity] = set()
    bonus = 0.0
    for entry in abilities if isinstance(abilities, list) else ():
        trig = entry.get("Triggered") if isinstance(entry, dict) else None
        if not isinstance(trig, dict):
            continue
        pol, _ = _classify_effect_list(trig.get("effects"), is_negative_aura=False)
        if pol != "neutral":
            pols.add(pol)
        if not _is_self_etb_condition(trig.get("condition")):
            bonus += 0.85 if pol in {"proactive", "harmful", "beneficial"} else 0.4
    return _merge_polarities(pols), min(bonus, 2.2)


def _compute_board_bonus(
    *,
    is_land: bool,
    is_vehicle: bool,
    mana_outputs: tuple[ColorVec, ...],
    produces_any_color: bool,
    trigger_bonus: float,
    activated_abilities: tuple[AbilityProfile, ...],
) -> float:
    if is_land:
        return 0.0
    bonus = trigger_bonus
    if mana_outputs or produces_any_color:
        bonus += 0.6
    if is_vehicle:
        bonus += 0.55
    useful_act = sum(1 for ab in activated_abilities if not ab.is_equip and (ab.is_mana_sink or ab.is_combat_pump))
    bonus += min(0.8, 0.35 * useful_act)
    return min(bonus, 2.8)


def _compile_card_profile(raw: dict[str, object]) -> CardProfile:
    types_obj = raw.get("types")
    raw_types = types_obj.get("types") if isinstance(types_obj, dict) else ()
    type_list = raw_types if isinstance(raw_types, list) else ()
    raw_subtypes = raw.get("subtypes")
    subtypes = raw_subtypes if isinstance(raw_subtypes, list) else ()
    statics = raw.get("statics")
    statics_list = statics if isinstance(statics, list) else ()
    is_aura = "Aura" in subtypes
    is_equipment = "Equipment" in subtypes
    is_land = "Land" in type_list
    is_instant = "Instant" in type_list
    effects = raw.get("spell_effects")
    has_neg_static = any(
        isinstance(item, dict) and (_is_negative_restriction(item) or _is_negative_continuous(item))
        for item in statics_list
    )
    pol, is_eot = _classify_effect_list(effects, is_negative_aura=is_aura and has_neg_static)
    trig_pol, trig_bonus = _parse_triggers(raw)
    in_combat, no_counters, own_land, can_player = _scan_target_predicates(
        {"effects": effects, "targeting": raw.get("targeting"), "abilities": raw.get("abilities")}
    )
    outputs, any_color = _parse_mana_outputs(raw)
    activated = _parse_abilities(raw, is_equipment=is_equipment)
    has_modal = isinstance(effects, list) and any(isinstance(item, dict) and "Modal" in item for item in effects)
    enters_tapped = any(isinstance(item, dict) and "EntersTapped" in item for item in statics_list)
    board_bonus = _compute_board_bonus(
        is_land=is_land,
        is_vehicle="Vehicle" in subtypes,
        mana_outputs=outputs,
        produces_any_color=any_color,
        trigger_bonus=trig_bonus,
        activated_abilities=activated,
    )
    return CardProfile(
        name=str(raw.get("name", "")),
        is_land=is_land,
        is_creature="Creature" in type_list,
        is_instant=is_instant,
        is_sorcery="Sorcery" in type_list,
        is_aura=is_aura,
        is_equipment=is_equipment,
        enters_tapped=enters_tapped,
        mana_cost=_parse_mana_cost(raw.get("mana_cost")),
        mana_outputs=outputs,
        produces_any_color=any_color,
        polarity=pol,
        trigger_polarity=trig_pol,
        board_bonus=board_bonus,
        is_combat_trick=is_instant and is_eot and pol == "beneficial",
        requires_in_combat_target=in_combat,
        requires_no_counters_target=no_counters,
        targets_own_land=own_land,
        can_target_player=can_player,
        has_modal=has_modal,
        activated_abilities=activated,
    )


@functools.lru_cache(maxsize=1)
def load_card_knowledge() -> dict[str, CardProfile]:
    raw_defs = json.loads(managym.card_definitions_json())
    profiles: dict[str, CardProfile] = {}
    for entry in raw_defs:
        if isinstance(entry, dict) and entry.get("name"):
            profile = _compile_card_profile(entry)
            profiles[profile.name] = profile
    return profiles


__all__ = [
    "AbilityProfile",
    "CardProfile",
    "ColorVec",
    "ManaCostSpec",
    "Polarity",
    "load_card_knowledge",
]

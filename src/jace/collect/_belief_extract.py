"""Public belief-feature extractors from `managym.ObservationBatch` CSR tables and `Observation`.

Extracts revealed opponent card counts, 16 gameplay signals, opponent hand and
library sizes, and five public-zone card multisets (`opp_permanents`,
`hero_permanents`, `stack`, `graveyard`, `exile`) with zero `jace.eval`,
`jace.forks`, or `jace.train` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import managym
import numpy as np
import torch
from managym.enums import StepEnum, ZoneEnum
from torch import Tensor

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    MAX_PUBLIC_ZONE_SLOTS,
    PUBLIC_ZONE_EXILE,
    PUBLIC_ZONE_GRAVEYARD,
    PUBLIC_ZONE_HERO_PERMANENTS,
    PUBLIC_ZONE_OPP_PERMANENTS,
    PUBLIC_ZONE_STACK,
)
from jace.policy.spec import ObservationSpec

if TYPE_CHECKING:
    from collections.abc import Buffer, Mapping, Sequence

__all__ = (
    "BatchPublicBeliefInputs",
    "build_def_lookup_tables",
    "extract_batch_public_belief_inputs",
    "extract_single_obs_inputs",
)

_COLORS = 5
_TURN_SCALE = 20.0
_PHASE_SCALE = 10.0
_STEP_SCALE = 15.0
_LIFE_SCALE = 20.0
_MANA_CSR_SCALE = 10.0
_ZONE_COUNT_CSR_SCALE = 60.0
_SPELLS_CSR_SCALE = 10.0
_NUM_PLAYERS = 2
_BASIC_SLOTS: Mapping[str, int] = {"Plains": 0, "Island": 1, "Swamp": 2, "Mountain": 3, "Forest": 4}
_PUBLIC_ZONES = frozenset(
    int(z) for z in (ZoneEnum.BATTLEFIELD, ZoneEnum.GRAVEYARD, ZoneEnum.STACK, ZoneEnum.EXILE, ZoneEnum.COMMAND)
)
_PHASE_COLS: tuple[tuple[str, int], ...] = (
    ("phase_beginning", 0),
    ("phase_precombat_main", 1),
    ("phase_combat", 2),
    ("phase_postcombat_main", 3),
    ("phase_ending", 4),
)
_STEP_COLS: tuple[tuple[str, int], ...] = (
    ("step_untap", int(StepEnum.BEGINNING_UNTAP)),
    ("step_upkeep", int(StepEnum.BEGINNING_UPKEEP)),
    ("step_draw", int(StepEnum.BEGINNING_DRAW)),
    ("step_main", int(StepEnum.PRECOMBAT_MAIN_STEP)),
    ("step_beginning_of_combat", int(StepEnum.COMBAT_BEGIN)),
    ("step_declare_attackers", int(StepEnum.COMBAT_DECLARE_ATTACKERS)),
    ("step_declare_blockers", int(StepEnum.COMBAT_DECLARE_BLOCKERS)),
    ("step_combat_damage", int(StepEnum.COMBAT_DAMAGE)),
    ("step_end_of_combat", int(StepEnum.COMBAT_END)),
    ("step_postcombat_main", int(StepEnum.POSTCOMBAT_MAIN_STEP)),
    ("step_end", int(StepEnum.ENDING_END)),
    ("step_cleanup", int(StepEnum.ENDING_CLEANUP)),
    ("step_first_strike_combat_damage", int(StepEnum.COMBAT_FIRST_STRIKE_DAMAGE)),
)
_MANA_COLS: tuple[str, ...] = ("mana_white", "mana_blue", "mana_black", "mana_red", "mana_green")
_ALL_MANA_COLS: tuple[str, ...] = (*_MANA_COLS, "mana_colorless")


@dataclass(frozen=True, slots=True)
class BatchPublicBeliefInputs:
    revealed: Tensor  # float32 [B, C]
    signals: Tensor  # float32 [B, GAMEPLAY_SIGNAL_DIM]
    hand_sizes: Tensor  # int64 [B]
    lib_sizes: Tensor  # int64 [B]
    zone_card_ids: Tensor  # int32 [B, M]
    zone_ids: Tensor  # uint8 [B, M]
    zone_counts: Tensor  # uint8 [B, M]


@dataclass(frozen=True, slots=True)
class _CsrViews:
    ap_off: np.ndarray
    ap_rec: np.ndarray
    op_off: np.ndarray
    op_rec: np.ndarray
    ts_off: np.ndarray | None
    ts_rec: np.ndarray | None
    ac_off: np.ndarray
    ac_rec: np.ndarray
    oc_off: np.ndarray
    oc_rec: np.ndarray
    aperm_off: np.ndarray
    aperm_rec: np.ndarray
    operm_off: np.ndarray
    operm_rec: np.ndarray
    st_off: np.ndarray
    st_rec: np.ndarray
    sem_off: np.ndarray
    sem_rec: np.ndarray


@lru_cache(maxsize=1)
def _csr_dtypes() -> dict[str, np.dtype[np.void]]:
    layout = ObservationSpec().layout
    keys = (
        "agent_player",
        "opponent_player",
        "player_turn_state",
        "agent_cards",
        "opponent_cards",
        "agent_permanents",
        "opponent_permanents",
        "stack",
        "semantic_cards",
    )
    return {
        key: np.dtype([(str(name), str(dt)) for name, dt, _ in layout.csr_fields[key]])
        for key in keys
        if key in layout.csr_fields
    }


@lru_cache(maxsize=1)
def _world_def_names() -> tuple[tuple[int, str], ...]:
    defs = managym.content_pool(managym.WORLD_SETUP)["definitions"]
    return tuple((int(row["card_def_id"]), str(row["registry_name"])) for row in defs)


def build_def_lookup_tables(card_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    # CSR definition columns (`opponent_permanents`, `agent_permanents`, `stack`,
    # `semantic_cards`) encode 1-based IDs (`card_def_id + 1`), reserving `0` for null/padding.
    name_to_idx = {name: i for i, name in enumerate(card_names)}
    entries = _world_def_names()
    max_id = max((def_id for def_id, _ in entries), default=-1)
    size = max_id + 2
    def_to_idx = np.full(size, -1, dtype=np.int64)
    basic_color = np.full(size, -1, dtype=np.int8)
    for def_id, name in entries:
        if def_id < 0:
            continue
        csr_id = def_id + 1
        if (idx := name_to_idx.get(name)) is not None:
            def_to_idx[csr_id] = idx
        if (color := _BASIC_SLOTS.get(name)) is not None:
            basic_color[csr_id] = color
    return def_to_idx, basic_color


def _read_csr_table(
    tables: Mapping[str, tuple[bool, Buffer, Buffer]],
    *,
    key: str,
    dtypes: Mapping[str, np.dtype[np.void]],
) -> tuple[np.ndarray, np.ndarray]:
    _, offsets_buf, records_buf = tables[key]
    return np.frombuffer(offsets_buf, dtype=np.int32), np.frombuffer(records_buf, dtype=dtypes[key])


def _open_csr_views(obs_batch: managym.ObservationBatch) -> _CsrViews:
    dtypes = _csr_dtypes()
    tables = obs_batch.tables()
    ap_off, ap_rec = _read_csr_table(tables, key="agent_player", dtypes=dtypes)
    op_off, op_rec = _read_csr_table(tables, key="opponent_player", dtypes=dtypes)
    has_ts = "player_turn_state" in tables and "player_turn_state" in dtypes
    ts_off, ts_rec = _read_csr_table(tables, key="player_turn_state", dtypes=dtypes) if has_ts else (None, None)
    ac_off, ac_rec = _read_csr_table(tables, key="agent_cards", dtypes=dtypes)
    oc_off, oc_rec = _read_csr_table(tables, key="opponent_cards", dtypes=dtypes)
    aperm_off, aperm_rec = _read_csr_table(tables, key="agent_permanents", dtypes=dtypes)
    operm_off, operm_rec = _read_csr_table(tables, key="opponent_permanents", dtypes=dtypes)
    st_off, st_rec = _read_csr_table(tables, key="stack", dtypes=dtypes)
    sem_off, sem_rec = _read_csr_table(tables, key="semantic_cards", dtypes=dtypes)
    return _CsrViews(
        ap_off=ap_off,
        ap_rec=ap_rec,
        op_off=op_off,
        op_rec=op_rec,
        ts_off=ts_off,
        ts_rec=ts_rec,
        ac_off=ac_off,
        ac_rec=ac_rec,
        oc_off=oc_off,
        oc_rec=oc_rec,
        aperm_off=aperm_off,
        aperm_rec=aperm_rec,
        operm_off=operm_off,
        operm_rec=operm_rec,
        st_off=st_off,
        st_rec=st_rec,
        sem_off=sem_off,
        sem_rec=sem_rec,
    )


def _lookup_def(table: np.ndarray, def_id: int) -> int:
    return int(table[def_id]) if 0 < def_id < len(table) else -1


def _inc_tally(tallies: dict[tuple[int, int], int], *, zone_id: int, card_idx: int) -> None:
    key = (zone_id, card_idx)
    tallies[key] = tallies.get(key, 0) + 1


def _pack_tallies(
    tallies: Mapping[tuple[int, int], int],
    *,
    max_slots: int,
    z_cards_row: np.ndarray,
    z_ids_row: np.ndarray,
    z_counts_row: np.ndarray,
) -> None:
    for slot, ((zone_id, card_idx), count) in enumerate(tallies.items()):
        if slot >= max_slots:
            break
        z_cards_row[slot] = card_idx
        z_ids_row[slot] = zone_id
        z_counts_row[slot] = min(255, count)


def _is_public_csr_card(row: np.void) -> bool:
    return bool(
        int(row["zone_graveyard"])
        or int(row["zone_exile"])
        or int(row["zone_battlefield"])
        or int(row["zone_stack"])
        or int(row["zone_command"])
    )


def _tally_card_zone_slice(
    tallies: dict[tuple[int, int], int],
    *,
    cards: np.ndarray,
    sem_defs: np.ndarray,
    def_to_idx: np.ndarray,
    revealed_row: np.ndarray | None,
) -> None:
    for i in range(min(len(cards), len(sem_defs))):
        row = cards[i]
        c_idx = -1 if int(row["is_token"]) != 0 else _lookup_def(def_to_idx, int(sem_defs[i]["value"]))
        if c_idx < 0:
            continue
        if revealed_row is not None and _is_public_csr_card(row):
            revealed_row[c_idx] += 1.0
        if int(row["zone_graveyard"]) != 0:
            _inc_tally(tallies, zone_id=PUBLIC_ZONE_GRAVEYARD, card_idx=c_idx)
        elif int(row["zone_exile"]) != 0:
            _inc_tally(tallies, zone_id=PUBLIC_ZONE_EXILE, card_idx=c_idx)


def _extract_phase_and_step(opp_row: np.void) -> tuple[float, float]:
    phase_val = next((idx / _PHASE_SCALE for col, idx in _PHASE_COLS if int(opp_row[col]) != 0), 0.0)
    step_val = next((idx / _STEP_SCALE for col, idx in _STEP_COLS if int(opp_row[col]) != 0), 0.0)
    return phase_val, step_val


def _extract_opp_perm_tells(
    opp_perms: np.ndarray,
    *,
    def_to_idx: np.ndarray,
    basic_color: np.ndarray,
    revealed_row: np.ndarray,
    tallies: dict[tuple[int, int], int],
    colors: list[float],
) -> tuple[float, float, float, float]:
    untapped = attacked = blocked = recent_lands = 0.0
    for perm in opp_perms:
        def_id = int(perm["definition"])
        c_idx = -1 if int(perm["is_token"]) != 0 else _lookup_def(def_to_idx, def_id)
        if c_idx >= 0:
            revealed_row[c_idx] += 1.0
            _inc_tally(tallies, zone_id=PUBLIC_ZONE_OPP_PERMANENTS, card_idx=c_idx)
        is_land = int(perm["is_land"]) != 0
        if is_land and int(perm["tapped"]) == 0:
            untapped += 1.0
            if (slot := _lookup_def(basic_color, def_id)) >= 0:
                colors[slot] += 1.0
        attacked = 1.0 if (attacked or int(perm["attacking"]) or int(perm["attacked_this_turn"])) else 0.0
        blocked = 1.0 if (blocked or int(perm["blocking"])) else 0.0
        recent_lands += float(is_land and int(perm["entered_this_turn"]) != 0)
    return untapped, attacked, blocked, recent_lands


def _tally_defs(
    tallies: dict[tuple[int, int], int],
    *,
    records: np.ndarray,
    def_to_idx: np.ndarray,
    zone_id: int,
    skip_tokens: bool,
) -> None:
    for rec in records:
        if skip_tokens and int(rec["is_token"]) != 0:
            continue
        if (c_idx := _lookup_def(def_to_idx, int(rec["definition"]))) >= 0:
            _inc_tally(tallies, zone_id=zone_id, card_idx=c_idx)


def _fill_csr_row(
    row_idx: int,
    *,
    views: _CsrViews,
    def_to_idx: np.ndarray,
    basic_color: np.ndarray,
    revealed_row: np.ndarray,
    signals_row: np.ndarray,
    z_cards_row: np.ndarray,
    z_ids_row: np.ndarray,
    z_counts_row: np.ndarray,
    max_zone_slots: int,
) -> tuple[int, int]:
    ap_row = views.ap_rec[int(views.ap_off[row_idx])]
    op_row = views.op_rec[int(views.op_off[row_idx])]
    tallies: dict[tuple[int, int], int] = {}

    _tally_defs(
        tallies,
        records=views.st_rec[int(views.st_off[row_idx]) : int(views.st_off[row_idx + 1])],
        def_to_idx=def_to_idx,
        zone_id=PUBLIC_ZONE_STACK,
        skip_tokens=False,
    )
    colors = [float(op_row[col]) * _MANA_CSR_SCALE for col in _MANA_COLS]
    pool_total = sum(float(op_row[col]) * _MANA_CSR_SCALE for col in _ALL_MANA_COLS)
    untapped, attacked, blocked, recent_lands = _extract_opp_perm_tells(
        views.operm_rec[int(views.operm_off[row_idx]) : int(views.operm_off[row_idx + 1])],
        def_to_idx=def_to_idx,
        basic_color=basic_color,
        revealed_row=revealed_row,
        tallies=tallies,
        colors=colors,
    )
    _tally_defs(
        tallies,
        records=views.aperm_rec[int(views.aperm_off[row_idx]) : int(views.aperm_off[row_idx + 1])],
        def_to_idx=def_to_idx,
        zone_id=PUBLIC_ZONE_HERO_PERMANENTS,
        skip_tokens=True,
    )
    _tally_card_zone_slice(
        tallies,
        cards=views.oc_rec[int(views.oc_off[row_idx]) : int(views.oc_off[row_idx + 1])],
        sem_defs=views.sem_rec[int(views.sem_off[2 * row_idx + 1]) : int(views.sem_off[2 * row_idx + 2])],
        def_to_idx=def_to_idx,
        revealed_row=revealed_row,
    )
    _tally_card_zone_slice(
        tallies,
        cards=views.ac_rec[int(views.ac_off[row_idx]) : int(views.ac_off[row_idx + 1])],
        sem_defs=views.sem_rec[int(views.sem_off[2 * row_idx]) : int(views.sem_off[2 * row_idx + 1])],
        def_to_idx=def_to_idx,
        revealed_row=None,
    )
    _pack_tallies(
        tallies, max_slots=max_zone_slots, z_cards_row=z_cards_row, z_ids_row=z_ids_row, z_counts_row=z_counts_row
    )
    phase_val, step_val = _extract_phase_and_step(op_row)
    spells_cast = 0.0
    if (
        views.ts_off is not None
        and views.ts_rec is not None
        and int(views.ts_off[row_idx + 1]) - int(views.ts_off[row_idx]) >= _NUM_PLAYERS
    ):
        spells_cast = float(views.ts_rec[int(views.ts_off[row_idx]) + 1]["spells_cast"]) * _SPELLS_CSR_SCALE
    signals_row[0:_COLORS] = colors
    signals_row[5] = untapped + pool_total
    signals_row[6] = float(op_row["turn"])
    signals_row[7] = phase_val
    signals_row[8] = step_val
    signals_row[9] = 0.0 if int(op_row["is_active"]) != 0 else 1.0
    signals_row[10] = attacked
    signals_row[11] = blocked
    signals_row[12] = spells_cast
    signals_row[13] = recent_lands
    signals_row[14] = float(ap_row["life"])
    signals_row[15] = float(op_row["life"])
    hand_sz = max(0, round(float(op_row["hand_count"]) * _ZONE_COUNT_CSR_SCALE))
    lib_sz = max(0, round(float(op_row["library_count"]) * _ZONE_COUNT_CSR_SCALE))
    return hand_sz, lib_sz


def extract_batch_public_belief_inputs(
    obs_batch: managym.ObservationBatch,
    *,
    card_names: Sequence[str],
    def_to_idx: np.ndarray | None = None,
    basic_color: np.ndarray | None = None,
    max_zone_slots: int = MAX_PUBLIC_ZONE_SLOTS,
) -> BatchPublicBeliefInputs:
    if def_to_idx is None or basic_color is None:
        def_to_idx, basic_color = build_def_lookup_tables(card_names)
    views = _open_csr_views(obs_batch)
    n_batch = int(obs_batch.batch_size)
    n_cards = len(card_names)

    revealed = np.zeros((n_batch, n_cards), dtype=np.float32)
    signals = np.zeros((n_batch, GAMEPLAY_SIGNAL_DIM), dtype=np.float32)
    hand_sizes = np.zeros(n_batch, dtype=np.int64)
    lib_sizes = np.zeros(n_batch, dtype=np.int64)
    z_cards = np.full((n_batch, max_zone_slots), -1, dtype=np.int32)
    z_ids = np.zeros((n_batch, max_zone_slots), dtype=np.uint8)
    z_counts = np.zeros((n_batch, max_zone_slots), dtype=np.uint8)

    for b in range(n_batch):
        hand_sizes[b], lib_sizes[b] = _fill_csr_row(
            b,
            views=views,
            def_to_idx=def_to_idx,
            basic_color=basic_color,
            revealed_row=revealed[b],
            signals_row=signals[b],
            z_cards_row=z_cards[b],
            z_ids_row=z_ids[b],
            z_counts_row=z_counts[b],
            max_zone_slots=max_zone_slots,
        )
    return BatchPublicBeliefInputs(
        revealed=torch.from_numpy(revealed),
        signals=torch.from_numpy(signals),
        hand_sizes=torch.from_numpy(hand_sizes),
        lib_sizes=torch.from_numpy(lib_sizes),
        zone_card_ids=torch.from_numpy(z_cards),
        zone_ids=torch.from_numpy(z_ids),
        zone_counts=torch.from_numpy(z_counts),
    )


def _extract_obs_opp_perms(
    opp_perms: Sequence[managym.Permanent],
    *,
    name_to_idx: Mapping[str, int],
    revealed: Tensor,
    tallies: dict[tuple[int, int], int],
    colors: list[float],
) -> tuple[float, float, float, float]:
    untapped = attacked = blocked = recent_lands = 0.0
    for perm in opp_perms:
        name = str(perm.characteristics.name)
        if not bool(perm.is_token) and (idx := name_to_idx.get(name)) is not None:
            revealed[0, idx] += 1.0
            _inc_tally(tallies, zone_id=PUBLIC_ZONE_OPP_PERMANENTS, card_idx=idx)
        is_land = bool(perm.characteristics.card_types.is_land)
        if is_land and not bool(perm.tapped):
            untapped += 1.0
            if (slot := _BASIC_SLOTS.get(name)) is not None:
                colors[slot] += 1.0
        attacked = 1.0 if (attacked or bool(perm.attacking) or bool(perm.attacked_this_turn)) else 0.0
        blocked = 1.0 if (blocked or bool(perm.blocking)) else 0.0
        recent_lands += float(is_land and bool(perm.entered_this_turn))
    return untapped, attacked, blocked, recent_lands


_ZONE_TALLY_MAP: Mapping[int, int] = {
    int(ZoneEnum.GRAVEYARD): PUBLIC_ZONE_GRAVEYARD,
    int(ZoneEnum.EXILE): PUBLIC_ZONE_EXILE,
}


def _tally_obs_cards(
    cards: Sequence[managym.Card],
    *,
    name_to_idx: Mapping[str, int],
    tallies: dict[tuple[int, int], int],
    revealed: Tensor | None,
) -> None:
    for card in cards:
        idx = None if bool(card.is_token) else name_to_idx.get(str(card.characteristics.name))
        if idx is None:
            continue
        zone_v = int(card.zone)
        if revealed is not None and zone_v in _PUBLIC_ZONES:
            revealed[0, idx] += 1.0
        if (z_id := _ZONE_TALLY_MAP.get(zone_v)) is not None:
            _inc_tally(tallies, zone_id=z_id, card_idx=idx)


def extract_single_obs_inputs(
    obs: managym.Observation,
    *,
    name_to_idx: Mapping[str, int],
    num_cards: int,
    max_zone_slots: int = MAX_PUBLIC_ZONE_SLOTS,
) -> BatchPublicBeliefInputs:
    hero, opp = obs.agent, obs.opponent
    revealed = torch.zeros((1, num_cards), dtype=torch.float32)
    tallies: dict[tuple[int, int], int] = {}
    for obj in obs.stack_objects:
        if obj.characteristics is not None and (idx := name_to_idx.get(str(obj.characteristics.name))) is not None:
            _inc_tally(tallies, zone_id=PUBLIC_ZONE_STACK, card_idx=idx)

    pool = [float(v) for v in opp.mana]
    colors = [pool[i] if i < len(pool) else 0.0 for i in range(_COLORS)]
    untapped, attacked, blocked, recent_lands = _extract_obs_opp_perms(
        obs.opponent_permanents, name_to_idx=name_to_idx, revealed=revealed, tallies=tallies, colors=colors
    )
    for perm in obs.agent_permanents:
        if not bool(perm.is_token) and (idx := name_to_idx.get(str(perm.characteristics.name))) is not None:
            _inc_tally(tallies, zone_id=PUBLIC_ZONE_HERO_PERMANENTS, card_idx=idx)

    _tally_obs_cards(obs.opponent_cards, name_to_idx=name_to_idx, tallies=tallies, revealed=revealed)
    _tally_obs_cards(obs.agent_cards, name_to_idx=name_to_idx, tallies=tallies, revealed=None)

    z_cards = np.full((1, max_zone_slots), -1, dtype=np.int32)
    z_ids = np.zeros((1, max_zone_slots), dtype=np.uint8)
    z_counts = np.zeros((1, max_zone_slots), dtype=np.uint8)
    _pack_tallies(
        tallies, max_slots=max_zone_slots, z_cards_row=z_cards[0], z_ids_row=z_ids[0], z_counts_row=z_counts[0]
    )

    raw_sig = [
        *colors,
        untapped + sum(pool),
        obs.turn.turn_number / _TURN_SCALE,
        int(obs.turn.phase) / _PHASE_SCALE,
        int(obs.turn.step) / _STEP_SCALE,
        0.0 if bool(opp.is_active) else 1.0,
        attacked,
        blocked,
        float(opp.spells_cast),
        recent_lands,
        hero.life / _LIFE_SCALE,
        opp.life / _LIFE_SCALE,
    ]
    return BatchPublicBeliefInputs(
        revealed=revealed,
        signals=torch.tensor([raw_sig[:GAMEPLAY_SIGNAL_DIM]], dtype=torch.float32),
        hand_sizes=torch.tensor([int(opp.zone_counts[int(ZoneEnum.HAND)])], dtype=torch.int64),
        lib_sizes=torch.tensor([int(opp.zone_counts[int(ZoneEnum.LIBRARY)])], dtype=torch.int64),
        zone_card_ids=torch.from_numpy(z_cards),
        zone_ids=torch.from_numpy(z_ids),
        zone_counts=torch.from_numpy(z_counts),
    )

"""Prepared batch dataclasses and host-to-device tensor transfer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from jace.policy.catalog import CatalogPrograms, PackedSchedule

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = (
    "EffectRoutes",
    "FactPrograms",
    "FactRoutes",
    "PreparedBatch",
    "move_to_device",
)

type Array = np.ndarray


@dataclass(frozen=True, slots=True)
class FactPrograms[A]:
    rows: A
    numbers: A
    positions: A
    mask: A
    schedule: PackedSchedule[A]


@dataclass(frozen=True, slots=True)
class FactRoutes[A]:
    kinds: A
    columns: A
    id_rows: A
    id_mask: A
    detail_rows: A
    detail_mask: A
    token_rows: A
    token_mask: A
    source_rows: A
    targets: A
    linked: A
    programs: FactPrograms[A] | None
    compact: bool = False


@dataclass(frozen=True, slots=True)
class EffectRoutes[A]:
    numeric: A
    controller: A
    controller_mask: A
    source_object: A
    source_object_mask: A
    modification_rows: A
    source_rows: A
    detail_rows: A
    detail_kinds: A
    detail_numbers: A
    detail_is_number: A
    token_indexes: A
    schedule: PackedSchedule[A]
    routes: A
    member_records: A


@dataclass(frozen=True)
class PreparedBatch[A]:
    batch: int
    legal_support: bool
    agent_player: A
    opponent_player: A
    agent_cards: A
    opponent_cards: A
    permanents: A
    validity: A
    card_rows: A
    known_rows: A
    known_counts: A
    library_rows: A
    library_weights: A
    deck_rows: A
    deck_counts: A
    permanent_rows: A
    stack: A
    stack_rows: A
    stack_targets: A
    stack_mask: A
    link_targets: tuple[A, ...]
    link_masks: tuple[A, ...]
    facts: FactRoutes[A]
    effects: EffectRoutes[A] | None
    relation_features: A
    relation_valid: A
    relation_rows: A
    relation_objects: tuple[A, ...]
    relation_object_masks: tuple[A, ...]
    frame_indexes: A
    legal: A
    legal_batches: A
    legal_slots: A
    action_features: A
    action_frames: A
    action_frame_mask: A
    name_rows: A
    group_first: A
    group_last: A
    group_mask: A
    group_counts: A
    candidate_rows: A
    focus: A
    focus_mask: A
    is_agent: A
    attention_columns: A | None = None
    programs: CatalogPrograms[A] | None = None
    live_index: A | None = None
    live_offsets: A | None = None
    guard: Callable[[object], None] | None = None
    belief_hidden: A | None = None
    expected_hand_vec: A | None = None


def _to_dev(arr: Array, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device=device)


def _move_schedule(sched: PackedSchedule[Array], device: torch.device) -> PackedSchedule[torch.Tensor]:
    return PackedSchedule(
        gather=_to_dev(sched.gather, device),
        sizes=sched.sizes,
        unpack=_to_dev(sched.unpack, device),
        restore=_to_dev(sched.restore, device),
    )


def _move_programs(progs: CatalogPrograms[Array], device: torch.device) -> CatalogPrograms[torch.Tensor]:
    return CatalogPrograms(
        rows=_to_dev(progs.rows, device),
        tokens=_to_dev(progs.tokens, device),
        schedule=_move_schedule(progs.schedule, device),
    )


def _move_facts(facts: FactRoutes[Array], device: torch.device) -> FactRoutes[torch.Tensor]:
    fp = facts.programs
    moved_fp = (
        FactPrograms(
            rows=_to_dev(fp.rows, device),
            numbers=_to_dev(fp.numbers, device),
            positions=_to_dev(fp.positions, device),
            mask=_to_dev(fp.mask, device),
            schedule=_move_schedule(fp.schedule, device),
        )
        if fp is not None
        else None
    )
    return FactRoutes(
        kinds=_to_dev(facts.kinds, device),
        columns=_to_dev(facts.columns, device),
        id_rows=_to_dev(facts.id_rows, device),
        id_mask=_to_dev(facts.id_mask, device),
        detail_rows=_to_dev(facts.detail_rows, device),
        detail_mask=_to_dev(facts.detail_mask, device),
        token_rows=_to_dev(facts.token_rows, device),
        token_mask=_to_dev(facts.token_mask, device),
        source_rows=_to_dev(facts.source_rows, device),
        targets=_to_dev(facts.targets, device),
        linked=_to_dev(facts.linked, device),
        programs=moved_fp,
        compact=facts.compact,
    )


def _move_effects(eff: EffectRoutes[Array] | None, device: torch.device) -> EffectRoutes[torch.Tensor] | None:
    if eff is None:
        return None
    return EffectRoutes(
        numeric=_to_dev(eff.numeric, device),
        controller=_to_dev(eff.controller, device),
        controller_mask=_to_dev(eff.controller_mask, device),
        source_object=_to_dev(eff.source_object, device),
        source_object_mask=_to_dev(eff.source_object_mask, device),
        modification_rows=_to_dev(eff.modification_rows, device),
        source_rows=_to_dev(eff.source_rows, device),
        detail_rows=_to_dev(eff.detail_rows, device),
        detail_kinds=_to_dev(eff.detail_kinds, device),
        detail_numbers=_to_dev(eff.detail_numbers, device),
        detail_is_number=_to_dev(eff.detail_is_number, device),
        token_indexes=_to_dev(eff.token_indexes, device),
        schedule=_move_schedule(eff.schedule, device),
        routes=_to_dev(eff.routes, device),
        member_records=_to_dev(eff.member_records, device),
    )


def move_to_device(batch: PreparedBatch[Array], device: torch.device) -> PreparedBatch[torch.Tensor]:
    return PreparedBatch(
        batch=batch.batch,
        legal_support=batch.legal_support,
        agent_player=_to_dev(batch.agent_player, device),
        opponent_player=_to_dev(batch.opponent_player, device),
        agent_cards=_to_dev(batch.agent_cards, device),
        opponent_cards=_to_dev(batch.opponent_cards, device),
        permanents=_to_dev(batch.permanents, device),
        validity=_to_dev(batch.validity, device),
        card_rows=_to_dev(batch.card_rows, device),
        known_rows=_to_dev(batch.known_rows, device),
        known_counts=_to_dev(batch.known_counts, device),
        library_rows=_to_dev(batch.library_rows, device),
        library_weights=_to_dev(batch.library_weights, device),
        deck_rows=_to_dev(batch.deck_rows, device),
        deck_counts=_to_dev(batch.deck_counts, device),
        permanent_rows=_to_dev(batch.permanent_rows, device),
        stack=_to_dev(batch.stack, device),
        stack_rows=_to_dev(batch.stack_rows, device),
        stack_targets=_to_dev(batch.stack_targets, device),
        stack_mask=_to_dev(batch.stack_mask, device),
        link_targets=tuple(_to_dev(x, device) for x in batch.link_targets),
        link_masks=tuple(_to_dev(x, device) for x in batch.link_masks),
        facts=_move_facts(batch.facts, device),
        effects=_move_effects(batch.effects, device),
        relation_features=_to_dev(batch.relation_features, device),
        relation_valid=_to_dev(batch.relation_valid, device),
        relation_rows=_to_dev(batch.relation_rows, device),
        relation_objects=tuple(_to_dev(x, device) for x in batch.relation_objects),
        relation_object_masks=tuple(_to_dev(x, device) for x in batch.relation_object_masks),
        frame_indexes=_to_dev(batch.frame_indexes, device),
        legal=_to_dev(batch.legal, device),
        legal_batches=_to_dev(batch.legal_batches, device),
        legal_slots=_to_dev(batch.legal_slots, device),
        action_features=_to_dev(batch.action_features, device),
        action_frames=_to_dev(batch.action_frames, device),
        action_frame_mask=_to_dev(batch.action_frame_mask, device),
        name_rows=_to_dev(batch.name_rows, device),
        group_first=_to_dev(batch.group_first, device),
        group_last=_to_dev(batch.group_last, device),
        group_mask=_to_dev(batch.group_mask, device),
        group_counts=_to_dev(batch.group_counts, device),
        candidate_rows=_to_dev(batch.candidate_rows, device),
        focus=_to_dev(batch.focus, device),
        focus_mask=_to_dev(batch.focus_mask, device),
        is_agent=_to_dev(batch.is_agent, device),
        attention_columns=None if batch.attention_columns is None else _to_dev(batch.attention_columns, device),
        programs=None if batch.programs is None else _move_programs(batch.programs, device),
        live_index=None if batch.live_index is None else _to_dev(batch.live_index, device),
        live_offsets=None if batch.live_offsets is None else _to_dev(batch.live_offsets, device),
        guard=batch.guard,
        belief_hidden=None if batch.belief_hidden is None else _to_dev(batch.belief_hidden, device),
        expected_hand_vec=None if batch.expected_hand_vec is None else _to_dev(batch.expected_hand_vec, device),
    )

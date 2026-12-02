"""Rollout collection, v11 policy construction, belief conditioning, and deck curricula.

Groups the engine-facing collection primitives (`agent`, `belief`, `decks`, `local`, `pool`)
that build `PolicyNet` models, attach frozen `BeliefNet` opponent conditioning trackers,
shard 17Lands and built-in deck catalogs across curriculum stages, and gather complete-game
rollouts in-process or across spawned CPU workers. Never imports `jace.eval`, keeping
rollout collection independent of evaluation code.
"""

from jace.collect.agent import build_agent, build_damped_rl_components
from jace.collect.belief import (
    DEFAULT_BELIEF_TOP_K,
    BeliefConditioningSpec,
    FrozenBeliefTracker,
    add_belief_cond_cli_args,
    build_frozen_belief_tracker,
    extract_public_belief_inputs_from_batch,
)
from jace.collect.decks import (
    DeckSource,
    HumanDeckCatalog,
    build_curriculum_deck_source,
    build_curriculum_stage_pools,
    build_human_deck_source,
    curriculum_blend_spec,
    elemental_decks,
    load_human_deck_catalog,
    needs_curriculum_refresh,
    nested_card_pools,
    parse_curriculum_stages,
    row_to_deck,
    sample_human_decks,
    top_card_pool,
)
from jace.collect.local import LocalCollectorConfig, LocalShardedCollector, add_full_data_rl_args
from jace.collect.pool import MultiProcessCollector, WorkerPoolConfig

__all__ = (
    "DEFAULT_BELIEF_TOP_K",
    "BeliefConditioningSpec",
    "DeckSource",
    "FrozenBeliefTracker",
    "HumanDeckCatalog",
    "LocalCollectorConfig",
    "LocalShardedCollector",
    "MultiProcessCollector",
    "WorkerPoolConfig",
    "add_belief_cond_cli_args",
    "add_full_data_rl_args",
    "build_agent",
    "build_curriculum_deck_source",
    "build_curriculum_stage_pools",
    "build_damped_rl_components",
    "build_frozen_belief_tracker",
    "build_human_deck_source",
    "curriculum_blend_spec",
    "elemental_decks",
    "extract_public_belief_inputs_from_batch",
    "load_human_deck_catalog",
    "needs_curriculum_refresh",
    "nested_card_pools",
    "parse_curriculum_stages",
    "row_to_deck",
    "sample_human_decks",
    "top_card_pool",
)

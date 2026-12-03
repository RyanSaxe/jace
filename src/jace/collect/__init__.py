"""Rollout collection, v11 policy construction, and deck-source curricula for self-play.

Groups the engine-facing collection primitives (`agent`, `decks`, `local`, `memory`,
`pool`) that build `PolicyNet` models, shard 17Lands and built-in deck catalogs
across curriculum stages, bridge live GRU belief memory, and gather complete-game
rollouts in-process or across spawned CPU workers. Never imports `jace.eval`,
keeping rollout collection independent of evaluation code.
"""

from jace.collect.agent import build_agent, build_damped_rl_components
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
from jace.collect.memory import (
    CARD_PROGRAM_EMBED_DIM,
    LiveBeliefMemory,
    load_live_belief_memory_for_checkpoint,
)
from jace.collect.pool import MultiProcessCollector, WorkerPoolConfig

__all__ = (
    "CARD_PROGRAM_EMBED_DIM",
    "DeckSource",
    "HumanDeckCatalog",
    "LiveBeliefMemory",
    "LocalCollectorConfig",
    "LocalShardedCollector",
    "MultiProcessCollector",
    "WorkerPoolConfig",
    "add_full_data_rl_args",
    "build_agent",
    "build_curriculum_deck_source",
    "build_curriculum_stage_pools",
    "build_damped_rl_components",
    "build_human_deck_source",
    "curriculum_blend_spec",
    "elemental_decks",
    "load_human_deck_catalog",
    "load_live_belief_memory_for_checkpoint",
    "needs_curriculum_refresh",
    "nested_card_pools",
    "parse_curriculum_stages",
    "row_to_deck",
    "sample_human_decks",
    "top_card_pool",
)

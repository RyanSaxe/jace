"""Sole authorized boundary between Jace and upstream ``manabot``.

All runtime and type-only imports from ``manabot`` across ``src/jace/`` must
funnel through this single leaf module, enforced by
``.byor/rules/project/jace.manabot-import-boundaries.yml``.

Why this seam exists
--------------------
``managym`` (the Rust MTG engine) has zero dependency on ``manabot``. Pure
Python and engine-facing Jace modules (such as ``jace.heuristic``,
``jace.eval.players``, ``jace.studio`` replay/board serialization,
``jace.rl`` pure math, and ``jace.belief``) should depend on ``managym`` alone
and must never add new symbols to this file.

What currently stays behind this seam
-------------------------------------
Upstream ``manabot`` currently supplies six groups of gameplay RL plumbing:

1. **Checkpoints**: ``load_checkpoint``, ``save_checkpoint`` (Academy-native
   ``.safetensors`` + ``PolicySpec`` container I/O).
2. **Policy and inference**: ``ActorCritic``, ``PolicyInference``,
   ``evaluate_observation``, ``on_device``.
3. **Observation and program encoding**: ``ObservationSpace``, ``Prepared``,
   ``catalog_programs``, ``reference_distribution``, ``MemoryArchive``,
   ``archive_memory``, ``restore_memory``.
4. **Collection and rollouts**: ``CollectionSession``, ``AdmittedRollout``,
   ``Collector``, ``RolloutBatch``, ``open_collector``, ``collect``,
   ``collect_pair``, ``close_collector``.
5. **Game error recovery**: ``GameAttempt``, ``GameErrorPolicy``,
   ``GameErrorState``, ``settle``.
6. **Match, reward, decks, and config specs**: ``Match``, ``Reward``,
   ``UniformDecks``, ``MatchConfig``, ``ModelConfig``, ``ObservationConfig``,
   ``RewardConfig``.

Retirement roadmap
------------------
This module is a temporary isolation boundary meant to shrink over time:

- Never import upstream ``manabot.training.learner`` or recipe modules here
  (guarded by ``jace.no-manabot-learner-recipes.yml``).
- Replace each group behind parity tests only when Jace needs ownership:
  e.g. swapping ``ActorCritic`` / encoder heads directly onto ``managym`` when
  model architecture experiments outgrow upstream ``PolicySpec``, or replacing
  the collector if upstream rollout plumbing drifts from Jace's needs.
- Once every group is owned by Jace directly on ``managym``, delete this file
  and drop the ``manabot`` dependency from ``pyproject.toml``.
"""

from __future__ import annotations

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.bot import evaluate_observation
from manabot.backends.torch.checkpoint import load_checkpoint, save_checkpoint
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.env.match import Match, Reward
from manabot.env.memory_store import MemoryArchive, archive_memory, restore_memory
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig, RewardConfig
from manabot.policy.prepare import Prepared, catalog_programs, reference_distribution
from manabot.training.decks import UniformDecks
from manabot.training.rollout.collection import (
    Collector,
    RolloutBatch,
    close_collector,
    collect,
    collect_pair,
    open_collector,
)
from manabot.training.state.game_errors import GameAttempt, GameErrorPolicy, GameErrorState, settle

__all__ = (
    "ActorCritic",
    "AdmittedRollout",
    "CollectionSession",
    "Collector",
    "GameAttempt",
    "GameErrorPolicy",
    "GameErrorState",
    "Match",
    "MatchConfig",
    "MemoryArchive",
    "ModelConfig",
    "ObservationConfig",
    "ObservationSpace",
    "PolicyInference",
    "Prepared",
    "Reward",
    "RewardConfig",
    "RolloutBatch",
    "UniformDecks",
    "archive_memory",
    "catalog_programs",
    "close_collector",
    "collect",
    "collect_pair",
    "evaluate_observation",
    "load_checkpoint",
    "on_device",
    "open_collector",
    "reference_distribution",
    "restore_memory",
    "save_checkpoint",
    "settle",
)

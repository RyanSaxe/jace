"""Evaluation, unified player registry, behavioral forensics, and checkpoint diffs for Jace v2.

Provides mirrored paired-deal scoring with optional native Academy game recording and
probability-averaging policy ensembles (`deals`), the unified player contract and
registry (`players`), multi-worker parallel and adaptive sequential evaluation
(`parallel`), 40-game Magic-principles behavioral auditing against `managym.Heuristic`
(`forensics`), and fixed held-out probe-state policy diffs across checkpoints (`diffs`).
Every evaluation runs directly over `managym` observations without importing any
training loop or upstream recipe.
"""

from jace.eval.deals import (
    Deal,
    EnsemblePolicyPlayer,
    MatchScore,
    PlayerFn,
    PolicyPlayer,
    build_deals,
    build_human_deals,
    elemental_decks,
    heuristic_player,
    play_match,
    random_player,
    wilson_interval,
)
from jace.eval.diffs import DecisionShift, DiffSummary, ProbeState, capture_probes, diff_checkpoints
from jace.eval.forensics import ForensicsReport, run_forensics
from jace.eval.parallel import (
    AdaptiveEvalConfig,
    AdaptiveEvalResult,
    PairedDealResult,
    PairedMatchScore,
    evaluate_adaptive,
    evaluate_agent_parallel,
    evaluate_ensemble_parallel,
    paired_score_metrics,
    play_adaptive_parallel,
    play_deals_parallel,
    summarize_paired_deals,
)
from jace.eval.players import (
    BeliefPolicySpec,
    PlayerFactory,
    PlayerHandle,
    PlayerSpec,
    is_registered_player,
    open_player,
    parse_opponent_specs,
    register_player,
    registered_players,
    resolve_player_spec,
    unregister_player,
)

__all__ = (
    "AdaptiveEvalConfig",
    "AdaptiveEvalResult",
    "BeliefPolicySpec",
    "Deal",
    "DecisionShift",
    "DiffSummary",
    "EnsemblePolicyPlayer",
    "ForensicsReport",
    "MatchScore",
    "PairedDealResult",
    "PairedMatchScore",
    "PlayerFactory",
    "PlayerFn",
    "PlayerHandle",
    "PlayerSpec",
    "PolicyPlayer",
    "ProbeState",
    "build_deals",
    "build_human_deals",
    "capture_probes",
    "diff_checkpoints",
    "elemental_decks",
    "evaluate_adaptive",
    "evaluate_agent_parallel",
    "evaluate_ensemble_parallel",
    "heuristic_player",
    "is_registered_player",
    "open_player",
    "paired_score_metrics",
    "parse_opponent_specs",
    "play_adaptive_parallel",
    "play_deals_parallel",
    "play_match",
    "random_player",
    "register_player",
    "registered_players",
    "resolve_player_spec",
    "run_forensics",
    "summarize_paired_deals",
    "unregister_player",
    "wilson_interval",
)

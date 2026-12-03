"""Pure-tensor opponent belief inference, format deck priors, and pre-game `DeckScorer` models.

This package operates exclusively on PyTorch tensors and pure-tensor card tables
(`jace.belief.embeddings`) with no engine (`managym`/`manabot`) dependencies.
"""

from jace.belief.aux_head import PolicyBeliefAuxHead
from jace.belief.deck_scorer import DeckScorer, evaluate_opening_hand_vs_deck_scorer, score_deck_vs_field
from jace.belief.embeddings import (
    CardSetEncoder,
    CardTable,
    CardVectors,
    EmptyCardSetError,
    Scorer,
    own_parameters,
)
from jace.belief.history import (
    HISTORY_EVENT_DIM,
    MAX_EARLIER_BELIEFS,
    MAX_HISTORY_STEPS,
    BeliefHistoryBatch,
    BeliefHistoryBuffer,
    age_encoding,
    pack_history_batches,
)
from jace.belief.model import (
    GAMEPLAY_SIGNAL_DIM,
    BeliefNet,
    belief_loss,
    evaluate_belief_log_loss,
    infer_belief_state,
    load_belief_net,
    project_belief_overrides,
    save_belief_net,
    train_belief_net,
)
from jace.belief.prior import (
    BayesianDeckPoolPrior,
    PriorBackend,
    SetTransformerPrior,
    fit_format_prior,
    load_format_prior,
    save_format_prior,
)
from jace.belief.types import BeliefOverride, BeliefState, FormatPrior, PriorBackendName

__all__ = (
    "GAMEPLAY_SIGNAL_DIM",
    "HISTORY_EVENT_DIM",
    "MAX_EARLIER_BELIEFS",
    "MAX_HISTORY_STEPS",
    "BayesianDeckPoolPrior",
    "BeliefHistoryBatch",
    "BeliefHistoryBuffer",
    "BeliefNet",
    "BeliefOverride",
    "BeliefState",
    "CardSetEncoder",
    "CardTable",
    "CardVectors",
    "DeckScorer",
    "EmptyCardSetError",
    "FormatPrior",
    "PolicyBeliefAuxHead",
    "PriorBackend",
    "PriorBackendName",
    "Scorer",
    "SetTransformerPrior",
    "age_encoding",
    "belief_loss",
    "evaluate_belief_log_loss",
    "evaluate_opening_hand_vs_deck_scorer",
    "fit_format_prior",
    "infer_belief_state",
    "load_belief_net",
    "load_format_prior",
    "own_parameters",
    "pack_history_batches",
    "project_belief_overrides",
    "save_belief_net",
    "save_format_prior",
    "score_deck_vs_field",
    "train_belief_net",
)

"""Self-play reinforcement learning algorithms and training loop for Jace v2.

Separates pure tensor RL math (`credit`, `select`, `losses`, `schedules`, `pool`, `ema`,
`prefetch`, `diagnostics`) from the `managym.VectorEnv` rollout and training bridges
(`rollout`, `loop`) so credit assignment, row filtering, schedules, snapshot pools, and
policy/value losses can be composed, swapped, and unit-tested without starting native
Magic games.
"""

from jace.rl.credit import CreditFn, CreditTargets, Trajectory, gae_wdl, monte_carlo, standardize_advantages
from jace.rl.diagnostics import GradientAgreementTracker, snapshot_win_rate
from jace.rl.ema import EmaWeights
from jace.rl.loop import (
    CollectFn,
    LossScheduleFn,
    StepRecord,
    TrainConfig,
    UpdateCallback,
    UpdateConfig,
    UpdateStats,
    train_self_play,
    update_step,
)
from jace.rl.losses import (
    ForkLossBreakdown,
    LossBreakdown,
    LossFn,
    PolicyBatch,
    categorical_value_loss,
    damped_policy_loss,
    fork_pairwise_loss,
    fork_targets_from_returns,
    forward_kl,
    logit_z_loss,
    policy_log_probs,
    ppg_auxiliary_loss,
    ppo_loss,
    reverse_kl,
)
from jace.rl.pool import PrecisionKind, SnapshotEntry, SnapshotPool, load_snapshot
from jace.rl.schedules import DampedSchedule, DecaySchedule
from jace.rl.select import SelectFn, all_rows, bucketed_minibatch_order, top_fraction, training_row_indexes

__all__ = (
    "CollectFn",
    "CreditFn",
    "CreditTargets",
    "DampedSchedule",
    "DecaySchedule",
    "EmaWeights",
    "ForkLossBreakdown",
    "GradientAgreementTracker",
    "LossBreakdown",
    "LossFn",
    "LossScheduleFn",
    "PolicyBatch",
    "PrecisionKind",
    "SelectFn",
    "SnapshotEntry",
    "SnapshotPool",
    "StepRecord",
    "TrainConfig",
    "Trajectory",
    "UpdateCallback",
    "UpdateConfig",
    "UpdateStats",
    "all_rows",
    "bucketed_minibatch_order",
    "categorical_value_loss",
    "damped_policy_loss",
    "fork_pairwise_loss",
    "fork_targets_from_returns",
    "forward_kl",
    "gae_wdl",
    "load_snapshot",
    "logit_z_loss",
    "monte_carlo",
    "policy_log_probs",
    "ppg_auxiliary_loss",
    "ppo_loss",
    "reverse_kl",
    "snapshot_win_rate",
    "standardize_advantages",
    "top_fraction",
    "train_self_play",
    "training_row_indexes",
    "update_step",
)

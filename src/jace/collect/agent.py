"""Shared v11 `PolicyNet` construction and RL component builders for self-play.

Centralizes `PolicyNet` + `ObservationSpec` creation across self-play loops,
multi-process rollout workers, and batched counterfactual fork workers so every
process constructs identical v11 observation capacities (including optional
`stream_norm`, `focus_film`, and `live_tokens`).
"""

from __future__ import annotations

from jace.policy import BackboneKind, MemoryMode, ObservationSpec, PolicyNet, PolicySpec
from jace.rl import (
    CreditFn,
    DampedSchedule,
    DecaySchedule,
    LossFn,
    LossScheduleFn,
    SelectFn,
    all_rows,
    damped_policy_loss,
    gae_wdl,
    top_fraction,
)

__all__ = (
    "build_agent",
    "build_damped_rl_components",
)


def build_agent(
    *,
    hidden_dim: int = 64,
    attention_layers: int = 2,
    stream_norm: bool = False,
    focus_film: bool = False,
    backbone: BackboneKind = "legacy",
    memory_mode: MemoryMode = "none",
    memory_dim: int = 0,
    expected_hand_dim: int = 0,
    bucketed_shapes: bool = True,
    live_tokens: bool = False,
) -> tuple[PolicyNet, ObservationSpec]:
    obs_spec = ObservationSpec(max_cards_per_player=80, max_permanents_per_player=64)
    policy_spec = PolicySpec(
        hidden_dim=hidden_dim,
        attention_layers=attention_layers,
        num_attention_heads=4,
        policy_film=True,
        focus_film=focus_film,
        stream_norm=stream_norm,
        backbone=backbone,
        memory_mode=memory_mode,
        memory_dim=memory_dim,
        expected_hand_dim=expected_hand_dim,
    )
    return PolicyNet(obs_spec, policy_spec, bucketed_shapes=bucketed_shapes, live_tokens=live_tokens), obs_spec


def build_damped_rl_components(
    *,
    updates: int,
    learning_rate: float,
    lam_policy: float,
    lam_value: float,
    select_kind: str,
    min_advantage: float,
    clip: float,
    collection_kl: float,
    magnet_kl: float,
    value_coef: float,
    z_loss_coef: float = 0.0,
    schedule_kind: str,
    schedule_decay: float,
) -> tuple[CreditFn, SelectFn, LossFn, LossScheduleFn | None]:
    credit: CreditFn = gae_wdl(gamma=1.0, lam_policy=lam_policy, lam_value=lam_value)
    select: SelectFn = (
        all_rows
        if select_kind == "all"
        else top_fraction(0.5 if select_kind == "top50" else 0.25, minimum=min_advantage)
    )
    default_loss = damped_policy_loss(
        clip=clip,
        collection_kl=collection_kl,
        magnet_kl=magnet_kl,
        value_coef=value_coef,
        z_loss_coef=z_loss_coef,
    )
    if schedule_kind == "none":
        return credit, select, default_loss, None
    schedule: DampedSchedule | DecaySchedule = (
        DecaySchedule(
            total_updates=updates,
            lr_initial=learning_rate,
            tau_initial=magnet_kl,
            decay=schedule_decay,
        )
        if schedule_kind == "decay"
        else DampedSchedule(total_updates=updates, lr_max=learning_rate, tau_scale=magnet_kl)
    )

    def _loss_for_update(update_idx: int) -> tuple[float, float, LossFn]:
        lr, tau = schedule.rates(update_idx)
        return (
            lr,
            tau,
            damped_policy_loss(
                clip=clip,
                collection_kl=collection_kl,
                magnet_kl=tau,
                value_coef=value_coef,
                z_loss_coef=z_loss_coef,
            ),
        )

    return credit, select, default_loss, _loss_for_update

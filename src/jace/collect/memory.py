"""Live O(1) recurrent GRU belief memory provider for rollouts and evaluation.

Bridges `jace.belief.BeliefNet(history_mode="gru")` to `jace.policy.PolicyNet`
without violating downward package boundaries (`jace.policy` stays belief-free and
`jace.belief` stays engine-free). Steps the GRU strictly under `torch.no_grad()`
so PPO gradients never corrupt supervised belief weights, and maintains isolated
per-`(env_row, seat)` hidden states with clean episode resets.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from jace.belief import (
    GAMEPLAY_SIGNAL_DIM,
    BayesianDeckPoolPrior,
    BeliefNet,
    FormatPrior,
    PublicStepInput,
    load_belief_net,
    load_format_prior,
)
from jace.collect._belief_extract import (
    BatchPublicBeliefInputs,
    build_def_lookup_tables,
    extract_batch_public_belief_inputs,
    extract_single_obs_inputs,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import managym

    from jace.belief import PriorBackend
    from jace.policy.spec import MemoryMode

__all__ = (
    "CARD_PROGRAM_EMBED_DIM",
    "BatchPublicBeliefInputs",
    "LiveBeliefMemory",
    "export_frozen_belief_state",
    "extract_batch_public_belief_inputs",
    "find_companion_belief_dir",
    "load_live_belief_memory_for_checkpoint",
)

CARD_PROGRAM_EMBED_DIM = 32
_SPELLS_CAST_SLOT = 12


@dataclass(slots=True)
class _SlotState:
    hidden: Tensor  # [L, H] on provider device
    prev_revealed: Tensor | None  # float32 [C] on CPU
    prev_spells: float = 0.0
    prev_deck_prior: Tensor | None = None  # float32 [C] on provider device


def _revealed_delta(rev: Tensor, prev_revealed: Tensor | None) -> tuple[bool, float, int]:
    if prev_revealed is None:
        newly_total = float(rev.sum().item())
        card_id = int(rev.argmax().item()) if newly_total > 0.0 else -1
        return True, newly_total, card_id
    if torch.equal(rev, prev_revealed):
        return False, 0.0, -1
    delta_rev = (rev - prev_revealed).clamp_min(0.0)
    newly_total = float(delta_rev.sum().item())
    card_id = int(delta_rev.argmax().item()) if newly_total > 0.0 else -1
    return True, newly_total, card_id


class LiveBeliefMemory:
    """Stateful no-grad GRU belief memory tracker for rollouts and live evaluation.

    Maintains isolated per-`(env_row, seat)` hidden states `h_t` across an episode
    and produces detached `(belief_hidden, expected_hand_vec)` conditioning tensors
    matching `PolicySpec.memory_mode`.
    """

    def __init__(
        self,
        belief_net: BeliefNet,
        *,
        memory_mode: MemoryMode,
        card_names: Sequence[str],
        prior: FormatPrior | None = None,
        prior_backend: PriorBackend | None = None,
        device: str | torch.device = "cpu",
        clone_model: bool = True,
    ) -> None:
        if memory_mode == "none":
            msg = "LiveBeliefMemory requires memory_mode in ('gru_film', 'expected_hand', 'both')"
            raise ValueError(msg)
        if belief_net.recurrent_history is None or belief_net.history_mode != "gru":
            msg = "LiveBeliefMemory requires BeliefNet(..., use_history=True, history_mode='gru')"
            raise ValueError(msg)
        if memory_mode in ("expected_hand", "both") and prior is None:
            msg = f"memory_mode={memory_mode!r} requires a FormatPrior for expected_hand_vec"
            raise ValueError(msg)
        if memory_mode in ("expected_hand", "both") and belief_net.embedding is None:
            msg = f"memory_mode={memory_mode!r} requires BeliefNet with card embeddings"
            raise ValueError(msg)
        self.memory_mode: MemoryMode = memory_mode
        self._device = torch.device(device)
        self.card_names: tuple[str, ...] = tuple(card_names)
        self._name_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.card_names)}
        self._def_to_idx, self._basic_color = build_def_lookup_tables(self.card_names)
        self.prior: FormatPrior | None = prior
        self._device_prior: FormatPrior | None = (
            None
            if prior is None
            else FormatPrior(
                format_id=prior.format_id,
                card_names=prior.card_names,
                mean_copies=prior.mean_copies.detach().to(device=self._device, dtype=torch.float32),
                cond_copies=prior.cond_copies.detach().to(device=self._device, dtype=torch.float32),
                booster_fallback=prior.booster_fallback.detach().to(device=self._device, dtype=torch.float32),
                deck_pool=None if prior.deck_pool is None else prior.deck_pool.detach().to(device=self._device),
                copy_limits=(
                    None
                    if prior.copy_limits is None
                    else prior.copy_limits.detach().to(device=self._device, dtype=torch.float32)
                ),
            )
        )
        self._prior_backend: PriorBackend = prior_backend if prior_backend is not None else BayesianDeckPoolPrior()
        model = copy.deepcopy(belief_net) if clone_model else belief_net
        model = model.to(self._device).eval()
        for param in model.parameters():
            param.requires_grad = False
        self.belief_net: BeliefNet = model
        self._layers = int(model.recurrent_history.layers) if model.recurrent_history is not None else 1
        self._hidden_dim = int(model.hidden_dim)
        self._copy_limits: Tensor | None = None if self._device_prior is None else self._device_prior.copy_limits
        self._card_table: Tensor | None = None
        self._slots: dict[tuple[int, int], _SlotState] = {}
        self._refresh_card_table()

    @torch.no_grad()
    def _refresh_card_table(self) -> None:
        self._card_table = self.belief_net.encode_card_table(len(self.card_names), device=self._device)

    @torch.no_grad()
    def sync_from(self, source: BeliefNet) -> None:
        self.sync_state_dict(source.state_dict())

    @torch.no_grad()
    def sync_state_dict(self, state_dict: Mapping[str, Tensor]) -> None:
        detached = {k: v.detach().to(device=self._device) for k, v in state_dict.items()}
        self.belief_net.load_state_dict(detached)
        self.belief_net.eval()
        self._refresh_card_table()

    def reset(self, env_row: int | None = None) -> None:
        if env_row is None:
            self._slots.clear()
            return
        self._slots.pop((env_row, 0), None)
        self._slots.pop((env_row, 1), None)

    def _build_step_and_hidden(
        self,
        inputs: BatchPublicBeliefInputs,
        *,
        slot_keys: Sequence[tuple[int, int]],
    ) -> tuple[PublicStepInput, Tensor, list[_SlotState], list[int]]:
        events: list[Tensor] = []
        card_ids: list[int] = []
        hiddens: list[Tensor] = []
        states: list[_SlotState] = []
        changed_prior_indices: list[int] = []
        for idx, key in enumerate(slot_keys):
            state = self._slots.get(key)
            if state is None:
                state = _SlotState(
                    hidden=torch.zeros((self._layers, self._hidden_dim), device=self._device, dtype=torch.float32),
                    prev_revealed=None,
                    prev_spells=0.0,
                )
                self._slots[key] = state
            rev = inputs.revealed[idx]
            sig = inputs.signals[idx]
            rev_changed, newly_total, card_id = _revealed_delta(rev, state.prev_revealed)
            if rev_changed or state.prev_deck_prior is None:
                changed_prior_indices.append(idx)
            if rev_changed:
                state.prev_revealed = rev.clone()
            cur_spells = float(sig[_SPELLS_CAST_SLOT].item())
            delta_spells = max(0.0, cur_spells - state.prev_spells)
            extra = torch.tensor(
                [
                    math.log1p(max(0, int(inputs.hand_sizes[idx].item()))),
                    math.log1p(max(0, int(inputs.lib_sizes[idx].item()))),
                    math.log1p(max(0.0, newly_total)),
                    delta_spells,
                ],
                dtype=torch.float32,
            )
            events.append(torch.cat((sig[:GAMEPLAY_SIGNAL_DIM], extra), dim=0))
            card_ids.append(card_id)
            hiddens.append(state.hidden)
            state.prev_spells = cur_spells
            states.append(state)

        step_input = PublicStepInput(
            event=torch.stack(events, dim=0).to(device=self._device),
            card_id=torch.tensor(card_ids, dtype=torch.int64, device=self._device),
            zone_card_ids=inputs.zone_card_ids.to(device=self._device),
            zone_ids=inputs.zone_ids.to(device=self._device),
            zone_counts=inputs.zone_counts.to(device=self._device),
        )
        h_prev = torch.stack(hiddens, dim=1)
        return step_input, h_prev, states, changed_prior_indices

    def _resolve_deck_priors(
        self,
        revealed_dev: Tensor,
        *,
        device_prior: FormatPrior,
        states: Sequence[_SlotState],
        changed_indices: Sequence[int],
    ) -> Tensor:
        rows: list[Tensor | None] = [state.prev_deck_prior for state in states]
        if changed_indices:
            changed_idx = torch.tensor(changed_indices, dtype=torch.int64, device=self._device)
            fresh = self._prior_backend.posterior_deck(
                revealed_dev.index_select(0, changed_idx),
                device_prior,
            ).to(device=self._device, dtype=torch.float32)
            for pos, batch_idx in enumerate(changed_indices):
                row = fresh[pos].detach()
                states[batch_idx].prev_deck_prior = row
                rows[batch_idx] = row
        resolved = [row for row in rows if row is not None]
        if len(resolved) != len(rows):
            msg = "deck prior cache missing after refresh"
            raise RuntimeError(msg)
        return torch.stack(resolved, dim=0)

    @torch.no_grad()
    def _step_inputs(
        self,
        inputs: BatchPublicBeliefInputs,
        *,
        slot_keys: Sequence[tuple[int, int]],
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None]:
        step_input, h_prev, states, changed_prior_indices = self._build_step_and_hidden(inputs, slot_keys=slot_keys)
        if self.memory_mode == "gru_film":
            h_next = self.belief_net.step_history(step_input, hidden=h_prev, card_embeddings=self._card_table)
            for idx, state in enumerate(states):
                state.hidden = h_next[:, idx].detach()
            return h_next[-1].detach().to(device=device), None

        if self._device_prior is None:
            msg = f"memory_mode={self.memory_mode!r} requires a FormatPrior"
            raise RuntimeError(msg)
        revealed_dev = inputs.revealed.to(device=self._device)
        deck_prior = self._resolve_deck_priors(
            revealed_dev,
            device_prior=self._device_prior,
            states=states,
            changed_indices=changed_prior_indices,
        )
        out = self.belief_net.step_belief(
            step_input,
            deck_prior=deck_prior,
            revealed_counts=revealed_dev,
            gameplay_signals=inputs.signals.to(device=self._device),
            opp_hand_size=inputs.hand_sizes.to(device=self._device),
            opp_library_size=inputs.lib_sizes.to(device=self._device),
            hidden=h_prev,
            copy_limits=self._copy_limits,
            card_embeddings=self._card_table,
        )
        for idx, state in enumerate(states):
            state.hidden = out.hidden[:, idx].detach()
        if out.expected_hand_vec is None:
            msg = f"memory_mode={self.memory_mode!r} produced no expected_hand_vec"
            raise RuntimeError(msg)
        belief_h = out.belief_hidden.detach().to(device=device) if self.memory_mode == "both" else None
        expected_hand = out.expected_hand_vec.detach().to(device=device)
        return belief_h, expected_hand

    @torch.no_grad()
    def step_batch(
        self,
        obs_batch: managym.ObservationBatch,
        *,
        slot_keys: Sequence[tuple[int, int]],
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None]:
        if len(slot_keys) != int(obs_batch.batch_size):
            msg = f"slot_keys length ({len(slot_keys)}) != obs_batch.batch_size ({obs_batch.batch_size})"
            raise ValueError(msg)
        inputs = extract_batch_public_belief_inputs(
            obs_batch,
            card_names=self.card_names,
            def_to_idx=self._def_to_idx,
            basic_color=self._basic_color,
        )
        return self._step_inputs(inputs, slot_keys=slot_keys, device=device)

    @torch.no_grad()
    def step_observation(
        self,
        obs: managym.Observation,
        *,
        slot_key: tuple[int, int] = (0, 0),
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None]:
        inputs = extract_single_obs_inputs(obs, name_to_idx=self._name_to_idx, num_cards=len(self.card_names))
        return self._step_inputs(inputs, slot_keys=(slot_key,), device=device)


@torch.no_grad()
def export_frozen_belief_state(belief_net: BeliefNet) -> dict[str, Tensor]:
    raw_state = {k: v.detach().to(device="cpu") for k, v in belief_net.state_dict().items()}
    if belief_net.embedding is None:
        return raw_state
    cleaned = {k: v for k, v in raw_state.items() if not k.startswith("embedding.")}
    table = belief_net.encode_card_table()
    if table is not None:
        cleaned["embedding.table"] = table.detach().to(device="cpu")
    return cleaned


def find_companion_belief_dir(checkpoint_path: Path) -> Path | None:
    resolved = checkpoint_path.resolve()
    for candidate in (resolved.parent / "belief", resolved.parent.parent / "belief"):
        if (candidate / "belief_net.pt").is_file():
            return candidate
    return None


def load_live_belief_memory_for_checkpoint(
    checkpoint_path: Path,
    *,
    memory_mode: MemoryMode,
    belief_dir: Path | None = None,
    device: str | torch.device = "cpu",
) -> LiveBeliefMemory:
    resolved_dir = belief_dir if belief_dir is not None else find_companion_belief_dir(checkpoint_path)
    if resolved_dir is None or not (resolved_dir / "belief_net.pt").is_file():
        msg = (
            f"checkpoint {checkpoint_path} uses memory_mode={memory_mode!r} but no companion "
            "belief/belief_net.pt was found beside it"
        )
        raise FileNotFoundError(msg)
    belief_net = load_belief_net(resolved_dir / "belief_net.pt")
    prior_path = resolved_dir / "prior.pt"
    prior = load_format_prior(prior_path) if prior_path.is_file() else None
    if prior is None:
        msg = f"companion belief/prior.pt not found in {resolved_dir} for memory_mode={memory_mode!r}"
        raise FileNotFoundError(msg)
    return LiveBeliefMemory(
        belief_net,
        memory_mode=memory_mode,
        card_names=prior.card_names,
        prior=prior,
        device=device,
        clone_model=False,
    )

"""Jace-native v11 gameplay policy built directly on `managym` and `jace.cards`."""

from __future__ import annotations

from jace.policy.bundle import BUNDLE_FORMAT_VERSION, BundleManifest, InferenceBundle, export_bundle, load_bundle
from jace.policy.checkpoint import load_policy, save_policy
from jace.policy.model import ObjectAttentionBlock, PolicyNet, PolicyScope, evaluate_observation
from jace.policy.prepare import (
    PreparedBatch,
    encode_observations,
    move_to_device,
    observation_row_sizes,
    prepare_batch,
    reference_distribution,
)
from jace.policy.spec import BackboneKind, MemoryMode, ObservationSpec, PolicySpec

__all__ = (
    "BUNDLE_FORMAT_VERSION",
    "BackboneKind",
    "BundleManifest",
    "InferenceBundle",
    "MemoryMode",
    "ObjectAttentionBlock",
    "ObservationSpec",
    "PolicyNet",
    "PolicyScope",
    "PolicySpec",
    "PreparedBatch",
    "encode_observations",
    "evaluate_observation",
    "export_bundle",
    "load_bundle",
    "load_policy",
    "move_to_device",
    "observation_row_sizes",
    "prepare_batch",
    "reference_distribution",
    "save_policy",
)

"""Self-contained portable inference bundles for `PolicyNet` and optional `BeliefNet` + `FormatPrior`.

Exports any Jace/Academy `.safetensors` checkpoint (normalizing older-era checkpoints
onto the canonical format) alongside an Academy `policy.json`, optional `belief/`
artifacts (`belief_net.pt`, `prior.pt`), and a SHA-256 verified `manifest.json`
with relative paths so bundles move cleanly across directories and machines.
`InferenceBundle` exposes `act(obs)`, `evaluate(obs)`, a `PlayerHandle`-compatible
`select_action(obs)` adapter for Arena H2H, and `to_academy_policy()` for Academy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Self

from jace.belief import BeliefNet, FormatPrior, load_belief_net, load_format_prior
from jace.policy.checkpoint import load_policy, save_policy
from jace.policy.model import PolicyNet, PolicyScope, evaluate_observation
from jace.policy.provider import JacePolicy

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import managym
    import torch

    from jace.policy.spec import ObservationSpec

__all__ = (
    "BUNDLE_FORMAT_VERSION",
    "BundleManifest",
    "InferenceBundle",
    "export_bundle",
    "load_bundle",
    "main",
)

BUNDLE_FORMAT_VERSION = 1
_MANIFEST_NAME = "manifest.json"
_POLICY_FILENAME = "policy.safetensors"
_POLICY_SPEC_FILENAME = "policy.json"


@dataclass(frozen=True, slots=True)
class BundleManifest:
    format_version: int
    name: str
    policy_file: str
    policy_spec_file: str
    policy_sha256: str
    deterministic: bool
    belief_net_file: str | None = None
    belief_net_sha256: str | None = None
    prior_file: str | None = None
    prior_sha256: str | None = None
    extra: dict[str, object] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_file_hash(path: Path, expected: str | None, *, verify: bool) -> None:
    if not path.is_file():
        msg = f"bundle artifact missing: {path}"
        raise FileNotFoundError(msg)
    if verify and expected is not None:
        actual = _sha256_file(path)
        if actual != expected:
            msg = f"bundle checksum mismatch for {path.name}: expected {expected[:12]}, got {actual[:12]}"
            raise ValueError(msg)


def _resolve_source_checkpoint(checkpoint: Path) -> Path:
    resolved = checkpoint.resolve()
    if resolved.is_dir():
        candidate = resolved / _POLICY_FILENAME
        if candidate.is_file():
            return candidate
    if resolved.is_file():
        return resolved
    msg = f"checkpoint not found: {checkpoint}"
    raise FileNotFoundError(msg)


def _export_belief_artifacts(
    out_dir: Path,
    *,
    belief_dir: Path | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    if belief_dir is None:
        return None, None, None, None
    resolved = belief_dir.resolve()
    if not resolved.is_dir():
        msg = f"belief directory not found: {belief_dir}"
        raise FileNotFoundError(msg)
    target_dir = out_dir / "belief"
    belief_file: str | None = None
    belief_sha: str | None = None
    prior_file: str | None = None
    prior_sha: str | None = None

    src_net = resolved / "belief_net.pt"
    if src_net.is_file():
        load_belief_net(src_net)
        target_dir.mkdir(parents=True, exist_ok=True)
        dst_net = target_dir / "belief_net.pt"
        shutil.copy2(src_net, dst_net)
        belief_file = "belief/belief_net.pt"
        belief_sha = _sha256_file(dst_net)

    src_prior = resolved / "prior.pt"
    if src_prior.is_file():
        load_format_prior(src_prior)
        target_dir.mkdir(parents=True, exist_ok=True)
        dst_prior = target_dir / "prior.pt"
        shutil.copy2(src_prior, dst_prior)
        prior_file = "belief/prior.pt"
        prior_sha = _sha256_file(dst_prior)

    return belief_file, belief_sha, prior_file, prior_sha


def _parse_manifest(bundle_dir: Path) -> BundleManifest:
    manifest_path = bundle_dir / _MANIFEST_NAME
    if not manifest_path.is_file():
        msg = f"bundle manifest not found: {manifest_path}"
        raise FileNotFoundError(msg)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"malformed bundle manifest in {manifest_path}"
        raise TypeError(msg)
    version = int(raw.get("format_version", 0))
    if version != BUNDLE_FORMAT_VERSION:
        msg = f"unsupported bundle format_version {version}; expected {BUNDLE_FORMAT_VERSION}"
        raise ValueError(msg)
    extra_raw = raw.get("extra")
    extra = dict(extra_raw) if isinstance(extra_raw, dict) else {}
    return BundleManifest(
        format_version=version,
        name=str(raw["name"]),
        policy_file=str(raw["policy_file"]),
        policy_spec_file=str(raw["policy_spec_file"]),
        policy_sha256=str(raw["policy_sha256"]),
        deterministic=bool(raw.get("deterministic", True)),
        belief_net_file=None if raw.get("belief_net_file") is None else str(raw["belief_net_file"]),
        belief_net_sha256=None if raw.get("belief_net_sha256") is None else str(raw["belief_net_sha256"]),
        prior_file=None if raw.get("prior_file") is None else str(raw["prior_file"]),
        prior_sha256=None if raw.get("prior_sha256") is None else str(raw["prior_sha256"]),
        extra=extra,
    )


class InferenceBundle:
    def __init__(
        self,
        *,
        bundle_dir: Path,
        manifest: BundleManifest,
        policy: PolicyNet,
        obs_spec: ObservationSpec,
        belief_net: BeliefNet | None = None,
        prior: FormatPrior | None = None,
        deterministic: bool | None = None,
        seed: int = 0,
    ) -> None:
        self.bundle_dir = bundle_dir.resolve()
        self.manifest = manifest
        self.policy = policy
        self.obs_spec = obs_spec
        self.belief_net = belief_net
        self.prior = prior
        self.deterministic = manifest.deterministic if deterministic is None else deterministic
        self._rng = random.Random(seed)
        self._scope: PolicyScope | None = None

    def __enter__(self) -> Self:
        self._ensure_scope()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _ensure_scope(self) -> PolicyScope:
        if self._scope is None:
            self.policy.eval()
            scope = PolicyScope(self.policy, cache_catalog=True)
            scope.__enter__()
            self._scope = scope
        return self._scope

    def close(self) -> None:
        if self._scope is not None:
            self._scope.__exit__(None, None, None)
            self._scope = None

    @property
    def label(self) -> str:
        return self.manifest.name

    @property
    def needs_decision_memory(self) -> bool:
        return self.obs_spec.max_decision_records > 0

    def evaluate(
        self,
        obs: managym.Observation,
        *,
        deterministic: bool | None = None,
    ) -> tuple[int, tuple[float, ...], float]:
        scope = self._ensure_scope()
        probs, value = evaluate_observation(scope, obs, obs_spec=self.obs_spec)
        use_det = self.deterministic if deterministic is None else deterministic
        if use_det:
            action = max(range(len(probs)), key=probs.__getitem__)
        else:
            action = self._rng.choices(range(len(probs)), weights=probs, k=1)[0]
        return action, probs, value

    def act(self, obs: managym.Observation, *, deterministic: bool | None = None) -> int:
        action, _, _ = self.evaluate(obs, deterministic=deterministic)
        return action

    def select_action(self, obs: managym.Observation, *, env: managym.Env | None = None) -> int:
        del env
        return self.act(obs)

    def __call__(self, obs: managym.Observation) -> int:
        return self.act(obs)

    def to_academy_policy(self, *, deterministic: bool | None = None) -> JacePolicy:
        use_det = self.deterministic if deterministic is None else deterministic
        return JacePolicy(self.bundle_dir / self.manifest.policy_file, deterministic=use_det)


def export_bundle(
    out_dir: Path,
    *,
    checkpoint: Path,
    belief_dir: Path | None = None,
    deterministic: bool = True,
    name: str | None = None,
    extra: Mapping[str, object] | None = None,
) -> Path:
    src_ckpt = _resolve_source_checkpoint(checkpoint)
    net, obs_spec = load_policy(src_ckpt)
    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    policy_path = resolved_out / _POLICY_FILENAME
    extra_dict = dict(extra) if extra is not None else {}
    save_policy(net, obs_spec, path=policy_path, extra=extra_dict)

    spec_path = resolved_out / _POLICY_SPEC_FILENAME
    spec_payload = {
        "provider": "jace",
        "artifact": str(policy_path),
        "config": {"deterministic": deterministic},
    }
    spec_path.write_text(json.dumps(spec_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    belief_file, belief_sha, prior_file, prior_sha = _export_belief_artifacts(resolved_out, belief_dir=belief_dir)
    manifest = BundleManifest(
        format_version=BUNDLE_FORMAT_VERSION,
        name=name or src_ckpt.stem,
        policy_file=_POLICY_FILENAME,
        policy_spec_file=_POLICY_SPEC_FILENAME,
        policy_sha256=_sha256_file(policy_path),
        deterministic=deterministic,
        belief_net_file=belief_file,
        belief_net_sha256=belief_sha,
        prior_file=prior_file,
        prior_sha256=prior_sha,
        extra=extra_dict,
    )
    (resolved_out / _MANIFEST_NAME).write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return resolved_out


def load_bundle(
    bundle_dir: Path,
    *,
    device: str | torch.device = "cpu",
    deterministic: bool | None = None,
    seed: int = 0,
    verify_hashes: bool = True,
    bucketed_shapes: bool = True,
) -> InferenceBundle:
    resolved = bundle_dir.resolve()
    manifest = _parse_manifest(resolved)

    policy_path = resolved / manifest.policy_file
    _verify_file_hash(policy_path, manifest.policy_sha256, verify=verify_hashes)
    policy, obs_spec = load_policy(policy_path, bucketed_shapes=bucketed_shapes)
    policy.to(device).eval()

    belief_net: BeliefNet | None = None
    if manifest.belief_net_file is not None:
        net_path = resolved / manifest.belief_net_file
        _verify_file_hash(net_path, manifest.belief_net_sha256, verify=verify_hashes)
        belief_net = load_belief_net(net_path).to(device).eval()

    prior: FormatPrior | None = None
    if manifest.prior_file is not None:
        prior_path = resolved / manifest.prior_file
        _verify_file_hash(prior_path, manifest.prior_sha256, verify=verify_hashes)
        prior = load_format_prior(prior_path)

    return InferenceBundle(
        bundle_dir=resolved,
        manifest=manifest,
        policy=policy,
        obs_spec=obs_spec,
        belief_net=belief_net,
        prior=prior,
        deterministic=deterministic,
        seed=seed,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jace.policy.bundle", description="Export portable Jace inference bundles")
    sub = parser.add_subparsers(dest="command", required=True)
    p_exp = sub.add_parser("export", help="Export a policy checkpoint and optional belief dir into a bundle")
    p_exp.add_argument("--checkpoint", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--belief-dir", type=Path, default=None)
    p_exp.add_argument("--name", default=None)
    p_exp.add_argument("--stochastic", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    out = export_bundle(
        args.out_dir,
        checkpoint=args.checkpoint,
        belief_dir=args.belief_dir,
        deterministic=not args.stochastic,
        name=args.name,
    )
    sys.stdout.write(json.dumps({"bundle_dir": str(out), "manifest": str(out / _MANIFEST_NAME)}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

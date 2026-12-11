#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Google Colab GPU training launcher with chunked resume, kernel keepalive, and sync.

Provisions (or reuses via `--reuse-session`) a Colab runtime through
`uvx --from google-colab-cli colab`, uploads cached 17Lands decks and optional resume
artifacts via `scripts/_colab_remote.py` (streaming large files over gzipped SSH stdin),
bootstraps the repository over short-lived SSH, and launches `jace.train.full_data`
detached via `colab exec` so SSH channels never hang. A tunnel-free 120s `colab exec`
poll loop keeps the Colab kernel active, detects zombie processes via `/proc/{pid}/status`,
ignores transient failed/empty polls in the stall watchdog, syncs run artifacts via
incremental downloads or fast gzipped SSH tar (`--tar-sync`), and stops the VM in
cleanup unless `--keep-vm` is set.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from _colab_remote import (
    COLAB_CMD,
    DEFAULT_DOWNLOAD_CHUNK_BYTES,
    DEFAULT_EVAL_STALL_TIMEOUT_S,
    DEFAULT_EXPERIMENT,
    DEFAULT_GZIP_UPLOAD_THRESHOLD_BYTES,
    DEFAULT_MAX_CONSECUTIVE_POLL_FAILURES,
    DEFAULT_MAX_RSS_GB,
    DEFAULT_MAX_STALL_RESTARTS,
    DEFAULT_POLL_INTERVAL_S,
    DEFAULT_REPO_URL,
    DEFAULT_STALL_TIMEOUT_S,
    DEFAULT_SYNC_INTERVAL_S,
    DEFAULT_UPLOAD_CHUNK_BYTES,
    GPU_CHOICES,
    HIGH_MEM_SUPPORTED_GPUS,
    REMOTE_DECKS_PATH,
    REMOTE_EXEC_TIMEOUT_S,
    RESUME_FILENAME,
    TRANSFER_TIMEOUT_S,
    ColabRunConfig,
    CommandResult,
    CommandRunner,
    GpuKind,
    build_remote_script,
    extract_int_flag,
    format_dry_run_plan,
    is_checkpoint_artifact,
    is_checkpoint_artifact_name,
    is_proc_status_alive,
    provision_command,
    remote_launch_code,
    remote_poll_code,
    remote_run_dir,
    sync_metrics_only,
    sync_once,
    sync_tar_ssh,
    upload_file,
    upload_resume_files,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = (
    "DEFAULT_EXPERIMENT",
    "DEFAULT_GZIP_UPLOAD_THRESHOLD_BYTES",
    "DEFAULT_MAX_CONSECUTIVE_POLL_FAILURES",
    "DEFAULT_MAX_STALL_RESTARTS",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_REPO_URL",
    "DEFAULT_STALL_TIMEOUT_S",
    "DEFAULT_SYNC_INTERVAL_S",
    "DEFAULT_UPLOAD_CHUNK_BYTES",
    "GPU_CHOICES",
    "HIGH_MEM_SUPPORTED_GPUS",
    "ColabRunConfig",
    "CommandResult",
    "CommandRunner",
    "GpuKind",
    "build_remote_script",
    "format_dry_run_plan",
    "is_proc_status_alive",
    "main",
    "provision_command",
    "remote_launch_code",
    "remote_poll_code",
    "run_colab_training",
    "sync_tar_ssh",
)

_GPU_MAP: dict[str, GpuKind] = {"T4": "T4", "L4": "L4", "G4": "G4", "A100": "A100", "H100": "H100"}
_LOGGER = logging.getLogger(__name__)

_EXEC_TIMEOUT_S = 90.0
_PROVISION_TIMEOUT_S = 420.0
_TRANSFER_TIMEOUT_S = TRANSFER_TIMEOUT_S
_SETUP_TIMEOUT_S = 900.0
_STOP_TIMEOUT_S = 60.0
_is_checkpoint_artifact = is_checkpoint_artifact
_sync_once = sync_once


def _run_subprocess(
    args: Sequence[str],
    *,
    check: bool = True,
    input_text: str | None = None,
    input_bytes: bytes | None = None,
    capture_bytes: bool = False,
    timeout: float | None = None,
) -> CommandResult:
    if input_text is not None and input_bytes is not None:
        msg = "cannot pass both input_text and input_bytes"
        raise ValueError(msg)
    if input_bytes is not None or capture_bytes:
        completed_bytes = subprocess.run(
            tuple(args),
            check=check,
            input=input_bytes,
            capture_output=True,
            timeout=timeout,
        )
        raw_out = completed_bytes.stdout or b""
        stdout = "" if capture_bytes else raw_out.decode("utf-8", errors="replace")
        return CommandResult(returncode=completed_bytes.returncode, stdout=stdout, stdout_bytes=raw_out)
    capture = input_text is not None
    completed = subprocess.run(
        tuple(args),
        check=check,
        input=input_text,
        text=capture,
        capture_output=capture,
        timeout=timeout,
    )
    return CommandResult(returncode=completed.returncode, stdout=completed.stdout or "")


def _validate_numeric_settings(cfg: ColabRunConfig) -> None:
    if cfg.poll_interval_s < 0 or cfg.sync_interval_s < 0:
        msg = f"intervals must be >= 0, got poll={cfg.poll_interval_s}, sync={cfg.sync_interval_s}"
        raise ValueError(msg)
    if cfg.upload_chunk_bytes <= 0 or cfg.download_chunk_bytes <= 0 or cfg.gzip_upload_threshold_bytes <= 0:
        msg = (
            f"transfer thresholds must be > 0, got upload_chunk={cfg.upload_chunk_bytes}, "
            f"download_chunk={cfg.download_chunk_bytes}, gzip={cfg.gzip_upload_threshold_bytes}"
        )
        raise ValueError(msg)
    if cfg.max_rss_gb < 0.0:
        msg = f"max_rss_gb must be >= 0, got {cfg.max_rss_gb}"
        raise ValueError(msg)


def _validate_inputs(cfg: ColabRunConfig) -> None:
    if not cfg.decks_path.is_file():
        msg = f"decks file not found: {cfg.decks_path}"
        raise FileNotFoundError(msg)
    if cfg.resume_from is not None:
        resume_state = cfg.resume_from / "checkpoints" / RESUME_FILENAME
        if not resume_state.is_file():
            msg = f"resume state not found: {resume_state}"
            raise FileNotFoundError(msg)
    _validate_numeric_settings(cfg)


def _parse_remote_exit_code(stdout: str) -> int:
    for token in stdout.split():
        if token.startswith("EXIT="):
            raw = token.removeprefix("EXIT=")
            return int(raw) if raw.isdigit() else 1
    return 1


def _poll_once(
    exec_cmd: tuple[str, ...],
    *,
    poll_code: str,
    ticks: int,
    runner: CommandRunner,
) -> str:
    try:
        result = runner(exec_cmd, check=False, input_text=poll_code, timeout=_EXEC_TIMEOUT_S)
    except (subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("poll keepalive failed on tick %d: %s", ticks, exc)
        return ""
    if result.returncode != 0:
        _LOGGER.warning("poll keepalive exited %d on tick %d", result.returncode, ticks)
        return ""
    stdout = result.stdout
    if stdout:
        sys.stdout.write(stdout if stdout.endswith("\n") else f"{stdout}\n")
        sys.stdout.flush()
    return stdout


def _parse_poll_token(stdout: str, prefix: str) -> str | None:
    for item in stdout.split():
        if item.startswith(prefix):
            return item.removeprefix(prefix)
    return None


def _parse_remote_lines(stdout: str) -> int | None:
    raw = _parse_poll_token(stdout, "LINES=")
    return int(raw) if raw is not None and raw.isdigit() else None


def _parse_remote_rss_mb(stdout: str) -> int | None:
    raw = _parse_poll_token(stdout, "RSS_MB=")
    return int(raw) if raw is not None and raw.isdigit() else None


def _parse_snapshot_names(stdout: str) -> tuple[str, ...]:
    raw = _parse_poll_token(stdout, "SNAPSHOTS=")
    if not raw:
        return ()
    return tuple(name for name in raw.split(",") if is_checkpoint_artifact_name(name))


def _is_in_eval_window(stdout: str, *, eval_every: int) -> bool:
    if eval_every <= 0:
        return False
    if _parse_poll_token(stdout, "LAST_KIND=") != "train":
        return False
    raw_u = _parse_poll_token(stdout, "LAST_UPDATE=")
    if raw_u is None or not raw_u.isdigit():
        return False
    update = int(raw_u)
    return update > 0 and update % eval_every == 0


def _launch_remote_training(
    cfg: ColabRunConfig,
    *,
    runner: CommandRunner,
    force_resume: bool = False,
    seed_offset: int = 0,
    append_log: bool = False,
    kill_existing: bool = False,
) -> None:
    launch_code = remote_launch_code(
        cfg,
        force_resume=force_resume,
        seed_offset=seed_offset,
        append_log=append_log,
        kill_existing=kill_existing,
    )
    exec_cmd = (*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", str(REMOTE_EXEC_TIMEOUT_S))
    result = runner(exec_cmd, check=True, input_text=launch_code, timeout=_EXEC_TIMEOUT_S)
    if result.stdout:
        sys.stdout.write(result.stdout if result.stdout.endswith("\n") else f"{result.stdout}\n")
        sys.stdout.flush()


def _restart_stalled_training(
    cfg: ColabRunConfig,
    *,
    remote_run_dir_path: str,
    restart_idx: int,
    runner: CommandRunner,
) -> None:
    _LOGGER.warning(
        "stall watchdog triggered (restart %d/%d); syncing metrics and restarting with shifted seed",
        restart_idx,
        cfg.max_stall_restarts,
    )
    sync_metrics_only(cfg, remote_run_dir_path=remote_run_dir_path, runner=runner)
    _launch_remote_training(
        cfg,
        runner=runner,
        force_resume=True,
        seed_offset=restart_idx * 1000,
        append_log=True,
        kill_existing=True,
    )


@dataclass(slots=True)
class _StallTracker:
    last_lines: int | None
    last_progress: float
    eval_every: int
    restarts: int = 0
    consecutive_poll_failures: int = 0

    def _record_poll_failure(self, cfg: ColabRunConfig) -> int | None:
        self.consecutive_poll_failures += 1
        _LOGGER.warning(
            "ignoring failed/empty poll (%d/%d); not treating as training stall",
            self.consecutive_poll_failures,
            cfg.max_consecutive_poll_failures,
        )
        if (
            cfg.max_consecutive_poll_failures > 0
            and self.consecutive_poll_failures >= cfg.max_consecutive_poll_failures
        ):
            _LOGGER.error("poll keepalive failed %d consecutive times; exiting", self.consecutive_poll_failures)
            return 1
        return None

    def observe(
        self,
        stdout: str,
        *,
        cfg: ColabRunConfig,
        remote_run_dir_path: str,
        runner: CommandRunner,
        clock: Callable[[], float],
    ) -> int | None:
        if not stdout.strip() or ("ALIVE=" not in stdout and "LINES=" not in stdout):
            return self._record_poll_failure(cfg)
        self.consecutive_poll_failures = 0
        rss_mb = _parse_remote_rss_mb(stdout)
        rss_exceeded = cfg.max_rss_gb > 0.0 and rss_mb is not None and rss_mb >= cfg.max_rss_gb * 1024.0
        lines = _parse_remote_lines(stdout)
        if not rss_exceeded and lines is not None and (self.last_lines is None or lines > self.last_lines):
            self.last_lines = lines
            self.last_progress = clock()
            return None
        threshold = (
            cfg.eval_stall_timeout_s if _is_in_eval_window(stdout, eval_every=self.eval_every) else cfg.stall_timeout_s
        )
        if not rss_exceeded and (threshold <= 0 or (clock() - self.last_progress) < threshold):
            return None
        if rss_exceeded:
            _LOGGER.warning("training RSS %d MiB reached %.1f GiB limit; triggering restart", rss_mb, cfg.max_rss_gb)
        if self.restarts >= cfg.max_stall_restarts:
            _LOGGER.error("stall watchdog exhausted %d restarts; stopping VM", cfg.max_stall_restarts)
            return 124
        self.restarts += 1
        _restart_stalled_training(
            cfg,
            remote_run_dir_path=remote_run_dir_path,
            restart_idx=self.restarts,
            runner=runner,
        )
        self.last_progress = clock()
        return None


def _watch_remote_training(
    cfg: ColabRunConfig,
    *,
    remote_run_dir_path: str,
    runner: CommandRunner,
    clock: Callable[[], float] = time.monotonic,
    discovered_snapshots: set[str] | None = None,
) -> int:
    poll_code = remote_poll_code(remote_run_dir_path)
    exec_cmd = (*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", str(REMOTE_EXEC_TIMEOUT_S))
    sync_every = max(1, cfg.sync_interval_s // max(1, cfg.poll_interval_s)) if cfg.sync_interval_s > 0 else 0
    ticks = 0
    snapshots = set() if discovered_snapshots is None else discovered_snapshots
    eval_every = extract_int_flag(cfg.extra_args, flag="--eval-every", default=100)
    tracker = _StallTracker(last_lines=None, last_progress=clock(), eval_every=eval_every)
    while True:
        if cfg.poll_interval_s > 0:
            time.sleep(cfg.poll_interval_s)
        ticks += 1
        stdout = _poll_once(exec_cmd, poll_code=poll_code, ticks=ticks, runner=runner)
        snapshots.update(_parse_snapshot_names(stdout))
        if sync_every > 0 and ticks % sync_every == 0:
            sync_once(cfg, remote_run_dir=remote_run_dir_path, runner=runner, snapshot_names=snapshots)
        if "ALIVE=False" in stdout:
            return _parse_remote_exit_code(stdout)
        stall_exit = tracker.observe(
            stdout,
            cfg=cfg,
            remote_run_dir_path=remote_run_dir_path,
            runner=runner,
            clock=clock,
        )
        if stall_exit is not None:
            return stall_exit


def _stop_session(session: str, *, runner: CommandRunner) -> None:
    stop_result = runner((*COLAB_CMD, "stop", "-s", session), check=False, timeout=_STOP_TIMEOUT_S)
    if stop_result.returncode != 0:
        _LOGGER.warning("colab stop -s %s exited with %d", session, stop_result.returncode)
    runner((*COLAB_CMD, "usage"), check=False, timeout=_STOP_TIMEOUT_S)


def run_colab_training(
    cfg: ColabRunConfig,
    *,
    runner: CommandRunner | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    _validate_inputs(cfg)
    if cfg.dry_run:
        sys.stdout.write(format_dry_run_plan(cfg))
        return 0

    active_runner: CommandRunner = _run_subprocess if runner is None else runner
    run_dir = remote_run_dir(cfg)
    remote_script = build_remote_script(cfg)
    (cfg.backup_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    if not cfg.reuse_session:
        active_runner(provision_command(cfg), check=True, timeout=_PROVISION_TIMEOUT_S)

    try:
        upload_file(
            cfg,
            local_path=cfg.decks_path,
            remote_path=REMOTE_DECKS_PATH,
            runner=active_runner,
            skip_if_unchanged=cfg.reuse_session,
        )
        upload_resume_files(
            cfg,
            remote_run_dir_path=run_dir,
            runner=active_runner,
            skip_if_unchanged=cfg.reuse_session,
        )
        ssh_cmd = (*COLAB_CMD, "ssh", "-s", cfg.session, "--", "bash", "-lc", remote_script)
        active_runner(ssh_cmd, check=True, timeout=_SETUP_TIMEOUT_S)
        _launch_remote_training(cfg, runner=active_runner)
        discovered_snapshots: set[str] = set()
        try:
            return _watch_remote_training(
                cfg,
                remote_run_dir_path=run_dir,
                runner=active_runner,
                clock=clock,
                discovered_snapshots=discovered_snapshots,
            )
        finally:
            sync_once(cfg, remote_run_dir=run_dir, runner=active_runner, snapshot_names=discovered_snapshots, full=True)
    finally:
        if cfg.keep_vm:
            _LOGGER.info(
                "keeping Colab session %r running (--keep-vm); reattach with --reuse-session %s",
                cfg.session,
                cfg.session,
            )
        else:
            _stop_session(cfg.session, runner=active_runner)


def _parse_gpu(raw: str) -> GpuKind:
    if raw not in _GPU_MAP:
        msg = f"unsupported GPU {raw!r}; expected one of {', '.join(GPU_CHOICES)}"
        raise ValueError(msg)
    return _GPU_MAP[raw]


def _resolve_session_args(
    parser: argparse.ArgumentParser,
    *,
    session: str | None,
    reuse_session: str | None,
) -> tuple[str, bool]:
    if reuse_session is not None:
        if session is not None and session != reuse_session:
            parser.error(f"--session ({session!r}) and --reuse-session ({reuse_session!r}) must match")
        return reuse_session, True
    if session is None:
        parser.error("either --session or --reuse-session is required")
    return session, False


def _parse_args(argv: Sequence[str] | None) -> ColabRunConfig:
    parser = argparse.ArgumentParser(
        description="Run jace.train.full_data on a Google Colab GPU with chunked resume, keepalive, and local sync.",
        epilog="Additional arguments (optionally after '--') are forwarded to jace.train.full_data.",
    )
    parser.add_argument("--session", default=None, help="Colab session name for a new VM")
    parser.add_argument("--gpu", choices=GPU_CHOICES, default="L4", help="Colab GPU accelerator")
    parser.add_argument(
        "--high-mem",
        action="store_true",
        default=False,
        help="request high-RAM machine shape (ignored on A100/G4/H100 where Colab rejects shape=hm)",
    )
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Git repository URL cloned on the VM")
    parser.add_argument("--branch", default="main", help="Git branch checked out on the VM")
    parser.add_argument("--decks-path", type=Path, required=True, help="local cached decks.pt to upload")
    parser.add_argument("--backup-dir", type=Path, required=True, help="local folder receiving synced metrics/state")
    parser.add_argument(
        "--resume-from", type=Path, default=None, help="local run folder with checkpoints/resume-state.pt"
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="experiment folder under /content/runs")
    parser.add_argument("--run-id", required=True, help="run identifier under /content/runs/<experiment>")
    parser.add_argument(
        "--poll-interval-s",
        type=int,
        default=DEFAULT_POLL_INTERVAL_S,
        help="seconds between colab exec keepalive/liveness polls",
    )
    parser.add_argument(
        "--sync-interval-s",
        type=int,
        default=DEFAULT_SYNC_INTERVAL_S,
        help="seconds between periodic HTTP syncs (0 disables periodic sync)",
    )
    parser.add_argument(
        "--stall-timeout-s",
        type=int,
        default=DEFAULT_STALL_TIMEOUT_S,
        help="seconds with unchanged metrics.jsonl during training before auto-restarting (0 disables)",
    )
    parser.add_argument(
        "--eval-stall-timeout-s",
        type=int,
        default=DEFAULT_EVAL_STALL_TIMEOUT_S,
        help="seconds allowed at eval_every boundaries before auto-restarting (0 disables)",
    )
    parser.add_argument(
        "--max-stall-restarts",
        type=int,
        default=DEFAULT_MAX_STALL_RESTARTS,
        help="max automatic in-place stall restarts before stopping the VM",
    )
    parser.add_argument(
        "--max-poll-failures",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_POLL_FAILURES,
        help="max consecutive failed/empty colab exec polls before exiting (0 retries forever)",
    )
    parser.add_argument(
        "--max-rss-gb",
        type=float,
        default=DEFAULT_MAX_RSS_GB,
        help="restart training with a shifted seed if process tree RSS reaches this GiB limit (0 disables)",
    )
    parser.add_argument(
        "--download-chunk-mb",
        type=int,
        default=DEFAULT_DOWNLOAD_CHUNK_BYTES // (1024 * 1024),
        help="chunk size in MiB for verified chunked downloads of large resume checkpoints",
    )
    parser.add_argument(
        "--tar-sync",
        action="store_true",
        default=False,
        help="stream run artifacts via fast gzipped SSH tar sync (falls back to colab download on SSH error)",
    )
    parser.add_argument(
        "--reuse-session",
        metavar="SESSION",
        default=None,
        help="attach to an already-running Colab session name or ID (skips provisioning and unchanged uploads)",
    )
    parser.add_argument(
        "--keep-vm",
        action="store_true",
        default=False,
        help="skip colab stop on exit so the warm VM can be reused",
    )
    parser.add_argument("--dry-run", action="store_true", default=False, help="print plan without calling colab")
    parser.add_argument(
        "--preflight-first",
        action="store_true",
        default=False,
        help="run synchronous --preflight smoke gate over SSH before detaching training",
    )
    ns, extra = parser.parse_known_args(argv)
    session, reuse_session = _resolve_session_args(parser, session=ns.session, reuse_session=ns.reuse_session)
    forwarded = tuple(extra[1:] if extra and extra[0] == "--" else extra)
    return ColabRunConfig(
        session=session,
        decks_path=ns.decks_path,
        backup_dir=ns.backup_dir,
        run_id=ns.run_id,
        gpu=_parse_gpu(ns.gpu),
        high_mem=ns.high_mem,
        repo_url=ns.repo_url,
        branch=ns.branch,
        resume_from=ns.resume_from,
        experiment=ns.experiment,
        poll_interval_s=ns.poll_interval_s,
        sync_interval_s=ns.sync_interval_s,
        stall_timeout_s=ns.stall_timeout_s,
        eval_stall_timeout_s=ns.eval_stall_timeout_s,
        max_stall_restarts=ns.max_stall_restarts,
        max_consecutive_poll_failures=ns.max_poll_failures,
        max_rss_gb=ns.max_rss_gb,
        download_chunk_bytes=ns.download_chunk_mb * 1024 * 1024,
        reuse_session=reuse_session,
        keep_vm=ns.keep_vm,
        dry_run=ns.dry_run,
        preflight_first=ns.preflight_first,
        tar_sync=ns.tar_sync,
        extra_args=forwarded,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = _parse_args(argv)
    return run_colab_training(cfg)


if __name__ == "__main__":
    raise SystemExit(main())

"""Failure-mode invariant tests for the standalone `scripts/colab_run.py` launcher.

Uses an injected `_RecordingRunner` strictly to guard local lifecycle and billing
invariants: fail-fast input checks before `colab new`, GPU `--high-mem` gating,
guaranteed VM teardown without clobbering local backups when setup fails, gzipped SSH
stdin and chunked SHA-256 uploads, detached `colab exec` launch/restart, warm VM reuse
(`--keep-vm` / `--reuse-session`), tunnel-free `colab exec` keepalive polling with
timeout recovery and exit-code propagation, and side-effect-free `--dry-run` / `--`
flag forwarding.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import logging
import os
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from _colab_remote import download_file_chunked, sync_once
from colab_run import (
    DEFAULT_POLL_INTERVAL_S,
    ColabRunConfig,
    CommandResult,
    GpuKind,
    _StallTracker,
    build_remote_script,
    format_dry_run_plan,
    is_proc_status_alive,
    main,
    provision_command,
    remote_launch_code,
    remote_poll_code,
    run_colab_training,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class _Call:
    cmd: tuple[str, ...]
    check: bool
    input_text: str | None
    input_bytes: bytes | None
    timeout: float | None


class _RecordingRunner:
    def __init__(
        self,
        *,
        fail_on_subcommand: str | None = None,
        fail_gzip_ssh: bool = False,
        remote_sha_status: str = "SHA_MISSING",
        remote_artifacts: Sequence[tuple[str, int]] = (),
        exec_responses: Sequence[CommandResult | Exception] = (CommandResult(0, "ALIVE=False EXIT=0\n"),),
        tar_response: CommandResult | Exception | None = None,
    ) -> None:
        self.calls: list[_Call] = []
        self._fail_on_subcommand = fail_on_subcommand
        self._fail_gzip_ssh = fail_gzip_ssh
        self._remote_sha_status = remote_sha_status
        self._remote_artifacts = tuple(remote_artifacts)
        self._exec_responses = list(exec_responses)
        self._tar_response = tar_response

    def __call__(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        input_text: str | None = None,
        input_bytes: bytes | None = None,
        capture_bytes: bool = False,
        timeout: float | None = None,
    ) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(_Call(cmd, check, input_text, input_bytes, timeout))
        subcommand = cmd[4] if len(cmd) > 4 else ""
        if self._fail_gzip_ssh and subcommand == "ssh" and input_bytes is not None:
            raise subprocess.CalledProcessError(returncode=255, cmd=cmd)
        if capture_bytes and subcommand == "ssh" and self._tar_response is not None:
            if isinstance(self._tar_response, Exception):
                raise self._tar_response
            return self._tar_response
        if self._fail_on_subcommand == subcommand:
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd)
        if subcommand == "exec":
            return self._handle_exec(input_text)
        return CommandResult(returncode=0)

    def _handle_exec(self, input_text: str | None) -> CommandResult:
        if input_text and "SHA_MATCH" in input_text:
            return CommandResult(0, f"{self._remote_sha_status}\n")
        if input_text and "subprocess.Popen" in input_text:
            return CommandResult(0, "LAUNCHED pid=42\n")
        if input_text and "('games', 'forensics')" in input_text:
            listing = "".join(f"ARTIFACT\t{rel}\t{size}\n" for rel, size in self._remote_artifacts)
            return CommandResult(0, listing)
        next_resp = self._exec_responses.pop(0) if self._exec_responses else CommandResult(0, "ALIVE=False EXIT=0\n")
        if isinstance(next_resp, Exception):
            raise next_resp
        return next_resp

    def subcommands(self) -> list[str]:
        return [call.cmd[4] for call in self.calls]


def _make_decks(tmp_path: Path, content: bytes = b"decks") -> Path:
    decks = tmp_path / "decks.pt"
    decks.write_bytes(content)
    return decks


def test_missing_decks_or_resume_state_fails_before_provisioning(tmp_path: Path) -> None:
    runner = _RecordingRunner()
    missing_decks_cfg = ColabRunConfig(
        session="exp-a",
        decks_path=tmp_path / "missing.pt",
        backup_dir=tmp_path / "backup",
        run_id="r1",
    )
    with pytest.raises(FileNotFoundError):
        run_colab_training(missing_decks_cfg, runner=runner)
    assert runner.calls == []

    decks = _make_decks(tmp_path)
    empty_resume_dir = tmp_path / "incomplete-run"
    empty_resume_dir.mkdir()
    bad_resume_cfg = ColabRunConfig(
        session="exp-a",
        decks_path=decks,
        backup_dir=tmp_path / "backup",
        run_id="r1",
        resume_from=empty_resume_dir,
    )
    with pytest.raises(FileNotFoundError):
        run_colab_training(bad_resume_cfg, runner=runner)
    assert runner.calls == []


def test_setup_failure_stops_vm_without_syncing_and_download_errors_still_stop(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    stop_runner = _RecordingRunner(fail_on_subcommand="ssh")
    stop_cfg = ColabRunConfig(
        session="fail-stop",
        decks_path=decks,
        backup_dir=tmp_path / "backup-stop",
        run_id="r-fail",
        poll_interval_s=0,
        sync_interval_s=0,
    )
    with pytest.raises(subprocess.CalledProcessError):
        run_colab_training(stop_cfg, runner=stop_runner)
    assert stop_runner.subcommands() == ["new", "upload", "ssh", "stop", "usage"]

    keep_runner = _RecordingRunner(fail_on_subcommand="ssh")
    keep_cfg = ColabRunConfig(
        session="fail-keep",
        decks_path=decks,
        backup_dir=tmp_path / "backup-keep",
        run_id="r-keep",
        poll_interval_s=0,
        sync_interval_s=0,
        keep_vm=True,
    )
    with pytest.raises(subprocess.CalledProcessError):
        run_colab_training(keep_cfg, runner=keep_runner)
    assert keep_runner.subcommands() == ["new", "upload", "ssh"]

    sync_runner = _RecordingRunner(fail_on_subcommand="download")
    sync_cfg = ColabRunConfig(
        session="sync-err",
        decks_path=decks,
        backup_dir=tmp_path / "backup-sync",
        run_id="r-sync",
        poll_interval_s=0,
        sync_interval_s=0,
    )
    assert run_colab_training(sync_cfg, runner=sync_runner) == 0
    assert sync_runner.subcommands() == [
        "new",
        "upload",
        "ssh",
        "exec",
        "exec",
        "exec",
        "download",
        "download",
        "download",
        "stop",
        "usage",
    ]


def test_resume_from_prepares_dirs_chunks_large_state_and_verifies_sha256(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    resume_dir = tmp_path / "prior-run"
    ckpts_dir = resume_dir / "checkpoints"
    ckpts_dir.mkdir(parents=True)
    (resume_dir / "config.json").write_text("{}\n")
    (resume_dir / "metrics.jsonl").write_text('{"update": 40}\n')
    large_state = b"0123456789" * 5  # 50 bytes -> 3 chunks at chunk_bytes=20
    (ckpts_dir / "resume-state.pt").write_bytes(large_state)
    (ckpts_dir / "iter-0040.safetensors").write_bytes(b"wt")
    (ckpts_dir / "iter-0040.policy.json").write_text("{}")

    runner = _RecordingRunner()
    cfg = ColabRunConfig(
        session="tla-resume",
        decks_path=decks,
        backup_dir=tmp_path / "backup",
        run_id="run-02",
        resume_from=resume_dir,
        poll_interval_s=0,
        sync_interval_s=0,
        upload_chunk_bytes=20,
    )
    assert run_colab_training(cfg, runner=runner) == 0

    expected_sha = hashlib.sha256(large_state).hexdigest()
    part_uploads = [
        call.cmd for call in runner.calls if call.cmd[4] == "upload" and "resume-state.pt.parts/part-" in call.cmd[8]
    ]
    assert len(part_uploads) == 3

    ssh_cmds = [call.cmd for call in runner.calls if call.cmd[4] == "ssh"]
    assert any("forensics" in " ".join(cmd) and "games" in " ".join(cmd) for cmd in ssh_cmds)
    assert any(expected_sha in cmd[-1] and "sha256sum" in cmd[-1] for cmd in ssh_cmds)

    launch_calls = [
        call
        for call in runner.calls
        if call.cmd[4] == "exec" and call.input_text and "subprocess.Popen" in call.input_text
    ]
    assert len(launch_calls) == 1
    assert "--decks-path /content/decks.pt --resume" in (launch_calls[0].input_text or "")


def test_poll_loop_recovers_timeout_syncs_periodically_and_returns_remote_exit(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    runner = _RecordingRunner(
        exec_responses=[
            subprocess.TimeoutExpired(cmd=("colab", "exec"), timeout=90.0),
            CommandResult(0, "ALIVE=True EXIT= PID=42 GPU=[7000 MiB, 23034 MiB, 85 %] LAST={}\n"),
            CommandResult(0, "ALIVE=False EXIT=7 PID=42 GPU=[0 MiB, 23034 MiB, 0 %] LAST={}\n"),
        ]
    )
    cfg = ColabRunConfig(
        session="poll-test",
        decks_path=decks,
        backup_dir=tmp_path / "backup-poll",
        run_id="r-poll",
        poll_interval_s=0,
        sync_interval_s=1,
    )
    assert run_colab_training(cfg, runner=runner) == 7
    poll_execs = [
        call
        for call in runner.calls
        if call.cmd[4] == "exec" and call.input_text and "ALIVE={alive}" in call.input_text
    ]
    assert len(poll_execs) == 3
    assert all(call.timeout == 90.0 for call in poll_execs)
    download_calls = [call for call in runner.calls if call.cmd[4] == "download"]
    assert len(download_calls) == 12  # 3 periodic ticks * 3 files + final sync * 3 files
    assert runner.subcommands()[-2:] == ["stop", "usage"]


def test_cli_dry_run_forwards_after_double_dash_and_executes_zero_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    decks = _make_decks(tmp_path)
    backup_dir = tmp_path / "backup-dry"
    runner = _RecordingRunner()
    dry_cfg = ColabRunConfig(
        session="dry-sess",
        decks_path=decks,
        backup_dir=backup_dir,
        run_id="dry-01",
        dry_run=True,
        extra_args=("--updates", "10"),
    )
    assert run_colab_training(dry_cfg, runner=runner) == 0
    assert runner.calls == []
    assert not backup_dir.exists()
    capsys.readouterr()

    code = main(
        [
            "--session",
            "cli-dry",
            "--decks-path",
            str(decks),
            "--backup-dir",
            str(backup_dir),
            "--run-id",
            "cli-01",
            "--dry-run",
            "--",
            "--updates",
            "25",
            "--eval-every",
            "5",
        ]
    )
    assert code == 0
    assert not backup_dir.exists()
    output = capsys.readouterr().out
    assert 'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"' in output
    assert "nohup" not in output
    assert "subprocess.Popen" in output
    assert "start_new_session=True" in output
    assert "uv run python -m jace.train.full_data" in output
    assert "--updates 25 --eval-every 5" in output
    assert " -- --updates" not in output


def test_stall_watchdog_restarts_with_shifted_seed_and_stops_on_exhaustion(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    clock_val = [0.0]

    def fake_clock() -> float:
        clock_val[0] += 100.0
        return clock_val[0]

    # First tick establishes LINES=10; second tick stays at LINES=10 past stall_timeout_s=50 -> restarts with seed 1005;
    # third tick finishes cleanly.
    recover_runner = _RecordingRunner(
        exec_responses=[
            CommandResult(0, "ALIVE=True EXIT= PID=42 LINES=10 GPU=[1000 MiB, 97887 MiB, 0 %] LAST={}\n"),
            CommandResult(0, "ALIVE=True EXIT= PID=42 LINES=10 GPU=[1000 MiB, 97887 MiB, 0 %] LAST={}\n"),
            CommandResult(0, "ALIVE=False EXIT=0 PID=99 LINES=12 GPU=[0 MiB, 97887 MiB, 0 %] LAST={}\n"),
        ]
    )
    recover_cfg = ColabRunConfig(
        session="stall-recover",
        decks_path=decks,
        backup_dir=tmp_path / "backup-recover",
        run_id="r-rec",
        poll_interval_s=0,
        sync_interval_s=0,
        stall_timeout_s=50,
        max_stall_restarts=2,
        extra_args=("--seed", "5"),
    )
    assert run_colab_training(recover_cfg, runner=recover_runner, clock=fake_clock) == 0
    ssh_cmds = [call.cmd[-1] for call in recover_runner.calls if call.cmd[4] == "ssh"]
    assert len(ssh_cmds) == 1  # bootstrap only; restart uses detached colab exec
    launch_codes = [
        call.input_text
        for call in recover_runner.calls
        if call.cmd[4] == "exec" and call.input_text and "subprocess.Popen" in call.input_text
    ]
    assert len(launch_codes) == 2
    assert "/content/jace/.venv/bin/python" in launch_codes[1]
    assert "--resume" in launch_codes[1]
    assert "--seed 1005" in launch_codes[1]

    # Exhausting max_stall_restarts=0 stops the VM and returns exit code 124
    exhaust_runner = _RecordingRunner(
        exec_responses=[
            CommandResult(0, "ALIVE=True EXIT= PID=42 LINES=10 GPU=[1000 MiB, 97887 MiB, 0 %] LAST={}\n"),
            CommandResult(0, "ALIVE=True EXIT= PID=42 LINES=10 GPU=[1000 MiB, 97887 MiB, 0 %] LAST={}\n"),
        ]
    )
    exhaust_cfg = ColabRunConfig(
        session="stall-exhaust",
        decks_path=decks,
        backup_dir=tmp_path / "backup-exhaust",
        run_id="r-exh",
        poll_interval_s=0,
        sync_interval_s=0,
        stall_timeout_s=50,
        max_stall_restarts=0,
    )
    assert run_colab_training(exhaust_cfg, runner=exhaust_runner, clock=fake_clock) == 124
    assert exhaust_runner.subcommands()[-2:] == ["stop", "usage"]


def test_chunked_upload_sends_keepalive_and_prefers_newer_backup_resume(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    stale_dir = tmp_path / "stale-resume"
    backup_dir = tmp_path / "backup-newer"
    (stale_dir / "checkpoints").mkdir(parents=True)
    (backup_dir / "checkpoints").mkdir(parents=True)

    stale_bytes = b"A" * 65  # 7 chunks at chunk_bytes=10
    newer_bytes = b"B" * 65  # 7 chunks -> triggers keepalive at idx=5
    stale_file = stale_dir / "checkpoints" / "resume-state.pt"
    newer_file = backup_dir / "checkpoints" / "resume-state.pt"
    stale_file.write_bytes(stale_bytes)
    newer_file.write_bytes(newer_bytes)
    os.utime(stale_file, (1_000_000, 1_000_000))
    os.utime(newer_file, (2_000_000, 2_000_000))

    runner = _RecordingRunner(
        exec_responses=[
            CommandResult(0, "upload-keepalive\n"),
            CommandResult(0, "ALIVE=False EXIT=0\n"),
        ]
    )
    cfg = ColabRunConfig(
        session="keepalive-resume",
        decks_path=decks,
        backup_dir=backup_dir,
        run_id="r-keepalive",
        resume_from=stale_dir,
        poll_interval_s=0,
        sync_interval_s=0,
        upload_chunk_bytes=10,
    )
    assert run_colab_training(cfg, runner=runner) == 0

    keepalive_calls = [
        call for call in runner.calls if call.cmd[4] == "exec" and call.input_text == "print('upload-keepalive')\n"
    ]
    assert len(keepalive_calls) == 1

    expected_sha = hashlib.sha256(newer_bytes).hexdigest()
    ssh_cmds = [call.cmd[-1] for call in runner.calls if call.cmd[4] == "ssh"]
    assert any(expected_sha in script for script in ssh_cmds)


def test_detached_launch_uses_colab_exec_with_valid_python_and_no_ssh_nohup(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    cfg = ColabRunConfig(
        session="exec-launch",
        decks_path=decks,
        backup_dir=tmp_path / "backup",
        run_id="r-launch",
        poll_interval_s=0,
        sync_interval_s=0,
        extra_args=("--updates", "50"),
    )
    bootstrap = build_remote_script(cfg)
    assert "nohup" not in bootstrap
    assert "train.pid" not in bootstrap

    launch_code = remote_launch_code(cfg)
    ast.parse(launch_code)
    assert "subprocess.Popen" in launch_code
    assert "start_new_session=True" in launch_code
    assert "stdin=subprocess.DEVNULL" in launch_code
    assert "close_fds=True" in launch_code
    assert "--updates 50" in launch_code

    restart_code = remote_launch_code(cfg, force_resume=True, seed_offset=1000, append_log=True, kill_existing=True)
    ast.parse(restart_code)
    assert "RESTARTED pid=" in restart_code
    assert "--resume" in restart_code
    assert "--seed 1001" in restart_code

    fail_runner = _RecordingRunner(fail_on_subcommand="exec")
    with pytest.raises(subprocess.CalledProcessError):
        run_colab_training(cfg, runner=fail_runner)
    assert fail_runner.subcommands() == ["new", "upload", "ssh", "exec", "stop", "usage"]


def test_high_mem_guarded_by_gpu_shape(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    decks = _make_decks(tmp_path)
    cases: tuple[tuple[GpuKind, bool, bool], ...] = (
        ("T4", True, False),
        ("L4", True, False),
        ("A100", False, True),
        ("G4", False, True),
        ("H100", False, True),
    )
    for gpu, expect_flag, expect_warning in cases:
        caplog.clear()
        cfg = ColabRunConfig(
            session="hm-test",
            decks_path=decks,
            backup_dir=tmp_path / "backup",
            run_id="r-hm",
            gpu=gpu,
            high_mem=True,
        )
        with caplog.at_level(logging.WARNING):
            cmd = provision_command(cfg)
        assert ("--high-mem" in cmd) is expect_flag
        assert bool(caplog.records) is expect_warning
        if expect_warning:
            assert gpu in caplog.text
            assert "shape=hm" in caplog.text

        caplog.clear()
        no_hm_cfg = ColabRunConfig(
            session="hm-off",
            decks_path=decks,
            backup_dir=tmp_path / "backup",
            run_id="r-no-hm",
            gpu=gpu,
            high_mem=False,
        )
        with caplog.at_level(logging.WARNING):
            assert "--high-mem" not in provision_command(no_hm_cfg)
        assert caplog.records == []


def test_large_upload_streams_gzip_over_ssh_stdin_and_falls_back_on_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    payload = b"mtg-deck-record-0123456789\n" * 2000  # ~54 KiB, compresses tightly
    decks = _make_decks(tmp_path, content=payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    runner = _RecordingRunner()
    cfg = ColabRunConfig(
        session="gzip-ok",
        decks_path=decks,
        backup_dir=tmp_path / "backup-ok",
        run_id="r-gz",
        poll_interval_s=0,
        sync_interval_s=0,
        gzip_upload_threshold_bytes=1024,
    )
    assert run_colab_training(cfg, runner=runner) == 0

    gzip_calls = [call for call in runner.calls if call.cmd[4] == "ssh" and call.input_bytes is not None]
    assert len(gzip_calls) == 1
    assert gzip_calls[0].input_bytes is not None
    assert len(gzip_calls[0].input_bytes) < len(payload)
    assert gzip.decompress(gzip_calls[0].input_bytes) == payload
    assert "gunzip -c" in gzip_calls[0].cmd[-1]
    assert expected_sha in gzip_calls[0].cmd[-1]
    assert "mv -f" in gzip_calls[0].cmd[-1]
    assert [call for call in runner.calls if call.cmd[4] == "upload"] == []

    # Transient gzip SSH error logs a warning and falls back to `colab upload`.
    fallback_runner = _RecordingRunner(fail_gzip_ssh=True)
    with caplog.at_level(logging.WARNING):
        assert run_colab_training(cfg, runner=fallback_runner) == 0
    assert "falling back to colab upload" in caplog.text
    upload_calls = [call for call in fallback_runner.calls if call.cmd[4] == "upload"]
    assert len(upload_calls) == 1


def test_keep_vm_and_reuse_session_lifecycle_and_cli_parsing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = b"warm-decks-payload" * 200
    decks = _make_decks(tmp_path, content=payload)

    # 1. --keep-vm skips `colab stop` and `colab usage` on clean exit.
    keep_runner = _RecordingRunner()
    keep_cfg = ColabRunConfig(
        session="warm-a100",
        decks_path=decks,
        backup_dir=tmp_path / "backup-run1",
        run_id="run-1",
        gpu="A100",
        poll_interval_s=0,
        sync_interval_s=0,
        keep_vm=True,
    )
    assert run_colab_training(keep_cfg, runner=keep_runner) == 0
    assert "stop" not in keep_runner.subcommands()
    assert "usage" not in keep_runner.subcommands()

    # 2. --reuse-session with matching remote decks.pt skips `colab new` and deck upload,
    #    updates repo via SSH, and does NOT force --resume for a fresh chained run.
    reuse_match_runner = _RecordingRunner(remote_sha_status="SHA_MATCH")
    reuse_cfg = ColabRunConfig(
        session="warm-a100",
        decks_path=decks,
        backup_dir=tmp_path / "backup-run2",
        run_id="run-2",
        branch="fix/colab-plumbing",
        poll_interval_s=0,
        sync_interval_s=0,
        reuse_session=True,
        keep_vm=True,
        gzip_upload_threshold_bytes=1024,
    )
    assert run_colab_training(reuse_cfg, runner=reuse_match_runner) == 0
    assert "new" not in reuse_match_runner.subcommands()
    assert "upload" not in reuse_match_runner.subcommands()
    assert [c for c in reuse_match_runner.calls if c.cmd[4] == "ssh" and c.input_bytes is not None] == []
    ssh_bootstrap = [c.cmd[-1] for c in reuse_match_runner.calls if c.cmd[4] == "ssh"]
    assert len(ssh_bootstrap) == 1
    assert "fetch origin fix/colab-plumbing" in ssh_bootstrap[0]
    launch_calls = [
        c
        for c in reuse_match_runner.calls
        if c.cmd[4] == "exec" and c.input_text and "subprocess.Popen" in c.input_text
    ]
    assert len(launch_calls) == 1
    assert "--resume" not in (launch_calls[0].input_text or "")

    # 3. --reuse-session uploads decks.pt when remote copy is missing or stale.
    reuse_miss_runner = _RecordingRunner(remote_sha_status="SHA_MISSING")
    assert run_colab_training(reuse_cfg, runner=reuse_miss_runner) == 0
    assert "new" not in reuse_miss_runner.subcommands()
    gzip_uploads = [c for c in reuse_miss_runner.calls if c.cmd[4] == "ssh" and c.input_bytes is not None]
    assert len(gzip_uploads) == 1

    # 4. Dry-run plan for --reuse-session omits `colab new`.
    dry_plan = format_dry_run_plan(reuse_cfg)
    assert "colab new" not in dry_plan

    # 5. CLI accepts `--reuse-session <name>` without `--session`, and rejects missing/mismatched sessions.
    capsys.readouterr()
    code = main(
        [
            "--reuse-session",
            "warm-a100",
            "--keep-vm",
            "--decks-path",
            str(decks),
            "--backup-dir",
            str(tmp_path / "backup-cli-reuse"),
            "--run-id",
            "run-3",
            "--dry-run",
        ]
    )
    assert code == 0
    cli_out = capsys.readouterr().out
    assert "colab new" not in cli_out
    assert "colab stop" not in cli_out
    assert "-s warm-a100" in cli_out

    with pytest.raises(SystemExit):
        main(
            [
                "--decks-path",
                str(decks),
                "--backup-dir",
                str(tmp_path / "backup-no-sess"),
                "--run-id",
                "r",
                "--dry-run",
            ]
        )

    with pytest.raises(SystemExit):
        main(
            [
                "--session",
                "sess-a",
                "--reuse-session",
                "sess-b",
                "--decks-path",
                str(decks),
                "--backup-dir",
                str(tmp_path / "backup-mismatch"),
                "--run-id",
                "r",
                "--dry-run",
            ]
        )


def test_incremental_sync_downloads_new_games_and_forensics_without_redownloading(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    backup_dir = tmp_path / "backup-artifacts"
    (backup_dir / "games").mkdir(parents=True)
    (backup_dir / "forensics").mkdir(parents=True)

    # Already synced locally with matching size -> must not be re-downloaded.
    (backup_dir / "games" / "eval-iter-0050.jsonl").write_bytes(b"g" * 128)
    (backup_dir / "forensics" / "iter-0050.json").write_bytes(b"f" * 64)
    # Empty 0-byte local placeholder -> must be downloaded cleanly.
    (backup_dir / "games" / "eval-iter-0075.jsonl").write_bytes(b"")

    remote_artifacts = (
        ("games/eval-iter-0050.jsonl", 128),
        ("games/eval-iter-0075.jsonl", 256),
        ("games/eval-iter-0100.jsonl", 512),
        ("games/eval-iter-0100.jsonl.partial", 100),
        ("forensics/iter-0050.json", 64),
        ("forensics/iter-0100.json", 200),
        ("forensics/summary.md", 80),
    )
    runner = _RecordingRunner(remote_artifacts=remote_artifacts)
    cfg = ColabRunConfig(
        session="sync-artifacts",
        decks_path=decks,
        backup_dir=backup_dir,
        run_id="run-art",
        poll_interval_s=0,
        sync_interval_s=0,
    )
    remote_dir = "/content/runs/colab/run-art"
    sync_once(cfg, remote_run_dir=remote_dir, runner=runner)

    downloaded = [(call.cmd[7], call.cmd[8]) for call in runner.calls if call.cmd[4] == "download"]
    downloaded_remotes = [remote for remote, _ in downloaded]
    assert f"{remote_dir}/games/eval-iter-0100.jsonl" in downloaded_remotes
    assert f"{remote_dir}/games/eval-iter-0075.jsonl" in downloaded_remotes
    assert f"{remote_dir}/forensics/iter-0100.json" in downloaded_remotes
    assert f"{remote_dir}/forensics/summary.md" in downloaded_remotes
    assert f"{remote_dir}/games/eval-iter-0050.jsonl" not in downloaded_remotes
    assert f"{remote_dir}/forensics/iter-0050.json" not in downloaded_remotes
    assert f"{remote_dir}/games/eval-iter-0100.jsonl.partial" not in downloaded_remotes
    assert (
        f"{remote_dir}/games/eval-iter-0100.jsonl",
        str(backup_dir / "games" / "eval-iter-0100.jsonl"),
    ) in downloaded
    assert (f"{remote_dir}/forensics/iter-0100.json", str(backup_dir / "forensics" / "iter-0100.json")) in downloaded

    # Once downloaded files exist locally with matching size, a follow-up sync skips them.
    (backup_dir / "games" / "eval-iter-0075.jsonl").write_bytes(b"g" * 256)
    (backup_dir / "games" / "eval-iter-0100.jsonl").write_bytes(b"g" * 512)
    (backup_dir / "forensics" / "iter-0100.json").write_bytes(b"f" * 200)
    (backup_dir / "forensics" / "summary.md").write_bytes(b"m" * 80)

    second_runner = _RecordingRunner(remote_artifacts=remote_artifacts)
    sync_once(cfg, remote_run_dir=remote_dir, runner=second_runner)
    second_remotes = [call.cmd[7] for call in second_runner.calls if call.cmd[4] == "download"]
    assert not any("/games/" in path or "/forensics/" in path for path in second_remotes)

    # Fresh backup_dir without games/ or forensics/ has parent directories created before download.
    fresh_backup = tmp_path / "fresh-backup"
    fresh_cfg = ColabRunConfig(
        session="sync-fresh",
        decks_path=decks,
        backup_dir=fresh_backup,
        run_id="run-art",
        poll_interval_s=0,
        sync_interval_s=0,
    )
    fresh_runner = _RecordingRunner(
        remote_artifacts=(("games/eval-iter-0100.jsonl", 512), ("forensics/iter-0100.json", 200))
    )
    sync_once(fresh_cfg, remote_run_dir=remote_dir, runner=fresh_runner)
    assert (fresh_backup / "games").is_dir()
    assert (fresh_backup / "forensics").is_dir()


def test_stall_tracker_ignores_empty_and_failed_polls_until_limit(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    cfg = ColabRunConfig(
        session="empty-poll-test",
        decks_path=decks,
        backup_dir=tmp_path / "backup",
        run_id="r-empty",
        poll_interval_s=0,
        sync_interval_s=0,
        stall_timeout_s=50,
        max_stall_restarts=2,
        max_consecutive_poll_failures=3,
    )
    now = [0.0]

    def clock() -> float:
        now[0] += 100.0
        return now[0]

    runner = _RecordingRunner()
    tracker = _StallTracker(last_lines=None, last_progress=0.0, eval_every=40)

    # Establish healthy progress at LINES=5.
    assert (
        tracker.observe("ALIVE=True LINES=5\n", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) is None
    )
    assert tracker.last_lines == 5

    # Two empty/garbage polls advance clock well past stall_timeout_s=50 without falsely restarting!
    assert tracker.observe("", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) is None
    assert (
        tracker.observe("ssh: transient error\n", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) is None
    )
    assert tracker.restarts == 0
    assert tracker.consecutive_poll_failures == 2
    assert runner.calls == []

    # A healthy poll resets consecutive_poll_failures back to 0.
    assert (
        tracker.observe("ALIVE=True LINES=6\n", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) is None
    )
    assert tracker.consecutive_poll_failures == 0
    assert tracker.last_lines == 6

    # Reaching max_consecutive_poll_failures=3 exits with code 1 (and still never triggers stall restart).
    assert tracker.observe("", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) is None
    assert tracker.observe("", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) is None
    assert tracker.observe("", cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=clock) == 1
    assert tracker.restarts == 0


def test_zombie_detection_via_proc_status_and_remote_poll_code() -> None:
    assert DEFAULT_POLL_INTERVAL_S == 120
    assert is_proc_status_alive("Name:\tpython\nState:\tR (running)\nPid:\t42\n") is True
    assert is_proc_status_alive("Name:\tpython\nState:\tS (sleeping)\nPid:\t42\n") is True
    assert is_proc_status_alive("Name:\tpython\nState:\tZ (zombie)\nPid:\t42\n") is False
    assert is_proc_status_alive("Name:\tpython\nState: Z (zombie)\nPid:\t42\n") is False
    assert is_proc_status_alive("Name:\tpython\nState:\tX (dead)\nPid:\t42\n") is False
    assert is_proc_status_alive("") is False

    poll_code = remote_poll_code("/content/runs/colab/r1")
    ast.parse(poll_code)
    assert "/proc/{pid}/status" in poll_code
    assert "State:\\tZ" in poll_code
    assert "State: Z" in poll_code
    assert '["ps",' not in poll_code


def _build_tar_gz_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for rel_name, payload in files.items():
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_gzip_ssh_tar_sync_extracts_artifacts_and_falls_back_on_error(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    backup_dir = tmp_path / "backup-tar"
    tar_bytes = _build_tar_gz_bytes(
        {
            "metrics.jsonl": b'{"update": 1}\n',
            "config.json": b'{"run_id": "tar-test"}\n',
            "job.log": b"training ok\n",
        }
    )
    runner = _RecordingRunner(tar_response=CommandResult(0, stdout_bytes=tar_bytes))
    cfg = ColabRunConfig(
        session="tar-sess",
        decks_path=decks,
        backup_dir=backup_dir,
        run_id="tar-test",
        poll_interval_s=0,
        sync_interval_s=0,
        tar_sync=True,
    )
    sync_once(cfg, remote_run_dir="/content/runs/colab/tar-test", runner=runner, full=False)
    assert (backup_dir / "metrics.jsonl").read_text(encoding="utf-8") == '{"update": 1}\n'
    assert (backup_dir / "job.log").read_text(encoding="utf-8") == "training ok\n"
    ssh_cmds = [call.cmd[-1] for call in runner.calls if call.cmd[4] == "ssh"]
    assert len(ssh_cmds) == 1
    assert "--exclude='checkpoints/weights-u*.pt'" in ssh_cmds[0]
    assert [call for call in runner.calls if call.cmd[4] == "download"] == []

    # Final full=True sync includes checkpoints.
    full_runner = _RecordingRunner(tar_response=CommandResult(0, stdout_bytes=tar_bytes))
    sync_once(cfg, remote_run_dir="/content/runs/colab/tar-test", runner=full_runner, full=True)
    full_ssh = [call.cmd[-1] for call in full_runner.calls if call.cmd[4] == "ssh"]
    assert "--exclude='checkpoints/weights-u*.pt'" not in full_ssh[0]

    # SSH error falls back cleanly to colab download.
    fallback_runner = _RecordingRunner(tar_response=subprocess.TimeoutExpired(cmd=("colab", "ssh"), timeout=60.0))
    sync_once(cfg, remote_run_dir="/content/runs/colab/tar-test", runner=fallback_runner, full=True)
    assert any(call.cmd[4] == "download" for call in fallback_runner.calls)

    # Dry-run plan reflects --tar-sync.
    plan = format_dry_run_plan(cfg)
    assert "tar --warning=no-file-changed" in plan


def test_chunked_download_verifies_sha256_retries_and_skips_unchanged(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    payload = b"resume-state-bytes-" * 10
    expected_sha = hashlib.sha256(payload).hexdigest()
    chunks = {"part-0000": payload[:80], "part-0001": payload[80:]}
    failed_once = [False]
    downloads: list[str] = []

    def fake_runner(
        args: Sequence[str],
        *,
        check: bool = True,
        input_text: str | None = None,
        input_bytes: bytes | None = None,
        capture_bytes: bool = False,
        timeout: float | None = None,
    ) -> CommandResult:
        _ = (check, input_bytes, capture_bytes, timeout)
        sub = args[4]
        if sub == "exec" and input_text and "CHUNKED_SHA" in input_text:
            return CommandResult(0, f"CHUNKED_SHA={expected_sha} CHUNKED_PARTS=part-0000,part-0001\n")
        if sub == "exec" and input_text and "rmtree" in input_text:
            return CommandResult(0, "")
        if sub == "download":
            part_name = args[7].rsplit("/", 1)[-1]
            downloads.append(part_name)
            if part_name == "part-0001" and not failed_once[0]:
                failed_once[0] = True
                return CommandResult(1, "")
            Path(args[8]).write_bytes(chunks[part_name])
            return CommandResult(0, "")
        return CommandResult(0, "")

    cfg = ColabRunConfig(
        session="chunk-dl",
        decks_path=decks,
        backup_dir=tmp_path / "backup",
        run_id="r-chunk",
        download_chunk_bytes=80,
    )
    dst = tmp_path / "backup" / "checkpoints" / "resume-state.pt"
    assert download_file_chunked(cfg, remote_path="/content/r/resume-state.pt", local_path=dst, runner=fake_runner)
    assert dst.read_bytes() == payload
    assert downloads == ["part-0000", "part-0001", "part-0001"]

    # Second call with identical local sha256 skips all chunk downloads.
    downloads.clear()
    assert download_file_chunked(cfg, remote_path="/content/r/resume-state.pt", local_path=dst, runner=fake_runner)
    assert downloads == []


def test_stall_tracker_restarts_immediately_when_rss_exceeds_limit(tmp_path: Path) -> None:
    decks = _make_decks(tmp_path)
    cfg = ColabRunConfig(
        session="rss-guard",
        decks_path=decks,
        backup_dir=tmp_path / "backup",
        run_id="r-rss",
        poll_interval_s=0,
        sync_interval_s=0,
        stall_timeout_s=3600,
        max_stall_restarts=2,
        max_rss_gb=40.0,
    )
    runner = _RecordingRunner()
    tracker = _StallTracker(last_lines=None, last_progress=0.0, eval_every=100)
    assert "RSS_MB=" in remote_poll_code("/content/runs/colab/r-rss")
    # Below limit: healthy progress, no restart.
    ok_poll = "ALIVE=True PID=42 RSS_MB=12000 LINES=5\n"
    assert tracker.observe(ok_poll, cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=lambda: 1.0) is None
    assert tracker.restarts == 0
    # At/above 40 GiB (40960 MiB): triggers restart even when LINES increased.
    oom_poll = "ALIVE=True PID=42 RSS_MB=42000 LINES=6\n"
    assert tracker.observe(oom_poll, cfg=cfg, remote_run_dir_path="/r", runner=runner, clock=lambda: 2.0) is None
    assert tracker.restarts == 1
    assert any(c.cmd[4] == "exec" and c.input_text and "--seed 1001" in c.input_text for c in runner.calls)

"""Remote bootstrap, detached launch, and transfer helpers for `scripts/colab_run.py`.

Defines the Colab launcher configuration and command protocols (`ColabRunConfig`,
`CommandResult`, `CommandRunner`), remote bootstrap/launch/poll code generation with
`/proc/{pid}/status` zombie and process-tree RSS reporting (`is_proc_status_alive`),
gzipped SSH stdin and chunked SHA-256 uploads, fast gzipped SSH tar sync
(`sync_tar_ssh`), chunked SHA-256 verified downloads (`download_file_chunked`),
incremental checkpoint/games/forensics downloads, and dry-run plan formatting.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import logging
import shlex
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal, Protocol

from _colab_download import download_file_chunked as _download_file_chunked_impl

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = (
    "CHECKPOINT_SUFFIXES",
    "COLAB_CMD",
    "DEFAULT_DOWNLOAD_CHUNK_BYTES",
    "DEFAULT_EVAL_STALL_TIMEOUT_S",
    "DEFAULT_EXPERIMENT",
    "DEFAULT_GZIP_UPLOAD_THRESHOLD_BYTES",
    "DEFAULT_MAX_CONSECUTIVE_POLL_FAILURES",
    "DEFAULT_MAX_RSS_GB",
    "DEFAULT_MAX_STALL_RESTARTS",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_REPO_URL",
    "DEFAULT_STALL_TIMEOUT_S",
    "DEFAULT_SYNC_INTERVAL_S",
    "DEFAULT_UPLOAD_CHUNK_BYTES",
    "GPU_CHOICES",
    "HIGH_MEM_SUPPORTED_GPUS",
    "REMOTE_DECKS_PATH",
    "REMOTE_EXEC_TIMEOUT_S",
    "REMOTE_EXIT_FILE",
    "REMOTE_LOG_FILE",
    "REMOTE_PID_FILE",
    "REMOTE_REPO_DIR",
    "REMOTE_RUNS_DIR",
    "RESUME_FILENAME",
    "SYNC_ARTIFACT_SUFFIXES",
    "TRANSFER_TIMEOUT_S",
    "ColabRunConfig",
    "CommandResult",
    "CommandRunner",
    "GpuKind",
    "build_preflight_args",
    "build_remote_script",
    "build_train_args",
    "download_file_chunked",
    "extract_int_flag",
    "format_dry_run_plan",
    "incremental_artifact_targets",
    "incremental_snapshot_targets",
    "is_checkpoint_artifact",
    "is_checkpoint_artifact_name",
    "is_proc_status_alive",
    "is_sync_artifact",
    "list_remote_artifacts",
    "planned_commands",
    "prepare_resume_dirs_command",
    "provision_command",
    "remote_launch_code",
    "remote_poll_code",
    "remote_run_dir",
    "resume_uploads",
    "shift_seed_args",
    "sync_metrics_only",
    "sync_once",
    "sync_tar_ssh",
    "sync_targets",
    "upload_file",
    "upload_resume_files",
)

GpuKind = Literal["T4", "L4", "G4", "A100", "H100"]

GPU_CHOICES: tuple[GpuKind, ...] = ("T4", "L4", "G4", "A100", "H100")
# Colab's /tun/m/assign rejects shape=hm with HTTP 400 on A100, G4, and H100.
HIGH_MEM_SUPPORTED_GPUS: frozenset[GpuKind] = frozenset({"T4", "L4"})
DEFAULT_REPO_URL = "https://github.com/RyanSaxe/jace.git"
DEFAULT_EXPERIMENT = "colab"
DEFAULT_POLL_INTERVAL_S = 120
DEFAULT_SYNC_INTERVAL_S = 900
DEFAULT_STALL_TIMEOUT_S = 180
DEFAULT_EVAL_STALL_TIMEOUT_S = 1800
DEFAULT_MAX_STALL_RESTARTS = 20
DEFAULT_MAX_CONSECUTIVE_POLL_FAILURES = 10
DEFAULT_MAX_RSS_GB = 0.0
DEFAULT_UPLOAD_CHUNK_BYTES = 48 * 1024 * 1024
DEFAULT_DOWNLOAD_CHUNK_BYTES = 256 * 1024 * 1024
DEFAULT_GZIP_UPLOAD_THRESHOLD_BYTES = 8 * 1024 * 1024

COLAB_CMD: tuple[str, ...] = ("uvx", "--from", "google-colab-cli", "colab")
REMOTE_DECKS_PATH = "/content/decks.pt"
REMOTE_REPO_DIR = "/content/jace"
REMOTE_RUNS_DIR = "/content/runs"
REMOTE_PID_FILE = "/content/train.pid"
REMOTE_EXIT_FILE = "/content/train.exit"
REMOTE_LOG_FILE = "/content/train.log"
RESUME_FILENAME = "resume-state.pt"
CHECKPOINT_SUFFIXES: tuple[str, ...] = (".safetensors", ".policy.json")
SYNC_ARTIFACT_SUFFIXES: dict[str, tuple[str, ...]] = {
    "games": (".jsonl",),
    "forensics": (".json", ".jsonl", ".md"),
}
REMOTE_EXEC_TIMEOUT_S = 45
TRANSFER_TIMEOUT_S = 600.0

_LOGGER = logging.getLogger(__name__)
_KILL_REMOTE_TRAIN = (
    "if [ -f /content/train.pid ]; then "
    'OLD=$(cat /content/train.pid); pkill -9 -P "$OLD" 2>/dev/null || true; kill -9 "$OLD" 2>/dev/null || true; '
    "fi; pkill -9 -f '/content/jace/.venv/bin/python -m jace\\.train\\.full_data' || true"
)


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stdout_bytes: bytes = b""


class CommandRunner(Protocol):
    def __call__(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        input_text: str | None = None,
        input_bytes: bytes | None = None,
        capture_bytes: bool = False,
        timeout: float | None = None,
    ) -> CommandResult: ...


@dataclass(frozen=True, slots=True)
class ColabRunConfig:
    session: str
    decks_path: Path
    backup_dir: Path
    run_id: str
    gpu: GpuKind = "L4"
    high_mem: bool = False
    repo_url: str = DEFAULT_REPO_URL
    branch: str = "main"
    resume_from: Path | None = None
    experiment: str = DEFAULT_EXPERIMENT
    poll_interval_s: int = DEFAULT_POLL_INTERVAL_S
    sync_interval_s: int = DEFAULT_SYNC_INTERVAL_S
    stall_timeout_s: int = DEFAULT_STALL_TIMEOUT_S
    eval_stall_timeout_s: int = DEFAULT_EVAL_STALL_TIMEOUT_S
    max_stall_restarts: int = DEFAULT_MAX_STALL_RESTARTS
    max_consecutive_poll_failures: int = DEFAULT_MAX_CONSECUTIVE_POLL_FAILURES
    max_rss_gb: float = DEFAULT_MAX_RSS_GB
    upload_chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES
    download_chunk_bytes: int = DEFAULT_DOWNLOAD_CHUNK_BYTES
    gzip_upload_threshold_bytes: int = DEFAULT_GZIP_UPLOAD_THRESHOLD_BYTES
    reuse_session: bool = False
    keep_vm: bool = False
    dry_run: bool = False
    preflight_first: bool = False
    tar_sync: bool = False
    extra_args: tuple[str, ...] = ()


def remote_run_dir(cfg: ColabRunConfig) -> str:
    return f"{REMOTE_RUNS_DIR}/{cfg.experiment}/{cfg.run_id}"


def provision_command(cfg: ColabRunConfig) -> tuple[str, ...]:
    if cfg.high_mem and cfg.gpu not in HIGH_MEM_SUPPORTED_GPUS:
        _LOGGER.warning(
            "omitting --high-mem for GPU %s (Colab rejects shape=hm with HTTP 400 on A100/G4/H100)",
            cfg.gpu,
        )
        return (*COLAB_CMD, "new", "-s", cfg.session, "--gpu", cfg.gpu)
    extra = ("--high-mem",) if cfg.high_mem else ()
    return (*COLAB_CMD, "new", "-s", cfg.session, "--gpu", cfg.gpu, *extra)


def is_checkpoint_artifact_name(name: str) -> bool:
    if name == RESUME_FILENAME:
        return False
    is_weight_snapshot = name.startswith("weights-u") and name.endswith(".pt")
    return name.endswith(CHECKPOINT_SUFFIXES) or is_weight_snapshot


def is_checkpoint_artifact(path: Path) -> bool:
    return path.is_file() and is_checkpoint_artifact_name(path.name)


def resume_uploads(resume_from: Path, *, remote_run_dir_path: str) -> list[tuple[Path, str]]:
    uploads: list[tuple[Path, str]] = [
        (candidate, f"{remote_run_dir_path}/{filename}")
        for filename in ("config.json", "metrics.jsonl")
        if (candidate := resume_from / filename).is_file()
    ]
    checkpoints_dir = resume_from / "checkpoints"
    uploads.append((checkpoints_dir / RESUME_FILENAME, f"{remote_run_dir_path}/checkpoints/{RESUME_FILENAME}"))
    uploads.extend(
        (path, f"{remote_run_dir_path}/checkpoints/{path.name}")
        for path in sorted(checkpoints_dir.iterdir())
        if is_checkpoint_artifact(path)
    )
    return uploads


def prepare_resume_dirs_command(session: str, *, remote_run_dir_path: str) -> tuple[str, ...]:
    dirs = (
        f"{remote_run_dir_path}/checkpoints",
        f"{remote_run_dir_path}/games",
        f"{remote_run_dir_path}/forensics",
    )
    return (*COLAB_CMD, "ssh", "-s", session, "--", "mkdir", "-p", *dirs)


def sync_targets(backup_dir: Path, *, remote_run_dir_path: str) -> tuple[tuple[str, Path], ...]:
    return (
        (f"{remote_run_dir_path}/metrics.jsonl", backup_dir / "metrics.jsonl"),
        (f"{remote_run_dir_path}/config.json", backup_dir / "config.json"),
        (f"{remote_run_dir_path}/checkpoints/{RESUME_FILENAME}", backup_dir / "checkpoints" / RESUME_FILENAME),
    )


def extract_int_flag(extra_args: Sequence[str], *, flag: str, default: int) -> int:
    prefix = f"{flag}="
    for idx, arg in enumerate(extra_args):
        if arg == flag and idx + 1 < len(extra_args) and extra_args[idx + 1].lstrip("-").isdigit():
            return int(extra_args[idx + 1])
        if arg.startswith(prefix):
            raw = arg.removeprefix(prefix)
            if raw.lstrip("-").isdigit():
                return int(raw)
    return default


def shift_seed_args(extra_args: Sequence[str], *, seed_offset: int) -> list[str]:
    base_seed = extract_int_flag(extra_args, flag="--seed", default=1)
    filtered: list[str] = []
    skip_next = False
    for idx, arg in enumerate(extra_args):
        if skip_next:
            skip_next = False
            continue
        if arg == "--seed" and idx + 1 < len(extra_args):
            skip_next = True
        elif not arg.startswith("--seed="):
            filtered.append(arg)
    return [*filtered, "--seed", str(base_seed + seed_offset)]


def build_train_args(cfg: ColabRunConfig, *, force_resume: bool = False, seed_offset: int = 0) -> list[str]:
    train_args = [
        *("uv", "run", "python", "-m", "jace.train.full_data"),
        *("--runs-dir", REMOTE_RUNS_DIR, "--experiment", cfg.experiment),
        *("--run-id", cfg.run_id, "--decks-path", REMOTE_DECKS_PATH),
    ]
    if (cfg.resume_from is not None or force_resume) and "--resume" not in cfg.extra_args:
        train_args.append("--resume")
    if seed_offset == 0:
        train_args.extend(cfg.extra_args)
    else:
        train_args.extend(shift_seed_args(cfg.extra_args, seed_offset=seed_offset))
    return train_args


def build_preflight_args(cfg: ColabRunConfig) -> list[str]:
    args = [arg for arg in build_train_args(cfg, force_resume=False) if arg != "--resume"]
    if "--preflight" not in args:
        args.append("--preflight")
    return args


def build_remote_script(cfg: ColabRunConfig) -> str:
    branch_q = shlex.quote(cfg.branch)
    repo_q = shlex.quote(REMOTE_REPO_DIR)
    clone_cmd = f"  git clone --branch {branch_q} --single-branch {shlex.quote(cfg.repo_url)} {repo_q}"
    repo_sync_cmd = (
        f"if [ ! -d {repo_q}/.git ]; then\n{clone_cmd}\nelse\n"
        f"  git -C {repo_q} fetch origin {branch_q} && git -C {repo_q} checkout -B {branch_q} FETCH_HEAD\nfi"
    )
    preflight_lines = [shlex.join(build_preflight_args(cfg))] if cfg.preflight_first else []
    lines = [
        "set -euo pipefail",
        'export PATH="$HOME/.local/bin:$PATH"',
        'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
        "if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi",
        repo_sync_cmd,
        *([_KILL_REMOTE_TRAIN, "sleep 2"] if cfg.reuse_session else []),
        f"cd {repo_q}",
        "uv sync --frozen",
        *preflight_lines,
    ]
    return "\n".join(lines) + "\n"


def remote_launch_code(
    cfg: ColabRunConfig,
    *,
    force_resume: bool = False,
    seed_offset: int = 0,
    append_log: bool = False,
    kill_existing: bool = False,
) -> str:
    train_args = build_train_args(cfg, force_resume=force_resume, seed_offset=seed_offset)
    inner_cmd = f"{shlex.join(train_args)}; rc=$?; echo $rc > {REMOTE_EXIT_FILE}; exit $rc"
    log_mode = "ab" if append_log else "wb"
    tag = "RESTARTED" if kill_existing else "LAUNCHED"
    kill_block = (
        f"subprocess.run(['bash', '-c', {_KILL_REMOTE_TRAIN!r}], check=False)\ntime.sleep(2)\n" if kill_existing else ""
    )
    return (
        "import os, pathlib, subprocess, time\n"
        f"{kill_block}"
        f"pathlib.Path({REMOTE_EXIT_FILE!r}).unlink(missing_ok=True)\n"
        "env = os.environ.copy()\n"
        'env["PATH"] = f"{os.path.expanduser(\'~\')}/.local/bin:" + env.get("PATH", "")\n'
        'env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"\n'
        f"with pathlib.Path({REMOTE_LOG_FILE!r}).open({log_mode!r}) as log_fh:\n"
        "    proc = subprocess.Popen(\n"
        f"        ['bash', '-c', {inner_cmd!r}],\n"
        f"        cwd={REMOTE_REPO_DIR!r},\n"
        "        env=env,\n"
        "        stdin=subprocess.DEVNULL,\n"
        "        stdout=log_fh,\n"
        "        stderr=subprocess.STDOUT,\n"
        "        start_new_session=True,\n"
        "        close_fds=True,\n"
        "    )\n"
        f"pathlib.Path({REMOTE_PID_FILE!r}).write_text(f'{{proc.pid}}\\n')\n"
        "time.sleep(2)\n"
        "rc = proc.poll()\n"
        "if rc is not None:\n"
        f"    tail = pathlib.Path({REMOTE_LOG_FILE!r}).read_text(errors='ignore')[-1500:]\n"
        "    raise RuntimeError(f'remote training exited immediately (rc={rc}):\\n{tail}')\n"
        f"print(f'{tag} pid={{proc.pid}}')\n"
    )


def is_proc_status_alive(status_text: str) -> bool:
    for line in status_text.splitlines():
        if line.startswith("State:"):
            state = line.removeprefix("State:").strip()
            return bool(state) and state[0] not in {"Z", "X"}
    return False


def remote_poll_code(remote_run_dir_path: str) -> str:
    metrics_path = f"{remote_run_dir_path}/metrics.jsonl"
    checkpoints_path = f"{remote_run_dir_path}/checkpoints"
    return (
        "import json, pathlib, subprocess\n"
        f"pid_file, exit_file = pathlib.Path({REMOTE_PID_FILE!r}), pathlib.Path({REMOTE_EXIT_FILE!r})\n"
        "pid = int(pid_file.read_text().strip()) if pid_file.exists() else -1\n"
        "alive, rss_kb = False, 0\n"
        "if pid > 0:\n"
        "    st = pathlib.Path(f'/proc/{pid}/status')\n"
        "    if st.exists():\n"
        "        txt = st.read_text(errors='replace')\n"
        "        alive = ('State:\\tZ' not in txt) and ('State: Z' not in txt) and ('State:\\tX' not in txt)\n"
        "        for ln in txt.splitlines():\n"
        "            if ln.startswith('VmRSS:'):\n"
        "                parts = ln.split()\n"
        "                rss_kb += int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0\n"
        "        for pdir in pathlib.Path('/proc').iterdir():\n"
        "            if pdir.name.isdigit() and int(pdir.name) != pid:\n"
        "                try:\n"
        "                    ct = (pdir / 'status').read_text(errors='replace')\n"
        "                except OSError:\n"
        "                    continue\n"
        "                if f'PPid:\\t{pid}\\n' in ct:\n"
        "                    for ln in ct.splitlines():\n"
        "                        if ln.startswith('VmRSS:'):\n"
        "                            parts = ln.split()\n"
        "                            rss_kb += int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0\n"
        "exit_code = exit_file.read_text().strip() if exit_file.exists() else ''\n"
        "try:\n"
        '    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",'
        ' "--format=csv,noheader"]).decode().strip()\n'
        "except Exception:\n"
        '    gpu = "unavailable"\n'
        f"mp = pathlib.Path({metrics_path!r})\n"
        "lines = mp.read_text().splitlines() if mp.exists() and mp.stat().st_size else []\n"
        'last = lines[-1][:140] if lines else ""\n'
        'lu, lk = "none", "none"\n'
        "if lines:\n"
        "    try:\n"
        "        rec = json.loads(lines[-1])\n"
        '        lu, lk = str(rec.get("update", "none")), str(rec.get("kind", "none"))\n'
        "    except Exception:\n"
        "        pass\n"
        f"cp = pathlib.Path({checkpoints_path!r})\n"
        'snaps = ",".join(sorted(p.name for p in cp.glob("weights-u*.pt") if p.is_file())) if cp.is_dir() else ""\n'
        'print(f"ALIVE={alive} EXIT={exit_code} PID={pid} RSS_MB={rss_kb // 1024} LINES={len(lines)} '
        'LAST_UPDATE={lu} LAST_KIND={lk} SNAPSHOTS={snaps} GPU=[{gpu}] LAST={last}")\n'
        f"lp = pathlib.Path({REMOTE_LOG_FILE!r})\n"
        'if not alive and lp.exists(): print("LOG_TAIL:\\n" + lp.read_text(errors="ignore")[-1500:])\n'
    )


_UPLOAD_KEEPALIVE_EVERY = 5


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _remote_file_matches_sha(
    cfg: ColabRunConfig,
    *,
    remote_path: str,
    expected_sha: str,
    runner: CommandRunner,
) -> bool:
    check_code = (
        "import hashlib, pathlib\n"
        f"p = pathlib.Path({remote_path!r})\n"
        "if p.is_file():\n"
        "    h = hashlib.sha256()\n"
        "    with p.open('rb') as fh:\n"
        "        for chunk in iter(lambda: fh.read(1048576), b''):\n"
        "            h.update(chunk)\n"
        f"    print('SHA_MATCH' if h.hexdigest() == {expected_sha!r} else 'SHA_MISMATCH')\n"
        "else:\n"
        "    print('SHA_MISSING')\n"
    )
    try:
        result = runner(
            (*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", str(REMOTE_EXEC_TIMEOUT_S)),
            check=False,
            input_text=check_code,
            timeout=90.0,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0 and "SHA_MATCH" in result.stdout.split()


def _gzip_ssh_command(session: str, *, remote_path: str, expected_sha: str) -> tuple[str, ...]:
    remote_q = shlex.quote(remote_path)
    parent_q = shlex.quote(str(PurePosixPath(remote_path).parent))
    tmp_q = shlex.quote(f"{remote_path}.tmp")
    remote_cmd = (
        f"set -euo pipefail; mkdir -p {parent_q}; trap 'rm -f {tmp_q}' EXIT; "
        f"gunzip -c > {tmp_q}; actual=$(sha256sum {tmp_q} | awk '{{print $1}}'); "
        f'test "$actual" = {shlex.quote(expected_sha)}; mv -f {tmp_q} {remote_q}'
    )
    return (*COLAB_CMD, "ssh", "-s", session, "--", "bash", "-c", remote_cmd)


def _upload_gzip_ssh(
    cfg: ColabRunConfig,
    *,
    local_path: Path,
    remote_path: str,
    payload: bytes,
    expected_sha: str,
    runner: CommandRunner,
) -> None:
    compressed = gzip.compress(payload, compresslevel=6)
    _LOGGER.info(
        "streaming %s over gzip SSH (%d -> %d bytes) to %s",
        local_path.name,
        len(payload),
        len(compressed),
        remote_path,
    )
    cmd = _gzip_ssh_command(cfg.session, remote_path=remote_path, expected_sha=expected_sha)
    runner(cmd, check=True, input_bytes=compressed, timeout=TRANSFER_TIMEOUT_S)


def _upload_chunked(
    cfg: ColabRunConfig,
    *,
    payload: bytes,
    remote_path: str,
    runner: CommandRunner,
) -> None:
    expected_sha = hashlib.sha256(payload).hexdigest()
    remote_parts_dir = f"{remote_path}.parts"
    runner((*COLAB_CMD, "ssh", "-s", cfg.session, "--", "mkdir", "-p", remote_parts_dir), check=True, timeout=60.0)
    with tempfile.TemporaryDirectory(prefix="jace-colab-chunk-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        chunk_size = cfg.upload_chunk_bytes
        for idx, offset in enumerate(range(0, len(payload), chunk_size)):
            if idx > 0 and idx % _UPLOAD_KEEPALIVE_EVERY == 0:
                runner(
                    (*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", "30"),
                    check=False,
                    input_text="print('upload-keepalive')\n",
                    timeout=60.0,
                )
            part_path = tmp_root / f"part-{idx:04d}"
            part_path.write_bytes(payload[offset : offset + chunk_size])
            runner(
                (*COLAB_CMD, "upload", "-s", cfg.session, str(part_path), f"{remote_parts_dir}/{part_path.name}"),
                check=True,
                timeout=TRANSFER_TIMEOUT_S,
            )
            part_path.unlink()

    reassemble = (
        f"set -euo pipefail; cat {shlex.quote(remote_parts_dir)}/part-* > {shlex.quote(remote_path)}; "
        f"rm -rf {shlex.quote(remote_parts_dir)}; "
        f"actual=$(sha256sum {shlex.quote(remote_path)} | awk '{{print $1}}'); "
        f'test "$actual" = {shlex.quote(expected_sha)}'
    )
    runner(
        (*COLAB_CMD, "ssh", "-s", cfg.session, "--", "bash", "-lc", reassemble),
        check=True,
        timeout=TRANSFER_TIMEOUT_S,
    )


def _upload_via_colab_api(
    cfg: ColabRunConfig,
    *,
    local_path: Path,
    remote_path: str,
    runner: CommandRunner,
) -> None:
    if local_path.stat().st_size <= cfg.upload_chunk_bytes:
        runner(
            (*COLAB_CMD, "upload", "-s", cfg.session, str(local_path), remote_path),
            check=True,
            timeout=TRANSFER_TIMEOUT_S,
        )
        return
    _upload_chunked(cfg, payload=local_path.read_bytes(), remote_path=remote_path, runner=runner)


def upload_file(
    cfg: ColabRunConfig,
    *,
    local_path: Path,
    remote_path: str,
    runner: CommandRunner,
    skip_if_unchanged: bool = False,
) -> bool:
    if skip_if_unchanged:
        expected_sha = _sha256_file(local_path)
        if _remote_file_matches_sha(cfg, remote_path=remote_path, expected_sha=expected_sha, runner=runner):
            _LOGGER.info("remote %s already matches local sha256; skipping upload", remote_path)
            return False

    if local_path.stat().st_size > cfg.gzip_upload_threshold_bytes:
        payload = local_path.read_bytes()
        expected_sha = hashlib.sha256(payload).hexdigest()
        try:
            _upload_gzip_ssh(
                cfg,
                local_path=local_path,
                remote_path=remote_path,
                payload=payload,
                expected_sha=expected_sha,
                runner=runner,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            _LOGGER.warning("gzip SSH upload failed for %s (%s); falling back to colab upload", remote_path, exc)
        else:
            return True

    _upload_via_colab_api(cfg, local_path=local_path, remote_path=remote_path, runner=runner)
    return True


def is_sync_artifact(subdir: str, name: str) -> bool:
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        return False
    suffixes = SYNC_ARTIFACT_SUFFIXES.get(subdir)
    return suffixes is not None and name.endswith(suffixes)


def _parse_artifact_line(line: str) -> tuple[str, int] | None:
    tag, sep1, rest = line.strip().partition("\t")
    rel_path, sep2, size_raw = rest.partition("\t")
    if tag != "ARTIFACT" or not sep1 or not sep2 or not size_raw.isdigit():
        return None
    subdir, sep, name = rel_path.partition("/")
    if not sep or not is_sync_artifact(subdir, name):
        return None
    return (f"{subdir}/{name}", int(size_raw))


def _parse_sync_meta_stdout(stdout: str) -> tuple[list[tuple[str, int]], int]:
    artifacts: list[tuple[str, int]] = []
    resume_size = 0
    for line in stdout.splitlines():
        if line.startswith("RESUME_SIZE\t"):
            raw = line.partition("\t")[2].strip()
            resume_size = int(raw) if raw.isdigit() else resume_size
        elif (item := _parse_artifact_line(line)) is not None:
            artifacts.append(item)
    return artifacts, resume_size


def _list_remote_sync_meta(
    cfg: ColabRunConfig,
    *,
    remote_run_dir_path: str,
    runner: CommandRunner,
) -> tuple[list[tuple[str, int]], int]:
    list_code = (
        "import pathlib\n"
        f"root = pathlib.Path({remote_run_dir_path!r})\n"
        "for sub in ('games', 'forensics'):\n"
        "    d = root / sub\n"
        "    if d.is_dir():\n"
        "        for p in sorted(d.iterdir()):\n"
        "            if p.is_file():\n"
        "                print(f'ARTIFACT\\t{sub}/{p.name}\\t{p.stat().st_size}')\n"
        f"rs = root / 'checkpoints' / {RESUME_FILENAME!r}\n"
        "if rs.is_file():\n"
        "    print(f'RESUME_SIZE\\t{rs.stat().st_size}')\n"
    )
    try:
        result = runner(
            (*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", str(REMOTE_EXEC_TIMEOUT_S)),
            check=False,
            input_text=list_code,
            timeout=90.0,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("remote artifact listing failed for %s: %s", remote_run_dir_path, exc)
        return [], 0
    return _parse_sync_meta_stdout(result.stdout) if result.returncode == 0 else ([], 0)


def list_remote_artifacts(
    cfg: ColabRunConfig,
    *,
    remote_run_dir_path: str,
    runner: CommandRunner,
) -> list[tuple[str, int]]:
    artifacts, _ = _list_remote_sync_meta(cfg, remote_run_dir_path=remote_run_dir_path, runner=runner)
    return artifacts


def incremental_artifact_targets(
    backup_dir: Path,
    *,
    remote_run_dir_path: str,
    remote_artifacts: Sequence[tuple[str, int]],
) -> list[tuple[str, Path]]:
    targets: list[tuple[str, Path]] = []
    for rel_path, remote_size in sorted(set(remote_artifacts)):
        subdir, sep, name = rel_path.partition("/")
        if not sep or not is_sync_artifact(subdir, name) or remote_size <= 0:
            continue
        local_path = backup_dir / subdir / name
        if local_path.is_file() and local_path.stat().st_size >= remote_size:
            continue
        targets.append((f"{remote_run_dir_path}/{subdir}/{name}", local_path))
    return targets


def incremental_snapshot_targets(
    backup_dir: Path,
    *,
    remote_run_dir_path: str,
    snapshot_names: Sequence[str] | set[str],
) -> list[tuple[str, Path]]:
    targets: list[tuple[str, Path]] = []
    for name in sorted(set(snapshot_names)):
        if not is_checkpoint_artifact_name(name):
            continue
        local_path = backup_dir / "checkpoints" / name
        if local_path.is_file():
            continue
        targets.append((f"{remote_run_dir_path}/checkpoints/{name}", local_path))
    return targets


def _tar_sync_command(session: str, *, remote_run_dir_path: str, full: bool) -> tuple[str, ...]:
    excludes = (
        "--exclude='*.tmp' --exclude='*.partial'"
        if full
        else "--exclude='*.tmp' --exclude='*.partial' "
        "--exclude='checkpoints/weights-u*.pt' --exclude='checkpoints/iter-*.safetensors'"
    )
    remote_q = shlex.quote(remote_run_dir_path)
    log_q = shlex.quote(REMOTE_LOG_FILE)
    remote_cmd = (
        f"mkdir -p {remote_q} && "
        f"cp -f {log_q} {remote_q}/job.log 2>/dev/null || true && "
        f"tar --warning=no-file-changed {excludes} -C {remote_q} -czf - ."
    )
    return (*COLAB_CMD, "ssh", "-s", session, "--", "bash", "-lc", remote_cmd)


def sync_tar_ssh(
    cfg: ColabRunConfig,
    *,
    remote_run_dir_path: str,
    runner: CommandRunner,
    full: bool = False,
) -> bool:
    cfg.backup_dir.mkdir(parents=True, exist_ok=True)
    cmd = _tar_sync_command(cfg.session, remote_run_dir_path=remote_run_dir_path, full=full)
    try:
        result = runner(cmd, check=False, capture_bytes=True, timeout=TRANSFER_TIMEOUT_S)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("gzip SSH tar sync failed for %s: %s", remote_run_dir_path, exc)
        return False
    if result.returncode not in {0, 1} or not result.stdout_bytes:
        _LOGGER.warning("gzip SSH tar sync returned exit=%d bytes=%d", result.returncode, len(result.stdout_bytes))
        return False
    try:
        with tarfile.open(fileobj=io.BytesIO(result.stdout_bytes), mode="r:gz") as archive:
            archive.extractall(path=cfg.backup_dir, filter="data")
    except (tarfile.TarError, OSError) as exc:
        _LOGGER.warning("failed to extract gzip SSH tar archive into %s: %s", cfg.backup_dir, exc)
        return False
    return True


def download_file_chunked(
    cfg: ColabRunConfig,
    *,
    remote_path: str,
    local_path: Path,
    runner: CommandRunner,
    retries: int = 3,
) -> bool:
    return _download_file_chunked_impl(
        cfg,
        remote_path=remote_path,
        local_path=local_path,
        colab_cmd=COLAB_CMD,
        exec_timeout_s=REMOTE_EXEC_TIMEOUT_S,
        transfer_timeout_s=TRANSFER_TIMEOUT_S,
        runner=runner,
        retries=retries,
    )


def _download_sync_target(
    cfg: ColabRunConfig,
    *,
    remote_path: str,
    local_path: Path,
    resume_size: int,
    runner: CommandRunner,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if remote_path.endswith(f"/{RESUME_FILENAME}") and resume_size > cfg.download_chunk_bytes:
        if not download_file_chunked(cfg, remote_path=remote_path, local_path=local_path, runner=runner):
            _LOGGER.warning("chunked resume download failed for %s", remote_path)
        return
    cmd = (*COLAB_CMD, "download", "-s", cfg.session, remote_path, str(local_path))
    try:
        result = runner(cmd, check=False, timeout=TRANSFER_TIMEOUT_S)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("sync failed for %s: %s", remote_path, exc)
        return
    if result.returncode != 0:
        _LOGGER.debug("sync skipped %s (exit %d)", remote_path, result.returncode)


def sync_once(
    cfg: ColabRunConfig,
    *,
    remote_run_dir: str,
    runner: CommandRunner,
    snapshot_names: Sequence[str] | set[str] = (),
    full: bool = False,
) -> None:
    (cfg.backup_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    if cfg.tar_sync and sync_tar_ssh(cfg, remote_run_dir_path=remote_run_dir, runner=runner, full=full):
        return
    remote_artifacts, resume_size = _list_remote_sync_meta(cfg, remote_run_dir_path=remote_run_dir, runner=runner)
    targets = [
        *sync_targets(cfg.backup_dir, remote_run_dir_path=remote_run_dir),
        *incremental_snapshot_targets(
            cfg.backup_dir,
            remote_run_dir_path=remote_run_dir,
            snapshot_names=snapshot_names,
        ),
        *incremental_artifact_targets(
            cfg.backup_dir,
            remote_run_dir_path=remote_run_dir,
            remote_artifacts=remote_artifacts,
        ),
    ]
    for remote_path, local_path in targets:
        _download_sync_target(
            cfg,
            remote_path=remote_path,
            local_path=local_path,
            resume_size=resume_size,
            runner=runner,
        )


def _resolve_resume_dir(cfg: ColabRunConfig) -> Path | None:
    if cfg.resume_from is None:
        return None
    backup_resume = cfg.backup_dir / "checkpoints" / RESUME_FILENAME
    source_resume = cfg.resume_from / "checkpoints" / RESUME_FILENAME
    if (
        cfg.backup_dir.resolve() != cfg.resume_from.resolve()
        and backup_resume.is_file()
        and source_resume.is_file()
        and backup_resume.stat().st_mtime > source_resume.stat().st_mtime
    ):
        _LOGGER.info("preferring newer backup resume-state.pt in %s over stale %s", cfg.backup_dir, cfg.resume_from)
        return cfg.backup_dir
    return cfg.resume_from


def upload_resume_files(
    cfg: ColabRunConfig,
    *,
    remote_run_dir_path: str,
    runner: CommandRunner,
    skip_if_unchanged: bool = False,
) -> None:
    resume_dir = _resolve_resume_dir(cfg)
    if resume_dir is None:
        return
    # Jupyter's Contents API requires parent folders to exist before PUT uploads.
    runner(prepare_resume_dirs_command(cfg.session, remote_run_dir_path=remote_run_dir_path), check=True, timeout=60.0)
    for local_path, remote_path in resume_uploads(resume_dir, remote_run_dir_path=remote_run_dir_path):
        upload_file(
            cfg,
            local_path=local_path,
            remote_path=remote_path,
            runner=runner,
            skip_if_unchanged=skip_if_unchanged,
        )


def sync_metrics_only(cfg: ColabRunConfig, *, remote_run_dir_path: str, runner: CommandRunner) -> None:
    cfg.backup_dir.mkdir(parents=True, exist_ok=True)
    cmd = (
        *COLAB_CMD,
        "download",
        "-s",
        cfg.session,
        f"{remote_run_dir_path}/metrics.jsonl",
        str(cfg.backup_dir / "metrics.jsonl"),
    )
    try:
        runner(cmd, check=False, timeout=TRANSFER_TIMEOUT_S)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("metrics sync before restart failed: %s", exc)


def _planned_upload_command(cfg: ColabRunConfig, *, local_path: Path, remote_path: str) -> tuple[str, ...]:
    if local_path.is_file() and local_path.stat().st_size > cfg.gzip_upload_threshold_bytes:
        return (*COLAB_CMD, "ssh", "-s", cfg.session, "--", "bash", "-c", f"gunzip -c > {shlex.quote(remote_path)}")
    return (*COLAB_CMD, "upload", "-s", cfg.session, str(local_path), remote_path)


def planned_commands(cfg: ColabRunConfig, *, remote_run_dir_path: str, remote_script: str) -> list[tuple[str, ...]]:
    commands: list[tuple[str, ...]] = []
    if not cfg.reuse_session:
        commands.append(provision_command(cfg))
    commands.append(_planned_upload_command(cfg, local_path=cfg.decks_path, remote_path=REMOTE_DECKS_PATH))
    if cfg.resume_from is not None:
        commands.append(prepare_resume_dirs_command(cfg.session, remote_run_dir_path=remote_run_dir_path))
        commands.extend(
            _planned_upload_command(cfg, local_path=local_path, remote_path=remote_path)
            for local_path, remote_path in resume_uploads(cfg.resume_from, remote_run_dir_path=remote_run_dir_path)
        )
    commands.append((*COLAB_CMD, "ssh", "-s", cfg.session, "--", "bash", "-lc", remote_script))
    commands.append((*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", str(REMOTE_EXEC_TIMEOUT_S)))
    commands.append((*COLAB_CMD, "exec", "-s", cfg.session, "--timeout", str(REMOTE_EXEC_TIMEOUT_S)))
    if cfg.tar_sync:
        commands.append(_tar_sync_command(cfg.session, remote_run_dir_path=remote_run_dir_path, full=True))
    else:
        commands.extend(
            (*COLAB_CMD, "download", "-s", cfg.session, remote_path, str(local_path))
            for remote_path, local_path in sync_targets(cfg.backup_dir, remote_run_dir_path=remote_run_dir_path)
        )
    if not cfg.keep_vm:
        commands.append((*COLAB_CMD, "stop", "-s", cfg.session))
        commands.append((*COLAB_CMD, "usage"))
    return commands


def format_dry_run_plan(cfg: ColabRunConfig) -> str:
    run_dir = remote_run_dir(cfg)
    remote_script = build_remote_script(cfg)
    launch_code = remote_launch_code(cfg)
    commands = planned_commands(cfg, remote_run_dir_path=run_dir, remote_script=remote_script)
    sections = [
        "Local commands:",
        *(f"  {shlex.join(cmd)}" for cmd in commands),
        "",
        "Remote script:",
        remote_script.rstrip("\n"),
        "",
        "Remote launch code:",
        launch_code.rstrip("\n"),
    ]
    return "\n".join(sections) + "\n"

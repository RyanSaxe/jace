"""Chunked SHA-256 verified downloads for large Google Colab run artifacts.

Splits multi-gigabyte remote files (such as `checkpoints/resume-state.pt`) into
fixed-size chunks on the Colab VM, skips unchanged local files by SHA-256,
downloads each chunk with retries, verifies the full reassembled digest, and
replaces the local file atomically so partial transfers never corrupt backups.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from _colab_remote import ColabRunConfig, CommandRunner

__all__ = ("download_file_chunked",)

_LOGGER = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _cleanup_remote_parts(
    cfg: ColabRunConfig,
    *,
    parts_dir: str,
    colab_cmd: tuple[str, ...],
    exec_timeout_s: int,
    runner: CommandRunner,
) -> None:
    code = f"import shutil\nshutil.rmtree({parts_dir!r}, ignore_errors=True)\n"
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        runner(
            (*colab_cmd, "exec", "-s", cfg.session, "--timeout", str(exec_timeout_s)),
            check=False,
            input_text=code,
            timeout=60.0,
        )


def _prepare_remote_chunks(
    cfg: ColabRunConfig,
    *,
    remote_path: str,
    parts_dir: str,
    colab_cmd: tuple[str, ...],
    exec_timeout_s: int,
    transfer_timeout_s: float,
    runner: CommandRunner,
) -> tuple[str, list[str]] | None:
    chunk_arg = str(cfg.download_chunk_bytes)
    prep_code = (
        "import hashlib, pathlib, shutil, subprocess\n"
        f"src = pathlib.Path({remote_path!r})\n"
        "if not src.is_file():\n"
        "    raise FileNotFoundError(str(src))\n"
        "h = hashlib.sha256()\n"
        "with src.open('rb') as fh:\n"
        "    for blk in iter(lambda: fh.read(1048576), b''):\n"
        "        h.update(blk)\n"
        f"pdir = pathlib.Path({parts_dir!r})\n"
        "shutil.rmtree(pdir, ignore_errors=True)\n"
        "pdir.mkdir(parents=True, exist_ok=True)\n"
        f"cmd = ['split', '-b', {chunk_arg!r}, '-d', '-a', '4', str(src), str(pdir / 'part-')]\n"
        "subprocess.run(cmd, check=True)\n"
        "parts = ','.join(sorted(p.name for p in pdir.iterdir() if p.is_file()))\n"
        "print(f'CHUNKED_SHA={h.hexdigest()} CHUNKED_PARTS={parts}')\n"
    )
    try:
        prep = runner(
            (*colab_cmd, "exec", "-s", cfg.session, "--timeout", str(exec_timeout_s)),
            check=False,
            input_text=prep_code,
            timeout=transfer_timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("chunked download prep failed for %s: %s", remote_path, exc)
        return None
    if prep.returncode != 0:
        return None
    tokens = prep.stdout.split()
    sha = next((t.removeprefix("CHUNKED_SHA=") for t in tokens if t.startswith("CHUNKED_SHA=")), "")
    parts_raw = next((t.removeprefix("CHUNKED_PARTS=") for t in tokens if t.startswith("CHUNKED_PARTS=")), "")
    parts = [p for p in parts_raw.split(",") if p]
    return (sha, parts) if sha and parts else None


def _download_part_with_retries(
    cfg: ColabRunConfig,
    *,
    remote_part: str,
    part_dst: Path,
    colab_cmd: tuple[str, ...],
    transfer_timeout_s: float,
    runner: CommandRunner,
    retries: int,
) -> bool:
    cmd = (*colab_cmd, "download", "-s", cfg.session, remote_part, str(part_dst))
    for _ in range(max(1, retries)):
        try:
            res = runner(cmd, check=False, timeout=transfer_timeout_s)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            continue
        if res.returncode == 0 and part_dst.is_file():
            return True
    _LOGGER.warning("chunked download failed on %s", remote_part)
    return False


def _assemble_and_verify_parts(local_parts: Sequence[Path], *, local_path: Path, expected_sha: str) -> bool:
    tmp_path = local_path.with_name(f".{local_path.name}.tmp")
    hasher = hashlib.sha256()
    with tmp_path.open("wb") as out_fh:
        for part_dst in local_parts:
            with part_dst.open("rb") as in_fh:
                while chunk := in_fh.read(1048576):
                    hasher.update(chunk)
                    out_fh.write(chunk)
    if hasher.hexdigest() != expected_sha:
        tmp_path.unlink(missing_ok=True)
        _LOGGER.warning("chunked download sha256 mismatch for %s", local_path)
        return False
    tmp_path.replace(local_path)
    return True


def download_file_chunked(
    cfg: ColabRunConfig,
    *,
    remote_path: str,
    local_path: Path,
    colab_cmd: tuple[str, ...],
    exec_timeout_s: int,
    transfer_timeout_s: float,
    runner: CommandRunner,
    retries: int = 3,
) -> bool:
    parts_dir = f"{remote_path}.dlparts"
    prepared = _prepare_remote_chunks(
        cfg,
        remote_path=remote_path,
        parts_dir=parts_dir,
        colab_cmd=colab_cmd,
        exec_timeout_s=exec_timeout_s,
        transfer_timeout_s=transfer_timeout_s,
        runner=runner,
    )
    if prepared is None:
        return False
    expected_sha, parts = prepared
    try:
        if local_path.is_file() and _sha256_file(local_path) == expected_sha:
            _LOGGER.info("local %s already matches remote sha256; skipping chunked download", local_path)
            return True
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="jace-colab-dl-") as tmp_dir:
            tmp_root = Path(tmp_dir)
            local_parts: list[Path] = []
            for part_name in parts:
                part_dst = tmp_root / part_name
                if not _download_part_with_retries(
                    cfg,
                    remote_part=f"{parts_dir}/{part_name}",
                    part_dst=part_dst,
                    colab_cmd=colab_cmd,
                    transfer_timeout_s=transfer_timeout_s,
                    runner=runner,
                    retries=retries,
                ):
                    return False
                local_parts.append(part_dst)
            return _assemble_and_verify_parts(local_parts, local_path=local_path, expected_sha=expected_sha)
    finally:
        _cleanup_remote_parts(
            cfg,
            parts_dir=parts_dir,
            colab_cmd=colab_cmd,
            exec_timeout_s=exec_timeout_s,
            runner=runner,
        )

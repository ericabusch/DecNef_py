"""External command-line tools (dcm2niix, ANTs, FSL, FreeSurfer, AFNI).

`run(cmd)` executes a command list and raises `ToolError` with the captured
output on failure. `require(name)` checks a tool is on PATH up front so a run
fails at start, not at volume 1. No conda activation, no shell strings.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

log = logging.getLogger(__name__)


class ToolError(RuntimeError):
    pass


def which(name: str) -> Optional[str]:
    return shutil.which(name)


def require(*names: str) -> dict[str, str]:
    """Resolve each tool on PATH; raise ToolError naming every missing one."""
    found, missing = {}, []
    for name in names:
        path = which(name)
        if path is None:
            missing.append(name)
        else:
            found[name] = path
    if missing:
        raise ToolError(f"required tool(s) not found on PATH: {', '.join(missing)}")
    return found


def run(cmd: Sequence[str], env: Optional[dict] = None, cwd: Optional[Path] = None, log_output: bool = False,
        timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """Run `cmd` (a list), capture stdout+stderr; raise ToolError on non-zero exit or after `timeout` s
    (the process is killed)."""
    cmd = [str(c) for c in cmd]
    log.debug("run: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd,
                                timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timed out after {timeout}s: {' '.join(cmd)}") from exc
    if log_output and result.stdout:
        log.info(result.stdout)
    if result.returncode != 0:
        raise ToolError(f"command failed ({result.returncode}): {' '.join(cmd)}\n{result.stdout}")
    return result


def env_with(**extra: str) -> dict:
    env = dict(os.environ)
    env.update({k: str(v) for k, v in extra.items()})
    return env


def scratch_root() -> Optional[str]:
    """/dev/shm (RAM, local) when available, else the system temp folder."""
    shm = Path("/dev/shm")
    return str(shm) if shm.is_dir() and os.access(shm, os.W_OK) else None


def place_files(files: Sequence[Path], out_dir: Path) -> list[Path]:
    """Copy `files` into `out_dir` (same names) and return the new paths. Each file is written under a
    temporary name and renamed into place, NIfTIs last, so a NIfTI in out_dir is always complete and its
    sidecar is already there."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(files, key=lambda f: (".nii" in f.name, f.name))
    placed = []
    for f in ordered:
        part = out_dir / f".{f.name}.part"
        shutil.copyfile(f, part)
        os.replace(part, out_dir / f.name)
        placed.append(out_dir / f.name)
    return sorted(placed)


def dcm2niix(args: Sequence[str], inputs: Sequence[str | Path], out_dir: Path,
             timeout: Optional[float] = None) -> list[Path]:
    """Run `dcm2niix <args> -o <scratch> <inputs>` and move every file it writes into `out_dir`; returns the
    moved paths (NIfTIs and sidecars), sorted. dcm2niix never writes to `out_dir` itself: before converting it
    checks its output folder with access(W_OK), which on the lab NAS (NFS v3, /SINLAB/...) answers "not
    writable" although writes succeed, and it then refuses ("Unable to write to output folder")."""
    with tempfile.TemporaryDirectory(prefix="dcm2niix_", dir=scratch_root()) as tmp:
        run(["dcm2niix", *args, "-o", tmp, *inputs], timeout=timeout)
        return place_files([f for f in Path(tmp).iterdir() if f.is_file()], out_dir)

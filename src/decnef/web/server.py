"""`decnef web`: a lightweight browser dashboard for the experimenter.

Monitor (data-quality panels chosen with checkboxes, event marks), Run (start/stop jobs), Settings (a form
generated from the config schema, validated by the pipeline's own code) and Log. Layout inspired by the
rt-cloud web interface (github.com/brainiak/rt-cloud); no code from it.

Design rule: the dashboard can never hurt a scan.
* Standard library only (http.server); runs in its own process. The process itself keeps the priority it
  was started with, so the jobs it launches run at that priority too (they inherit it); on Linux the
  threads that answer requests lower only their own priority (per-thread nice 10). See `_lower_thread_priority`.
* It only *reads* run folders, incrementally (byte offsets: only new CSV lines are parsed and sent), and
  never consumes the pipeline's score queue. Slices are small PNGs made with numpy, on request.
* Jobs (runs, replays, launchers) are started as their own process groups: they keep running if the
  dashboard stops, and are stopped with SIGINT (the pipeline's ordered Ctrl-C shutdown), then SIGTERM.
* Listens on 127.0.0.1 by default; every /api call needs the token printed at start-up.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import secrets
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import MISSING, fields, is_dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional, get_type_hints
from urllib.parse import parse_qs, urlparse

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"
TRACKED_FILES = ("scores.csv", "scores_z.csv", "fd_rt.csv", "dvars_rt.csv", "regression_status_rt.csv",
                 "stage_timing_rt.csv", "decoder_pattern_rt.csv", "coverage_rt.csv", "marks.csv")
MARKS_COLUMNS = ["volume_idx", "wall_time", "iso_time", "note"]
SLICE_DIRS = {"raw": ("raw",), "mc": ("mc",), "reg": ("reg",), "final": ("smooth", "masked", "mni", "t1", "reg")}
CONFIG_SUFFIXES = {".yaml", ".yml", ".json"}
MAX_CHUNK = 2_000_000          # bytes of new CSV text returned per file per request
STOP_GRACE_S = 15.0
REQUEST_THREAD_NICE = 10       # Linux only: added to the niceness of each request thread (never to the process)


def _lower_thread_priority(increment: int) -> bool:
    """Lower the priority of the *calling thread* only (Linux: niceness is per thread, setpriority on the
    thread id). Elsewhere niceness is per process and lowering it would be inherited by every job the
    dashboard starts, so nothing is done. Returns True when the priority was changed."""
    if not increment or not sys.platform.startswith("linux"):
        return False
    try:
        tid = threading.get_native_id()
        os.setpriority(os.PRIO_PROCESS, tid, os.getpriority(os.PRIO_PROCESS, tid) + int(increment))
        return True
    except (OSError, AttributeError):
        return False


# ----------------------------------------------------------------------------- config schema (for the form)
def _field_comments(cls) -> dict:
    import inspect

    out = {}
    try:
        for line in inspect.getsource(cls).splitlines():
            m = re.match(r"^\s{4}(\w+)\s*:[^#]*#\s*(.+)$", line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    except (OSError, TypeError):
        pass
    return out


def config_schema(cls=None, prefix: str = "") -> list:
    """The Settings tree as form fields: kind section|bool|int|float|text|choice|json, default, help, choices."""
    from decnef import config as C

    cls = cls or C.Settings
    hints, comments, out = get_type_hints(cls), _field_comments(cls), []
    for f in fields(cls):
        tp, optional = C._unwrap_optional(hints[f.name])
        key = f"{prefix}{f.name}"
        item = {"name": f.name, "key": key, "optional": optional, "help": comments.get(f.name, ""),
                "required": f.default is MISSING and f.default_factory is MISSING}
        if is_dataclass(tp):
            item.update(kind="section", fields=config_schema(tp, key + "."))
        else:
            if key in C._CHOICES:
                item.update(kind="choice", choices=sorted(C._CHOICES[key]))
            elif tp is bool:
                item["kind"] = "bool"
            elif tp is int:
                item["kind"] = "int"
            elif tp is float:
                item["kind"] = "float"
            elif tp in (str, Path):
                item["kind"] = "text"
            else:
                item["kind"] = "json"
            if f.default is not MISSING:
                item["default"] = C._to_plain(f.default)
            elif f.default_factory is not MISSING:
                item["default"] = C._to_plain(f.default_factory())
        out.append(item)
    return out


# ----------------------------------------------------------------------------- small helpers
def json_safe(obj):
    """Browsers reject NaN/Infinity in JSON (Python writes them, e.g. max_poly_order: Infinity in the run
    metadata): send inf as the string "inf" (as config files spell it) and NaN as null."""
    import math

    if isinstance(obj, float) and not math.isfinite(obj):
        return None if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def png_gray(img) -> bytes:
    """8-bit grayscale PNG from a 2-D uint8 array (no imaging library)."""
    import numpy as np

    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def slice_montage(path: Path, height: int = 160):
    """Axial, coronal and sagittal middle slices of a volume, side by side, as a uint8 image."""
    import nibabel as nib
    import numpy as np

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if data.ndim > 3:
        data = data[..., -1]
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    finite = data[np.isfinite(data)]
    lo, hi = (np.percentile(finite, [2, 98]) if finite.size else (0.0, 1.0))
    scale = 255.0 / (hi - lo) if hi > lo else 0.0
    cx, cy, cz = (s // 2 for s in data.shape)
    views = [(data[:, :, cz], zooms[0], zooms[1]), (data[:, cy, :], zooms[0], zooms[2]), (data[cx, :, :], zooms[1], zooms[2])]
    panes = []
    for sl, du, dv in views:
        sl = np.rot90(np.nan_to_num(sl))                      # rows = second axis, top = high
        ph, pw = sl.shape[0] * dv, sl.shape[1] * du           # physical size
        h = height
        w = max(1, int(round(height * pw / ph)))
        rows = np.minimum((np.arange(h) * sl.shape[0] / h).astype(int), sl.shape[0] - 1)
        cols = np.minimum((np.arange(w) * sl.shape[1] / w).astype(int), sl.shape[1] - 1)
        panes.append(np.clip((sl[np.ix_(rows, cols)] - lo) * scale, 0, 255).astype(np.uint8))
        panes.append(np.zeros((height, 4), np.uint8))
    return np.hstack(panes[:-1])


def latest_volume(run_dir: Path, kind: str) -> Optional[Path]:
    for sub in SLICE_DIRS.get(kind, ()):
        folder = run_dir / sub
        if folder.is_dir():
            vols = sorted(p for p in folder.glob("vol_*.nii*") if not p.name.startswith(".") and "_orig" not in p.name)
            if vols:
                return vols[-1]
    return None


def last_volume_idx(run_dir: Path) -> Optional[int]:
    """The newest volume the pipeline has logged (fd_rt.csv, else scores.csv)."""
    for name in ("fd_rt.csv", "scores.csv", "stage_timing_rt.csv"):
        p = run_dir / name
        if p.exists():
            try:
                with open(p, "rb") as f:
                    f.seek(max(0, p.stat().st_size - 4096))
                    lines = [ln for ln in f.read().decode(errors="replace").splitlines() if ln.strip()]
                if len(lines) and lines[-1].split(",")[0].isdigit():
                    return int(lines[-1].split(",")[0])
            except OSError:
                pass
    return None


def read_new_rows(path: Path, offset: int) -> dict:
    """CSV rows added since `offset` (bytes), complete lines only; the header when reading from 0.

    `from` is the offset actually read from: the client appends rows only if it equals the offset it
    holds (a late or repeated response is dropped instead of duplicating rows). An offset that cannot
    belong to this file (past its end, negative, or not just after a newline: the file was replaced)
    restarts at 0 with `reset: true` and the header, so the client rebuilds the table."""
    if not path.exists():
        return {"offset": 0, "from": 0, "rows": [], "missing": True}
    size = path.stat().st_size
    reset = False
    with open(path, "rb") as f:
        if offset < 0 or offset > size:
            reset = True
        elif offset > 0:
            f.seek(offset - 1)
            reset = f.read(1) != b"\n"
        if reset:
            offset = 0
        f.seek(offset)
        chunk = f.read(min(size - offset, MAX_CHUNK))
    end = chunk.rfind(b"\n")
    out = {"offset": offset, "from": offset, "rows": []}
    if reset:
        out["reset"] = True
    if end < 0:
        return out
    text = chunk[: end + 1].decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    out["offset"] = offset + end + 1
    if offset == 0 and rows:
        out["header"], rows = rows[0], rows[1:]
    out["rows"] = rows
    return out


# ----------------------------------------------------------------------------- jobs
class Job:
    def __init__(self, job_id: str, label: str, cmd: list, cwd: str, log_path: Path, config: Optional[str],
                 watch: Optional[str]):
        self.id, self.label, self.cmd, self.cwd, self.log_path = job_id, label, cmd, cwd, log_path
        self.config, self.watch = config, watch
        self.started = time.time()
        self.pid = self.pgid = None
        self.returncode: Optional[int] = None
        self.stop_requested = False
        self._proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(self.log_path, "ab", buffering=0)
        logf.write(f"$ {' '.join(self.cmd)}\n".encode())
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self._proc = subprocess.Popen(self.cmd, cwd=self.cwd or None, stdout=logf, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        logf.close()
        self.pid = self._proc.pid
        self.pgid = os.getpgid(self.pid)

    def alive(self) -> bool:
        if self._proc is not None:
            rc = self._proc.poll()
            if rc is not None:
                self.returncode = rc
                return False
            return True
        if self.pid is None:
            return False
        try:
            os.kill(self.pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def stop(self) -> None:
        """SIGINT (ordered shutdown, as Ctrl-C), then SIGTERM, then SIGKILL, to the job's process group."""
        if not self.alive() or self.pgid is None:
            return
        self.stop_requested = True

        def escalate():
            for sig, wait in ((signal.SIGINT, STOP_GRACE_S), (signal.SIGTERM, 5.0), (signal.SIGKILL, 0.0)):
                try:
                    os.killpg(self.pgid, sig)
                except ProcessLookupError:
                    return
                t0 = time.time()
                while time.time() - t0 < wait:
                    if not self.alive():
                        return
                    time.sleep(0.2)

        threading.Thread(target=escalate, daemon=True).start()

    def to_dict(self) -> dict:
        alive = self.alive()
        return {"id": self.id, "label": self.label, "cmd": self.cmd, "cwd": self.cwd, "config": self.config,
                "watch": self.watch, "started": self.started, "pid": self.pid, "alive": alive,
                "returncode": self.returncode, "stop_requested": self.stop_requested, "log": str(self.log_path),
                "reattached": self._proc is None}

    def record(self) -> dict:
        """What is persisted (jobs.json) so a restarted dashboard can re-attach to a running job."""
        return {"id": self.id, "label": self.label, "cmd": self.cmd, "cwd": self.cwd, "config": self.config,
                "watch": self.watch, "started": self.started, "pid": self.pid, "pgid": self.pgid,
                "returncode": self.returncode, "stop_requested": self.stop_requested, "log": str(self.log_path),
                "alive": self.alive()}

    @classmethod
    def from_record(cls, rec: dict) -> "Job":
        job = cls(rec["id"], rec.get("label", ""), rec.get("cmd", []), rec.get("cwd", ""), Path(rec["log"]),
                  rec.get("config"), rec.get("watch"))
        job.started = rec.get("started", job.started)
        job.returncode, job.stop_requested = rec.get("returncode"), bool(rec.get("stop_requested"))
        pid, pgid = rec.get("pid"), rec.get("pgid")
        # re-attach only if that pid is still the job: alive and still leading the job's process group
        # (a job is started as its own session, pgid == pid; a recycled pid would not match)
        if rec.get("alive") and pid and pgid:
            try:
                if os.getpgid(pid) == pgid:
                    job.pid, job.pgid = pid, pgid
            except (ProcessLookupError, PermissionError, OSError):
                pass
        return job


BUILTIN_LAUNCHERS = {
    "decnef_run": {"label": "decnef run (pipeline only: scanner data)",
                   "fields": ["config", "sub", "day", "run", "ap_block", "pa_block", "incoming"]},
    "decnef_simulate": {"label": "decnef simulate (synthetic scanner data)",
                        "fields": ["config", "sub", "day", "run", "n_volumes", "tr"]},
    "decnef_replay": {"label": "decnef replay (a recorded run's DICOMs)",
                      "fields": ["config", "sub", "day", "run", "replay_run", "ap_block", "pa_block", "dicom_dir", "max_volumes",
                                 "tr"]},
}


def builtin_command(name: str, form: dict, out_dir: Path) -> list:
    base = [sys.executable, "-m", "decnef.cli"]
    common = ["--config", form["config"], "--sub", form["sub"], "--day", form["day"], "--run", form["run"]]
    if form.get("ap_block") and form.get("pa_block"):
        common += ["--ap-block", str(form["ap_block"]), "--pa-block", str(form["pa_block"])]
    if name == "decnef_run":
        return base + ["run", *common] + (["--incoming", form["incoming"]] if form.get("incoming") else [])
    if name == "decnef_simulate":
        cmd = base + ["simulate", *common, "--level", "scanner", "--out", str(out_dir), "--quiet",
                      "--n-volumes", str(form.get("n_volumes") or 60)]
        return cmd + (["--tr", str(form["tr"])] if form.get("tr") else [])
    if name == "decnef_replay":
        # `decnef replay`: --run is the run field of the recorded DICOM names, --replay-run the new run id
        for key in ("dicom_dir", "replay_run"):
            if not form.get(key):
                raise ValueError(f"{key} is required for a replay")
        cmd = base + ["replay", *common, "--replay-run", str(form["replay_run"]), "--dicom-dir", form["dicom_dir"],
                      "--out", str(out_dir)]
        if form.get("max_volumes"):
            cmd += ["--max-volumes", str(form["max_volumes"])]
        return cmd + (["--tr", str(form["tr"])] if form.get("tr") else [])
    raise KeyError(name)


# ----------------------------------------------------------------------------- the application state
class Dashboard:
    def __init__(self, configs_dir: Path, jobs_dir: Path, watch: list[Path] = (), launchers_file: Optional[Path] = None,
                 token: Optional[str] = None):
        self.configs_dir = Path(configs_dir).resolve()
        self.jobs_dir = Path(jobs_dir).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.extra_watch = [Path(w).resolve() for w in watch]
        self.launchers = dict(BUILTIN_LAUNCHERS)
        self.custom_launchers = {}
        if launchers_file is not None:
            self.custom_launchers = self._load_launchers(Path(launchers_file))
            self.launchers.update({k: {"label": v.get("label", k), "fields": v.get("fields", [])}
                                   for k, v in self.custom_launchers.items()})
        self.token = token or secrets.token_urlsafe(16)
        # Jobs are spawned from this one thread, created here (normal priority) and never reniced: a child
        # inherits the niceness of the thread that forks it (per-thread on Linux), so jobs always start at
        # the priority `decnef web` was launched with, whatever the request threads do to themselves.
        from concurrent.futures import ThreadPoolExecutor

        self._spawner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decnef-web-spawn")
        self._spawner.submit(lambda: None).result()     # create the thread now, from the calling thread
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self._runs_cache: tuple[float, list] = (0.0, [])
        self._slice_cache: dict = {}
        self.jobs_file = self.jobs_dir / "jobs.json"
        self._saved_state = None
        self._load_jobs()

    # -- job metadata survives a dashboard restart
    def _load_jobs(self) -> None:
        if not self.jobs_file.exists():
            return
        try:
            records = json.loads(self.jobs_file.read_text())
        except (OSError, ValueError) as exc:
            log.warning("[WEB] could not read %s: %s", self.jobs_file, exc)
            return
        for rec in records if isinstance(records, list) else []:
            try:
                job = Job.from_record(rec)
            except (KeyError, TypeError) as exc:
                log.warning("[WEB] skipped a job record in %s: %s", self.jobs_file, exc)
                continue
            self.jobs[job.id] = job
            if job.alive():
                log.info("[WEB] re-attached to running job %s (pid %s)", job.id, job.pid)

    def save_jobs(self, force: bool = False) -> None:
        """Write jobs.json (the last 50 jobs) when anything changed (alive/returncode/stop)."""
        records = [j.record() for j in list(self.jobs.values())[-50:]]
        state = [(r["id"], r["alive"], r["returncode"], r["stop_requested"]) for r in records]
        if not force and state == self._saved_state:
            return
        tmp = self.jobs_file.with_name(self.jobs_file.name + ".tmp")
        try:
            tmp.write_text(json.dumps(records, indent=1, default=str))
            os.replace(tmp, self.jobs_file)
            self._saved_state = state
        except OSError as exc:
            log.warning("[WEB] could not write %s: %s", self.jobs_file, exc)

    @staticmethod
    def _load_launchers(path: Path) -> dict:
        from decnef.config import read_config_file

        data = read_config_file(path)
        for name, spec in data.items():
            if not isinstance(spec, dict) or not isinstance(spec.get("command"), list):
                raise ValueError(f"{path}: launcher {name!r} needs a 'command' list")
        return data

    # -- where runs live
    def watch_roots(self) -> list[Path]:
        from decnef.config import read_config_file

        roots = list(self.extra_watch) + [self.jobs_dir]
        for cfg in self.config_files():
            try:
                base = read_config_file(cfg).get("paths", {}).get("base_data")
                if base:
                    roots.append(Path(os.path.expandvars(str(base))).expanduser())
            except Exception:
                continue
        roots += [Path(os.path.expandvars(str(v["watch"]))).expanduser() for v in self.custom_launchers.values() if v.get("watch")]
        seen, out = set(), []
        for r in roots:
            r = r.resolve()
            if r not in seen and r.is_dir():
                seen.add(r)
                out.append(r)
        return out

    def list_runs(self, max_depth: int = 7) -> list[dict]:
        now = time.time()
        if now - self._runs_cache[0] < 3.0:
            return self._runs_cache[1]
        found = {}
        for root in self.watch_roots():
            base_depth = len(root.parts)
            for dirpath, dirnames, filenames in os.walk(root):
                depth = len(Path(dirpath).parts) - base_depth
                if depth >= max_depth:
                    dirnames[:] = []
                dirnames[:] = [d for d in dirnames if d not in {"mc", "reg", "raw", "unwarped", "smooth", "masked", "mni",
                                                                "t1", "coverage", "plots", "fastsurfer", "gpu_grids"}]
                if "session_metadata.json" in filenames or "scores.csv" in filenames:
                    p = Path(dirpath)
                    found[str(p)] = max((p / n).stat().st_mtime for n in filenames if (p / n).is_file())
        runs = sorted(({"path": k, "mtime": v} for k, v in found.items()), key=lambda r: -r["mtime"])
        self._runs_cache = (now, runs)
        return runs

    def check_run_dir(self, path: str) -> Path:
        p = Path(path).resolve()
        if not any(p == r or r in p.parents for r in self.watch_roots()):
            raise PermissionError(f"{p} is not under a watched folder")
        if not p.is_dir():
            raise FileNotFoundError(str(p))
        return p

    # -- configs
    def config_files(self) -> list[Path]:
        if not self.configs_dir.is_dir():
            return []
        return sorted(p for p in self.configs_dir.iterdir() if p.suffix.lower() in CONFIG_SUFFIXES and p.is_file())

    def config_path(self, name: str) -> Path:
        if not re.fullmatch(r"[\w.\-]+", name or "") or Path(name).suffix.lower() not in CONFIG_SUFFIXES:
            raise ValueError("config name: letters, digits, '.', '-', '_' and a .yaml/.yml/.json suffix")
        return self.configs_dir / name

    def configs_in_use(self) -> set:
        """Resolved paths (str) of the config files of running jobs."""
        return {str(Path(j.config).resolve()) for j in self.jobs.values() if j.alive() and j.config}

    # -- jobs
    def start_job(self, launcher: str, form: dict) -> Job:
        with self.lock:
            if any(j.alive() for j in self.jobs.values()):
                raise RuntimeError("a job is already running; stop it first")
            job_id = time.strftime("%Y%m%d-%H%M%S")
            out_dir = self.jobs_dir / job_id
            form = {k: (str(v).strip() if v is not None else "") for k, v in form.items()}
            if form.get("config"):
                form["config"] = str(self.config_path(form["config"]).resolve())
            config = form.get("config") or None          # the job records the resolved path (configs_in_use)
            if launcher in BUILTIN_LAUNCHERS:
                for key in ("config", "sub", "day", "run"):
                    if not form.get(key):
                        raise ValueError(f"{key} is required")
                cmd, cwd, watch = builtin_command(launcher, form, out_dir), str(self.configs_dir.parent), None
            elif launcher in self.custom_launchers:
                spec = self.custom_launchers[launcher]
                values = dict(form, out_dir=str(out_dir), python=sys.executable)
                try:
                    cmd = [str(a).format(**values) for a in spec["command"]]
                except KeyError as exc:
                    raise ValueError(f"launcher {launcher!r} needs the field {exc}") from exc
                cwd, watch = os.path.expandvars(str(spec.get("cwd", ""))), spec.get("watch")
            else:
                raise KeyError(f"unknown launcher {launcher!r}")
            job = Job(job_id, self.launchers[launcher]["label"], cmd, cwd, out_dir / "job.log", config, watch)
            self._spawner.submit(job.start).result()
            self.jobs[job_id] = job
            self.save_jobs(force=True)
            self._runs_cache = (0.0, [])
            log.info("[WEB] started job %s: %s", job_id, " ".join(cmd))
            return job

    def mark(self, run_dir: Path, note: str) -> dict:
        note = " ".join(str(note).split())[:500]
        row = {"volume_idx": last_volume_idx(run_dir), "wall_time": f"{time.time():.3f}",
               "iso_time": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note}
        path = run_dir / "marks.csv"
        with self.lock:
            new = not path.exists()
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(MARKS_COLUMNS)
                w.writerow(["" if row["volume_idx"] is None else row["volume_idx"], row["wall_time"], row["iso_time"], note])
        return row

    def slice_png(self, run_dir: Path, kind: str) -> tuple[Optional[bytes], Optional[str]]:
        path = latest_volume(run_dir, kind)
        if path is None:
            return None, None
        key = (str(path), path.stat().st_mtime_ns)
        if self._slice_cache.get("key") != key:
            self._slice_cache = {"key": key, "png": png_gray(slice_montage(path))}
        return self._slice_cache["png"], path.name


# ----------------------------------------------------------------------------- HTTP
_thread_state = threading.local()


class Handler(BaseHTTPRequestHandler):
    app: Dashboard = None          # set by make_server
    server_version = "decnef-web"

    def setup(self):
        super().setup()
        if not getattr(_thread_state, "reniced", False):          # once per request thread
            _thread_state.reniced = True
            _lower_thread_priority(self.thread_nice)

    thread_nice = REQUEST_THREAD_NICE

    def log_message(self, fmt, *args):          # quiet: one line per request would flood the terminal
        log.debug("[WEB] " + fmt, *args)

    # -- plumbing
    def _send(self, status, body: bytes, ctype: str, cache: bool = False):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=HTTPStatus.OK):
        self._send(status, json.dumps(json_safe(obj), default=str, allow_nan=False).encode(), "application/json")

    def _error(self, status, msg):
        self._json({"error": msg}, status)

    def _authorized(self) -> bool:
        token = self.headers.get("X-Decnef-Token") or parse_qs(urlparse(self.path).query).get("token", [""])[0]
        return secrets.compare_digest(token, self.app.token)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 5_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    # -- routes
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in ("/", "/index.html"):
            return self._send(HTTPStatus.OK, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path.startswith("/static/"):
            name = url.path[len("/static/"):]
            path = (STATIC / name).resolve()
            if STATIC not in path.parents or not path.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            ctype = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}.get(path.suffix, "application/octet-stream")
            return self._send(HTTPStatus.OK, path.read_bytes(), ctype + "; charset=utf-8", cache=False)
        if not url.path.startswith("/api/"):
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        if not self._authorized():
            return self._error(HTTPStatus.UNAUTHORIZED, "missing or wrong token (use the URL printed by `decnef web`)")
        try:
            return self._get_api(url.path, q)
        except PermissionError as exc:
            return self._error(HTTPStatus.FORBIDDEN, str(exc))
        except (FileNotFoundError, KeyError) as exc:
            return self._error(HTTPStatus.NOT_FOUND, str(exc))
        except Exception as exc:
            log.exception("[WEB] GET %s", url.path)
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def _get_api(self, path, q):
        app = self.app
        if path == "/api/status":
            app.save_jobs()
            return self._json({"jobs": [j.to_dict() for j in app.jobs.values()], "time": time.time(),
                               "watch": [str(r) for r in app.watch_roots()], "configs_dir": str(app.configs_dir)})
        if path == "/api/runs":
            return self._json({"runs": app.list_runs()})
        if path == "/api/meta":
            run = app.check_run_dir(q["run"])
            meta = run / "session_metadata.json"
            return self._json(json.loads(meta.read_text()) if meta.exists() else {})
        if path == "/api/series":
            run = app.check_run_dir(q["run"])
            offsets = json.loads(q.get("offsets") or "{}")
            return self._json({name: read_new_rows(run / name, int(offsets.get(name, 0))) for name in TRACKED_FILES})
        if path == "/api/slice":
            run = app.check_run_dir(q["run"])
            png, name = app.slice_png(run, q.get("kind", "mc"))
            if png is None:
                return self._error(HTTPStatus.NOT_FOUND, "no volume yet")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("X-Volume", name)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(png)
            return None
        if path == "/api/configs":
            return self._json({"configs": [p.name for p in app.config_files()], "in_use": sorted(
                Path(c).name for c in app.configs_in_use())})
        if path == "/api/schema":
            return self._json({"schema": config_schema()})
        if path == "/api/config":
            from decnef.config import from_dict, read_config_file

            raw = read_config_file(app.config_path(q["name"]))
            try:
                return self._json({"values": from_dict(raw).to_dict(), "error": None})
            except Exception as exc:
                return self._json({"values": raw, "error": str(exc)})
        if path == "/api/launchers":
            return self._json({"launchers": app.launchers})
        if path == "/api/jobs/log":
            job = app.jobs[q["id"]]
            offset = int(q.get("offset", 0))
            size = job.log_path.stat().st_size if job.log_path.exists() else 0
            if not job.log_path.exists():
                return self._json({"offset": 0, "text": ""})
            offset = min(max(0, offset), size)
            with open(job.log_path, "rb") as f:
                f.seek(offset)
                raw = f.read(min(size - offset, 200_000))
            # the next offset counts the bytes read, not the re-encoded text (errors="replace" changes lengths)
            return self._json({"offset": offset + len(raw), "text": raw.decode(errors="replace")})
        return self._error(HTTPStatus.NOT_FOUND, f"unknown endpoint {path}")

    def do_POST(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/") or not self._authorized():
            return self._error(HTTPStatus.UNAUTHORIZED, "missing or wrong token")
        try:
            body = self._body()
            return self._post_api(url.path, body)
        except PermissionError as exc:
            return self._error(HTTPStatus.FORBIDDEN, str(exc))
        except (ValueError, KeyError, RuntimeError, FileExistsError) as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            log.exception("[WEB] POST %s", url.path)
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def _post_api(self, path, body):
        app = self.app
        if path == "/api/mark":
            run = app.check_run_dir(body["run"])
            return self._json(app.mark(run, body.get("note", "")))
        if path == "/api/config/validate":
            from decnef.config import from_dict

            try:
                return self._json({"ok": True, "values": from_dict(body["values"]).to_dict()})
            except Exception as exc:
                return self._json({"ok": False, "error": str(exc)})
        if path == "/api/config/save":
            from decnef.config import from_dict, write_config_file

            target = app.config_path(body["name"])
            settings = from_dict(body["values"])                     # raises: nothing is written
            if str(target.resolve()) in app.configs_in_use():
                raise RuntimeError(f"{target.name} is used by the running job; save under another name")
            if target.exists():
                if not body.get("overwrite"):
                    raise FileExistsError(f"{target.name} exists; tick 'overwrite' (a backup is kept)")
                backup = target.with_name(f"{target.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
                backup.write_bytes(target.read_bytes())
            write_config_file(target, settings)
            return self._json({"saved": target.name})
        if path == "/api/jobs/start":
            job = app.start_job(body["launcher"], body.get("form", {}))
            return self._json(job.to_dict())
        if path == "/api/jobs/stop":
            app.jobs[body["id"]].stop()
            app.save_jobs(force=True)
            return self._json({"stopping": body["id"]})
        return self._error(HTTPStatus.NOT_FOUND, f"unknown endpoint {path}")


def make_server(app: Dashboard, host: str = "127.0.0.1", port: int = 8765,
                thread_nice: int = REQUEST_THREAD_NICE) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app, "thread_nice": thread_nice})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(configs_dir: Path, jobs_dir: Path, watch=(), launchers_file=None, host="127.0.0.1", port=8765,
          open_browser=True, nice: int = REQUEST_THREAD_NICE) -> None:
    # No os.nice() here: the process's niceness is inherited by every job it starts (that ran the
    # pipeline at nice 10+). Only request threads are lowered, and only where that is per thread (Linux).
    app = Dashboard(configs_dir, jobs_dir, watch, launchers_file)
    server = make_server(app, host, port, thread_nice=nice)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{server.server_address[1]}/?token={app.token}"
    print(f"decnef web: {url}\n  (Ctrl-C stops the dashboard; running jobs keep running)", flush=True)
    if open_browser:
        import webbrowser

        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

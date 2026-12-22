"""Volume ingest: DICOM file names, DICOM -> NIfTI conversion, and the incoming-folder watcher.

DICOM names are `SSS_RRRRRR_VVVVVV.dcm` (series, run, scan); the scan number is
the volume index. Watchdog `created`/`closed`/`moved` events (and a startup scan of
the folder, plus a re-listing whenever no volume has arrived for a while) feed a
priority queue ordered by scan number.
"""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from watchdog.events import FileSystemEventHandler

from . import tools

log = logging.getLogger(__name__)
DCM2NIIX_RETRIES = 3
DCM2NIIX_RETRY_SLEEP_S = 0.2
DCM2NIIX_TIMEOUT_S = 10.0      # one volume takes well under a second; a hung call must not stall the run


def parse_dicom_name(name: str) -> Optional[tuple[int, int, int]]:
    """'001_000004_000003.dcm' -> (series=1, run=4, scan=3); None if the name does not match."""
    parts = Path(name).stem.split("_")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None


def list_run_dicoms(folder: Path, run_id: int) -> list[Path]:
    """Existing `*.dcm` files of one run, in scan order (processed before going online)."""
    out = []
    for path in sorted(Path(folder).glob("*.dcm")):
        parsed = parse_dicom_name(path.name)
        if parsed is not None and parsed[1] == run_id:
            out.append(path)
    return out


def make_observer():
    """The watchdog observer for the incoming folder.

    On Linux it is an inotify observer with `generate_full_events=True`: with watchdog's default, a
    file renamed into the folder from a folder that is not watched (the simulator's and replay's
    staging folder, some DICOM forwarders) arrives as `created`, which the watcher ignores on Linux
    while it waits for a `closed` that never comes, so every volume after the startup listing was
    lost. With full events it arrives as `moved` (empty source path, dest_path = the new file)."""
    if sys.platform.startswith("linux"):
        from watchdog.observers.inotify import InotifyObserver
        return InotifyObserver(generate_full_events=True)
    from watchdog.observers import Observer
    return Observer()


def rescan_for_missed(watcher: "IncomingWatcher", folder: Path, run_id: int, min_age_s: float = 1.0) -> list[int]:
    """Safety net for a missed file event: queue this run's DICOMs that are in the folder but were
    never queued. A file is taken only once it has not been written to for `min_age_s` (its mtime),
    so a DICOM still being written (Samba transfers can take seconds during a pile-up) is left for
    its own `closed` event or the next rescan. Returns the scans it queued (normally none)."""
    now = time.time()
    found = []
    for path in list_run_dicoms(folder, run_id):
        scan = parse_dicom_name(path.name)[2]
        if watcher.knows(scan):
            continue
        try:
            age = now - path.stat().st_mtime
        except FileNotFoundError:
            continue
        if age >= min_age_s:
            watcher.enqueue(path)
            found.append(scan)
    if found:
        log.warning("[RT] %d volume(s) found by re-listing %s, not by a file event: scans %s", len(found), folder,
                    ", ".join(map(str, found)))
    return found


def convert_dicom(dicom_path: Path, raw_dir: Path, volume_idx: int, timeout: Optional[float] = DCM2NIIX_TIMEOUT_S) -> Path:
    """DICOM -> `raw_dir/vol_<idx>.nii` with dcm2niix (unchanged flags); returns the NIfTI path.
    Already-converted volumes are reused. Raises after DCM2NIIX_RETRIES attempts, or at once when a
    call exceeds `timeout` seconds (it is killed; the engine's retries decide what happens next)."""
    raw_dir = Path(raw_dir)
    raw_nii = raw_dir / f"vol_{volume_idx:05d}.nii"
    if raw_nii.exists():
        return raw_nii
    name = f"vol_{volume_idx:05d}"
    for attempt in range(1, DCM2NIIX_RETRIES + 1):
        # via a local scratch folder: dcm2niix refuses NAS output folders (see tools.dcm2niix)
        tools.dcm2niix(["-z", "n", "-s", "y", "-a", "y", "-b", "y", "-v", "0", "-f", name], [dicom_path], raw_dir,
                       timeout=timeout)
        produced = sorted(raw_dir.glob(f"{name}*.nii*"))
        if produced:
            return produced[0]
        log.warning("[DICOM] vol %05d: dcm2niix produced no output (attempt %d/%d)", volume_idx, attempt, DCM2NIIX_RETRIES)
        time.sleep(DCM2NIIX_RETRY_SLEEP_S)
    raise RuntimeError(f"dcm2niix produced no output for volume {volume_idx} ({dicom_path})")


class IncomingWatcher(FileSystemEventHandler):
    """Collects this run's DICOMs from filesystem events into a scan-ordered queue.
    `on_first_online_volume` is called once when the first volume arrives after
    `set_online()` (used to tell the physio receiver the run started)."""

    def __init__(self, run_id: int, on_first_online_volume=None, wait_for_close: Optional[bool] = None):
        super().__init__()
        self.run_id = int(run_id)
        # Linux (inotify) reports `created` when the scanner opens the file and `closed` when it has
        # finished writing it: there, wait for `closed` so dcm2niix never reads a half-written DICOM.
        # macOS (FSEvents) has no close events, so `created` is used as before.
        self.wait_for_close = sys.platform.startswith("linux") if wait_for_close is None else bool(wait_for_close)
        self._pending: queue.PriorityQueue = queue.PriorityQueue()
        self._pending_scans: set[int] = set()
        self._seen_scans: set[int] = set()
        self._event_ts: dict[int, float] = {}   # first filesystem event per scan (stage timing)
        self._online = False
        self._run_started = False
        self._on_first_online_volume = on_first_online_volume
        self._lock = threading.Lock()           # enqueue runs in the observer thread and in the main loop (listings)

    # watchdog callbacks
    def on_created(self, event):
        if not event.is_directory and not self.wait_for_close:
            self.enqueue(Path(event.src_path))

    def on_closed(self, event):
        if not event.is_directory:
            self.enqueue(Path(event.src_path))

    def on_moved(self, event):
        # a file renamed into the folder (simulate/replay use os.replace): no created/closed for it. With
        # make_observer's full inotify emitter an unmatched moved-to arrives here with an empty source
        if not event.is_directory:
            self.enqueue(Path(event.dest_path))

    def set_online(self) -> None:
        self._online = True

    def enqueue(self, path: Path) -> None:
        parsed = parse_dicom_name(path.name)
        if parsed is None or parsed[1] != self.run_id:
            return
        scan = parsed[2]
        first_online = False
        with self._lock:
            if self._online and not self._run_started:
                self._run_started = first_online = True
            if scan not in self._seen_scans and scan not in self._pending_scans:
                self._event_ts[scan] = time.time()
                self._pending.put((scan, path))
                self._pending_scans.add(scan)
        if first_online and self._on_first_online_volume is not None:
            self._on_first_online_volume()

    def knows(self, scan: int) -> bool:
        """True once `scan` has been queued (pending or already handed out)."""
        with self._lock:
            return int(scan) in self._seen_scans or int(scan) in self._pending_scans

    def next_pending(self, timeout: float = 0.0) -> Optional[tuple[int, Path]]:
        try:
            scan, path = self._pending.get(timeout=timeout) if timeout > 0 else self._pending.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            self._pending_scans.discard(scan)
            self._seen_scans.add(scan)
        return scan, path

    def event_timestamp(self, scan: int) -> Optional[float]:
        """Wall-clock time of the first `created`/`closed`/`moved` event (or startup listing) for `scan`."""
        return self._event_ts.get(int(scan))

    @property
    def pending_scans(self) -> set[int]:
        with self._lock:
            return set(self._pending_scans)

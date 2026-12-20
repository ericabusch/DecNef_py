"""QC plots: scanner-to-computer arrival timing and decoder-pattern correlation, live and after the run.

Both read only the run's CSV files, so neither touches the TR loop:

* arrival timing (`qc.timing_plot`): from `stage_timing_rt.csv` (`event_timestamp` = the first filesystem
  event the watcher saw for the volume's DICOM, i.e. when the scanner's file started arriving here).
  Top: the gap between consecutive volumes against the TR. Bottom: each arrival's offset from a steady
  one-per-TR schedule anchored at the first volume that arrived on its own, not in a startup bunch
  (positive = later than the schedule).
* decoder-pattern correlation (`qc.pattern_correlation`): from `decoder_pattern_rt.csv`, the Pearson
  correlation across the decoder's voxels between each final (scored) volume and the decoder's training
  pattern, coloured by stage; with partial_epi coverage, the decoder weight still in view.

`write_plots(run_dir)` saves PNGs into `<run_dir>/plots/` (called at the end of a run, and by
`decnef plot RUN_DIR`); `LivePlots` redraws the same figures in a window during the run (`qc.live_plots`).
"""
from __future__ import annotations

import csv
import json
import logging
import multiprocessing as mp
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

ARRIVAL_PNG = "arrival_timing.png"
PATTERN_PNG = "decoder_pattern.png"
LATE_FACTOR = 1.5       # a gap above 1.5 TR: a late (or missing) volume
BUNCHED_FACTOR = 0.5    # a gap below 0.5 TR: volumes arriving together (a backlog, or listed at startup)
STAGE_COLOURS = {"background": "#9e9e9e", "baseline": "#9e9e9e", "rest": "#9e9e9e"}
CYCLE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


# ----------------------------------------------------------------------------- reading
def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _float(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def run_tr(run_dir: Path, tr: Optional[float] = None) -> Optional[float]:
    """The TR given, else the one recorded in session_metadata.json."""
    if tr:
        return float(tr)
    meta = Path(run_dir) / "session_metadata.json"
    if meta.exists():
        try:
            return float(json.loads(meta.read_text()).get("tr")) or None
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    return None


def arrival_table(run_dir: Path, tr: float) -> dict:
    """Per volume (sorted): arrival time, gap to the previous volume and offset from the one-per-TR schedule."""
    rows = [r for r in _rows(Path(run_dir) / "stage_timing_rt.csv") if r.get("event_timestamp")]
    rows.sort(key=lambda r: int(r["volume_idx"]))
    vol = np.array([int(r["volume_idx"]) for r in rows], dtype=int)
    t = np.array([_float(r["event_timestamp"]) for r in rows], dtype=float)
    gap = np.full(len(t), np.nan)
    if len(t) > 1:
        gap[1:] = np.diff(t) / np.maximum(np.diff(vol), 1)          # a skipped volume counts as missing TRs
    offset = np.full(len(t), np.nan)
    # Anchor the schedule at the first volume that arrived on its own (its gap is a real inter-volume gap):
    # volumes already waiting at startup are listed together and would otherwise shift every offset.
    live = np.flatnonzero(np.isfinite(gap) & (gap >= BUNCHED_FACTOR * tr))
    if len(live):
        anchor = live[0]
        offset[anchor:] = (t[anchor:] - t[anchor]) - (vol[anchor:] - vol[anchor]) * tr
    late = gap > LATE_FACTOR * tr
    bunched = gap < BUNCHED_FACTOR * tr
    return {"volume": vol, "time": t, "gap": gap, "offset": offset, "late": late, "bunched": bunched}


def pattern_table(run_dir: Path) -> dict:
    rows = _rows(Path(run_dir) / "decoder_pattern_rt.csv")
    rows.sort(key=lambda r: int(r["volume_idx"]))
    cov = {int(r["volume_idx"]): _float(r.get("decoder_weight_covered_fraction"))
           for r in _rows(Path(run_dir) / "coverage_rt.csv")}
    vol = np.array([int(r["volume_idx"]) for r in rows], dtype=int)
    return {"volume": vol,
            "r": np.array([_float(r["pattern_r"]) for r in rows]),
            "n": np.array([_float(r["n_voxels"]) for r in rows]),
            "ready": np.array([r.get("reg_ready", "1") in ("1", "True", "true") for r in rows], dtype=bool),
            "stage": [r.get("stage") or "" for r in rows],
            "weight_covered": np.array([cov.get(int(v), np.nan) for v in vol])}


# ----------------------------------------------------------------------------- drawing (onto a given figure)
def draw_arrival(fig, run_dir: Path, tr: float) -> None:
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    d = arrival_table(run_dir, tr)
    if len(d["volume"]) == 0:
        ax1.text(0.5, 0.5, "no arrivals yet (stage_timing_rt.csv)", ha="center", va="center", transform=ax1.transAxes)
        return
    v, gap = d["volume"], d["gap"]
    ax1.axhspan(BUNCHED_FACTOR * tr, LATE_FACTOR * tr, color="#e8f5e9", zorder=0)
    ax1.axhline(tr, color="k", lw=1, ls="--", label=f"TR = {tr:g} s")
    ok = ~(d["late"] | d["bunched"])
    ax1.plot(v, gap, color="#607d8b", lw=0.8, zorder=1)
    ax1.scatter(v[ok], gap[ok], s=10, color="#1f77b4", zorder=2, label="on time")
    if d["late"].any():
        ax1.scatter(v[d["late"]], gap[d["late"]], s=22, color="#d62728", zorder=3, label=f"late (> {LATE_FACTOR:g} TR)")
    if d["bunched"].any():
        ax1.scatter(v[d["bunched"]], gap[d["bunched"]], s=22, color="#ff9800", marker="v", zorder=3,
                    label=f"bunched (< {BUNCHED_FACTOR:g} TR)")
    ax1.set_ylabel("gap to previous volume (s)")
    finite = gap[np.isfinite(gap)]
    summary = (f"median gap {np.median(finite):.3f} s, max {finite.max():.3f} s, "
               f"{int(d['late'].sum())} late, {int(d['bunched'].sum())} bunched" if finite.size else "")
    ax1.set_title(f"Scanner → computer arrival ({len(v)} volumes)  {summary}", fontsize=9)
    ax1.legend(fontsize=7, loc="upper right")
    ax2.axhline(0, color="k", lw=1, ls="--")
    ax2.plot(v, d["offset"], color="#1f77b4", lw=1)
    ax2.set_ylabel("arrival − steady schedule (s)")
    ax2.set_xlabel("volume")
    fig.tight_layout()


def draw_pattern(fig, run_dir: Path) -> None:
    fig.clear()
    d = pattern_table(run_dir)
    has_cov = bool(np.isfinite(d["weight_covered"]).any())
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]}) if has_cov else [fig.subplots(1, 1)]
    ax = axes[0]
    if len(d["volume"]) == 0:
        ax.text(0.5, 0.5, "no correlations yet (decoder_pattern_rt.csv)", ha="center", va="center", transform=ax.transAxes)
        return
    v, r = d["volume"], d["r"]
    ax.axhline(0, color="k", lw=0.8)
    ax.plot(v, r, color="#b0bec5", lw=0.8, zorder=1)
    stages = list(dict.fromkeys(d["stage"]))
    colours = {s: STAGE_COLOURS.get(s.lower(), CYCLE[i % len(CYCLE)]) for i, s in enumerate(stages)}
    stage_arr = np.array(d["stage"], dtype=object)
    for s in stages:
        sel = (stage_arr == s) & d["ready"]
        ax.scatter(v[sel], r[sel], s=12, color=colours[s], label=s or "(no stage)", zorder=2)
    if (~d["ready"]).any():
        ax.scatter(v[~d["ready"]], r[~d["ready"]], s=12, facecolors="none", edgecolors="#757575",
                   label="not regression-ready", zorder=2)
    if len(r) >= 5:
        k = 5
        smooth = np.convolve(np.nan_to_num(r), np.ones(k) / k, mode="same")
        ax.plot(v, smooth, color="k", lw=1.2, label=f"{k}-volume mean", zorder=3)
    finite = r[np.isfinite(r) & d["ready"]]
    title = "Final volume vs decoder training pattern (Pearson r across decoder voxels)"
    if finite.size:
        title += f"\nmean r = {finite.mean():.3f} (regression-ready volumes, n={finite.size})"
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("pattern r")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    if has_cov:
        axes[1].plot(v, d["weight_covered"], color="#6d4c41")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("decoder\nweight in view", fontsize=8)
    axes[-1].set_xlabel("volume")
    fig.tight_layout()


# ----------------------------------------------------------------------------- after the run
def write_plots(run_dir: Path, tr: Optional[float] = None, timing: bool = True, pattern: bool = True) -> list[Path]:
    """Save the plots whose data exist into <run_dir>/plots/ (Agg canvas: no window, no pyplot state)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    run_dir = Path(run_dir)
    out_dir = run_dir / "plots"
    written = []
    tr = run_tr(run_dir, tr)
    if timing and (run_dir / "stage_timing_rt.csv").exists():
        if tr is None:
            log.warning("[PLOT] no TR known for %s; arrival plot skipped (pass --tr)", run_dir)
        else:
            fig = Figure(figsize=(10, 6))
            FigureCanvasAgg(fig)
            draw_arrival(fig, run_dir, tr)
            out_dir.mkdir(exist_ok=True)
            fig.savefig(out_dir / ARRIVAL_PNG, dpi=120)
            written.append(out_dir / ARRIVAL_PNG)
    if pattern and (run_dir / "decoder_pattern_rt.csv").exists():
        fig = Figure(figsize=(10, 6))
        FigureCanvasAgg(fig)
        draw_pattern(fig, run_dir)
        out_dir.mkdir(exist_ok=True)
        fig.savefig(out_dir / PATTERN_PNG, dpi=120)
        written.append(out_dir / PATTERN_PNG)
    for p in written:
        log.info("[PLOT] %s", p)
    return written


# ----------------------------------------------------------------------------- live
class LivePlots:
    """A daemon process that redraws the enabled plots from the run's CSVs every `interval_s` seconds.
    Rendering problems never reach the pipeline."""

    def __init__(self, run_dir: Path, tr: float, timing: bool, pattern: bool, interval_s: float = 2.0):
        self.args = (str(run_dir), float(tr), bool(timing), bool(pattern), float(interval_s))
        self._process = self._stop = None

    def start(self) -> None:
        if self._process is not None or not (self.args[2] or self.args[3]):
            return
        ctx = mp.get_context("spawn")
        self._stop = ctx.Event()
        self._process = ctx.Process(target=_live_main, args=(*self.args, self._stop), daemon=True)
        self._process.start()
        log.info("[PLOT] live plots started (pid=%s)", self._process.pid)

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._process is not None:
            self._process.join(timeout=3.0)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1.0)
        self._process = self._stop = None


def _live_main(run_dir: str, tr: float, timing: bool, pattern: bool, interval_s: float, stop_event) -> None:
    plog = logging.getLogger("decnef.qcplots")
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        plog.warning("[PLOT] live plots disabled; could not import matplotlib GUI: %s", exc)
        return
    plt.ion()
    figs = {}
    if timing:
        figs["timing"] = plt.figure("Arrival timing", figsize=(8, 5))
    if pattern:
        figs["pattern"] = plt.figure("Decoder pattern correlation", figsize=(8, 5))
    run = Path(run_dir)
    while not stop_event.is_set():
        for name, fig in figs.items():
            try:
                draw_arrival(fig, run, tr) if name == "timing" else draw_pattern(fig, run)
                fig.canvas.draw_idle()
            except Exception as exc:          # a half-written CSV row, a closed window, ...
                plog.debug("[PLOT] %s redraw skipped: %s", name, exc)
        plt.pause(interval_s)
    plt.close("all")

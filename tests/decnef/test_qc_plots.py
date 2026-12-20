"""QC plots: scanner-to-computer arrival timing and decoder-pattern correlation (live and after the run)."""
import csv
import multiprocessing as mp
import time

import nibabel as nib
import numpy as np
import pytest

import synth
from synth import N_VOL
from decnef import outputs, pipeline, qcplots, stages
from decnef.decoder import DecoderScorer

from test_stages_pipeline import make_state, make_subject, raw_volume, settings_for

needs_librtp = pytest.mark.skipif(not synth.librtp_loads(), reason="librtp cannot be loaded on this machine")


# ----------------------------------------------------------------------------- the correlation
def test_pattern_correlation_values():
    p = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    r, n = stages.pattern_correlation(3 * p + 7, p)
    assert r == pytest.approx(1.0) and n == 5
    assert stages.pattern_correlation(-p, p)[0] == pytest.approx(-1.0)
    covered = np.array([True, True, True, False, False])
    r, n = stages.pattern_correlation(np.array([1, 2, 3, 99, -99.0]), p, covered)
    assert r == pytest.approx(1.0) and n == 3                  # uncovered voxels are left out
    assert np.isnan(stages.pattern_correlation(np.ones(5), p)[0])
    assert np.isnan(stages.pattern_correlation(p[:2], p[:2])[0])


def test_pattern_source_nifti_or_roi_template(tmp_path):
    w = np.zeros((4, 4, 3), np.float32)
    w[1, 1, 1], w[2, 2, 1], w[2, 3, 2] = 1.0, -0.5, 2.0
    nib.save(nib.Nifti1Image(w, np.eye(4)), tmp_path / "dec.nii")
    pat = np.arange(48, dtype=np.float32).reshape(4, 4, 3)
    nib.save(nib.Nifti1Image(pat, np.eye(4)), tmp_path / "pattern.nii")
    sc = DecoderScorer(tmp_path / "dec.nii")
    np.testing.assert_array_equal(sc.pattern_values(tmp_path / "pattern.nii"), pat[sc.mask])
    assert sc.pattern_values() is None                           # a NIfTI decoder has no template column
    nib.save(nib.Nifti1Image(pat[:3], np.eye(4)), tmp_path / "bad.nii")
    with pytest.raises(ValueError, match="decoder grid"):
        sc.pattern_values(tmp_path / "bad.nii")
    idx = np.argwhere(w != 0)
    lines = ["4 4 3", str(len(idx))] + [f"{x+1} {y+1} {z+1} {w[x, y, z]} {pat[x, y, z]}" for x, y, z in idx] + ["0 0 0 0.5 0"]
    (tmp_path / "roi.txt").write_text("\n".join(lines) + "\n")
    roi = DecoderScorer(None, roi_txt=tmp_path / "roi.txt")
    np.testing.assert_array_equal(roi.pattern_values(), pat[roi.mask])
    flat = [f"{x+1} {y+1} {z+1} {w[x, y, z]} 0" for x, y, z in idx]
    (tmp_path / "roi0.txt").write_text("\n".join(["4 4 3", str(len(idx))] + flat + ["0 0 0 0 0"]) + "\n")
    assert DecoderScorer(None, roi_txt=tmp_path / "roi0.txt").pattern_values() is None   # zeros: no pattern


def test_process_volume_logs_the_pattern_correlation(tmp_path):
    lay, dec = make_subject(tmp_path)
    shape = nib.load(dec).shape
    pat = np.zeros(shape, np.float32)
    pat[2, 2, 1], pat[3, 3, 1] = 1.0, 3.0
    nib.save(nib.Nifti1Image(pat, nib.load(dec).affine), tmp_path / "pattern.nii")
    settings = settings_for(lay, dec)
    st = make_state(lay, settings, dec)
    st.pattern = st.scorer.pattern_values(tmp_path / "pattern.nii")
    for v in (1, 2, 3):
        msg = pipeline.process_volume(st, raw_volume(lay, v, 100.0 + v), v, 10.0 + v)
    rows = list(csv.DictReader(open(lay.pattern_csv)))
    assert [r["volume_idx"] for r in rows] == ["1", "2", "3"] and list(rows[0]) == outputs.PATTERN_COLUMNS
    assert all(r["n_voxels"] == "2" for r in rows) and "pattern_r" in msg
    assert [r["stage"] for r in rows] == ["background", "background", "cue"]


# ----------------------------------------------------------------------------- arrival timing
def _timing_csv(run_dir, times):
    run_dir.mkdir(parents=True, exist_ok=True)
    for v, t in times:
        outputs.append_stage_timing(run_dir / "stage_timing_rt.csv", v, {"event_timestamp": t}, {}, t + 0.3)


def test_arrival_table_gaps_lateness_and_schedule_offset(tmp_path):
    tr = 1.0
    # vols 1-3 listed together at startup, then live: on time, late (2.0 s), on time, a skipped volume (7 missing)
    times = [(1, 100.0), (2, 100.0), (3, 100.0), (4, 101.0), (5, 103.0), (6, 104.0), (8, 106.0)]
    _timing_csv(tmp_path, times)
    d = qcplots.arrival_table(tmp_path, tr)
    np.testing.assert_allclose(d["gap"][1:], [0, 0, 1, 2, 1, 1])     # vol 8: 2 s over 2 volumes
    assert d["bunched"].tolist() == [False, True, True, False, False, False, False]
    assert d["late"].tolist() == [False, False, False, False, True, False, False]
    # schedule anchored at vol 4, the first that arrived on its own: 5 is 1 s late, 6 too, 8 (2 TRs on) too
    assert np.isnan(d["offset"][:3]).all()
    np.testing.assert_allclose(d["offset"][3:], [0.0, 1.0, 1.0, 1.0])


def test_write_plots_and_cli(tmp_path):
    run = tmp_path / "run"
    _timing_csv(run, [(v, 100.0 + 1.2 * v) for v in range(1, 20)])
    for v in range(1, 20):
        outputs.append_pattern(run / "decoder_pattern_rt.csv", v, np.sin(v / 3), 50, v > 3, "cue" if v % 2 else "fb")
        outputs.append_coverage(run / "coverage_rt.csv", v, 1.0, 0.9, 0.95, 0.9 - 0.01 * v)
    written = qcplots.write_plots(run, tr=1.2)
    assert [p.name for p in written] == [qcplots.ARRIVAL_PNG, qcplots.PATTERN_PNG]
    assert all(p.stat().st_size > 10_000 for p in written)
    (run / "plots").joinpath(qcplots.ARRIVAL_PNG).unlink()
    (run / "session_metadata.json").write_text('{"tr": 1.2}')
    from decnef.cli import main
    assert main(["plot", str(run)]) == 0 and (run / "plots" / qcplots.ARRIVAL_PNG).exists()
    assert main(["plot", str(tmp_path / "empty")]) == 1


def test_live_plots_process_starts_and_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")                  # the spawned child inherits it: no window in tests
    _timing_csv(tmp_path, [(v, 100.0 + v) for v in range(1, 6)])
    live = qcplots.LivePlots(tmp_path, 1.0, timing=True, pattern=True, interval_s=0.2)
    live.start()
    time.sleep(2.0)
    proc = live._process
    assert proc is not None and proc.is_alive()
    live.stop()
    assert not proc.is_alive()


# ----------------------------------------------------------------------------- a whole run
@needs_librtp
def test_run_writes_timing_and_pattern_plots(tmp_path, monkeypatch):
    synth.install_dcm2niix_stub(tmp_path, monkeypatch)
    from decnef.layout import RunLayout

    lay, decoder, vols = synth.make_subject(tmp_path)
    synth.stage_run(lay, "907", vols)
    dec_img = nib.load(decoder)
    pattern = tmp_path / "pattern.nii"
    nib.save(nib.Nifti1Image(vols[0], dec_img.affine), pattern)         # a stand-in "training pattern"
    settings = synth.new_settings(lay, decoder, **{"qc.timing_plot": True, "qc.pattern_correlation": True,
                                                   "decoder.pattern": str(pattern)})
    lay_new = RunLayout(lay.base_data, "99", "1", "907", incoming_root=lay.incoming_root)
    seen, msgs, code = synth.run_until(mp.get_context("spawn"), synth.new_pipeline, (settings, lay_new), N_VOL, timeout=120)
    assert code == 0 and len(seen) == N_VOL
    assert len(list(csv.DictReader(open(lay_new.pattern_csv)))) == N_VOL
    assert len(list(csv.DictReader(open(lay_new.stage_timing_csv)))) == N_VOL
    plots = lay_new.run_dir / "plots"
    assert (plots / qcplots.ARRIVAL_PNG).exists() and (plots / qcplots.PATTERN_PNG).exists()

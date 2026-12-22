import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from decnef import config as C
from decnef.decoder import DecoderScorer
from decnef.events import ScoreEvent, StageSchedule
from decnef.layout import RunLayout
from decnef import outputs

MINIMAL = {"paths": {"base_data": "/data"}, "pipeline": {"TR": 1.4}, "decoder": {"template": "dec.nii"}}


# ----------------------------------------------------------------------------- config
def test_minimal_config_builds_with_documented_defaults():
    s = C.from_dict(MINIMAL)
    assert s.pipeline.TR == 1.4 and s.pipeline.analysis_space == "mni" and s.pipeline.censor.fd.thr == 0.3
    assert s.physio.enable is False and s.pipeline.motion.max_poly_order == math.inf
    assert s.paths.base_data == Path("/data") and s.decoder.template == Path("dec.nii")


@pytest.mark.parametrize("bad, msg", [
    ({"pipeline": {"TR": 1.4}}, "paths"),
    ({"paths": {"base_data": "/d"}, "pipeline": {}}, "pipeline.TR"),
    ({**MINIMAL, "decoder": {}}, "decoder.template"),
    ({**MINIMAL, "pipeline": {"TR": 1.4, "analysis_space": "mars"}}, "analysis_space"),
    ({**MINIMAL, "pipeline": {"TR": 1.4, "typo": 1}}, "unknown key"),
    ({**MINIMAL, "physio": {"listener": True}}, "physio.listener"),
    ({**MINIMAL, "pipeline": {"TR": 1.4, "mask": {"analysis_mask": "custom"}}}, "mask.file"),
])
def test_missing_or_invalid_values_are_errors(bad, msg):
    with pytest.raises(C.ConfigError, match=msg):
        C.from_dict(bad)


def test_overrides_file_round_trip_and_case_folding(tmp_path):
    f = tmp_path / "decnef.yaml"
    f.write_text("paths: {base_data: /data}\npipeline: {TR: 1.4, analysis_space: T1, motion: {max_poly_order: inf}}\n"
                 "decoder: {template: dec.nii}\nstages: {baseline_trs: 2, cycle: [[iti, 3], [cue, 4]], n_cycles: 5}\n")
    s = C.load_settings(f, overrides=["pipeline.censor.fd.thr=0.5", "physio.enable=true", "qc.stream_kind=reg"])
    assert s.pipeline.analysis_space == "t1" and s.pipeline.censor.fd.thr == 0.5 and s.physio.enable is True
    assert s.stages.cycle == [["iti", 3], ["cue", 4]] and s.qc.stream_kind == "reg"
    out = tmp_path / "copy.json"
    C.write_config_file(out, s)
    again = C.from_dict(json.loads(out.read_text()))
    assert again.to_dict() == s.to_dict() and again.pipeline.motion.max_poly_order == math.inf


def test_override_none_is_a_choice_where_the_key_allows_it(tmp_path):
    """`--set pipeline.motion.mot_reg=none` is the choice "none" (GLM without motion regressors), not null;
    elsewhere none still means null."""
    f = tmp_path / "decnef.yaml"
    f.write_text("paths: {base_data: /data}\npipeline: {TR: 1.0}\ndecoder: {template: dec.nii, roi_txt: r.txt}\n")
    s = C.load_settings(f, overrides=["pipeline.motion.mot_reg=none", "decoder.roi_txt=none"])
    assert s.pipeline.motion.mot_reg == "none" and s.decoder.roi_txt is None
    assert C.load_settings(f, overrides=["pipeline.motion.mot_reg=None"]).pipeline.motion.mot_reg == "none"


def test_migrate_legacy_settings_covers_every_regressor_setting(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rt_global_settings import RegressorSettings

    old = RegressorSettings().to_json_dict()
    new = C.migrate_legacy(old, base_data="/data", incoming_root="/in", decoder_template="dec.nii")
    s = C.from_dict(new)
    assert s.pipeline.TR == old["TR"] and s.pipeline.censor.dvars.warmup == old["dvars_warmup"]
    assert s.qc.stream_kind == "mc"   # old 'unwarped' alias
    assert s.physio.enable == old["enable_biopac_physio"]
    assert C.migrate_legacy({"made_up": 1})["pipeline"] == {}          # ignored, like the old loader did
    with pytest.raises(C.ConfigError, match="no equivalent"):
        C.migrate_legacy({"made_up": 1}, unknown="error")


# ----------------------------------------------------------------------------- layout
def test_layout_paths_and_no_side_effects(tmp_path):
    lay = RunLayout(tmp_path, "01", "3", "4", ap_block=7, pa_block=8)
    assert lay.run_dir == tmp_path / "sub-01" / "3" / "func" / "4"
    assert lay.fmap_dir.name == "pair-ap007_pa008" and lay.trans_dir == tmp_path / "sub-01/3/func/trans"
    assert lay.mc_nii(12).name == "vol_00012_mc.nii" and lay.space_nii("mni", 3, original=True).name == "vol_00003_mni_orig.nii"
    assert not lay.run_dir.exists()          # properties never create directories
    lay.create_run_dirs()
    assert lay.raw_dir.is_dir() and lay.mc_dir.is_dir()
    assert lay.other_run("9").run_dir.name == "9"
    with pytest.raises(ValueError):
        RunLayout(tmp_path, "01", "3", "4", ap_block=7)


# ----------------------------------------------------------------------------- outputs
def test_csv_writers_match_original_columns(tmp_path):
    outputs.append_score(tmp_path / "scores.csv", 1, 0.5, None, True, 10.0, "cue")
    outputs.append_regression_status(tmp_path / "status.csv", 1, 0.1, 2.0, float("nan"), 0, 0, True, False)
    outputs.append_motion(tmp_path / "motion_rt.1D", np.arange(6, dtype=float))
    rows = list(csv.DictReader(open(tmp_path / "scores.csv")))
    assert list(rows[0]) == ["volume_idx", "timestamp", "score_raw", "score_original", "reg_ready", "event_type"]
    assert rows[0]["reg_ready"] == "1" and rows[0]["event_type"] == "cue"
    assert (tmp_path / "motion_rt.1D").read_text().strip() == "0.000000 1.000000 2.000000 3.000000 4.000000 5.000000"


def test_metadata_merge_is_atomic_and_shallow(tmp_path):
    p = tmp_path / "session_metadata.json"
    outputs.write_metadata(p, {"a": {"x": 1}, "b": 2})
    outputs.write_metadata(p, {"a": {"y": 2}})
    assert outputs.read_metadata(p) == {"a": {"y": 2}, "b": 2}
    assert not (tmp_path / ".session_metadata.json").exists()


def test_reference_score_stats_drop_first_reg_ready(tmp_path):
    for v, ready in [(1, 0), (2, 1), (3, 1), (4, 1)]:
        outputs.append_score(tmp_path / "scores.csv", v, float(v), reg_ready=bool(ready), timestamp=0.0)
        outputs.append_regression_status(tmp_path / "regression_status_rt.csv", v, 0, 0, 0, 0, 0, bool(ready), False)
    stats = outputs.load_reference_score_stats(tmp_path, "7")
    assert stats["n"] == 2 and stats["mean"] == 3.5 and stats["skipped_first_reg_ready"] and stats["run"] == "7"


# ----------------------------------------------------------------------------- decoder
def test_decoder_nifti_and_roi_formats_and_shape_check(tmp_path):
    import nibabel as nib

    w = np.zeros((3, 3, 3), dtype=np.float32); w[1, 1, 1] = 2.0; w[0, 0, 0] = -1.0
    nib.save(nib.Nifti1Image(w, np.eye(4)), tmp_path / "dec.nii")
    vol = np.ones((3, 3, 3), dtype=np.float32) * 3
    assert DecoderScorer(tmp_path / "dec.nii").score_from_array(vol) == 3.0
    roi = tmp_path / "roi.txt"
    roi.write_text("3 3 3\n2\n2 2 2 2.0 0\n1 1 1 -1.0 0\n0 0 0 0.25 0\n")
    assert DecoderScorer(tmp_path / "dec.nii", roi_txt=roi).score_from_array(vol) == 3.25
    with pytest.raises(ValueError, match="does not match decoder grid"):
        DecoderScorer(tmp_path / "dec.nii").score_from_array(np.ones((4, 3, 3)))
    with pytest.raises(FileNotFoundError):
        DecoderScorer(tmp_path / "missing.nii")


# ----------------------------------------------------------------------------- events
def test_score_event_requires_kind_source_and_reg_ready():
    ev = ScoreEvent.from_message({"kind": "score", "source": "pipeline", "volume_idx": 3, "score_raw": 0.1,
                                  "reg_ready": True, "stage": "cue", "extra": 1})
    assert ev.volume_idx == 3 and ev.reg_ready is True and ev.meta == {"extra": 1}
    assert ScoreEvent.from_message(ev.to_message()) == ev
    for bad in ({"volume_idx": 1}, {"kind": "score", "source": "pipeline", "volume_idx": 1}, {"kind": "x", "source": "s"}):
        with pytest.raises(ValueError):
            ScoreEvent.from_message(bad)


def test_stage_schedule_labels_and_windows():
    s = StageSchedule(skip_first_trs=2, baseline_trs=3, cycle=[("iti", 1), ("cue", 2), ("feedback", 1)], n_cycles=2)
    assert [s.label_for_volume(v) for v in range(1, 16)] == (
        ["background"] * 5 + ["iti", "cue", "cue", "feedback", "iti", "cue", "cue", "feedback", "post_task", "post_task"])
    assert s.windows()[0] == {"cycle": 0, "stage": "background", "start_tr": 1, "end_tr": 3}
    assert s.windows()[-1] == {"cycle": 2, "stage": "feedback", "start_tr": 11, "end_tr": 11}
    assert StageSchedule(cycle=[("rest", 1)]).label_for_volume(99) == "rest"
    assert StageSchedule().label_for_volume(5) is None


def test_incoming_watcher_handles_created_closed_and_moved_events(tmp_path):
    """macOS mode (FSEvents: no close events): `created` enqueues; a file renamed into the folder arrives as moved."""
    from watchdog.events import FileClosedEvent, FileCreatedEvent, FileMovedEvent

    from decnef.ingest import IncomingWatcher

    w = IncomingWatcher(4, wait_for_close=False)
    w.on_created(FileCreatedEvent(str(tmp_path / "001_000004_000002.dcm")))
    w.on_moved(FileMovedEvent(str(tmp_path / ".staging" / "x.dcm"), str(tmp_path / "001_000004_000001.dcm")))
    w.on_closed(FileClosedEvent(str(tmp_path / "001_000004_000002.dcm")))          # duplicate: ignored
    w.on_moved(FileMovedEvent(str(tmp_path / "a"), str(tmp_path / "001_000005_000001.dcm")))   # other run: ignored
    assert w.next_pending()[0] == 1 and w.next_pending()[0] == 2 and w.next_pending() is None
    assert w.event_timestamp(1) is not None and w.event_timestamp(2) is not None and w.event_timestamp(3) is None
    assert w.event_timestamp(1) >= w.event_timestamp(2)        # 1 was moved in after 2 was created


def _watch(folder, run_id):
    """A real observer on `folder` (as the pipeline arms it) feeding an IncomingWatcher."""
    from decnef.ingest import IncomingWatcher, make_observer

    watcher = IncomingWatcher(run_id)
    observer = make_observer()
    observer.schedule(watcher, str(folder), recursive=False)
    observer.start()
    return watcher, observer


def _wait_for(watcher, n, timeout=5.0):
    import time

    got, t_end = [], time.time() + timeout
    while len(got) < n and time.time() < t_end:
        item = watcher.next_pending(timeout=0.1)
        if item is not None:
            got.append(item[0])
    return got


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="inotify: Linux waits for `closed`/`moved`, never `created`")
def test_real_observer_sees_files_written_in_place_and_renamed_in(tmp_path):
    """What actually reaches the watcher from inotify, not hand-built events. The simulator and replay stage
    each DICOM in a sibling folder and os.replace it in: with watchdog's default observer that arrives as
    `created` (ignored on Linux) and every volume after the startup listing was lost. A file written in place
    (the scanner over Samba) arrives as `closed`; a rename inside the folder as `moved`."""
    import os

    incoming, staging = tmp_path / "incoming", tmp_path / "incoming_staging"
    incoming.mkdir(), staging.mkdir()
    watcher, observer = _watch(incoming, 4)
    try:
        (staging / "001_000004_000001.dcm").write_bytes(b"x" * 1000)              # simulator / replay: rename in
        os.replace(staging / "001_000004_000001.dcm", incoming / "001_000004_000001.dcm")
        with open(incoming / "001_000004_000002.dcm", "wb") as f:                # scanner: written in place
            f.write(b"x" * 1000)
        (incoming / "001_000004_000003.dcm.part").write_bytes(b"x" * 1000)         # rename inside the folder
        os.replace(incoming / "001_000004_000003.dcm.part", incoming / "001_000004_000003.dcm")
        (staging / "001_000005_000001.dcm").write_bytes(b"x")                      # another run: ignored
        os.replace(staging / "001_000005_000001.dcm", incoming / "001_000005_000001.dcm")
        assert sorted(_wait_for(watcher, 3)) == [1, 2, 3]
        assert _wait_for(watcher, 1, timeout=0.5) == []                            # no duplicates, no run 5
        assert all(watcher.event_timestamp(s) is not None for s in (1, 2, 3))
    finally:
        observer.stop()
        observer.join(timeout=5)


def test_rescan_queues_only_missed_files_that_are_no_longer_being_written(tmp_path):
    """The safety net behind a missed file event: a DICOM nobody queued is picked up by re-listing the folder,
    but only once its mtime is `min_age_s` old (a Samba write can take seconds); queued scans are not touched."""
    import os
    import time

    from decnef.ingest import IncomingWatcher, rescan_for_missed

    w = IncomingWatcher(4, wait_for_close=True)
    old = time.time() - 10
    for scan in (1, 2, 3):
        path = tmp_path / f"001_000004_00000{scan}.dcm"
        path.write_bytes(b"x")
        os.utime(path, (old, old))
    (tmp_path / "001_000004_000004.dcm").write_bytes(b"x")                         # still being written (fresh mtime)
    (tmp_path / "001_000005_000001.dcm").write_bytes(b"x")                         # another run
    w.enqueue(tmp_path / "001_000004_000001.dcm")                                  # seen by its event
    assert w.next_pending()[0] == 1
    assert rescan_for_missed(w, tmp_path, 4, min_age_s=1.0) == [2, 3]
    assert rescan_for_missed(w, tmp_path, 4, min_age_s=1.0) == []                  # already queued
    assert w.next_pending()[0] == 2 and w.next_pending()[0] == 3 and w.next_pending() is None
    assert rescan_for_missed(w, tmp_path, 4, min_age_s=0.0) == [4]


def test_incoming_watcher_linux_mode_waits_for_close(tmp_path):
    """Linux mode (inotify): `created` is ignored (the file may be half written), `closed` and moved-in enqueue,
    including an unmatched moved-to (empty source), as the full inotify emitter reports a rename from an
    unwatched folder."""
    from watchdog.events import FileClosedEvent, FileCreatedEvent, FileMovedEvent

    from decnef.ingest import IncomingWatcher

    w = IncomingWatcher(4, wait_for_close=True)
    w.on_created(FileCreatedEvent(str(tmp_path / "001_000004_000002.dcm")))
    assert w.next_pending() is None
    w.on_closed(FileClosedEvent(str(tmp_path / "001_000004_000002.dcm")))
    w.on_moved(FileMovedEvent("", str(tmp_path / "001_000004_000001.dcm")))
    w.on_moved(FileMovedEvent(str(tmp_path / "001_000004_000003.dcm"), ""))       # moved out: ignored
    assert w.next_pending()[0] == 1 and w.next_pending()[0] == 2 and w.next_pending() is None


def test_observer_sees_files_renamed_in_from_a_sibling_folder(tmp_path):
    """The simulator / replay stage each DICOM in `<incoming>_staging` and os.replace it in: the watcher must get
    it on this platform's real observer (on Linux the default inotify emitter reports it only as `created`)."""
    import os

    from decnef.ingest import IncomingWatcher, make_observer

    incoming, staging = tmp_path / "incoming", tmp_path / "incoming_staging"
    incoming.mkdir()
    staging.mkdir()
    w = IncomingWatcher(4)
    obs = make_observer()
    obs.schedule(w, str(incoming), recursive=False)
    obs.start()
    try:
        for v in (1, 2):
            tmp = staging / f"001_000004_{v:06d}.dcm"
            tmp.write_bytes(b"x")
            os.replace(tmp, incoming / tmp.name)
        got = [w.next_pending(timeout=5.0) for _ in range(2)]
    finally:
        obs.stop()
        obs.join(timeout=5)
    assert [g[0] if g else None for g in got] == [1, 2]


def test_stage_timing_row_has_every_column_and_derived_waits(tmp_path):
    import csv

    from decnef import outputs

    path = tmp_path / "stage_timing_rt.csv"
    stamps = {"event_timestamp": 10.0, "submit_timestamp": 10.1, "compute_start_timestamp": 10.2, "volume_timestamp": 10.2,
              "compute_end_timestamp": 10.3, "commit_start_timestamp": 10.35}
    outputs.append_stage_timing(path, 7, stamps, {"unwarp": 0.01, "mc": 0.05, "score": 0.002}, commit_end=10.5)
    outputs.append_stage_timing(path, 8, {}, {}, commit_end=11.0)       # startup-listed volume: no event stamp
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0]) == outputs.STAGE_TIMING_COLUMNS
    r = rows[0]
    assert abs(float(r["event_to_submit_s"]) - 0.1) < 1e-6 and abs(float(r["submit_to_compute_s"]) - 0.1) < 1e-6
    assert abs(float(r["dicom_s"]) - 0.1) < 1e-6 and abs(float(r["compute_to_commit_s"]) - 0.05) < 1e-6
    assert abs(float(r["commit_s"]) - 0.15) < 1e-6 and abs(float(r["event_to_done_s"]) - 0.5) < 1e-6
    assert r["mc_s"] == "0.050000" and r["censor_s"] == ""
    assert rows[1]["event_timestamp"] == "" and rows[1]["event_to_done_s"] == "" and rows[1]["commit_end_timestamp"] == "11.000000"


def test_cli_reads_arguments_from_a_file(tmp_path):
    from decnef.cli import build_parser

    f = tmp_path / "r.args"
    f.write_text("# a comment\n--config configs/minjoo.yaml\n--sub 99988 --day 8   # trailing comment\n--ap-block 2 --pa-block 3\n"
                 "--set 'decoder.template=/p/with space/d.nii'\n--dicom-dir /d --run 4 --replay-run 902 --out /o\n")
    a = build_parser().parse_args(["replay", f"@{f}", "--max-volumes", "40"])
    assert (a.sub, a.day, a.ap_block, a.pa_block, a.run, a.replay_run, a.max_volumes) == ("99988", "8", 2, 3, 4, 902, 40)
    assert a.overrides == ["decoder.template=/p/with space/d.nii"] and str(a.out) == "/o"
    b = build_parser().parse_args(["replay", f"@{f}", "--replay-run", "905"])       # later flags override the file
    assert b.replay_run == 905


def test_running_voxel_zscore_matches_the_expanding_window():
    """pipeline.voxel_zscore: volume t is z-scored per voxel against volumes 1..t (population SD); flat voxels and
    the first volume give 0."""
    from decnef.stages import RunningZScore

    rng = np.random.default_rng(0)
    vols = rng.normal(100, 5, (12, 4, 3, 2))
    vols[:, 0, 0, 0] = 7.0                               # a constant voxel
    z = RunningZScore()
    out = np.stack([z.apply(v) for v in vols])
    assert np.all(out[0] == 0) and np.all(out[:, 0, 0, 0] == 0)
    for t in range(1, 12):
        seen = vols[: t + 1]
        sd = seen.std(axis=0)
        expect = np.where(sd > 1e-6, (vols[t] - seen.mean(axis=0)) / np.where(sd > 1e-6, sd, 1), 0)
        np.testing.assert_allclose(out[t], expect, rtol=1e-5, atol=1e-5)


def test_glm_wait_volumes_decouples_the_glm_warmup_from_voxel_normalisation(tmp_path):
    f = tmp_path / "decnef.yaml"
    f.write_text("paths: {base_data: /data}\npipeline: {TR: 1.0, voxel_norm_ref_volumes: 20, voxel_zscore: true,\n"
                 "  motion: {mot_reg: none, max_poly_order: 1, glm_wait_volumes: 3}, nuisance: {use_wm: false, use_vent: false}}\n"
                 "decoder: {template: dec.nii}\n")
    s = C.load_settings(f)
    assert s.pipeline.motion.glm_wait_volumes == 3 and s.pipeline.voxel_zscore is True
    from decnef.simulate import SimulationConfig, reg_ready_from
    assert reg_ready_from(s, SimulationConfig(level="scores")) == 4          # RtpRegress: wait 3 volumes (constant + linear + 1), fit from volume 4
    s.pipeline.motion.glm_wait_volumes = None
    assert reg_ready_from(s, SimulationConfig(level="scores")) == 20         # the old coupling: 20 - 1, then one more
    with pytest.raises(C.ConfigError):
        C.load_settings(f, overrides=["pipeline.motion.glm_wait_volumes=-1"])

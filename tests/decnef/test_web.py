"""`decnef web`: the dashboard server (standard library only). Reads run folders incrementally, edits configs
through the pipeline's validation, marks events, starts/stops jobs as separate process groups."""
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from decnef import outputs
from decnef.web import server as W

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def app(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy(REPO / "configs" / "phantom.yaml", configs / "phantom.yaml")
    run = tmp_path / "watch" / "sub-1" / "1" / "func" / "4"
    run.mkdir(parents=True)
    (run / "session_metadata.json").write_text(json.dumps({"tr": 1.0, "settings": {"pipeline": {"motion": {"max_poly_order": float("inf")}}}}))
    launchers = tmp_path / "launchers.yaml"
    launchers.write_text(f"sleeper:\n  label: a task that sleeps\n  fields: [sub, seconds]\n"
                         f"  command: [\"{sys.executable}\", \"-c\", \"import time; print('task {{sub}}', flush=True); time.sleep({{seconds}})\"]\n")
    return W.Dashboard(configs, tmp_path / "jobs", watch=[tmp_path / "watch"], launchers_file=launchers, token="tok"), run


# ----------------------------------------------------------------------------- helpers
def test_json_safe_and_schema():
    assert W.json_safe({"a": float("inf"), "b": [float("nan"), 1.0], "c": -float("inf")}) == {"a": "inf", "b": [None, 1.0], "c": "-inf"}
    schema = {f["key"]: f for f in W.config_schema()}
    pipe = {f["key"]: f for f in schema["pipeline"]["fields"]}
    assert pipe["pipeline.analysis_space"]["kind"] == "choice" and "mni" in pipe["pipeline.analysis_space"]["choices"]
    assert pipe["pipeline.TR"]["required"] and pipe["pipeline.registration_threads"]["kind"] == "int"
    assert "repeatable" in pipe["pipeline.registration_threads"]["help"]
    assert schema["stages"]["optional"] and schema["stages"]["kind"] == "section"


def test_read_new_rows_is_incremental_and_skips_partial_lines(tmp_path):
    p = tmp_path / "fd_rt.csv"
    outputs.append_fd(p, 1, 0.1)
    first = W.read_new_rows(p, 0)
    assert first["header"] == ["volume_idx", "fd"] and first["rows"] == [["1", "0.1"]]
    with open(p, "a") as f:
        f.write("2,0.2\n3,0.")                             # volume 3 is still being written
    second = W.read_new_rows(p, first["offset"])
    assert second["rows"] == [["2", "0.2"]] and "header" not in second
    with open(p, "a") as f:
        f.write("3\n")
    assert W.read_new_rows(p, second["offset"])["rows"] == [["3", "0.3"]]
    assert W.read_new_rows(tmp_path / "missing.csv", 0)["missing"]


def test_slice_png(tmp_path):
    vol = tmp_path / "mc" / "vol_00007_mc.nii"
    vol.parent.mkdir()
    nib.save(nib.Nifti1Image(np.random.default_rng(0).normal(100, 10, (20, 24, 12)).astype(np.float32), np.diag([3, 3, 4, 1])), vol)
    assert W.latest_volume(tmp_path, "mc") == vol
    img = W.slice_montage(vol, height=80)
    assert img.dtype == np.uint8 and img.shape[0] == 80
    png = W.png_gray(img)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    idat = png[png.index(b"IDAT") + 4: png.index(b"IEND") - 8]
    assert (w, h) == (img.shape[1], img.shape[0]) and len(zlib.decompress(idat)) == h * (w + 1)


# ----------------------------------------------------------------------------- the dashboard
def test_runs_marks_and_path_guard(app, tmp_path):
    dash, run = app
    assert [r["path"] for r in dash.list_runs()] == [str(run.resolve())]
    with pytest.raises(PermissionError):
        dash.check_run_dir(str(tmp_path / "configs"))
    outputs.append_fd(run / "fd_rt.csv", 12, 0.1)
    row = dash.mark(run, "participant   moved\n")
    assert row["volume_idx"] == 12 and row["note"] == "participant moved"
    rows = W.read_new_rows(run / "marks.csv", 0)
    assert rows["header"] == W.MARKS_COLUMNS and rows["rows"][0][0] == "12"


def test_custom_launcher_job_start_and_stop(app):
    dash, _ = app
    job = dash.start_job("sleeper", {"sub": "07", "seconds": "60"})
    with pytest.raises(RuntimeError, match="already running"):
        dash.start_job("sleeper", {"sub": "08", "seconds": "1"})
    time.sleep(1.0)
    assert job.alive() and "task 07" in job.log_path.read_text()
    job.stop()
    for _ in range(50):
        if not job.alive():
            break
        time.sleep(0.1)
    assert not job.alive() and job.to_dict()["stop_requested"]
    with pytest.raises(ValueError, match="needs the field"):
        dash.start_job("sleeper", {"sub": "09"})


def test_builtin_command_lines(tmp_path):
    form = {"config": "/c/p.yaml", "sub": "1", "day": "2", "run": "3", "ap_block": "4", "pa_block": "5"}
    run = W.builtin_command("decnef_run", dict(form, incoming="/in"), tmp_path)
    assert run[1:4] == ["-m", "decnef.cli", "run"] and run[run.index("--ap-block") + 1] == "4" and run[-1] == "/in"
    rep = W.builtin_command("decnef_replay", dict(form, dicom_dir="/d", replay_run="906", max_volumes="10"), tmp_path)
    assert rep[rep.index("--out") + 1] == str(tmp_path) and rep[rep.index("--replay-run") + 1] == "906"
    # I24: the dashboard's replay command line is one `decnef replay` accepts
    from decnef.cli import build_parser
    a = build_parser().parse_args(rep[3:])
    assert (a.run, a.replay_run, a.max_volumes, str(a.dicom_dir), a.ap_block) == (3, 906, 10, "/d", 4)
    with pytest.raises(ValueError, match="replay_run"):
        W.builtin_command("decnef_replay", dict(form, dicom_dir="/d"), tmp_path)
    sim = W.builtin_command("decnef_simulate", form, tmp_path)
    build_parser().parse_args(sim[3:])


# ----------------------------------------------------------------------------- over HTTP
@pytest.fixture
def http(app):
    dash, run = app
    srv = W.make_server(dash, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None, token="tok"):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"X-Decnef-Token": token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    yield call, dash, run
    srv.shutdown()
    srv.server_close()


def test_http_token_static_and_series(http):
    call, dash, run = http
    assert call("/api/status", token="wrong")[0] == 401
    status, body, _ = call("/")
    assert status == 200 and b"decnef" in body
    assert call("/static/app.js")[0] == 200 and call("/static/../server.py")[0] == 404
    meta = json.loads(call(f"/api/meta?run={run}")[1])
    assert meta["settings"]["pipeline"]["motion"]["max_poly_order"] == "inf"     # valid JSON for the browser
    outputs.append_fd(run / "fd_rt.csv", 1, 0.2)
    first = json.loads(call(f"/api/series?run={run}")[1])
    assert first["fd_rt.csv"]["rows"] == [["1", "0.2"]] and first["scores.csv"]["missing"]
    outputs.append_fd(run / "fd_rt.csv", 2, 0.3)
    offsets = json.dumps({"fd_rt.csv": first["fd_rt.csv"]["offset"]})
    second = json.loads(call(f"/api/series?run={run}&offsets={urllib.request.quote(offsets)}")[1])
    assert second["fd_rt.csv"]["rows"] == [["2", "0.3"]]
    assert call("/api/series?run=/etc")[0] == 403


def test_http_config_edit_validate_save(http):
    call, dash, run = http
    loaded = json.loads(call("/api/config?name=phantom.yaml")[1])
    assert loaded["error"] is None
    values = loaded["values"]
    values["pipeline"]["analysis_space"] = "talairach"
    bad = json.loads(call("/api/config/validate", {"values": values})[1])
    assert not bad["ok"] and "talairach" in bad["error"]
    assert call("/api/config/save", {"name": "new.yaml", "values": values})[0] == 400     # invalid: nothing written
    assert not (dash.configs_dir / "new.yaml").exists()
    values["pipeline"]["analysis_space"] = "epi"
    values["pipeline"]["TR"] = 2.0
    assert call("/api/config/save", {"name": "new.yaml", "values": values})[0] == 200
    from decnef.config import load_settings
    assert load_settings(dash.configs_dir / "new.yaml").pipeline.TR == 2.0
    assert call("/api/config/save", {"name": "new.yaml", "values": values})[0] == 400     # exists, no overwrite
    assert call("/api/config/save", {"name": "new.yaml", "values": values, "overwrite": True})[0] == 200
    assert list(dash.configs_dir.glob("new.yaml.bak-*"))
    assert call("/api/config/save", {"name": "../evil.yaml", "values": values})[0] == 400
    marked = json.loads(call("/api/mark", {"run": str(run), "note": "cough"})[1])
    assert marked["note"] == "cough"


# ----------------------------------------------------------------------------- C10: job priority
def test_jobs_start_at_the_priority_decnef_web_was_launched_with(tmp_path, http):
    """The dashboard must not renice its process: jobs inherit it (the pipeline ran at nice 15). Started
    through a request thread (which lowers its own priority on Linux), the job still has our niceness."""
    call, dash, _ = http
    launchers = tmp_path / "nice.yaml"
    launchers.write_text(f"nice:\n  label: prints its niceness\n  fields: []\n"
                         f"  command: [\"{sys.executable}\", \"-c\", \"import os; print('NICE', os.nice(0), flush=True)\"]\n")
    dash.custom_launchers = dash._load_launchers(launchers)
    dash.launchers["nice"] = {"label": "nice", "fields": []}
    status, body, _ = call("/api/jobs/start", {"launcher": "nice", "form": {}})
    assert status == 200, body
    job = dash.jobs[json.loads(body)["id"]]
    for _ in range(100):
        if not job.alive():
            break
        time.sleep(0.05)
    line = [ln for ln in job.log_path.read_text().splitlines() if ln.startswith("NICE")][0]
    assert int(line.split()[1]) == os.nice(0)


def test_serve_does_not_renice_the_process(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(W.os, "nice", lambda n: called.append(n))
    monkeypatch.setattr(W, "make_server", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        W.serve(tmp_path / "configs", tmp_path / "jobs", open_browser=False)
    assert called == []


# ----------------------------------------------------------------------------- I27
def test_read_new_rows_offsets_are_robust(tmp_path):
    p = tmp_path / "fd_rt.csv"
    p.write_text("volume_idx,fd\n1,0.1\n2,0.2\n")
    first = W.read_new_rows(p, 0)
    assert first["from"] == 0 and len(first["rows"]) == 2
    again = W.read_new_rows(p, first["offset"])
    assert again["rows"] == [] and again["from"] == first["offset"] and "reset" not in again
    # replaced by a longer file: the old offset falls mid-line -> restart with the header
    p.write_text("volume_idx,fd\n10,0.55555\n11,0.6\n12,0.7\n")
    r = W.read_new_rows(p, first["offset"])
    assert r["reset"] and r["header"] == ["volume_idx", "fd"] and [row[0] for row in r["rows"]] == ["10", "11", "12"]
    assert W.read_new_rows(p, 10_000)["reset"] and W.read_new_rows(p, -5)["reset"]


def test_config_in_use_guard_compares_resolved_paths(app, tmp_path):
    dash, _ = app
    launchers = tmp_path / "cfg_launcher.yaml"
    launchers.write_text(f"holder:\n  label: holds a config\n  fields: [config]\n"
                         f"  command: [\"{sys.executable}\", \"-c\", \"import time; time.sleep(30)\"]\n")
    dash.custom_launchers = dash._load_launchers(launchers)
    dash.launchers["holder"] = {"label": "holder", "fields": ["config"]}
    job = dash.start_job("holder", {"config": "phantom.yaml"})
    try:
        assert dash.configs_in_use() == {str((dash.configs_dir / "phantom.yaml").resolve())}
        srv = W.make_server(dash, "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        from decnef.config import load_settings
        values = load_settings(dash.configs_dir / "phantom.yaml").to_dict()
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/config/save",
                                     data=json.dumps({"name": "phantom.yaml", "values": values, "overwrite": True}).encode(),
                                     headers={"X-Decnef-Token": "tok", "Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=10)
        assert exc.value.code == 400 and b"used by the running job" in exc.value.read()
        srv.shutdown()
        srv.server_close()
    finally:
        job.stop()
        for _ in range(100):
            if not job.alive():
                break
            time.sleep(0.05)


def test_a_restarted_dashboard_reattaches_to_a_running_job(app, tmp_path):
    dash, _ = app
    job = dash.start_job("sleeper", {"sub": "07", "seconds": "60"})
    try:
        assert (dash.jobs_dir / "jobs.json").exists()
        again = W.Dashboard(dash.configs_dir, dash.jobs_dir, token="tok")         # the server restarted
        j2 = again.jobs[job.id]
        assert j2.alive() and j2.pid == job.pid and j2.to_dict()["reattached"]
        with pytest.raises(RuntimeError, match="already running"):
            again.start_job("decnef_simulate", {"config": "phantom.yaml", "sub": "1", "day": "1", "run": "1"})
        j2.stop()                                                                 # stop works through the process group
        for _ in range(100):
            if not job.alive():
                break
            time.sleep(0.05)
        assert not job.alive()
        again.save_jobs()
        third = W.Dashboard(dash.configs_dir, dash.jobs_dir, token="tok")
        assert not third.jobs[job.id].alive() and third.jobs[job.id].pid is None   # a dead pid is not re-attached
    finally:
        job.stop()


def test_job_log_offsets_count_bytes(app):
    dash, _ = app
    job = dash.start_job("sleeper", {"sub": "éé", "seconds": "0"})
    for _ in range(100):
        if not job.alive():
            break
        time.sleep(0.05)
    with open(job.log_path, "ab") as f:
        f.write(b"bad bytes \xff\xfe\n")                       # decoded as U+FFFD: 3 bytes each when re-encoded
    srv = W.make_server(dash, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/jobs/log?id={job.id}&offset=0"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"X-Decnef-Token": "tok"}), timeout=10) as r:
        d = json.loads(r.read())
    srv.shutdown()
    srv.server_close()
    assert d["offset"] == job.log_path.stat().st_size and "task éé" in d["text"]

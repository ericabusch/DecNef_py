"""Audit I1 (hung dcm2niix), I20 (half-written files on Linux) and I6 (restart in a used run folder)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from decnef import ingest, tools


def test_run_kills_a_hung_command():
    with pytest.raises(tools.ToolError, match="timed out"):
        tools.run([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.3)


def test_convert_dicom_passes_the_timeout(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, timeout=None, **kw):
        seen["timeout"] = timeout
        raise tools.ToolError("command timed out")

    monkeypatch.setattr(tools, "run", fake_run)          # convert_dicom -> tools.dcm2niix -> tools.run
    with pytest.raises(tools.ToolError):
        ingest.convert_dicom(tmp_path / "001_000001_000001.dcm", tmp_path, 1, timeout=2.5)
    assert seen["timeout"] == 2.5


def test_watcher_waits_for_close_when_asked():
    ev = SimpleNamespace(is_directory=False, src_path="/in/001_000004_000003.dcm")
    w = ingest.IncomingWatcher(4, wait_for_close=True)
    w.on_created(ev)
    assert w.next_pending() is None                  # opened but maybe still being written
    w.on_closed(ev)
    assert w.next_pending()[0] == 3
    w2 = ingest.IncomingWatcher(4, wait_for_close=False)
    w2.on_created(ev)
    assert w2.next_pending()[0] == 3                 # macOS: no close events, created is used


def test_watcher_default_follows_the_platform():
    assert ingest.IncomingWatcher(1).wait_for_close == sys.platform.startswith("linux")

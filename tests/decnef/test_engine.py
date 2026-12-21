import threading
import time
from pathlib import Path

from decnef.engine import OrderedEngine, ResultEnvelope


def _engine(order_log, compute_delay=None, fail_scans=(), **kw):
    def compute(path, scan, volume_idx):
        if compute_delay:
            time.sleep(compute_delay.get(scan, 0.0))
        if scan in fail_scans:
            raise RuntimeError(f"boom {scan}")
        return ResultEnvelope(scan=scan, volume_idx=volume_idx, dicom_path=path, volume_timestamp=time.time(), success=True,
                              raw_nii=Path(f"vol_{scan}.nii"))

    lock = threading.Lock()

    def commit(env):
        with lock:
            order_log.append((env.scan, env.success, env.error))

    return OrderedEngine(compute, commit, **kw)


def _wait(engine, n, log, timeout=5.0):
    deadline = time.time() + timeout
    while len(log) < n and time.time() < deadline:
        engine.drain()
        time.sleep(0.01)


def test_commits_in_scan_order_even_when_compute_finishes_out_of_order():
    log = []
    eng = _engine(log, compute_delay={1: 0.3, 2: 0.0, 3: 0.1}, max_workers=3, commit_wait_timeout_s=5.0)
    for scan in (1, 2, 3):
        eng.submit(Path(f"{scan}.dcm"), scan)
    _wait(eng, 3, log)
    assert [s for s, ok, _ in log] == [1, 2, 3] and all(ok for _, ok, _ in log)
    assert eng.committed == 3 and eng.failed == 0 and eng.idle
    eng.shutdown()


def test_envelopes_carry_event_submit_compute_and_commit_stamps():
    seen = []
    eng = _engine(seen, fail_scans=(2,), max_workers=2, max_retries=1)
    envs = {}
    orig_commit = eng._commit

    def commit(env):
        envs[env.scan] = env
        orig_commit(env)

    eng._commit = commit
    t_event = time.time() - 1.0
    eng.submit(Path("1.dcm"), 1, event_timestamp=t_event)
    eng.submit(Path("2.dcm"), 2)
    _wait(eng, 2, seen)
    ok, failed = envs[1], envs[2]
    assert ok.event_timestamp == t_event and failed.event_timestamp is None
    for env in (ok, failed):
        assert env.submit_timestamp <= env.compute_start_timestamp <= env.compute_end_timestamp <= env.commit_start_timestamp
    assert ok.compute_start_timestamp <= ok.volume_timestamp <= ok.compute_end_timestamp
    eng.shutdown()


def test_compute_failure_is_committed_as_failed_envelope_after_retries():
    log = []
    eng = _engine(log, fail_scans={2}, max_workers=2, max_retries=2, commit_wait_timeout_s=5.0)
    import decnef.engine as E
    E.COMPUTE_RETRY_SLEEP_S = 0.0
    for scan in (1, 2, 3):
        eng.submit(Path(f"{scan}.dcm"), scan)
    _wait(eng, 3, log)
    assert [(s, ok) for s, ok, _ in log] == [(1, True), (2, False), (3, True)]
    assert "boom 2" in log[1][2] and eng.failed == 1
    eng.shutdown()


def test_missing_scan_is_skipped_after_timeout_and_late_result_dropped():
    log = []
    eng = _engine(log, max_workers=2, commit_wait_timeout_s=0.1)
    eng.submit(Path("1.dcm"), 1)
    _wait(eng, 1, log)
    eng.note_pending({2})                 # the watcher saw scan 2 ...
    eng.submit(Path("3.dcm"), 3)
    _wait(eng, 2, log, timeout=0.5)
    assert [s for s, _, _ in log] == [1]  # ... so 3 waits for it
    eng.note_pending(set())               # ... but it vanished (never submitted): skipped after the timeout
    _wait(eng, 3, log, timeout=3.0)
    assert [(s, ok) for s, ok, _ in log] == [(1, True), (2, False), (3, True)]
    assert "timeout" in log[1][2]
    eng.submit(Path("2.dcm"), 2)          # late: already past it
    time.sleep(0.2)
    eng.drain()
    assert len(log) == 3 and eng.last_committed_scan == 3
    eng.shutdown()


def test_pending_known_scans_hold_the_commit_order():
    log = []
    eng = _engine(log, max_workers=2, commit_wait_timeout_s=0.05)
    eng.note_pending({2})                 # watcher has seen scan 2 but it is not submitted yet
    eng.submit(Path("1.dcm"), 1)
    eng.submit(Path("3.dcm"), 3)
    _wait(eng, 1, log)
    time.sleep(0.2)
    eng.drain()
    assert [s for s, _, _ in log] == [1]  # 3 waits because 2 is known-pending
    eng.note_pending(set())
    eng.submit(Path("2.dcm"), 2)
    _wait(eng, 3, log)
    assert [s for s, _, _ in log] == [1, 2, 3]
    eng.shutdown()


def test_scan_never_seen_before_but_older_than_the_last_commit_is_reported():
    """Audit C2: arrivals 5, 3 -> 3 cannot be committed in order; it is reported (error log, on_dropped)."""
    log, dropped = [], []
    eng = _engine(log, on_dropped=lambda s, r: dropped.append(s))
    eng.submit(Path("5.dcm"), 5)
    _wait(eng, 1, log)
    eng.submit(Path("3.dcm"), 3)
    eng.submit(Path("3.dcm"), 3)          # reported once
    assert dropped == [3] and eng.dropped == [3] and [s for s, _, _ in log] == [5]
    # the engine keeps committing afterwards
    eng.submit(Path("6.dcm"), 6)
    _wait(eng, 2, log)
    assert [s for s, _, _ in log] == [5, 6]

import json
import socket
import time

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from decnef.physio import FileBuffer, Receiver, ReceiverConfig
from decnef.smoothing import MaskedGaussianSmoother, smooth_file


def test_receiver_round_trip_over_local_socket(tmp_path):
    rx = Receiver(ReceiverConfig(host="127.0.0.1", port=0, timeout=0.2, handshake_tr=1.4, subject="s", day="d", run="r",
                                 output_path=tmp_path / "rx.csv"))
    rx.start()
    try:
        with socket.create_connection(("127.0.0.1", rx.port), timeout=2) as c:
            c.settimeout(2)
            handshake = json.loads(c.makefile().readline())
            assert handshake["kind"] == "handshake" and handshake["tr"] == 1.4
            for v in (1, 2):
                c.sendall((json.dumps({"kind": "retrots", "volume_idx": v, "n_regressors": 3,
                                       "regressors": [v, v + 0.5, v + 1], "timestamp": 100.0 + v}) + "\n").encode())
            assert rx.wait_for_volume(2, timeout=2)
            retro = rx.get_retrots(1.4, 3, 0.0)                # vol 3 never arrives -> zero row, marked missing
            assert retro.shape == (3, 3) and retro[1, 1] == 2.5 and not retro[2].any()
            assert rx.was_missing(3) and not rx.was_missing(2)
            assert rx.get_trigger_timestamp(2) == 102.0
            rx.send_run_start()
            msg = json.loads(c.makefile().readline())
            assert msg["kind"] == "run_start" and msg["run"] == "r"
    finally:
        rx.stop()
    rows = (tmp_path / "rx.csv").read_text().splitlines()
    assert rows[0] == "volume_idx,timestamp,reg_01,reg_02,reg_03" and rows[2].startswith("2,102.000000,2.000000")

    fb = FileBuffer(tmp_path / "rx.csv", timeout=0.1, poll_interval=0.01)
    assert fb.get_retrots(1.4, 2, 0.0)[0, 0] == 1.0 and fb.was_missing(5) is False
    fb.get_retrots(1.4, 5, 0.0)
    assert fb.was_missing(5)


def test_smoother_matches_normalized_convolution_and_mask_only(tmp_path):
    rng = np.random.default_rng(0)
    mask = np.zeros((8, 8, 8), dtype=bool); mask[2:6, 1:7, 3:7] = True
    data = rng.normal(size=mask.shape)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    sm = MaskedGaussianSmoother(mask, affine, fwhm_mm=4.0)
    out = sm.apply(data).copy()
    sigma = 4.0 / (np.sqrt(8 * np.log(2)) * np.array([2.0, 2.0, 3.0]))
    num = gaussian_filter(np.where(mask, data, 0.0), sigma, mode="constant", cval=0.0, truncate=4.0)
    den = gaussian_filter(mask.astype(float), sigma, mode="constant", cval=0.0, truncate=4.0)
    expected = np.where(mask, num / np.where(den < 1e-6, 1.0, den), 0.0)
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)
    masked = MaskedGaussianSmoother(mask, affine, 0.0).apply(data)
    assert masked[~mask].max() == 0 and np.array_equal(masked[mask], data[mask])
    src = tmp_path / "v.nii"
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), src)
    dst = smooth_file(sm, src, tmp_path / "s.nii")
    assert dst.exists() and not (tmp_path / ".s.nii").exists()
    with pytest.raises(ValueError, match="grids differ"):
        smooth_file(sm, src, tmp_path / "x.nii") if False else smooth_file(
            MaskedGaussianSmoother(mask, np.eye(4), 1.0), src, tmp_path / "x.nii")


# ----------------------------------------------------------------------------- I25 / I26
def test_receiver_that_cannot_bind_fails_loudly(caplog):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        rx = Receiver(ReceiverConfig(host="127.0.0.1", port=port, timeout=0.05))
        with caplog.at_level("ERROR", logger="decnef.physio"):
            rx.start()                                          # in-process (pipeline) mode: logged, not raised
        assert rx.bind_error is not None and "could NOT listen" in caplog.text
        rx.stop()
        from decnef.physio import PhysioError
        with pytest.raises(PhysioError, match="could NOT listen"):
            Receiver(ReceiverConfig(host="127.0.0.1", port=port)).start(strict=True)


def test_rotate_stale_file_keeps_the_old_run(tmp_path):
    from decnef.physio import rotate_stale_file

    p = tmp_path / "physio.csv"
    assert rotate_stale_file(p) is None                         # nothing there
    p.write_text("volume_idx,timestamp,reg_01\n1,1.0,9.0\n")
    old = rotate_stale_file(p)
    assert not p.exists() and old.read_text().endswith("1,1.0,9.0\n") and old.name.endswith(".prev")
    p.write_text("volume_idx,timestamp,reg_01\n1,2.0,8.0\n")
    old2 = rotate_stale_file(p)
    assert old2 != old and old.exists() and old2.exists()        # never overwrites an earlier .prev


def test_fixed_physio_file_is_not_read_across_runs(tmp_path):
    """I26: a fixed physio.file used by the listener: the second run must not see the first run's samples."""
    from decnef import config as C
    from decnef.layout import RunLayout
    from decnef.session import physio_listener_setup

    fixed = tmp_path / "biopac" / "physio.csv"
    settings = C.from_dict({"paths": {"base_data": str(tmp_path / "data"), "incoming_root": str(tmp_path / "in")},
                            "pipeline": {"TR": 1.0}, "decoder": {"template": str(tmp_path / "d.nii")},
                            "physio": {"enable": True, "mode": "file", "listener": True, "file": str(fixed), "phys_reg": "RICOR8"}})
    lay = RunLayout(tmp_path / "data", "1", "1", "4", tmp_path / "in")
    s1, rc1 = physio_listener_setup(settings, lay)
    assert s1.physio.file == fixed and rc1.output_path == fixed
    fixed.parent.mkdir(parents=True)
    fixed.write_text("volume_idx,timestamp," + ",".join(f"reg_{i:02d}" for i in range(1, 9)) + "\n"
                     + "".join(f"{v},0.0," + ",".join(["7.0"] * 8) + "\n" for v in (1, 2, 3)))     # run 4's samples
    s2, _ = physio_listener_setup(settings, RunLayout(tmp_path / "data", "1", "1", "5", tmp_path / "in"))
    fb = FileBuffer(s2.physio.file, timeout=0.05, expected_regressors=8, poll_interval=0.01)
    assert not fb.get_retrots(1.0, 1, 0.0).any() and fb.was_missing(1)   # run 5 does not get run 4's vol 1
    assert len(list(fixed.parent.glob("physio.csv.*.prev"))) == 1


def test_decnef_run_starts_the_physio_listener(tmp_path, monkeypatch):
    """I26: `decnef run` with physio.listener starts the receiver process (as the session does) and the
    pipeline tails the CSV it writes."""
    import decnef.pipeline as P
    from decnef import cli, config as C

    with socket.socket() as s_:
        s_.bind(("127.0.0.1", 0))
        port = s_.getsockname()[1]
    cfg = tmp_path / "c.yaml"
    C.write_config_file(cfg, C.from_dict({
        "paths": {"base_data": str(tmp_path / "data"), "incoming_root": str(tmp_path / "in")}, "pipeline": {"TR": 1.0},
        "decoder": {"template": str(tmp_path / "d.nii")},
        "physio": {"enable": True, "mode": "file", "listener": True, "host": "127.0.0.1", "port": port, "handshake": False}}))
    seen = {}

    def fake_run_pipeline(settings, layout):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
            c.sendall((json.dumps({"kind": "retrots", "volume_idx": 1, "n_regressors": 8, "regressors": [1.0] * 8}) + "\n").encode())
            fb = FileBuffer(settings.physio.file, timeout=5.0, expected_regressors=8, poll_interval=0.02)
            seen["vol1"] = fb.wait_for_volume(1)
        seen["file"] = settings.physio.file
        return {"committed": 1, "failed": 0}

    monkeypatch.setattr(P, "run_pipeline", fake_run_pipeline)
    assert cli.main(["run", "--config", str(cfg), "--sub", "1", "--day", "1", "--run", "4"]) == 0
    assert seen["vol1"] and seen["file"].name.endswith(".csv")

    # and a listener that cannot bind refuses the run, loudly
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", port))
        busy.listen(1)
        monkeypatch.setattr(P, "run_pipeline", lambda *a: pytest.fail("the pipeline must not start"))
        assert cli.main(["run", "--config", str(cfg), "--sub", "1", "--day", "1", "--run", "4"]) == 1

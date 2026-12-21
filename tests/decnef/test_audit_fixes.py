"""Fixes from the 2026-12 pipeline audit (C1, C5-C9, I2, I7, I10), on the regression wrapper directly.

Synthetic data: 8x8x4 voxels, a constant baseline (1000) plus noise, slow drift and, where
asked, a 3% block signal. mot_reg 'none' (no volreg needed) unless a test says otherwise.
"""
import math

import nibabel as nib
import numpy as np
import pytest

from decnef import config as C
from decnef import stages
from decnef.rtpspy.rtp_regress import RtpRegress

SHAPE = (8, 8, 4)
N = 40


def series(n=N, seed=0, signal=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    drift = 5.0 * t / n
    block = signal * 1000.0 * ((t // 5) % 2)
    return [1000.0 + drift[i] + block[i] + rng.normal(0, 3.0, SHAPE).astype(np.float32) for i in range(n)]


def img(data, i):
    im = nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4))
    im.set_filename(f"vol_{i:05d}_mc.nii")
    return im


def regressor(**kw):
    args = dict(volreg=None, reg_mask=None, gs_mask=None, wm_mask=None, vent_mask=None, mot_reg="none",
                max_poly_order=math.inf, TR=2.0, max_scan_length=200, norm_ref_volumes=1)
    args.update(kw)
    return stages.MotionRegressor(**args)


def run(reg, vols, skip=(), censor=None):
    out = {}
    for i, v in enumerate(vols, start=1):
        if i in skip:
            continue
        fd = 1 if censor and i in censor else 0
        data, ready = reg.apply(img(v, i), i, fd_censor=fd)
        out[i] = (data, ready)
    return out


# ----------------------------------------------------------------------------- C7
def test_first_ready_volume_is_a_residual_not_raw_intensity():
    out = run(regressor(), series())
    ready = [i for i, (_, r) in out.items() if r]
    assert ready, "regression never became ready"
    first = ready[0]
    later = np.abs(np.stack([out[i][0] for i in ready[1:]])).mean()
    assert np.abs(out[first][0]).mean() < 5 * later          # was raw intensity minus ~100 (about 900 here)


# ----------------------------------------------------------------------------- C8
def test_missing_volume_stays_out_of_later_fits():
    vols = series(seed=1)
    full = run(regressor(), vols)
    gap = run(regressor(), vols, skip=(20,))
    for i in range(22, N + 1):
        assert np.isfinite(gap[i][0]).all() and gap[i][1]
        # one fewer row: the same fit up to a small change, never uninitialised memory (1e27 / NaN)
        assert np.abs(gap[i][0] - full[i][0]).max() < 1.0


# ----------------------------------------------------------------------------- C5 / C6
def test_nonfinite_volume_raises_and_later_volumes_recover():
    vols = series(seed=2)
    reg = regressor()
    run(reg, vols[:20])
    bad = vols[20].copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(stages.StageError):
        reg.apply(img(bad, 21), 21)
    for i in range(22, N + 1):
        data, ready = reg.apply(img(vols[i - 1], i), i)
        assert ready and np.isfinite(data).all() and np.abs(data).max() < 50


def test_regression_failure_is_an_error_not_clean_raw_data(tmp_path):
    wm = tmp_path / "wm.nii"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4)), str(wm))   # wrong shape
    reg = regressor(wm_mask=wm)
    reg._regress.mask_src_proc = stages.ProcSrc()
    vols = series(seed=3)
    with pytest.raises(stages.StageError, match="WM mask shape"):
        for i, v in enumerate(vols, start=1):
            reg._regress.mask_src_proc.proc_data = v
            reg.apply(img(v, i), i)


def test_motion_stage_rejects_nonfinite_volume():
    class S:   # only what motion_stage reads before refusing
        settings = type("x", (), {"pipeline": None})()
        layout = type("y", (), {"mc_nii": staticmethod(lambda i: "unused.nii")})()
    data = np.ones(SHAPE, dtype=np.float32)
    data[1, 1, 1] = np.inf
    with pytest.raises(stages.StageError, match="non-finite"):
        stages.motion_stage(S(), nib.Nifti1Image(data, np.eye(4)), 5)


# ----------------------------------------------------------------------------- C9
@pytest.mark.parametrize("order", [2, 2.0, "2"])
def test_finite_max_poly_order_keeps_regression_working(order):
    data = {"paths": {"base_data": "/tmp"}, "pipeline": {"TR": 2.0, "motion": {"max_poly_order": order}},
            "decoder": {"enable_scoring": False}}
    s = C.from_dict(data)
    assert s.pipeline.motion.max_poly_order == 2 and isinstance(s.pipeline.motion.max_poly_order, int)
    out = run(regressor(max_poly_order=2.0), series(seed=4))   # the wrapper accepts a float too
    ready = [i for i, (_, r) in out.items() if r]
    assert ready and all(np.abs(out[i][0]).max() < 50 for i in ready)


def test_fractional_max_poly_order_is_refused():
    with pytest.raises(C.ConfigError):
        C.from_dict({"paths": {"base_data": "/tmp"}, "pipeline": {"TR": 2.0, "motion": {"max_poly_order": 2.5}},
                     "decoder": {"enable_scoring": False}})


# ----------------------------------------------------------------------------- C1 (optional censoring)
def test_censoring_off_by_default_leaves_scores_unchanged():
    vols = series(seed=5)
    plain = run(regressor(), vols)
    flagged = run(regressor(), vols, censor={25})            # flags without regress_spikes: recorded only
    for i in plain:
        np.testing.assert_array_equal(plain[i][0], flagged[i][0])


def test_regress_spikes_removes_a_censored_spike():
    vols = series(seed=6)
    vols[24] = vols[24] + 200.0                              # a 20% artefact at volume 25
    plain = run(regressor(), vols)
    spiked = run(regressor(regress_spikes=True), vols, censor={25})
    assert np.abs(spiked[25][0]).max() < 1e-2                # the spike regressor absorbs the censored volume
    late = range(30, N + 1)
    err_plain = np.mean([np.abs(plain[i][0]).mean() for i in late])
    err_spiked = np.mean([np.abs(spiked[i][0]).mean() for i in late])
    assert err_spiked < err_plain                            # later residuals no longer carry the artefact


def test_spike_columns_do_not_lengthen_the_warmup():
    plain = run(regressor(), series(seed=7))
    spiked = run(regressor(regress_spikes=True), series(seed=7))
    assert [i for i, (_, r) in plain.items() if r][0] == [i for i, (_, r) in spiked.items() if r][0]


def test_regress_spikes_needs_regression_and_a_flag():
    base = {"paths": {"base_data": "/tmp"}, "decoder": {"enable_scoring": False}}
    with pytest.raises(C.ConfigError, match="enable_regression"):
        C.from_dict({**base, "pipeline": {"TR": 2.0, "motion": {"enable_regression": False},
                                          "censor": {"regress_spikes": True}}})
    with pytest.raises(C.ConfigError, match="fd.enable"):
        C.from_dict({**base, "pipeline": {"TR": 2.0, "censor": {"regress_spikes": True, "fd": {"enable": False},
                                                                  "dvars": {"enable": False}}}})


# ----------------------------------------------------------------------------- I10 (motion regressors optional)
def test_mot_reg_is_checked_and_case_insensitive():
    base = {"paths": {"base_data": "/tmp"}, "decoder": {"enable_scoring": False}}
    assert C.from_dict({**base, "pipeline": {"TR": 2.0, "motion": {"mot_reg": "MOT6"}}}).pipeline.motion.mot_reg == "mot6"
    assert C.from_dict({**base, "pipeline": {"TR": 2.0, "motion": {"mot_reg": "None"}}}).pipeline.motion.mot_reg == "none"
    with pytest.raises(C.ConfigError, match="mot_reg"):
        C.from_dict({**base, "pipeline": {"TR": 2.0, "motion": {"mot_reg": "mot7"}}})


def test_mot_reg_none_builds_no_motion_columns():
    reg = regressor(mot_reg="none")
    assert reg._regress.mot_reg == "None"
    run(reg, series(seed=8)[:20])
    assert not any(n in reg._regress.reg_names for n in ("roll", "dS"))


# ----------------------------------------------------------------------------- I2
def test_physio_wait_uses_the_physio_timeout():
    seen = {}

    class Physio:
        def get_retrots(self, TR, n, tshift, timeout=None):
            seen["timeout"] = timeout
            return None                                      # a dropout

    reg = regressor(phys_reg="RICOR8", rtp_physio=Physio(), physio_timeout=0.05)
    with pytest.raises(stages.StageError, match="no physio data"):
        run(reg, series(seed=9))
    assert seen["timeout"] == 0.05


def test_rtpregress_default_physio_timeout_is_one_tr():
    assert RtpRegress(TR=1.5, max_scan_length=10).physio_timeout is None


# ----------------------------------------------------------------------------- I5
def test_roi_weights_follow_their_voxels_whatever_the_file_order(tmp_path):
    from decnef.decoder import DecoderScorer

    rng = np.random.default_rng(10)
    dims = (5, 4, 3)
    vox = [(0, 1, 2), (4, 0, 0), (2, 3, 1), (1, 1, 0), (3, 2, 2)]
    w = rng.normal(size=len(vox))
    vol = rng.normal(size=dims).astype(np.float32)
    truth = float(sum(wi * vol[v] for wi, v in zip(w, vox))) + 0.5
    for name, order in (("c", sorted(range(5), key=lambda i: vox[i])),
                        ("fortran", sorted(range(5), key=lambda i: vox[i][::-1])), ("shuffled", [3, 0, 4, 1, 2])):
        p = tmp_path / f"roi_{name}.txt"
        lines = ["5 4 3", "5"] + [f"{vox[i][0]+1} {vox[i][1]+1} {vox[i][2]+1} {float(w[i])!r} {i}" for i in order] + ["0 0 0 0.5 0"]
        p.write_text("\n".join(lines) + "\n")
        sc = DecoderScorer(None, roi_txt=p)
        assert sc.score_from_array(vol) == pytest.approx(truth, rel=1e-5), name
        # the template column moves with its voxel too (pattern correlation uses it)
        np.testing.assert_array_equal(sc.template, np.asarray(sorted(range(5), key=lambda i: vox[i]), dtype=np.float32))


# ----------------------------------------------------------------------------- I21
def test_gpu_grid_cache_is_rebuilt_when_the_transforms_change(tmp_path, monkeypatch):
    from decnef import resampler

    moving, fixed, xfm = tmp_path / "moving.nii", tmp_path / "fixed.nii", tmp_path / "epi2t1.h5"
    nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.float32), np.eye(4)), str(moving))
    nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.float32), np.eye(4)), str(fixed))
    xfm.write_bytes(b"first registration")
    builds = []

    def fake_precompute(moving_ref, fixed_ref, transforms, out_dir, grid_name="sampling_grid.npz"):
        builds.append(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        grid = np.zeros((1, SHAPE[2], SHAPE[1], SHAPE[0], 3), np.float32)
        np.savez_compressed(out_dir / grid_name, grid=grid, moving_shape=np.asarray(SHAPE), fixed_shape=np.asarray(SHAPE),
                            fixed_affine=np.eye(4))
        return out_dir / grid_name

    monkeypatch.setattr(resampler, "precompute_sampling_grid", fake_precompute)
    settings = type("S", (), {"pipeline": type("P", (), {
        "resampler": type("R", (), {"use_gpu": True, "device": "cpu"})(), "analysis_space": "t1"})()})()
    layout = type("L", (), {"epi2t1_composite": xfm, "gpu_grids_dir": tmp_path / "grids", "motion_ref_epi": moving})()
    resampler.init_gpu_resampler(settings, layout, fixed)
    resampler.init_gpu_resampler(settings, layout, fixed)
    assert len(builds) == 1                               # same inputs: cached
    xfm.write_bytes(b"re-prepared registration")          # same grid shape/affine, new transform
    resampler.init_gpu_resampler(settings, layout, fixed)
    assert len(builds) == 2

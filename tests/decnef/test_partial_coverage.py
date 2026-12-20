"""partial_epi runtime: per-volume field-of-view coverage carried to the final grid (port of upstream 71381f0).

Off (full_brain, the default) nothing changes; on, uncovered voxels are zeroed in the score input, left out
of the smoothing and logged in coverage_rt.csv."""
import csv
import shutil

import nibabel as nib
import numpy as np
import pytest

from decnef import pipeline, stages
from decnef.smoothing import MaskedGaussianSmoother

from test_stages_pipeline import SHAPE, StubVolreg, make_state, make_subject, raw_volume, settings_for


class SlabVolreg(StubVolreg):
    """Stub motion correction whose field of view loses the z=1 slice on even volumes."""

    def resample_support(self, support, vol_idx):
        out = np.array(support, dtype=np.float32)
        if (vol_idx + 1) % 2 == 0:
            out[:, :, 1] = 0.4                       # partially covered: below the threshold -> dropped
        return out


def _partial_state(tmp_path, **over):
    lay, dec = make_subject(tmp_path)
    settings = settings_for(lay, dec, registration_mode="partial_epi", **over)
    st = make_state(lay, settings, dec)
    st.volreg, st.coverage, st.ref_mask = SlabVolreg(), True, st.dvars_mask
    return lay, dec, st


def test_full_brain_writes_no_coverage(tmp_path):
    lay, dec = make_subject(tmp_path)
    st = make_state(lay, settings_for(lay, dec), dec)
    pipeline.process_volume(st, raw_volume(lay, 1, 101.0), 1, 11.0)
    assert not st.coverage and st.mc_support is None and not lay.coverage_csv.exists()


def test_epi_space_coverage_zeroes_uncovered_voxels_and_logs(tmp_path):
    lay, dec, st = _partial_state(tmp_path)
    msgs = [pipeline.process_volume(st, raw_volume(lay, v, 100.0 + v), v, 10.0 + v) for v in (1, 2, 3)]
    reg2 = np.asarray(nib.load(lay.reg_nii(2)).dataobj)
    assert np.all(reg2[:, :, 1] == 0) and np.any(reg2[:, :, 2] != 0)
    assert msgs[1]["score_raw"] == 0.0                       # both decoder voxels sit in the lost slice
    rows = list(csv.DictReader(open(lay.coverage_csv)))
    assert [r["volume_idx"] for r in rows] == ["1", "2", "3"]
    assert float(rows[0]["decoder_weight_covered_fraction"]) == 1.0
    assert float(rows[1]["decoder_weight_covered_fraction"]) == 0.0
    assert float(rows[1]["epi_covered_fraction"]) == pytest.approx(0.5)   # mask spans z=1..2
    assert nib.load(lay.coverage_dir / "vol_00002_epi.nii").get_fdata()[:, :, 1].max() == 0


def test_smoothing_is_normalized_inside_the_covered_voxels(tmp_path):
    from decnef.smoothing import prepare_smoother
    from decnef.tools import run

    lay, dec, st = _partial_state(tmp_path, smoothing_fwhm_mm=6.0)
    st.smoother = prepare_smoother(lay, 6.0, "epi", lay.motion_ref_epi, run)
    for v in (1, 2):
        pipeline.process_volume(st, raw_volume(lay, v, 100.0), v, 10.0 + v)
    out = np.asarray(nib.load(lay.final_nii("smooth", 2)).dataobj)
    assert np.all(out[:, :, 1] == 0)
    mask = st.smoother.mask.copy()
    mask[:, :, 1] = False
    vals = out[mask]
    assert np.allclose(vals, vals[0], rtol=1e-6)            # constant input stays constant: no edge dimming


def test_warped_spaces_carry_coverage_through_the_transform(tmp_path, monkeypatch):
    lay, dec, st = _partial_state(tmp_path)
    st.settings.pipeline.analysis_space = "mni"
    for p in (lay.epi2t1_composite, lay.t1_to_mni_warp):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    calls = []

    def warp(state, src, dst, transforms):                  # identity "transform" on the same grid
        calls.append(src.name)
        shutil.copy(src, dst)

    monkeypatch.setattr(stages, "_warp", warp)
    for v in (1, 2):
        pipeline.process_volume(st, raw_volume(lay, v, 100.0 + v), v, 10.0 + v)
    assert "vol_00002_epi.nii" in calls
    mni2 = np.asarray(nib.load(lay.space_nii("mni", 2)).dataobj)
    assert np.all(mni2[:, :, 1] == 0)
    assert nib.load(lay.coverage_dir / "vol_00002_mni.nii").get_fdata()[:, :, 1].max() == 0


def test_partial_epi_is_recorded_in_provenance(tmp_path):
    from decnef import calibration
    lay, dec = make_subject(tmp_path)
    full = settings_for(lay, dec)
    pipeline.validate_run_provenance(full, lay, dec)
    import json
    assert "coverage_policy" not in json.loads(lay.provenance_json.read_text())
    lay2, dec2 = make_subject(tmp_path / "b")
    pipeline.validate_run_provenance(settings_for(lay2, dec2, registration_mode="partial_epi"), lay2, dec2)
    assert json.loads(lay2.provenance_json.read_text())["coverage_policy"] == stages.COVERAGE_POLICY


# ----------------------------------------------------------------------------- smoother
def _smoother(fwhm=6.0):
    mask = np.zeros((10, 10, 6), bool)
    mask[1:9, 1:9, 1:5] = True
    return MaskedGaussianSmoother(mask, np.diag([3., 3., 3., 1.]), fwhm), mask


def test_full_support_matches_the_original_computation():
    sm, mask = _smoother()
    data = np.random.default_rng(0).normal(100, 5, mask.shape).astype(np.float32)
    plain = sm.apply(data).copy()
    with_support = sm.apply(data, support_mask=np.ones(mask.shape, bool)).copy()
    np.testing.assert_array_equal(plain, with_support)
    np.testing.assert_array_equal(sm.apply(data), plain)    # the support call leaves no state behind


def test_partial_support_excludes_and_zeroes_uncovered_voxels():
    sm, mask = _smoother()
    support = np.ones(mask.shape, bool)
    support[:, :, 4:] = False
    data = np.full(mask.shape, 50.0, np.float32)
    data[:, :, 4] = 1e6                                       # garbage outside the field of view
    out = sm.apply(data, support_mask=support)
    assert np.all(out[:, :, 4] == 0)
    np.testing.assert_allclose(out[mask & support], 50.0, rtol=1e-9)
    masked, _ = _smoother(fwhm=0.0)
    out0 = masked.apply(data, support_mask=support)
    assert np.all(out0[:, :, 4] == 0) and np.all(out0[mask & support] == 50.0)
    with pytest.raises(ValueError):
        sm.apply(data, support_mask=np.full(mask.shape, 0.5))


# ----------------------------------------------------------------------------- native AFNI
def test_native_support_follows_the_motion_correction(tmp_path):
    """resample_support applied to the moved volume itself reproduces the motion-corrected volume, so the
    coverage moves exactly like the data (same transform, same direction)."""
    from scipy import ndimage

    try:
        from decnef.rtpspy.rtp_volreg import RtpVolreg
    except OSError as exc:
        pytest.skip(f"bundled AFNI library unavailable: {exc}")
    sh, aff = (32, 30, 20), np.diag([3., 3., 3.5, 1.])
    x, y, z = np.meshgrid(*[np.arange(s) for s in sh], indexing="ij")
    ref = (np.exp(-((x - 14) ** 2 / 40 + (y - 16) ** 2 / 25 + (z - 9) ** 2 / 12))
           + 0.6 * np.exp(-((x - 20) ** 2 / 10 + (y - 10) ** 2 / 15 + (z - 12) ** 2 / 8))).astype(np.float32)
    nib.save(nib.Nifti1Image(ref * 1000, aff), tmp_path / "ref.nii")
    ang = np.deg2rad(4.0)
    rot = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    centre = np.array(sh) / 2
    moved = ndimage.affine_transform(ref, rot, offset=centre - rot @ centre + [2.3, -1.4, 0.8], order=3).astype(np.float32)
    volreg = RtpVolreg(regmode="heptic", max_scan_length=4)
    volreg.ignore_init, volreg.save_proc = 0, False
    volreg.set_ref_vol(str(tmp_path / "ref.nii"))
    img = nib.Nifti1Image(moved * 1000, aff)
    img.set_filename(str(tmp_path / "mc.nii"))
    volreg.do_proc(img, vol_idx=0)
    corrected = np.asanyarray(img.dataobj).astype(np.float32) / 1000
    via_support = volreg.resample_support(np.clip(moved / moved.max(), 0, 1), 0) * moved.max()
    assert np.corrcoef(via_support.ravel(), corrected.ravel())[0, 1] > 0.999
    ones = volreg.resample_support(np.ones(sh, np.float32), 0)
    covered = ones >= stages.SUPPORT_THRESHOLD
    assert 0.5 < covered.mean() < 1.0                          # this motion moves part of the grid out of view
    assert volreg.regmode == "heptic"                          # global AFNI mode restored

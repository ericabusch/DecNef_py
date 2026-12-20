"""Saved PyHySCO fields are checked for folding (both Jacobians 1+Db and 1-Db positive) when a calibration
is loaded, reused or built, and again in float32 by the runtime applier. A valid existing calibration is
kept byte-for-byte; a folding one is refused without touching any file. (Port of upstream 3255b60.)"""
import json

import nibabel as nib
import numpy as np
import pytest

import synth
from decnef import calibration as C


def _fold(lay, derivative=1.2):
    """Overwrite the saved field with a constant PE derivative (|Db| >= 1 folds the image)."""
    folder, field, _ = C.native_paths(lay.fmap_dir)
    ap = nib.load(folder / "AP_mean.nii")
    shape = list(ap.shape)
    shape[1] += 1
    spacing = float(np.linalg.norm(ap.affine[:3, 1]))
    ramp = np.arange(shape[1], dtype=np.float32) * derivative * spacing
    nib.save(nib.Nifti1Image(np.broadcast_to(ramp[None, :, None], shape).copy(), np.eye(4)), field)
    return field


def test_synthetic_calibration_is_valid(tmp_path):
    lay, _, _ = synth.make_subject(tmp_path)
    stats = C.validate_native_field(lay.fmap_dir, 2)
    assert stats["min_ap_jacobian"] > 0 and stats["min_pa_jacobian"] > 0
    assert C.load_calibration(lay.fmap_dir)["phase_encoding_axis"] == 2


@pytest.mark.parametrize("derivative", [-1.2, -1.0, 1.0, 1.2])
def test_load_refuses_a_folding_field(tmp_path, derivative):
    lay, _, _ = synth.make_subject(tmp_path)
    _fold(lay, derivative)
    with pytest.raises(ValueError, match="nonpositive AP/PA Jacobians"):
        C.load_calibration(lay.fmap_dir)


def test_load_refuses_a_nonfinite_field(tmp_path):
    lay, _, _ = synth.make_subject(tmp_path)
    folder, field, _ = C.native_paths(lay.fmap_dir)
    data = np.asarray(nib.load(field).dataobj, dtype=np.float32).copy()
    data[0, 0, 0] = np.nan
    nib.save(nib.Nifti1Image(data, np.eye(4)), field)
    with pytest.raises(ValueError, match="nonfinite/invalid"):
        C.load_calibration(lay.fmap_dir)


def test_build_keeps_a_valid_calibration_and_refuses_a_folding_one(tmp_path, monkeypatch):
    lay, _, _ = synth.make_subject(tmp_path)
    folder, field, manifest = C.native_paths(lay.fmap_dir)
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: pytest.fail("PyHySCO must not run"))
    before = {p: p.read_bytes() for p in (field, manifest, folder / "AP_mean.nii")}
    C.build_native_calibration(lay.fmap_dir)
    assert before == {p: p.read_bytes() for p in before}
    _fold(lay)
    before = {p: p.read_bytes() for p in (field, manifest)}
    with pytest.raises(ValueError, match="fresh directory"):
        C.build_native_calibration(lay.fmap_dir)
    assert before == {p: p.read_bytes() for p in before}


def test_a_folding_new_estimate_is_not_published(tmp_path, monkeypatch):
    lay, _, _ = synth.make_subject(tmp_path)
    folder, field, manifest = C.native_paths(lay.fmap_dir)
    manifest.unlink()                                   # incomplete: build runs

    def fake_pyhysco(cmd, check, env, cwd):
        _fold(lay)

    monkeypatch.setattr(C.subprocess, "run", fake_pyhysco)
    with pytest.raises(ValueError, match="nonpositive AP/PA Jacobians"):
        C.build_native_calibration(lay.fmap_dir)
    assert field.exists() and not manifest.exists() and not manifest.with_suffix(".json.tmp").exists()


@pytest.mark.parametrize("polarity", [-1, 1])
def test_runtime_applier_refuses_a_folding_field(tmp_path, polarity):
    from decnef.unwarp import PreloadedApplier

    lay, _, _ = synth.make_subject(tmp_path)
    field = _fold(lay)
    with pytest.raises(ValueError, match="runtime precision"):
        PreloadedApplier(C.native_paths(lay.fmap_dir)[0] / "AP_mean.nii", field,
                         phase_encoding_direction=2, polarity=polarity, device="cpu")


def test_manifest_is_published_atomically(tmp_path):
    manifest = tmp_path / "calibration.json"
    C.write_manifest(manifest, {"a": 1})
    assert json.loads(manifest.read_text()) == {"a": 1} and not (tmp_path / "calibration.json.tmp").exists()

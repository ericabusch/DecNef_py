"""Opt-in partial-coverage (slab) EPI registration in the offline preparation (port of upstream 71381f0).

The full-brain command is unchanged; partial_epi fits the T1 brain onto the EPI slab (Translation -> Rigid,
optional SyN, identity init, EPI mask) and publishes the transforms under the usual epi2t1_* names."""
import json
import shlex

import nibabel as nib
import numpy as np
import pytest

import fmri_rt_preproc.pipeline as P
import run_preproc

EPI_AFF = np.diag([3.0, 3.0, 3.0, 1.0])
T1_AFF = np.diag([1.0, 1.0, 1.0, 1.0])


def _pipe(tmp_path, mode="partial_epi", syn=False):
    pipe = object.__new__(P.FMRIRealtimePreprocessor)
    pipe.anat_dir, pipe.trans_dir = tmp_path / "anat", tmp_path / "trans"
    pipe.anat_dir.mkdir()
    pipe.trans_dir.mkdir()
    pipe.registration_mode, pipe.partial_epi_syn, pipe.registration_threads = mode, syn, 1
    epi, mask = tmp_path / "epi_mean.nii", tmp_path / "epi_mask.nii"
    nib.save(nib.Nifti1Image(np.ones((8, 8, 4), np.float32), EPI_AFF), epi)
    m = np.zeros((8, 8, 4), np.uint8)
    m[2:6, 2:6, 1:3] = 1
    nib.save(nib.Nifti1Image(m, EPI_AFF), mask)
    for name in ("T1_brain.nii", "T1_N4.nii", "T1_combined_mask.nii"):
        nib.save(nib.Nifti1Image(np.ones((20, 20, 20), np.float32), T1_AFF), pipe.anat_dir / name)
    return pipe, epi, mask


def _fake_ants(calls):
    """Run a fake antsRegistration: write its two transforms and the warped images on the right grids."""
    def run(cmd, *a, **k):
        calls.append(cmd)
        if cmd[0] != "bash" or "antsRegistration" not in cmd[2]:
            return
        args = shlex.split(cmd[2].splitlines()[-1])
        prefix, warped, inv_warped = args[args.index("--output") + 1].strip("[]").split(",")
        fixed, moving = args[args.index("--metric") + 1].split("[")[1].split(",")[:2]
        for suffix, text in (("Composite.h5", "forward"), ("InverseComposite.h5", "inverse")):
            open(prefix + suffix, "w").write(text)
        ref = nib.load(fixed)
        nib.save(nib.Nifti1Image(np.zeros(ref.shape, np.float32), ref.affine), warped)       # moving on fixed grid
        mov = nib.load(moving)
        nib.save(nib.Nifti1Image(np.zeros(mov.shape, np.float32), mov.affine), inv_warped)   # fixed on moving grid
    return run


def test_partial_epi_command_and_published_transforms(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", _fake_ants(calls))
    pipe, epi, mask = _pipe(tmp_path)
    pipe._register_epi_to_t1(tmp_path, epi, mask)
    script = calls[0][2]
    args = shlex.split(script.splitlines()[-1])
    metrics = [args[i + 1] for i, a in enumerate(args) if a == "--metric"]
    assert all(m.startswith(f"MI[{epi},{pipe.anat_dir / 'T1_brain.nii'},") for m in metrics)   # fixed EPI, moving T1
    assert [args[i + 1] for i, a in enumerate(args) if a == "--transform"] == ["Translation[0.1]", "Rigid[0.1]"]
    assert args[args.index("--initial-moving-transform") + 1] == "Identity"
    assert {args[i + 1] for i, a in enumerate(args) if a == "--masks"} == {f"[{mask},NULL]"}
    assert "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1\n" in script and "--random-seed" in args
    t = pipe.trans_dir
    assert (t / "epi2t1_Composite.h5").read_text() == "inverse"          # EPI -> T1 = native inverse
    assert (t / "epi2t1_InverseComposite.h5").read_text() == "forward"   # T1 -> EPI = native forward
    assert nib.load(t / "epi2t1_Warped.nii").shape == (20, 20, 20)       # EPI on the T1 grid
    assert nib.load(t / "epi2t1_InverseWarped.nii").shape == (8, 8, 4)   # T1 on the EPI grid
    saved = json.loads((t / "registration.json").read_text())
    assert saved["mode"] == "partial_epi" and saved["partial_epi_syn"] is False


def test_partial_epi_syn_adds_a_syn_stage(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", _fake_ants(calls))
    pipe, epi, mask = _pipe(tmp_path, syn=True)
    pipe._register_epi_to_t1(tmp_path, epi, mask)
    args = shlex.split(calls[0][2].splitlines()[-1])
    assert [args[i + 1] for i, a in enumerate(args) if a == "--transform"] == ["Translation[0.1]", "Rigid[0.1]", "SyN[0.1,3,0]"]


def test_full_brain_command_is_unchanged(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", lambda cmd, *a, **k: calls.append(cmd))
    pipe, epi, mask = _pipe(tmp_path, mode="full_brain")
    pipe._register_epi_to_t1(tmp_path, epi, mask)
    script = calls[0][2]
    for expected in ("--initial-moving-transform [", "--masks [", "--transform Affine[0.1]", "--transform SyN[0.1,1,0]",
                     "MI[" + str(pipe.anat_dir / "T1_N4.nii") + ", " + str(epi)):
        assert expected in script
    assert "Translation" not in script and "Rigid" not in script and "--random-seed" not in script
    assert [c[0] for c in calls[1:]] == ["fslcpgeom", "fslcpgeom"]
    assert not (pipe.trans_dir / "registration.json").exists()


def _existing_outputs(pipe):
    for suffix in ("Composite.h5", "InverseComposite.h5", "Warped.nii", "InverseWarped.nii"):
        (pipe.trans_dir / f"epi2t1_{suffix}").write_text("x")


def test_unmarked_transforms_are_full_brain_and_not_reused_for_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run", lambda *a, **k: pytest.fail("must not register"))
    pipe, epi, mask = _pipe(tmp_path)
    _existing_outputs(pipe)
    with pytest.raises(ValueError, match="full_brain registration"):
        pipe._register_epi_to_t1(tmp_path, epi, mask)
    pipe.registration_mode = "full_brain"
    pipe._register_epi_to_t1(tmp_path, epi, mask)                      # legacy full-brain cache: reused


def test_partial_transforms_are_not_reused_for_full_brain_or_other_syn(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run", lambda *a, **k: pytest.fail("must not register"))
    pipe, epi, mask = _pipe(tmp_path)
    _existing_outputs(pipe)
    (pipe.trans_dir / "registration.json").write_text(json.dumps({"mode": "partial_epi", "partial_epi_syn": False}))
    pipe._register_epi_to_t1(tmp_path, epi, mask)                      # same recipe: reused
    pipe.partial_epi_syn = True
    with pytest.raises(ValueError, match="fresh day directory"):
        pipe._register_epi_to_t1(tmp_path, epi, mask)
    pipe.registration_mode, pipe.partial_epi_syn = "full_brain", False
    with pytest.raises(ValueError, match="partial_epi registration"):
        pipe._register_epi_to_t1(tmp_path, epi, mask)


def test_partial_needs_the_brain_and_a_nonempty_epi_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run", lambda *a, **k: pytest.fail("must not register"))
    pipe, epi, mask = _pipe(tmp_path)
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 4), np.uint8), EPI_AFF), mask)
    with pytest.raises(ValueError, match="empty"):
        pipe._register_epi_to_t1(tmp_path, epi, mask)
    (pipe.anat_dir / "T1_brain.nii").unlink()
    with pytest.raises(FileNotFoundError, match="T1_brain"):
        pipe._register_epi_to_t1(tmp_path, epi, mask)


def test_settings_select_the_mode(tmp_path):
    legacy = tmp_path / "s.json"
    legacy.write_text(json.dumps({"registration_mode": "partial_epi", "partial_epi_syn": True}))
    yml = tmp_path / "s.yaml"
    yml.write_text("pipeline:\n  TR: 1.0\n  registration_mode: partial_epi\n")
    assert run_preproc.load_prep_settings(legacy)["registration_mode"] == "partial_epi"
    assert run_preproc.load_prep_settings(legacy)["partial_epi_syn"] is True
    assert run_preproc.load_prep_settings(yml)["registration_mode"] == "partial_epi"


def test_constructor_validates_the_mode(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path))
    from fmri_rt_preproc.config import SubjectDayConfig

    cfg = SubjectDayConfig.for_single_run(subject_id="1", day_id="1", root=tmp_path, run_id="trans",
                                          epi_file=tmp_path / "epi.nii.gz", t1_file=tmp_path / "T1.nii",
                                          ap_file=tmp_path / "AP.nii.gz", pa_file=tmp_path / "PA.nii.gz",
                                          fieldmap_dir=tmp_path / "fmap")
    cfg.registration_mode, cfg.partial_epi_syn = "full_brain", True
    with pytest.raises(ValueError, match="partial_epi_syn"):
        P.FMRIRealtimePreprocessor(cfg)
    cfg.registration_mode, cfg.partial_epi_syn = "partial_epi", True
    assert P.FMRIRealtimePreprocessor(cfg).registration_mode == "partial_epi"
    cfg.to_json(tmp_path / "config.json")
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["registration_mode"] == "partial_epi" and saved["partial_epi_syn"] is True


def test_full_brain_registration_lists_fixed_then_moving(tmp_path, monkeypatch):
    """Audit I4 (as upstream registration.py): T1 is the fixed image (MI[T1, EPI]), so the initial
    transform and the masks must be [T1, EPI] too."""
    calls = []
    monkeypatch.setattr(P, "run", lambda cmd, *a, **k: calls.append(cmd))
    pipe, epi, mask = _pipe(tmp_path, mode="full_brain")
    pipe._register_epi_to_t1(tmp_path, epi, mask)
    script = calls[0][2]
    t1 = str(pipe.anat_dir / "T1_N4.nii")
    assert f"--initial-moving-transform [{t1}, {epi}, 1]" in script
    masks = script.split("--masks [", 1)[1].split("]", 1)[0].split(", ")
    assert masks[0] != str(mask) and masks[1] == str(mask)

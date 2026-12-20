"""Brain-mask preparation when FSL writes .nii.gz for an output named .nii (FSLOUTPUTTYPE=NIFTI_GZ).

A rerun after a partially completed preparation used to skip the hole filling (it only ran together with
mri_binarize) and then hand flirt a missing .nii. Port of upstream d3f0589 (K-Demin/DecNef_py)."""
from pathlib import Path

import pytest

import fmri_rt_preproc.pipeline as P


def _fake_tools(calls):
    """mri_binarize/mri_synthstrip write what they are told; FSL tools append .gz like NIFTI_GZ does."""
    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        tool = cmd[0]
        if tool == "mri_binarize":
            Path(cmd[cmd.index("--o") + 1]).write_text("x")
        elif tool == "mri_synthstrip":
            Path(cmd[cmd.index("-o") + 1]).write_text("x")
            Path(cmd[cmd.index("-m") + 1]).write_text("x")
        elif tool in ("fslmaths", "flirt"):
            out = cmd[cmd.index("-out") + 1] if tool == "flirt" else cmd[-1]
            if not Path(cmd[cmd.index("-in") + 1] if tool == "flirt" else cmd[1]).exists():
                raise FileNotFoundError(f"{tool}: missing input")
            Path(out + ".gz").write_text("x")
        else:
            raise AssertionError(cmd)
    return run


def _pipe(tmp_path):
    pipe = object.__new__(P.FMRIRealtimePreprocessor)
    pipe.anat_dir = tmp_path / "anat"
    pipe.anat_dir.mkdir()
    pipe.fastsurfer_sid = "sub"
    return pipe


def test_fresh_masks_with_gz_outputs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", _fake_tools(calls))
    pipe = _pipe(tmp_path)
    pipe._make_brain_masks(tmp_path / "T1_N4.nii", tmp_path / "fastsurfer")
    assert (pipe.anat_dir / "T1_combined_mask.nii.gz").is_file()
    flirt = next(c for c in calls if c[0] == "flirt")
    assert flirt[flirt.index("-in") + 1].endswith("brainmask_noCSF_filled.nii.gz")


def test_rerun_after_partial_run_rebuilds_the_filled_mask(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", _fake_tools(calls))
    pipe = _pipe(tmp_path)
    (pipe.anat_dir / "brainmask_noCSF.nii").write_text("x")      # binarize finished, fill did not
    pipe._make_brain_masks(tmp_path / "T1_N4.nii", tmp_path / "fastsurfer")
    assert [c[0] for c in calls] == ["fslmaths", "mri_synthstrip", "flirt", "fslmaths"]
    assert (pipe.anat_dir / "T1_combined_mask.nii.gz").is_file()


def test_complete_gz_masks_are_reused(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", _fake_tools(calls))
    pipe = _pipe(tmp_path)
    for name in ("brainmask_noCSF.nii", "brainmask_noCSF_filled.nii.gz", "T1_brain.nii", "T1_mask_skull.nii",
                 "T1_combined_mask.nii.gz"):
        (pipe.anat_dir / name).write_text("x")
    pipe._make_brain_masks(tmp_path / "T1_N4.nii", tmp_path / "fastsurfer")
    assert calls == []


def test_missing_combined_mask_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run", lambda cmd, *a, **k: None)          # tools that write nothing
    pipe = _pipe(tmp_path)
    for name in ("brainmask_noCSF.nii", "brainmask_noCSF_filled.nii", "T1_brain.nii", "T1_mask_skull.nii"):
        (pipe.anat_dir / name).write_text("x")
    with pytest.raises(FileNotFoundError, match="T1_combined_mask"):
        pipe._make_brain_masks(tmp_path / "T1_N4.nii", tmp_path / "fastsurfer")

"""The offline preparation unwarps its reference with the study's phase encoding, not a hardcoded PA."""
import json
from pathlib import Path

import pytest

import run_preproc


def test_defaults_without_a_settings_file():
    assert run_preproc.load_prep_fieldmap_settings(None) == {"fieldmap_method": "pyhysco", "epi_phase_encoding": "PA"}


def test_legacy_json_settings(tmp_path):
    f = tmp_path / "study_settings.json"
    f.write_text(json.dumps({"TR": 1.0, "epi_phase_encoding": "ap", "fieldmap_method": "PyHySCO"}))
    assert run_preproc.load_prep_fieldmap_settings(f) == {"fieldmap_method": "pyhysco", "epi_phase_encoding": "AP"}


def test_legacy_json_without_the_keys_keeps_defaults(tmp_path):
    f = tmp_path / "study_settings.json"
    f.write_text(json.dumps({"TR": 1.0}))
    assert run_preproc.load_prep_fieldmap_settings(f)["epi_phase_encoding"] == "PA"


def test_decnef_yaml_settings(tmp_path):
    f = tmp_path / "study.yaml"
    f.write_text("pipeline:\n  TR: 1.0\n  fieldmap:\n    method: pyhysco\n    epi_phase_encoding: AP\n")
    assert run_preproc.load_prep_fieldmap_settings(f) == {"fieldmap_method": "pyhysco", "epi_phase_encoding": "AP"}


def test_lab_configs_are_read(tmp_path):
    repo = Path(run_preproc.__file__).resolve().parent
    for f in sorted((repo / "configs").glob("*.yaml")):
        assert run_preproc.load_prep_fieldmap_settings(f)["epi_phase_encoding"] in {"AP", "PA"}


@pytest.mark.parametrize("payload", [{"epi_phase_encoding": "LR"}, {"fieldmap_method": "topup"}])
def test_invalid_values_are_rejected(tmp_path, payload):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        run_preproc.load_prep_fieldmap_settings(f)


def test_prepared_config_records_the_phase_encoding(tmp_path, monkeypatch):
    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path))   # only used to name the MNI template path
    from fmri_rt_preproc.config import SubjectDayConfig

    cfg = SubjectDayConfig.for_single_run(subject_id="1", day_id="1", root=tmp_path, run_id="trans",
                                          epi_file=tmp_path / "epi.nii.gz", t1_file=tmp_path / "T1.nii",
                                          ap_file=tmp_path / "AP.nii.gz", pa_file=tmp_path / "PA.nii.gz",
                                          fieldmap_dir=tmp_path / "fmap")
    cfg.epi_phase_encoding = "AP"
    cfg.to_json(tmp_path / "config.json")
    assert json.loads((tmp_path / "config.json").read_text())["epi_phase_encoding"] == "AP"


@pytest.mark.parametrize("module_name", ["rs_realtime_parallel"])
def test_launcher_forwards_the_settings_file(tmp_path, monkeypatch, module_name):
    import importlib

    mod = importlib.import_module(module_name)
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, check: calls.append(cmd))
    settings = tmp_path / "study.json"
    settings.write_text("{}")
    mod._run_preproc(sub="1", day="1", base_data=tmp_path, incoming_root=tmp_path, struct_block=1,
                     ap_block=2, pa_block=3, epi_block=4, settings_file=str(settings))
    cmd = calls[0]
    assert cmd[cmd.index("--settings-file") + 1] == str(settings.resolve())
    mod._run_preproc(sub="1", day="1", base_data=tmp_path, incoming_root=tmp_path, struct_block=1,
                     ap_block=2, pa_block=3, epi_block=4)
    assert "--settings-file" not in calls[1]

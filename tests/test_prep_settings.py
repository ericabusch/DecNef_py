"""The offline preparation unwarps its reference with the study's phase encoding, not a hardcoded PA."""
import json
from pathlib import Path

import pytest

import run_preproc


def test_defaults_without_a_settings_file():
    assert run_preproc.load_prep_settings(None) == {"fieldmap_method": "pyhysco", "epi_phase_encoding": "PA",
                                                    "registration_threads": 1, "registration_mode": "full_brain",
                                                    "partial_epi_syn": False}


def test_legacy_json_settings(tmp_path):
    f = tmp_path / "study_settings.json"
    f.write_text(json.dumps({"TR": 1.0, "epi_phase_encoding": "ap", "fieldmap_method": "PyHySCO"}))
    assert run_preproc.load_prep_settings(f)["epi_phase_encoding"] == "AP"


def test_legacy_json_without_the_keys_keeps_defaults(tmp_path):
    f = tmp_path / "study_settings.json"
    f.write_text(json.dumps({"TR": 1.0}))
    assert run_preproc.load_prep_settings(f)["epi_phase_encoding"] == "PA"


def test_decnef_yaml_settings(tmp_path):
    f = tmp_path / "study.yaml"
    f.write_text("pipeline:\n  TR: 1.0\n  fieldmap:\n    method: pyhysco\n    epi_phase_encoding: AP\n")
    assert run_preproc.load_prep_settings(f)["epi_phase_encoding"] == "AP"


def test_lab_configs_are_read(tmp_path):
    repo = Path(run_preproc.__file__).resolve().parent
    for f in sorted((repo / "configs").glob("*.yaml")):
        assert run_preproc.load_prep_settings(f)["epi_phase_encoding"] in {"AP", "PA"}


@pytest.mark.parametrize("payload", [{"epi_phase_encoding": "LR"}, {"fieldmap_method": "topup"},
                                     {"registration_threads": 0}, {"registration_threads": True},
                                     {"registration_mode": "slab"}, {"partial_epi_syn": "yes"}])
def test_invalid_values_are_rejected(tmp_path, payload):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        run_preproc.load_prep_settings(f)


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


def test_registration_threads_from_either_settings_format(tmp_path):
    legacy = tmp_path / "s.json"
    legacy.write_text(json.dumps({"registration_threads": 8}))
    yml = tmp_path / "s.yaml"
    yml.write_text("pipeline:\n  TR: 1.0\n  registration_threads: 4\n")
    assert run_preproc.load_prep_settings(legacy)["registration_threads"] == 8
    assert run_preproc.load_prep_settings(yml)["registration_threads"] == 4


def test_epi_to_t1_registration_uses_the_configured_itk_threads(tmp_path, monkeypatch):
    import fmri_rt_preproc.pipeline as P

    calls = []
    monkeypatch.setattr(P, "run", lambda cmd, *a, **k: calls.append(cmd))
    pipe = object.__new__(P.FMRIRealtimePreprocessor)
    pipe.anat_dir, pipe.trans_dir = tmp_path / "anat", tmp_path / "trans"
    pipe.registration_mode, pipe.partial_epi_syn = "full_brain", False
    for threads, expected in ((1, "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1\n"), (6, "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=6\n")):
        pipe.registration_threads = threads
        pipe._register_epi_to_t1(tmp_path, tmp_path / "epi_mean.nii", tmp_path / "epi_mask.nii")
        ants = [c for c in calls if c[0] == "bash" and "antsRegistration" in c[2]][-1][2]
        assert expected in ants and "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$(nproc)" not in ants
    with pytest.raises(ValueError):
        P.validate_registration_threads(0)


def test_decnef_config_accepts_registration_threads(tmp_path):
    from decnef.config import ConfigError, from_dict, migrate_legacy

    def settings(threads):
        return from_dict(migrate_legacy({"TR": 1.0, "registration_threads": threads}, base_data=tmp_path,
                                        incoming_root=tmp_path, decoder_template=tmp_path / "decoder.nii"))

    assert settings(3).pipeline.registration_threads == 3
    with pytest.raises(ConfigError):
        settings(0)


def test_merged_epi_gets_a_sidecar_for_the_phase_encoding_check(tmp_path):
    """Audit I3: fslmerge writes no epi_4d.json, so validate_bold never compared the BOLD phase encoding."""
    import json

    import run_preproc

    (tmp_path / "epi.nii.gz").write_bytes(b"")
    (tmp_path / "epi.json").write_text(json.dumps({"PhaseEncodingDirection": "j-"}))
    run_preproc._copy_epi_sidecar([tmp_path / "epi.nii.gz"], tmp_path / "epi_4d.json")
    assert json.loads((tmp_path / "epi_4d.json").read_text())["PhaseEncodingDirection"] == "j-"
    (tmp_path / "epi.json").write_text(json.dumps({"PhaseEncodingDirection": "j"}))
    run_preproc._copy_epi_sidecar([tmp_path / "epi.nii.gz"], tmp_path / "epi_4d.json")   # never overwritten
    assert json.loads((tmp_path / "epi_4d.json").read_text())["PhaseEncodingDirection"] == "j-"

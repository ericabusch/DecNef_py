# run_preproc.py
import logging
import argparse
import json
from pathlib import Path
import shutil
import time

from fmri_rt_preproc.config import SubjectDayConfig
from fmri_rt_preproc.pipeline import FMRIRealtimePreprocessor
from fmri_rt_preproc.native_fieldmap import find_source
from fmri_rt_preproc.utils import ensure_dir, run  # <- to call fslmerge

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fmri_rt_preproc")

BASE_DATA = Path(__file__).resolve().parent / "data"

DICOM_LIKE_SUFFIXES = {".dcm", ".ima"}

def _is_dicom_like(p: Path) -> bool:
    """Return True for DICOM-ish files we want to pass to dcm2niix (.dcm, .IMA)."""
    return p.is_file() and p.suffix.lower() in DICOM_LIKE_SUFFIXES


def _copy_epi_sidecar(epi_files, merged_json: Path) -> None:
    """fslmerge writes no JSON sidecar, so the phase-encoding / readout check in validate_bold
    (which reads epi_4d.json) never ran. Give the merged EPI the first input volume's sidecar."""
    if merged_json.exists():
        return
    for f in epi_files:
        src = f.with_name(f.name.removesuffix(".gz").removesuffix(".nii") + ".json")
        if src.exists():
            shutil.copyfile(src, merged_json)
            log.info("Phase-encoding check uses %s (copied to %s)", src.name, merged_json.name)
            return
    log.warning("No JSON sidecar next to the EPI files: the BOLD phase-encoding direction cannot be checked "
                "against the AP/PA calibration")


def _convert_dicoms_if_needed(dicom_dir: Path, out_prefix: str) -> list[Path]:
    """Convert DICOM-like files in ``dicom_dir`` to NIfTI using dcm2niix if present."""

    dicoms = sorted(f for f in dicom_dir.iterdir() if _is_dicom_like(f))
    if not dicoms:
        return []

    log.info(
        "No NIfTI files found – converting %d DICOM-like files in %s",
        len(dicoms),
        dicom_dir,
    )

    ensure_dir(dicom_dir)
    run([
        "dcm2niix",
        "-z", "y",
        "-b", "y",
        "-f", out_prefix,
        "-o", str(dicom_dir),
        str(dicom_dir),
    ])

    converted = sorted(dicom_dir.glob(f"{out_prefix}*.nii*"))
    log.info("Converted %d NIfTI file(s) from DICOM-like inputs", len(converted))
    return converted



def _parse_dicom_name(name: str):
    """
    Parse a Siemens-like DICOM filename: 001_000004_000003.dcm
    Returns (series_id, run_id, scan).
    """

    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) != 3:
        return None
    try:
        series_id = int(parts[0])
        run_id = int(parts[1])
        scan = int(parts[2])
    except ValueError:
        return None
    return series_id, run_id, scan


def _dicoms_for_block(incoming_dir: Path, block_id: int) -> list[Path]:
    """Collect DICOM-like files in ``incoming_dir`` matching the given block/run id."""
    if block_id is None:
        return []

    dicoms: list[Path] = []
    for f in sorted(incoming_dir.iterdir()):
        if not _is_dicom_like(f):
            continue
        parsed = _parse_dicom_name(f.name)
        if parsed is None:
            continue
        _, run_id, _ = parsed
        if run_id == block_id:
            dicoms.append(f)
    return dicoms


def _count_epi_dicoms(
    incoming_dir: Path,
    block_id: int,
    keep_start: int = 11,
    keep_end: int = 30,
) -> int:
    """Count EPI DICOM-like files available for a block in the target scan range."""
    count = 0
    for f in incoming_dir.iterdir():
        if not _is_dicom_like(f):
            continue
        parsed = _parse_dicom_name(f.name)
        if parsed is None:
            continue
        _, run_id, scan = parsed
        if run_id == block_id and keep_start <= scan <= keep_end:
            count += 1
    return count


def _wait_for_epi_dicoms(
    incoming_dir: Path,
    block_id: int,
    expected: int,
    keep_start: int = 11,
    keep_end: int = 30,
    poll_interval: float = 1.0,
) -> None:
    """Block until the expected number of EPI DICOMs are present."""
    log.info(
        "Waiting for %d EPI DICOMs (block %s, scans %d-%d) in %s",
        expected,
        block_id,
        keep_start,
        keep_end,
        incoming_dir,
    )
    while True:
        count = _count_epi_dicoms(incoming_dir, block_id, keep_start, keep_end)
        if count >= expected:
            log.info(
                "Detected %d EPI DICOMs for block %s; continuing.",
                count,
                block_id,
            )
            return
        time.sleep(poll_interval)



def _stage_convert_to_target(
    incoming_dir: Path, block_id: int, dest_path: Path
) -> Path:
    """Stage a specific block's DICOMs and convert them to a fixed NIfTI name."""

    ensure_dir(dest_path.parent)

    if dest_path.exists():
        log.info("Found existing file %s; skipping conversion", dest_path)
        return dest_path

    alternate = dest_path.with_suffix("") if dest_path.suffix == ".gz" else dest_path.with_suffix(".nii.gz")
    if alternate.exists():
        return alternate

    # Stage DICOMs in an isolated folder so conversions do not mix across runs.
    dest_prefix = dest_path.name.removesuffix(".gz").removesuffix(".nii")
    staging_dir = dest_path.parent / f".{dest_prefix}_dicoms"
    ensure_dir(staging_dir)

    # Clear any stale staged files from prior attempts.
    for stale in staging_dir.iterdir():
        stale.unlink()

    dicoms = _dicoms_for_block(incoming_dir, block_id)
    if not dicoms:
        raise FileNotFoundError(
            f"No DICOMs found in {incoming_dir} for block/run {block_id}."
        )

    log.info(
        "Staging %d DICOM(s) for block %s into %s", len(dicoms), block_id, staging_dir
    )
    for src in dicoms:
        dst = staging_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

    converted = _convert_dicoms_if_needed(staging_dir, dest_prefix)
    if not converted:
        raise FileNotFoundError(
            f"Failed to convert staged DICOMs for block/run {block_id} in {dest_path.parent}"
        )

    # Normalize the converted file to the expected name (e.g., AP.nii.gz)
    chosen = converted[0]
    chosen_json = chosen.with_name(chosen.name.removesuffix(".gz").removesuffix(".nii") + ".json")
    if chosen_json.exists():
        shutil.copy2(chosen_json, dest_path.parent / (dest_prefix + ".json"))
    if chosen != dest_path:
        if dest_path.exists():
            dest_path.unlink()
        chosen.rename(dest_path)

    # Clean up staged DICOMs to avoid re-conversion side effects later.
    for staged in staging_dir.iterdir():
        staged.unlink()
    staging_dir.rmdir()

    return dest_path


def _stage_epi_block(
    incoming_dir: Path,
    block_id: int,
    run_dir: Path,
    keep_start: int = 11,
    keep_end: int = 30,
) -> list[Path]:
    """
    Stage a subset of EPI DICOMs for a given block/run and convert to NIfTI.

    By default, drops the first 10 volumes (scans 1-10) and keeps scans 11-30
    so the resulting NIfTI set has 20 volumes.
    """

    ensure_dir(run_dir)

    existing = sorted(run_dir.glob("*.nii*"))
    if existing:
        log.info("Found existing EPI NIfTIs in %s; skipping staging", run_dir)
        return existing

    if block_id is None:
        raise ValueError(
            "--epi-block is required to stage incoming EPI DICOMs when --incoming-root is used."
        )

    expected = keep_end - keep_start + 1
    _wait_for_epi_dicoms(incoming_dir, block_id, expected, keep_start, keep_end)

    selected_dicoms: list[Path] = []
    for f in sorted(incoming_dir.iterdir()):
        if not _is_dicom_like(f):
            continue
        parsed = _parse_dicom_name(f.name)
        if parsed is None:
            continue
        _, run_id, scan = parsed
        if run_id == block_id and keep_start <= scan <= keep_end:
            selected_dicoms.append(f)

    log.info(
        "Staging %d EPI DICOM(s) for block %s into %s (keeping scans %d-%d)",
        len(selected_dicoms),
        block_id,
        run_dir,
        keep_start,
        keep_end,
    )
    for src in selected_dicoms:
        dst = run_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

    converted = _convert_dicoms_if_needed(run_dir, "epi")
    if not converted:
        raise FileNotFoundError(
            f"Failed to convert staged EPI DICOMs for block/run {block_id} in {run_dir}"
        )

    return converted



def _fieldmap_pair_dir(fmap_root: Path, ap_block: int | None, pa_block: int | None) -> Path:
    """Return the role-based pair folder for explicit AP/PA blocks."""

    if ap_block is None or pa_block is None:
        return fmap_root
    return fmap_root / f"pair-ap{ap_block:03d}_pa{pa_block:03d}"

def _find_structural(anat_dir: Path) -> Path:
    """Locate the first structural (T1) scan, converting DICOMs if necessary."""

    ensure_dir(anat_dir)

    candidates = sorted(anat_dir.glob("T1*.nii*"))
    if not candidates:
        converted = _convert_dicoms_if_needed(anat_dir, "T1")
        candidates = sorted(converted)

    if not candidates:
        raise FileNotFoundError(
            f"No structural scan found in {anat_dir}. "
            "Expected T1*.nii* or DICOM files."
        )

    log.info("Using structural scan: %s", candidates[0])
    return candidates[0]


def _find_fieldmap(fmap_dir: Path, prefix: str) -> Path:
    """Locate AP/PA fieldmap, converting DICOMs if necessary."""

    ensure_dir(fmap_dir)
    try:
        return find_source(fmap_dir, prefix)
    except FileNotFoundError:
        _convert_dicoms_if_needed(fmap_dir, prefix)
        return find_source(fmap_dir, prefix)


PREP_FIELDMAP_METHODS = {"pyhysco", "ants"}
PREP_PHASE_ENCODINGS = {"AP", "PA"}
PREP_REGISTRATION_MODES = {"full_brain", "partial_epi"}


def load_prep_settings(settings_file: Path | None) -> dict:
    """Fieldmap method, EPI phase encoding and registration threads for the preparation, from the study's settings.

    The preparation must unwarp the reference with the same polarity as the live BOLD, so it reads
    them from the same file the launcher uses. Accepts the legacy flat JSON (`fieldmap_method`,
    `epi_phase_encoding`) and the decnef YAML/JSON (`pipeline.fieldmap.method`,
    `pipeline.fieldmap.epi_phase_encoding`). Without a file: the historical defaults, pyhysco / PA.
    `registration_threads` (legacy) / `pipeline.registration_threads` (decnef): ITK threads for the
    epi->T1 ANTs fit, default 1 (repeatable). `registration_mode` (full_brain | partial_epi) and
    `partial_epi_syn`, same names in both formats (decnef: under `pipeline`).
    """
    out = {"fieldmap_method": "pyhysco", "epi_phase_encoding": "PA", "registration_threads": 1,
           "registration_mode": "full_brain", "partial_epi_syn": False}
    if settings_file is None:
        return out
    path = Path(settings_file).expanduser()
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    pipeline = data.get("pipeline")
    if isinstance(pipeline, dict):                      # decnef layout
        fmap = pipeline.get("fieldmap") or {}
        method, pe = fmap.get("method"), fmap.get("epi_phase_encoding")
        threads = pipeline.get("registration_threads")
        mode, syn = pipeline.get("registration_mode"), pipeline.get("partial_epi_syn")
    else:                                               # legacy RegressorSettings JSON
        method, pe = data.get("fieldmap_method"), data.get("epi_phase_encoding")
        threads = data.get("registration_threads")
        mode, syn = data.get("registration_mode"), data.get("partial_epi_syn")
    if method is not None:
        out["fieldmap_method"] = str(method).lower()
    if pe is not None:
        out["epi_phase_encoding"] = str(pe).upper()
    if threads is not None:
        out["registration_threads"] = threads
    if mode is not None:
        out["registration_mode"] = str(mode).lower()
    if syn is not None:
        if not isinstance(syn, bool):
            raise ValueError(f"{path}: partial_epi_syn must be true or false, got {syn!r}")
        out["partial_epi_syn"] = syn
    if out["registration_mode"] not in PREP_REGISTRATION_MODES:
        raise ValueError(f"{path}: registration_mode {out['registration_mode']!r} not in {sorted(PREP_REGISTRATION_MODES)}")
    if out["fieldmap_method"] not in PREP_FIELDMAP_METHODS:
        raise ValueError(f"{path}: fieldmap method {out['fieldmap_method']!r} not in {sorted(PREP_FIELDMAP_METHODS)}")
    if out["epi_phase_encoding"] not in PREP_PHASE_ENCODINGS:
        raise ValueError(f"{path}: epi_phase_encoding {out['epi_phase_encoding']!r} not in {sorted(PREP_PHASE_ENCODINGS)}")
    t = out["registration_threads"]
    if isinstance(t, bool) or not isinstance(t, int) or t < 1:
        raise ValueError(f"{path}: registration_threads must be a positive integer, got {t!r}")
    return out


def main():
    start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub", required=True, help="Subject ID, e.g. 0001")
    parser.add_argument("--day", required=True, help="Session/day label, e.g. 3")
    parser.add_argument(
        "--base-data",
        type=Path,
        default=BASE_DATA,
        help="Root data directory (default: ./data).",
    )
    parser.add_argument(
        "--epi-pattern",
        default="*.nii*",
        help="Glob pattern for raw EPI files inside the run dir (default: '*.nii*').",
    )
    parser.add_argument(
        "--incoming-root",
        type=Path,
        help="Optional folder containing raw DICOMs to stage/convert (Siemens 001_XXX_YYY.dcm naming).",
    )
    parser.add_argument(
        "--struct-block",
        type=int,
        help="Block/run id for the structural (UNI/T1) DICOMs inside incoming-root (required when using --incoming-root).",
    )
    parser.add_argument(
        "--ap-block",
        type=int,
        help="Block/run id for the AP fieldmap DICOMs inside incoming-root (required when using --incoming-root).",
    )
    parser.add_argument(
        "--pa-block",
        type=int,
        help="Block/run id for the PA fieldmap DICOMs inside incoming-root (required when using --incoming-root).",
    )
    parser.add_argument(
        "--epi-block",
        type=int,
        help="Block/run id for the EPI DICOMs inside incoming-root (used to stage scans 11-30 into func/trans).",
    )
    parser.add_argument(
        "--settings-file",
        type=Path,
        default=None,
        help="Study settings (legacy JSON or decnef YAML/JSON). The preparation takes the fieldmap method "
             "and EPI phase encoding (AP/PA) from it, so the reference matches the live run. Default: pyhysco / PA.",
    )
    parser.add_argument(
        "--registration-threads",
        type=int,
        default=None,
        help="ITK threads for the epi->T1 antsRegistration (overrides the settings file; default 1). "
             "1 gives the same transform on every run and machine; more threads are faster but not repeatable.",
    )
    parser.add_argument(
        "--registration-mode",
        choices=sorted(PREP_REGISTRATION_MODES),
        default=None,
        help="full_brain (default) or partial_epi for an EPI slab that does not cover the whole brain "
             "(overrides the settings file; docs/partial_epi.md).",
    )
    parser.add_argument(
        "--partial-epi-syn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="partial_epi only: add a SyN refinement after the linear T1->slab fit (overrides the settings file).",
    )
    parser.add_argument(
        "--no-save-config",
        action="store_true",
        help="Do not write config.json (use only in-memory config).",
    )
    args = parser.parse_args()

    # data/sub-0001/3
    day_root = args.base_data / f"sub-{args.sub}" / args.day
    func_root = day_root / "func"
    run_dir = func_root / "trans"   # we treat 'trans' as the single run folder

    if args.incoming_root:
        incoming_dir = args.incoming_root
        if not incoming_dir.exists():
            raise FileNotFoundError(f"Incoming directory does not exist: {incoming_dir}")

        anat_dir = day_root.parent / "anat"
        fmap_root = day_root / "fmap"
        fmap_dir = _fieldmap_pair_dir(fmap_root, args.ap_block, args.pa_block)
        ensure_dir(anat_dir)
        ensure_dir(fmap_dir)
        ensure_dir(run_dir)

        structural_present = any(anat_dir.glob("T1*.nii*")) or any(
            _is_dicom_like(f) for f in anat_dir.iterdir()
        )

        epi_present = any(run_dir.glob("*.nii*"))

        if None in (args.ap_block, args.pa_block):
            raise ValueError(
                "When providing --incoming-root you must also set --ap-block and --pa-block "
                "so the correct DICOM runs can be staged."
            )

        if args.struct_block is None and not structural_present:
            raise ValueError(
                "When providing --incoming-root you must set --struct-block unless the anat "
                "folder already contains a structural scan."
            )

        if args.struct_block is not None:
            _stage_convert_to_target(incoming_dir, args.struct_block, anat_dir / "T1.nii.gz")
        elif structural_present:
            log.info(
                "Found existing structural in %s; skipping --struct-block staging", anat_dir
            )

        _stage_convert_to_target(incoming_dir, args.ap_block, fmap_dir / "AP.nii.gz")
        _stage_convert_to_target(incoming_dir, args.pa_block, fmap_dir / "PA.nii.gz")

        if epi_present:
            log.info("Found existing EPI NIfTI(s) in %s; skipping --epi-block staging", run_dir)
        else:
            _stage_epi_block(incoming_dir, args.epi_block, run_dir)

    # ------------------------------------------------------------------
    # 1) Collect ALL EPI files in this run and merge into a single 4D file
    # ------------------------------------------------------------------
    epi_files = sorted(run_dir.glob(args.epi_pattern))
    if not epi_files:
        epi_files = _convert_dicoms_if_needed(run_dir, "epi")

    if not epi_files:
        raise FileNotFoundError(
            f"No EPI files found in {run_dir} matching pattern '{args.epi_pattern}' "
            "or convertible DICOMs."
        )

    log.info(f"Found {len(epi_files)} EPI files in {run_dir}")
    for f in epi_files:
        log.info(f"  EPI: {f.name}")

    merged_epi = run_dir / "epi_4d.nii.gz"
    if not merged_epi.exists():
        log.info(f"Merging EPI files into 4D: {merged_epi}")
        run(["fslmerge", "-t", str(merged_epi)] + [str(f) for f in epi_files])
    else:
        log.info(f"Using existing merged EPI: {merged_epi}")
    _copy_epi_sidecar(epi_files, run_dir / "epi_4d.json")

    # ------------------------------------------------------------------
    # 2) Build a config for this single run
    # ------------------------------------------------------------------
    # NOTE: we don't have args.run anymore; just give a fixed run_id
    t1_path = _find_structural(day_root.parent / "anat")
    fmap_root = day_root / "fmap"
    fmap_dir = _fieldmap_pair_dir(fmap_root, args.ap_block, args.pa_block)
    ap_path = _find_fieldmap(fmap_dir, "AP")
    pa_path = _find_fieldmap(fmap_dir, "PA")

    cfg = SubjectDayConfig.for_single_run(
        subject_id=args.sub,
        day_id=args.day,
        root=day_root,
        run_id="trans",      # arbitrary ID for this synthetic run
        epi_file=merged_epi,
        t1_file=t1_path,
        ap_file=ap_path,
        pa_file=pa_path,
        fieldmap_dir=fmap_dir,
    )
    prep = load_prep_settings(args.settings_file)
    cfg.fieldmap_method = prep["fieldmap_method"]
    cfg.epi_phase_encoding = prep["epi_phase_encoding"]
    cfg.registration_threads = args.registration_threads if args.registration_threads is not None \
        else prep["registration_threads"]
    cfg.registration_mode = args.registration_mode or prep["registration_mode"]
    cfg.partial_epi_syn = args.partial_epi_syn if args.partial_epi_syn is not None else prep["partial_epi_syn"]
    if cfg.partial_epi_syn and cfg.registration_mode != "partial_epi":
        raise ValueError("--partial-epi-syn / partial_epi_syn requires registration_mode=partial_epi")
    log.info("Preparation fieldmap method=%s, EPI phase encoding=%s, registration %s (SyN refinement: %s), "
             "threads=%d (%s)", cfg.fieldmap_method, cfg.epi_phase_encoding, cfg.registration_mode,
             cfg.partial_epi_syn, cfg.registration_threads, args.settings_file or "defaults")

    # Optionally save config.json so you can re-use it later
    config_path = day_root / "config.json"
    if not args.no_save_config:
        cfg.to_json(config_path)
        log.info(f"Saved config to {config_path}")

    # ------------------------------------------------------------------
    # 3) Run the pipeline (anat + fmap + this one run)
    # ------------------------------------------------------------------
    pipe = FMRIRealtimePreprocessor(cfg)
    pipe.run_all()

    log.info("Preprocessing finished.")
    end = time.time()
    print("Elapsed:", end - start, "seconds")

    # QC plot using decoder (unchanged)
    if cfg.runs:
        run_cfg = cfg.runs[0]
        run_dir = run_cfg.epi_file.parent
        decoder_path = Path("/SSD2/DecNef_py/decoders/rweights_NSF_grouppred_cvpcrTMP_nonzeros.nii")
        if decoder_path.exists():
            pipe.qc_plot_epi_in_mni(run_dir, decoder_path=decoder_path)


if __name__ == "__main__":
    main()

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os

@dataclass
class RunConfig:
    id: str
    epi_file: Path

@dataclass
class SubjectDayConfig:
    subject_id: str
    day_id: str
    root: Path
    subject_root: Path
    ap_file: Path
    pa_file: Path
    t1_file: Path
    mni_template: Path
    runs: list[RunConfig]
    fieldmap_dir: Path | None = None
    fieldmap_method: str = "pyhysco"
    epi_phase_encoding: str = "PA"
    registration_threads: int = 1     # ITK threads for epi->T1 antsRegistration; 1 = repeatable fits
    registration_mode: str = "full_brain"   # full_brain | partial_epi (docs/partial_epi.md)
    partial_epi_syn: bool = False
    project_root = Path(__file__).resolve().parents[1]
    decoder_template = project_root / "decoders" / "rweights_NSF_grouppred_cvpcrTMP_nonzeros.nii"

    @classmethod
    def from_json(cls, path: str | Path) -> "SubjectDayConfig":
        cfg = json.loads(Path(path).read_text())
        root = Path(cfg["root"])
        subject_root = Path(cfg.get("subject_root", root.parent))
        runs = [
            RunConfig(id=r["id"], epi_file=root / r["epi_file"])
            for r in cfg["runs"]
        ]
        return cls(
            subject_id=cfg["subject_id"],
            day_id=cfg["day_id"],
            root=root,
            subject_root=subject_root,
            ap_file=root / cfg.get("ap_file", "fmap/AP.nii"),
            pa_file=root / cfg.get("pa_file", "fmap/PA.nii"),
            fieldmap_dir=root / cfg.get("fieldmap_dir", "fmap"),
            t1_file=subject_root / "anat" / "T1.nii",
            mni_template=Path(cfg["templates"]["mni_t1"]),
            runs=runs,
            fieldmap_method=cfg.get("fieldmap_method", "pyhysco"),
            epi_phase_encoding=cfg.get("epi_phase_encoding", "PA"),
            registration_threads=int(cfg.get("registration_threads", 1)),
            registration_mode=cfg.get("registration_mode", "full_brain"),
            partial_epi_syn=bool(cfg.get("partial_epi_syn", False)),
        )

    @classmethod
    def auto_from_layout(
        cls,
        subject_id: str,
        day_id: str,
        root: Path,
        epi_basename: str = "epi.nii",
    ) -> "SubjectDayConfig":
        """
        Build config from a standard layout:

        subject_root/
          anat/T1.nii.gz
        root/
          fmap/AP.nii.gz, PA.nii.gz
          func/run-XX/epi_basename
        """
        # Infer MNI template from FREESURFER_HOME
        fs_home = os.environ.get("FREESURFER_HOME")
        if fs_home is None:
            raise RuntimeError(
                "FREESURFER_HOME is not set. Can't infer MNI template path."
            )
        mni_template = (
            Path(fs_home)
            / "average"
            / "mni_icbm152_nlin_asym_09c"
            / "mni_icbm152_t1_tal_nlin_asym_09c.nii.gz"
        )

        func_root = root / "func"
        if not func_root.exists():
            raise FileNotFoundError(f"func directory not found: {func_root}")

        runs: list[RunConfig] = []
        for run_dir in sorted(func_root.glob("run-*")):
            epi_path = run_dir / epi_basename
            if not epi_path.exists():
                raise FileNotFoundError(
                    f"EPI file not found: {epi_path} "
                    f"(expected basename: {epi_basename})"
                )
            runs.append(RunConfig(id=run_dir.name, epi_file=epi_path))

        return cls(
            subject_id=subject_id,
            day_id=day_id,
            root=root,
            subject_root=root.parent,
            ap_file=root / "fmap" / "AP.nii.gz",
            pa_file=root / "fmap" / "PA.nii.gz",
            fieldmap_dir=root / "fmap",
            t1_file=root.parent / "anat" / "T1.nii.gz",
            mni_template=mni_template,
            runs=runs,
            fieldmap_method="pyhysco",
            epi_phase_encoding="PA",
        )

    @classmethod
    def for_single_run(
        cls,
        subject_id: str,
        day_id: str,
        root: Path,
        run_id: str,
        epi_file: Path,
        t1_file: Path | None = None,
        ap_file: Path | None = None,
        pa_file: Path | None = None,
        fieldmap_dir: Path | None = None,
    ) -> "SubjectDayConfig":
        """
        Build config for a SINGLE run, where epi_file is already a merged 4D EPI.

        Layout:
            subject_root/
              anat/T1.nii
            root/
              fmap/AP.nii, PA.nii
              func/<run_id>/epi_4d.nii.gz
        """
        import os

        # Infer MNI template from FREESURFER_HOME (same as in auto_from_layout)
        fs_home = os.environ.get("FREESURFER_HOME")
        if fs_home is None:
            raise RuntimeError(
                "FREESURFER_HOME is not set. Can't infer MNI template path."
            )
        mni_template = (
            Path(fs_home)
            / "average"
            / "mni_icbm152_nlin_asym_09c"
            / "mni_icbm152_t1_tal_nlin_asym_09c.nii.gz"
        )

        runs = [RunConfig(id=run_id, epi_file=epi_file)]

        def pick_existing(primary: Path, fallback_suffix: str) -> Path:
            if primary.exists():
                return primary
            fallback = primary.with_suffix(primary.suffix + fallback_suffix)
            return fallback if fallback.exists() else primary

        ap_path = ap_file or root / "fmap" / "AP.nii"
        ap_path = pick_existing(ap_path, ".gz")

        pa_path = pa_file or root / "fmap" / "PA.nii"
        pa_path = pick_existing(pa_path, ".gz")

        t1_path = t1_file or root.parent / "anat" / "T1.nii"
        t1_path = pick_existing(t1_path, ".gz")

        return cls(
            subject_id=subject_id,
            day_id=day_id,
            root=root,
            subject_root=root.parent,
            ap_file=ap_path,
            pa_file=pa_path,
            fieldmap_dir=fieldmap_dir or ap_path.parent,
            t1_file=t1_path,
            mni_template=mni_template,
            runs=runs,
            fieldmap_method="pyhysco",
            epi_phase_encoding="PA",
        )


    def to_json(self, path: str | Path):
        """
        Save a simple JSON config so we can re-use it or edit manually.

        We store relative epi_file paths and template path.
        """
        root = self.root
        cfg = {
            "subject_id": self.subject_id,
            "day_id": self.day_id,
            "root": str(root),
            "subject_root": str(self.subject_root),
            "templates": {
                "mni_t1": str(self.mni_template),
            },
            "fieldmap_method": self.fieldmap_method,
            "epi_phase_encoding": self.epi_phase_encoding,
            "registration_threads": self.registration_threads,
            "registration_mode": self.registration_mode,
            "partial_epi_syn": self.partial_epi_syn,
            "ap_file": str(self.ap_file.relative_to(root)),
            "pa_file": str(self.pa_file.relative_to(root)),
            "fieldmap_dir": str((self.fieldmap_dir or self.ap_file.parent).relative_to(root)),
            "runs": [
                {
                    "id": r.id,
                    "epi_file": str(r.epi_file.relative_to(root))
                }
                for r in self.runs
            ],
        }
        path = Path(path)
        path.write_text(json.dumps(cfg, indent=2) + "\n")

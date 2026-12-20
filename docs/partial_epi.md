# Partial-coverage (slab) EPI

For an EPI that covers a slab rather than the whole brain. Opt-in: with the
default `registration_mode: full_brain` nothing changes, neither in the
preparation (same ANTs command) nor in the real-time run (same outputs).
Ported from upstream `71381f0` (K-Demin/DecNef_py) **without** upstream's
`3956b2b`, which made the slab recipe the default for every scan and
changed full-brain transforms.

## Settings

| Key (decnef: under `pipeline`; legacy JSON: top level) | Default | Effect |
| --- | --- | --- |
| `registration_mode` | `full_brain` | `partial_epi`: slab-aware registration in the preparation, per-volume coverage in the real-time run |
| `partial_epi_syn` | `false` | `partial_epi` only: add a SyN refinement after the linear fit |
| `registration_threads` | `1` | ITK threads for the registration (1 = the same transform every time) |

## Preparation (`run_preproc.py`)

```bash
python run_preproc.py --sub S --day D ... --settings-file configs/<study>.yaml
# or explicitly: --registration-mode partial_epi [--partial-epi-syn]
```

`partial_epi` fits the skull-stripped T1 (`anat/T1_brain.nii`, moving) onto
the corrected EPI slab (`epi_unwarped_mean`, fixed): Translation → Rigid
(→ SyN), mutual information inside the EPI mask, initialized from the image
headers (identity), following the
[ANTs partial-slab example](https://github.com/ntustison/PartialSlabEpiT1ImageRegistration).
There is no Affine stage (a slab cannot constrain the stretching of a whole
brain) and no centre-of-mass start (a slab's centroid is not the T1's). The
headers must already place EPI and T1 roughly together; check
`epi2t1_Warped.nii` against `anat/T1_N4.nii` after preparing.

The result is published under the usual names with their usual meaning, so
everything downstream is unchanged:

| File | Meaning |
| --- | --- |
| `func/trans/epi2t1_Composite.h5` | EPI → T1 (the native inverse) |
| `func/trans/epi2t1_InverseComposite.h5` | T1 → EPI (the native forward; WM/ventricle masks) |
| `func/trans/epi2t1_Warped.nii` | EPI on the T1 grid |
| `func/trans/epi2t1_InverseWarped.nii` | T1 on the EPI grid |
| `func/trans/t1_to_partial_epi_*` | the native ANTs outputs |
| `func/trans/registration.json` | the recipe (`mode`, `partial_epi_syn`, threads) |

Existing transforms are reused only by a request for the same recipe;
transforms without `registration.json` are full-brain fits. Switching mode
needs a fresh day directory (nothing is overwritten).

## Real-time run (`decnef`)

With `registration_mode: partial_epi`, for every volume:

1. The estimated motion is applied to the acquisition's field of view
   (`RtpVolreg.resample_support`, linear, no new fit, no intensities): the
   reference-grid voxels this volume actually covers.
2. That coverage goes through the same transform as the BOLD (EPI → T1/MNI)
   and only voxels with full support are kept (`>= 1 - 1e-5`), so no kept
   voxel interpolates a sample from outside the field of view.
3. Uncovered voxels are zeroed in the score input; the final smoothing is
   normalized within the covered voxels (no dimming at the slab edge).
4. `coverage_rt.csv`: per volume, the covered fraction of the reference EPI
   mask, of the final mask, of the decoder voxels, and of the decoder's
   squared weight. Per-volume masks are kept in `coverage/`.

Scoring is unchanged: a decoder voxel outside the slab contributes 0. Watch
`decoder_weight_covered_fraction`: a decoder trained on whole-brain data loses
that share of its weight.

Not done (upstream handles these in later commits that also change the
full-brain pipeline): the GLM still sees the edge voxels' time series as
acquired, including volumes where motion moved them out of view; and the
nuisance masks are the static T1 masks mapped into the slab.

Open work (validation with a cropped full-brain run, the edge-voxel margin, decoder coverage) is
pinned in `docs/to-do-1023.md`, "Pinned for later: slab (partial-coverage) EPI".

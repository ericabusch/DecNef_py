# Configuration

One file per study (YAML or JSON), loaded with `decnef.config.load_settings`
or `--config` on the command line. Every setting lives in it; there is no
module global and no hidden default for a path or a decoder — a missing
required value is an error at load time. `--set key.path=value` overrides any
field; `decnef config show --config f.yaml` prints the effective tree;
`decnef config migrate old.json` translates an old `rt_settings.json` (its
`_comment_*` keys are skipped, `pipeline_engine` is dropped: only the ordered
engine exists).

Simulation parameters (`decnef.simulate.SimulationConfig`: level, number of
volumes, phantom geometry, noise, injected signal, output directory) are not
config keys: they are passed to `start_session(cfg, simulate=...)` or as
`decnef simulate` flags, so a study config never carries test settings.

```yaml
paths:
  base_data: /data/decnef          # required. sub-<sub>/<day>/... lives here       (old --base-data)
  incoming_root: /incoming         # optional here, else --incoming on the CLI       (old --incoming-root)

decoder:
  template: decoders/d.nii         # required when scoring (and for t1/mni spaces: it is the resampling reference)
  roi_txt: null                    # ATR-style ROI_DECODER.txt; preferred over the NIfTI when given
  reference_score_run: null        # run whose scores.csv gives the z-score mean/std   (old --rs)
  enable_scoring: true
  enable_original_score: false     # also score the un-regressed volume -> score_original
  pattern: null                    # training-pattern NIfTI on the decoder grid, for qc.pattern_correlation
                                   # (default: the ROI file's template column)

pipeline:
  TR: 1.4                          # required
  analysis_space: mni              # epi | t1 | mni
  voxel_norm_ref_volumes: 20       # warm-up window: regression readiness / voxel normalisation
  voxel_zscore: false              # running per-voxel z-score of each reg_ready volume, (x - mean) / SD over the run so far
  skip_first_trs: 0                # non-steady-state volumes: no FD/DVARS flag, kept out of the regression fit and the
                                   # normalisation reference (reg_ready false), labelled pre_label (one setting for everything)
  smoothing_fwhm_mm: 0.0
  motion:
    enable_regression: true        # the nuisance GLM on/off (old enable_motion_regression); off = voxel normalisation
    mot_reg: mot6                  # motion regressors in that GLM: none | mot6 | mot12 | dmot6 (case-insensitive).
                                   # none = regression with polynomials / WM / Vent / GS / physio but no motion
    max_poly_order: inf            # inf, or a whole number (kept an int; 2.5 is refused)
    glm_wait_volumes: null         # volumes the cumulative GLM collects before its first fit (reg_ready from the next one;
                                   # RtpRegress raises it to n_regressors + 1). null = voxel_norm_ref_volumes - 1
    brain_radius_mm: 50.0          # FD radius (was hardcoded)
    volreg_mode: heptic            # RtpVolreg regmode (was hardcoded)
  censor:
    fd:    {enable: true, thr: 0.3}                                   # (old enable_fd_censor_reg, fd_thr)
    dvars: {enable: true, thr_robust_z: 3.0, warmup: 20, mask_source: ref_mask}
    plus1: true                    # also censor the volume after a spike (old censor_plus1)
    regress_spikes: false          # true: each flagged volume gets a spike regressor in the GLM (needs enable_regression);
                                   # false: flags are only recorded (regression_status_rt.csv and the score event's
                                   # censored / fd_censor / dvars_censor), scores are unchanged
  nuisance: {use_gs: false, use_wm: true, use_vent: true}
  mask:
    analysis_mask: whole_brain     # whole_brain | cortical_gm | custom
    file: null                     # custom mask (old analysis_mask_file)
    space: final                   # final | epi | t1 | mni (old analysis_mask_space)
  fieldmap:
    method: pyhysco
    epi_phase_encoding: PA         # AP | PA
    preloaded: true                # cache the field once per run (old use_preloaded_pyhysco)
    device: cuda                   # CPU fallback when unavailable
    backend: grid_sample           # grid_sample | gather1d
    save_intermediate_unwarped: true
  resampler: {use_gpu: false, device: cuda}     # GPU warp to the decoder grid instead of antsApplyTransforms
  engine:
    max_workers: 6                 # dcm2niix threads (<= 10)
    commit_wait_timeout_s: 1.0     # skip a scan that was seen but never arrived, once a newer one is ready
    max_retries: 3                 # dcm2niix retries
    dcm2niix_timeout_s: 10.0       # a dcm2niix call is killed after this (then retried)
    rt_max_scan_length: 2000
    stage_timing: false            # write stage_timing_rt.csv (filesystem event -> dcm2niix -> every ordered stage)
  truncate_t1_to_epi_fov: true     # used by the rs_pca plugin's T1 reference
  truncate_t1_padding_vox: 2
  registration_threads: 1          # preparation only (run_preproc.py --settings-file): ITK threads for the epi->T1
                                   # antsRegistration. 1 gives the same transform every time; more is faster but not repeatable
  registration_mode: full_brain    # full_brain | partial_epi: EPI covering a slab, not the whole brain (docs/partial_epi.md)
  partial_epi_syn: false           # partial_epi only: SyN refinement after the linear fit

physio:                            # BIOPAC RetroTS regressors (old biopac_*; enable was true by default, now false)
  enable: false
  host: 0.0.0.0                    # no lab default any more
  port: 15000
  timeout: 0.3                     # seconds to wait for a volume's regressors before zero-filling
  phys_reg: RICOR8                 # RICOR8 | RVT5 | RVT+RICOR13
  handshake: true
  start_online_only: false
  mode: tcp                        # tcp | file
  file: null                       # CSV for mode=file (written by the listener process)
  poll_interval: 0.05
  listener: false                  # run the receiver in its own process (requires enable and mode=file)
  timelag: false                   # write biopac_timelag.csv

qc:
  volume_viewer: false             # live matplotlib viewer in a daemon process (old enable_volume_streamer)
  stream_kind: mc                  # raw | mc | reg | score_input (old 'unwarped' alias = mc)
  every_n: 1
  max_queue: 2
  window_title: RT volume QC
  timing_plot: false               # plot when each volume arrived from the scanner (gap vs TR, offset from schedule);
                                   # records stage_timing_rt.csv even with pipeline.engine.stage_timing: false
  pattern_correlation: false       # per volume: Pearson r across decoder voxels, final volume vs decoder.pattern
                                   # -> decoder_pattern_rt.csv. Without decoder.pattern the reference is the ROI
                                   # file's 5th column, which preparation fills with the mean EPI: then r measures
                                   # how much the volume still looks like the mean image (a stability check), not
                                   # similarity to the training pattern
  live_plots: false                # also redraw the enabled plots in a window during the run
                                   # (PNGs go to <run>/plots/ at the end either way; again any time: decnef plot RUN_DIR)

stages:                            # optional: trial-stage labels for scores.csv / ScoreEvent.stage
  baseline_trs: 20                 # after pipeline.skip_first_trs
  cycle: [[iti, 3], [cue, 4], [scans, 3], [delay, 3], [feedback, 3]]
  n_cycles: 20                     # null = repeat forever
  pre_label: background
  baseline_label: background
  post_label: post_task
```

Validation: choices are checked (and case-folded where the old code did),
`TR > 0`, `smoothing_fwhm_mm >= 0`, `voxel_norm_ref_volumes >= 1`,
`mask.file` required for `custom`, `physio.listener` requires `enable` and
`mode=file`, unknown keys are errors.

Values can also be built in Python: `decnef.config.from_dict({...})`, and a
launcher may set `settings.stages` / `settings.pipeline.voxel_norm_ref_volumes`
before `start_session` (see `examples/nf_events_launcher.py`).


## Censoring and motion regression are options

| Want | Settings |
|---|---|
| No GLM at all (voxel normalisation) | `pipeline.motion.enable_regression: false` |
| GLM without motion regressors | `enable_regression: true`, `mot_reg: none` |
| GLM with motion regressors | `mot_reg: mot6` (or `mot12`, `dmot6`) |
| Linear trend only, from the first few volumes | `mot_reg: none`, `max_poly_order: 1`, `nuisance.use_wm/use_vent/use_gs: false`, `motion.glm_wait_volumes: 3` |
| Each voxel z-scored against the run so far | `voxel_zscore: true` (after the GLM; written to `reg/`) |
| Record FD/DVARS flags only (default) | `censor.fd.enable` / `censor.dvars.enable` true, `censor.regress_spikes: false` |
| Censor flagged volumes in the GLM | `censor.regress_spikes: true` (needs `enable_regression: true`) |
| No flags at all | `censor.fd.enable: false`, `censor.dvars.enable: false` |

Every score event carries `censored`, `fd_censor` and `dvars_censor`, so a task can choose to
ignore censored volumes in any of these modes. With `regress_spikes`, a censored volume's own
residual is zero (the spike regressor absorbs it), so its score is the decoder bias. The 2026-12 audit's
simulation measured what each choice costs in recovered signal:
motion regressors removed most of a task signal that was slightly correlated with motion, while
WM/ventricle regressors and polynomials cost almost nothing.

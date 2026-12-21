# Browser dashboard (`decnef web`)

For the experimenter at the in-room PC: one browser tab to watch data quality
while the scan runs, mark events, edit study settings and start/stop runs.
Layout inspired by the [rt-cloud](https://github.com/brainiak/rt-cloud) web
interface (no code from it).

```bash
decnef web --configs configs/                 # prints http://127.0.0.1:8765/?token=...
decnef web --configs configs/ --launchers launchers.yaml --watch /data/other_runs
```

Open the printed URL (it carries a token; every request needs it). Bookmark
`http://127.0.0.1:8765/#monitor` etc. after the first visit in that tab.

## It never gets in the way of a scan

- Standard library only; its own process. Jobs it starts run at the priority
  you started `decnef web` with (the dashboard process is *not* reniced, since
  every child would inherit that). On Linux the threads that answer the page
  lower only their own priority (per-thread nice 10); on macOS the dashboard
  runs at normal priority (its work is a few small file reads per second).
- It only **reads** run folders: once a second, just the CSV lines added since
  the last read. It never takes events from the pipeline's score queue.
- The slice view is a small PNG made from the newest volume when it changes.
- The page redraws only panels that got new data and does nothing while the
  tab is hidden.
- Jobs started from the page run in their own process group: closing the page,
  or stopping `decnef web`, leaves them running; restart the dashboard and it
  picks the run up again from its files and re-attaches to the job (pid,
  process group, config and log are kept in `<jobs-dir>/jobs.json`): it shows
  as running and **Stop** works. Its exit code is not known after a restart.
- Listens on this computer only (`--host 127.0.0.1`). Do not expose it on the
  hospital network; from another machine use an SSH tunnel
  (`ssh -L 8765:127.0.0.1:8765 lab-machine`).

To check the overhead, replay the same run with and without the dashboard open
and compare `stage_timing_rt.csv` (`qc.timing_plot: true`).

## Tabs

**Monitor.** Pick the run folder (or keep *follow newest*), tick the panels you
want (remembered per browser):

| Panel | From |
| --- | --- |
| Decoder score, coloured by stage (hollow: not regression-ready) | `scores.csv` |
| Score z against the reference run | `scores_z.csv` |
| Head motion (FD) with the censor threshold | `fd_rt.csv` |
| DVARS robust z with the threshold | `dvars_rt.csv` |
| Censoring and regression readiness | `regression_status_rt.csv` |
| Scanner → computer arrival gaps vs TR | `stage_timing_rt.csv` (`qc.timing_plot`) |
| Processing latency per stage vs TR | `stage_timing_rt.csv` |
| Final volume vs decoder pattern (r) | `decoder_pattern_rt.csv` (`qc.pattern_correlation`) |
| Coverage (partial EPI) | `coverage_rt.csv` |
| Latest volume: three slices of raw / mc / reg / final | the run's volume folders |

The bar under the header turns yellow or red with a short message for: FD above
threshold, 3+ censored volumes in a row, a late volume (> 1.5 TR gap),
processing slower than the TR (red when growing), no new volume for a while
during a job, decoder weight in view < 80 %, a failed job or an error in its log
(the log of the running job, else the newest one, whichever job the Log tab
shows), and **missing volumes**: a volume that failed or never arrived writes no
row in any file, so every number between 1 and the newest volume that has no
row anywhere is listed in the bar and drawn as a red line on the panels.

**Mark an event**: type a note (press `M` to jump to the box) or use the quick
buttons. Saved to `<run>/marks.csv` (`volume_idx, wall_time, iso_time, note`,
the volume being the newest one processed) and drawn as a purple line on every
panel.

**Run.** Start `decnef run` (live scanner data), `decnef simulate` or `decnef
replay`, or a task launcher (below), with a config from the configs folder.
For a replay, *run* is the run field of the recorded DICOM names and
*replay_run* the new run id written under the job's folder (as `decnef replay
--run R --replay-run N`); *max_volumes* is optional.
One job at a time. **Stop** sends Ctrl-C (the ordered shutdown), then
terminates after 15 s. The Log tab shows the job's output.

**Settings.** A form generated from the config schema (choices as menus, the
comments from `config.py` as help, sections fold), the changes listed against
the file as loaded. **Validate** runs the pipeline's own checks; **Save** writes
only valid settings, never over a file without *overwrite* (which keeps a
`.bak-<time>` copy), and never over the config of the running job. The file is
rewritten in full: comments in a hand-written YAML are not kept, so save under
a new name to keep the original.

## Task launchers

A YAML file (`--launchers`) adds entries to the Run tab. Each command is a list;
`{field}` is replaced by the value typed in the form (`{config}` becomes the
config's full path, `{out_dir}` the job folder, `{python}` this Python):

```yaml
affrt_clips:
  label: affRT clips run
  fields: [config, sub, day, run]
  command: ["{python}", "run_task.py", "--config", "{config}", "--sub", "{sub}", "--day", "{day}", "--run", "{run}", "--task", "clips"]
  cwd: /home/erica/affRT_study
  watch: /SSD2/erica/affRT_study/data       # where its run folders appear (for Monitor)
```

The task keeps its own window, display and session; the dashboard only starts
it, watches its run folder, and stops it (Ctrl-C, as from a terminal).

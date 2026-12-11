# Results Format

Deliverable scripts write experiment outputs through `results.py` (`Run`, `write_tables`), and `unified.py build` joins them into `results/unified.csv`, `results/unified_summary.md`, `results/table_*.tex`, and `results/fig_*.{pdf,png}`.

## Layout

```
outputs/<experiment>/<run_id>/      gitignored; one directory per run
  run.json                          provenance: what ran, on what, with which code
  metrics.csv                       aggregate numbers, long format (schema below)
  <unit>.csv                        one row per episode / event / frame (schemas below)
  figures/                          optional
results/                            tracked; written by deliverable scripts and unified.py
  <experiment>.csv                  every metrics.csv row behind its tables, plus run_id
  <experiment>_<table>.tex          one per experiment table
  <experiment>_numbers.tex          \res{...} macros, one per metric row
  unified.csv                       joined paper-level metrics and 95% CIs across all monitors
  unified_summary.md                readable markdown summary of unified.csv
  table_*.tex, fig_*.{pdf,png}      paper tables and Figures 2–4 rendered from unified.csv
```

`run_id` is `<YYYYmmdd-HHMMSS>-<experiment>-<tag>`, e.g. `20261029-021552-oracle-events`.

Experiments (= script names): `libero_baseline` (SmolVLA episode success, Normal vs. LIBERO-VPro `B1.delay0.5s_agent`), `oracle` (scripted oracle pose and finger opening), `oracle_degraded` (pose noise, dropout, and lag ablations), `foundation_pose` (256 px RGB-D pose tracking on scripted events), `oracle_rollouts` (oracle pose and finger opening on SmolVLA grasp attempts), `policy_monitor` (SmolVLA action-chunk drift and end-effector tracking ablation), and `vlm_monitor` (legacy VLM table importer; current VLM runs feed directly into `unified.py build` and `vlm_calibrate.py`).

## Tables

Each deliverable script declares its tables in `TABLES`; `write_tables` writes `<experiment>_<table>.tex` and deletes stale tables for that experiment. The paper's main and supplementary quantitative tables (`table_a.tex`, `table_a_calibrated_vlms.tex`, `table_a_brush.tex`, `table_b.tex`, `table_policy.tex`) and Figures 2–4 (`fig_table_b_drops`, `fig_table_a`, `fig_policy_vlm_cal`) are rendered directly from `results/unified.csv`.

| Experiment | Tables |
|---|---|
| `libero_baseline` | `success`, `drop`, `no_live_vision` |
| `oracle` | `headline`, `by_event_type`, `by_source`, `label_sanity`, `ambiguous_sensitivity` |
| `oracle_degraded` | `auroc`, `auroc_by_event_type` |
| `foundation_pose` | `accuracy`, `accuracy_by_type`, `headline`, `by_event_type`, `by_source`, `label_sanity`, `degraded_subset` |
| `oracle_rollouts` | `detection`, `any_alarm`, `by_setting`, `coverage`, `frame_baseline` |
| `policy_monitor` | `detection`, `any_alarm`, `by_setting`, `coverage` |

## run.json

| Field | Meaning |
|---|---|
| `run_id`, `experiment`, `tag` | identity |
| `created_utc`, `host`, `slurm_job_id` | when and where |
| `git_commit`, `git_dirty` | code version; `git_dirty: true` means uncommitted changes were used |
| `script`, `argv` | entry point and arguments |
| `hardware` | e.g. `cuda:NVIDIA A100`, `cpu`, `mps` |
| `datasets` | list of `{name, path, manifest_sha256}`; the hash is of the dataset's `SHA256SUMS` or labels file |
| `config` | every parameter that changes results (thresholds, cutoffs, seeds, resolutions) |
| `protocol` | one paragraph: what is held out, what was calibrated on what, anything exploratory |
| `status` | `complete`, `partial`, or `failed` |

## metrics.csv (long format)

One number per row. Columns, in this order:

| Column | Example | Notes |
|---|---|---|
| `experiment` | `oracle` | |
| `dataset` | `events`, `libero`, `libero_vpro` | |
| `split` | `dev`, `test`, `all` | `test` only for data never used to calibrate |
| `subject_type` | `policy`, `monitor`, `estimator` | |
| `subject` | `smolvla`, `oracle.combined`, `foundationpose` | |
| `condition` | `normal`, `B1.delay0.5s_agent`, `noise_cm=2` | perturbation or degradation applied |
| `group` | `all`, `source=injected:shift_object`, `suite=libero_object`, `camera=wrist` | breakdown; `all` for the headline |
| `cutoff_steps` | `5` | empty when not applicable |
| `metric` | `success_rate`, `auroc`, `failure_recall`, `false_alarm_rate`, `pos_err_cm_median` | |
| `value` | `0.85` | fractions as 0–1, distances in cm, angles in degrees, times in seconds |
| `ci_low`, `ci_high` | | 95%: Wilson for proportions, bootstrap for episodes/AUROC; empty if not computed |
| `n` | `100` | units the value is computed over |
| `notes` | `exploratory` | free text |

## Unit files

`episodes.csv` (libero_baseline): `policy, suite, task_id, trial, condition, category, success, steps, max_steps, replan_steps, wall_s, seed`

`event_scores.csv` (oracle, oracle_degraded, foundation_pose, oracle_rollouts, policy_monitor): `monitor, dataset, event_id, condition, cutoff_steps, score, threshold, alarm, label, source, inference_s`

`pose_errors.csv` (foundation_pose): `estimator, dataset, event_id, camera, resolution, step, pos_err_cm, rot_err_deg, adds_cm, tracked, ms`

Booleans are `0`/`1`. Missing values are empty cells, never `nan` strings.

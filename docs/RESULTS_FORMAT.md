# Results format

Every deliverable script writes this layout through `results.py` (`Run`, `write_tables`).

## Layout

```
outputs/<experiment>/<run_id>/      gitignored; one directory per run
  run.json                          provenance: what ran, on what, with which code
  metrics.csv                       aggregate numbers, long format (schema below)
  <unit>.csv                        one row per episode / event / frame (schemas below)
  figures/                          optional
results/                            tracked; written only by the deliverable scripts
  <experiment>.csv                  every metrics.csv row behind its tables, plus run_id
  <experiment>_<table>.tex          one per table
  <experiment>_numbers.tex          \res{...} macros, one per metric row
```

`run_id` is `<YYYYmmdd-HHMMSS>-<experiment>-<tag>`, e.g. `20261029-021552-oracle-events`.

Experiments (= script names): `libero_baseline` (policy success, Normal vs LIBERO-VPro B1),
`oracle` (monitor with ground-truth pose), `oracle_degraded` (monitor under pose noise / dropout /
lag), `foundation_pose` (estimated vs ground-truth pose; monitor using estimated poses),
`oracle_rollouts` (monitor on the policies' own grasp attempts), `vlm_monitor` (image-only VLM
monitor logs imported by `vlm_results.py`), and `policy_monitor` (the policy's own predictions as the signal, on
the same grasp attempts as `oracle_rollouts`).

## Tables

Each script declares its tables in `TABLES`; `write_tables` writes one `<experiment>_<table>.tex` per
table with rows and deletes the experiment's other `.tex` files (`oracle_*` leaves `oracle_degraded_*`
alone), so `results/` holds only what the current code
produces.

| Experiment | Tables |
|---|---|
| `libero_baseline` | `success`, `drop`, `no_live_vision` |
| `oracle` | `headline`, `by_event_type`, `by_source`, `label_sanity`, `ambiguous_sensitivity` |
| `oracle_degraded` | `auroc`, `auroc_by_event_type` |
| `foundation_pose` | `accuracy`, `accuracy_by_type`, `headline`, `by_event_type`, `by_source`, `label_sanity`, `degraded_subset` |
| `oracle_rollouts` | `detection`, `any_alarm`, `by_setting`, `coverage`, `frame_baseline` |
| `vlm_monitor` | `headline`, `operational`, `by_event_type` |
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
| `protocol` | one paragraph: what is held out, what was tuned on what, anything exploratory |
| `status` | `complete`, `partial`, or `failed` |

## metrics.csv (long format)

One number per row. Columns, in this order:

| Column | Example | Notes |
|---|---|---|
| `experiment` | `oracle` | |
| `dataset` | `events`, `libero`, `libero_vpro` | |
| `split` | `dev`, `test`, `all` | `test` only for data never used to tune |
| `subject_type` | `policy`, `monitor`, `estimator` | |
| `subject` | `smolvla`, `openvla`, `oracle.combined`, `foundationpose` | |
| `condition` | `normal`, `B1.freeze_agent`, `noise_cm=2` | perturbation or degradation applied |
| `group` | `all`, `source=injected:shift_object`, `suite=libero_object`, `camera=wrist` | breakdown; `all` for the headline |
| `cutoff_steps` | `5` | empty when not applicable |
| `metric` | `success_rate`, `auroc`, `failure_recall`, `false_alarm_rate`, `pos_err_cm_median` | |
| `value` | `0.85` | fractions as 0–1, distances in cm, angles in degrees, times in seconds |
| `ci_low`, `ci_high` | | 95%: Wilson for proportions, bootstrap for AUROC; empty if not computed |
| `n` | `100` | units the value is computed over |
| `notes` | `exploratory` | free text; `exploratory` marks anything tuned on its own test data |

## Unit files

`episodes.csv` (libero_baseline): `policy, suite, task_id, trial, condition, category, success, steps,
max_steps, replan_steps, wall_s, seed`

`event_scores.csv` (oracle, oracle_degraded, foundation_pose, oracle_rollouts, policy_monitor): `monitor, dataset, event_id, condition, cutoff_steps, score,
threshold, alarm, label, source, inference_s`

`pose_errors.csv` (foundation_pose): `estimator, dataset, event_id, camera, resolution, step,
pos_err_cm, rot_err_deg, adds_cm, tracked, ms`

Booleans are `0`/`1`. Missing values are empty cells, never `nan` strings.

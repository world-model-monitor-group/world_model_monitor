# Policy monitor on the shared attempt set

`policy_monitor.py` at the repo root is the midterm experiment and is unchanged. This folder scores the same
signals, plus two from the 2026 literature and a finger-opening floor, on a shared dataset's attempt ids and
cutoffs, and writes the prediction files the team's scorer reads (`third_party/LIBERO-contact-team-review/TEAM_HANDOFF.md`).

| File | What it does |
|---|---|
| `signals.py` | The window from the close command to an observation step, and the signals on it |
| `calibrate.py` | Episode-grouped calibration splits and conformal thresholds |
| `shared.py` | Command line: shared dataset + baseline run → one prediction CSV per monitor |

## Run

From the repo root, in the environment that runs `policy_monitor.py`:

```bash
python -m policy.shared --dataset <shared-dataset> --run <baseline-run> --out <dir>
python -m policy.shared --dataset <shared-dataset> --run <baseline-run> --out <dir-normal> --mode normal
python third_party/LIBERO-contact-team-review/analysis/evaluate_lift_contact.py score --dataset <shared-dataset> \
  --team-predictions <dir>/policy.*.csv <dir>/proprio.gripper.csv --out-dir <scores>
```

The baseline run must have chunk logging (the default). Nothing here needs the simulator or a GPU.

## The shared run of 2026-12-04

`data/` is gitignored, so the run is local. Download the team's Drive folder
`20261204-053241-libero_baseline-contact_shared` into `data/shared/` under the same name (`frames/` and `images/`
are not needed here). The scorer is in `third_party/LIBERO-contact-team-review/analysis/`.

```bash
R=data/shared/20261204-053241-libero_baseline-contact_shared
python -m policy.shared --dataset $R/lift_contact_b82bb21777 --run $R --out $R/policy_predictions/cross5
python -m policy.shared --dataset $R/lift_contact_b82bb21777 --run $R --out $R/policy_predictions/cross10 --folds 10
```

| In `$R` | From | Content |
|---|---|---|
| `states/`, `episodes_*.jsonl`, `run.json`, `episodes.csv`, `metrics.csv` | Drive | the baseline run: 40 episodes |
| `lift_contact_b82bb21777/` | Drive | frozen dataset: 32 scored attempts, 102 queries, labels |
| `contact_results_3b06b6d900_2a4e0033c1/` | Drive | VLM comparison and the policy/pose templates |
| `policy_predictions/cross5`, `cross10` | this folder | prediction files; `cross10/scored/` is the scorer's output |

This run has 10 SmolVLA and 1 OpenVLA `SUCCESS` attempts, so OpenVLA is `UNAVAILABLE` throughout and SmolVLA gets
verdicts on 15 (`cross5`) or 23 (`cross10`) of its queries. Preliminary: it needs more trials per task.

## Monitors

| Monitor | Policies | Signal |
|---|---|---|
| `policy.plan`, `policy.step` | SmolVLA | executed actions vs the chunk predicted at the close / at the previous decision |
| `policy.entropy` | OpenVLA | mean action-token entropy over the window |
| `policy.motion` | both | realized vs commanded end-effector displacement |
| `policy.combined` | both | max of the four above over their thresholds: the midterm's definition, unchanged |
| `policy.overlap` | SmolVLA | speed-normalized, smoothed disagreement of consecutive chunks (after VLA-FAIL, arXiv 2606.21386) |
| `policy.entropy_peak` | OpenVLA | peak of 0.25 s window means of token entropy (after arXiv 2603.18342) |
| `proprio.gripper` | both | finger opening vs its median on calibration successes: the proprioceptive floor |

A monitor is `UNAVAILABLE` on a policy that does not provide its signal, so the scorer reports single-policy
monitors per policy and withholds their pooled rows. `policy.combined` and `proprio.gripper` cover both policies.

The constants of the two added signals (`ALPHA`, `V_MIN`, `PEAK_W` in `signals.py`) are fixed and not tuned on
outcomes. Our forms follow the cited papers' ideas, not their exact formulas.

## What the monitor reads

Per episode, only `action`, `chunk`, `entropy`, `eef_pos` and `gripper_qpos`, and only rows from the close step
through the query's observation step. It never reads object pose, contact flags or the episode outcome. The
success definition and the clock's anchor both come from the dataset, so a change to either needs no code change.

## Calibration split

Thresholds are conformal at 95 % on `SUCCESS` attempts of the same policy at the same cutoff.

- `cross` (default): 5-fold over (task, trial) groups. A group holds every setting's episode of one initial
  state, and an attempt is scored with thresholds fitted on other groups only. Every attempt gets a verdict.
- `normal`: fitted on Normal-setting successes and applied to the other settings; Normal attempts are
  `UNAVAILABLE`. Monitor names end in `.normal_cal`.

A calibration pool with fewer than 8 successes gives `UNAVAILABLE`, not a guess. With one trial per task the pools
are small and the conformal rank is often the largest calibration score (`capped_at_max` in `calibration.json`),
so false-alarm rates sit above the nominal 5 %. `calibration.json` records the folds, pool sizes and thresholds.

## Latency

`total_latency_ms` is this script's scoring time for the query, plus the policy's mean per-step inference time
for monitors that read the policy's output at the observation step. `policy.motion` and `proprio.gripper` read
state only.

## Tests

```bash
python3 -m pytest tests/test_policy_shared.py
```

Synthetic run and dataset. One test runs the team's scorer on the files and is skipped when the review package is
not in the checkout.

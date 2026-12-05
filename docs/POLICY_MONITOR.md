# Policy-based monitor

## Where it fits in the group project

The proposal names three candidate monitors. The pose/object-tracker branch is `oracle.py`, `oracle_degraded.py`,
`foundation_pose.py` and `oracle_rollouts.py`; the VLM branch is `vlm_run.py` and friends (`docs/VLM_MONITOR.md`).
This is the third: use the policy directly. The monitor predicts what the policy will do next from what it is doing
now and compares that prediction to what actually happens; the discrepancy is the error signal.

| Monitor | What it observes | Failure signal |
|---|---|---|
| Oracle / FoundationPose | object pose + robot state | object did not move with the gripper |
| VLMs | RGB images + task text | model classifies the grasp as success or failure |
| Policy-based | the policy's own outputs + robot state | the policy departs from its own plan, or its action distribution spreads |

## Signals

Both VLAs decide every 50 ms step. SmolVLA predicts a 50-step action chunk at every decision and executes only the
first action, so the discarded 49 actions are its forecast of its own next second and a half. OpenVLA predicts one
action as 7 discrete tokens, each with a distribution over 256 bins.

- **plan** (SmolVLA): after the gripper closes at step j, how far the actions actually taken at j+1..j+k are from
  the chunk predicted at j. A grasp that works needs no new plan; a grasp that fails makes the policy re-plan as
  soon as it sees the outcome.
- **step** (SmolVLA): the one-step-ahead version, each action against the previous decision's prediction of it.
  Local, and noisier (flow-matching noise is redrawn per decision).
- **entropy** (OpenVLA): mean action-token entropy over the window. The policy's own uncertainty, available before
  any effect is visible.
- **motion** (both): realized end-effector displacement against the commanded deltas (0.05 m per unit action,
  gain fitted on successes). The literal expected-effect-vs-observed-effect check from proprioception; expected
  to be weak on grasps because a light object barely changes tracking. Kept as the baseline of this branch.
- **combined**: max over the policy's terms of term / threshold.

Thresholds are conformal per policy (`oracle.conformal`, 95 %), either cross-fitted within the rollouts or fitted on
Normal-setting successes and applied under camera staleness. See `docs/EXPERIMENTS.md` section 5.

## What the state logs must contain

`libero_baseline.py` writes, per step, `chunk` (T, chunk_size, 7), `entropy` (T, 7) and `action_std` (T, 7) next
to the executed `action` (schema in the run's `run.json`). Runs made before this logging existed, or with
`--no-chunk-log`, have no `chunk` array and `policy_monitor.py` refuses them with a message. The executed actions
are identical with and without the logging: SmolVLA's executed action is computed exactly as before and the
chunk is post-processed from the same forward pass; OpenVLA's `output_scores` path is cross-checked against
`predict_action` on the first request of every server process.

## Reading the results against `oracle_rollouts`

Run both on the same `libero_baseline` run. Event ids (`<policy>__<setting>__t<task>__r<trial>__j<step>`) are
identical, so any attempt can be looked up in both `event_scores.csv` files. The paired comparison is
`results/oracle_rollouts_by_setting.tex` (condition `thresholds=cross-fitted`) against
`results/policy_monitor_by_setting.tex` (condition `thresholds=cross-fitted`): same attempts, same labels, same
cutoff, same false-alarm target. The expected pattern is that the pose monitor keeps its recall under camera
staleness while plan and step lose theirs, because the policy cannot see what it cannot see.

Caveats: with one trial per task the per-policy calibration pools have a few dozen successes, so the conformal
rank is often the maximum calibration score (recorded as `capped_at_max` in `run.json`); cross-fitted rows pool
settings and are not held out across them; attempts are not independent within an episode (intervals resample
episodes).

## On the shared attempt set

`policy/` scores these signals on a shared dataset's attempt ids and cutoffs and writes the prediction files the
team's scorer reads, with calibration split by episode group. It adds two signals from recent work and a
finger-opening floor. See `policy/README.md`.

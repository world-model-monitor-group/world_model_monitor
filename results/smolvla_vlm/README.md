# SmolVLA grasp monitoring

All seven monitors see the same 310 SmolVLA grasp attempts across ten LIBERO-Object tasks and 99 episodes with attempts. A grasp succeeds if both finger pads touch the target one second after the gripper starts closing. Each cutoff is measured from that close command. The 0.25 and 0.50 s checks predict later contact. The 1.00 s check coincides with the label.

| SmolVLA main camera | Episodes with attempts | Attempts | Actual successes | Actual failures |
| --- | ---: | ---: | ---: | ---: |
| Normal | 50 | 89 | 54 | 35 |
| Delayed by 0.5 s | 49 | 221 | 56 | 165 |

The delay affects the policy's main camera. The VLMs inspect the live recorded camera views in both conditions.

## Files

- [Comparison workbook](SmolVLA_monitor_comparison.xlsx) presents one table per camera condition.
- [Comparison CSV](comparison.csv) has 66 rows covering two camera conditions, three cutoffs, and eleven monitor/decision-rule combinations. Correct successes and false alarms each use actual successes as their denominator. Failure recall uses actual failures. Inconclusive zero-shot responses earn no correct verdict and raise no alarm. The 95% intervals resample episodes.
- [Guardian decisions](guardian_decisions.csv) contains all 1,860 attempt-level records for the two variants and three cutoffs. Join on `event_id` and `cutoff_steps` (5, 10, or 20). `classification` gives the zero-shot verdict. The calibrated rule raises an alarm when `failure_score > threshold`. Each row includes the held-out fold and both decision-ready times in seconds.

## Sources and comparison

Qwen A/B, I-FailSense and the three baselines use the five-trial rollout predictions in the [v1.0-data release](https://github.com/world-model-monitor-group/world_model_monitor/releases/tag/v1.0-data). The baseline rows use the cross-fitted `policy.plan`, `oracle.robot` (finger opening) and `oracle.combined` (simulator pose and finger opening) decisions. Guardian scores and timings come from the two A100 runs archived in `SmolVLA_guardian_results.zip` (0.50 s) and `SmolVLA_Guardian_remaining_results.zip` (0.25 and 1.00 s).

The calibrated VLMs and native policy share two episode-grouped folds. Each held-out fold uses a threshold fitted on 55 successful SmolVLA grasps in the other fold, targeting a 5% false-alarm rate. The published pose and finger thresholds pool calibration examples from both policies. All rows here use only SmolVLA for evaluation. See the [calibration tools](../../experiments/rollout_calibration/README.md).

The VLM timing column adds each observation cutoff to the measured processing time. Guardian used an NVIDIA A100-SXM4-80GB. The released Qwen and I-FailSense run configurations omit the GPU model. Blank timing cells indicate that this comparison supplies no timing estimate for that row.

# LIBERO contact experiment — pre-run team review

**Question for the team.** At the moment the robot starts trying to lift, can each monitor tell whether a gripper finger touched the intended object during closing? How soon does a correct answer arrive?

**What we plan to run.** One shared LIBERO-Object collection using group commit `6b09820c449519bdfb8c7aeaa1d4f2167334534c`. The preset covers 10 grocery-object tasks, SmolVLA and OpenVLA, normal cameras and a half-second delay on the policy’s main camera, with one trial per combination. That gives 40 planned episodes. An episode can contain zero, one, or several eligible attempts. Their IDs and camera recordings become available after collection.

| Decision to review | Proposed rule |
|---|---|
| What counts as success? | Either finger pad touches the target at any point from the close command through the state immediately before the first lift command executes. A brief brush or contact already present at close counts. The object may stay on the table. |
| Which attempts get a time zero? | The baseline requires 3 consecutive close commands and a 20-step gap between accepted starts. While the gripper is still commanded closed, the first upward command with normalized vertical action at least 0.1 marks a lift attempt. A close with no distinct lift is recorded with its exclusion reason. |
| When does each monitor answer? | At lift onset and 0.25, 0.50 and 1.00 seconds later. Each answer concerns contact during the same preceding close. Later checks can use additional evidence, but the answer key stays fixed. |
| What can the monitors see? | Each VLM gets live main- and wrist-camera frames at close onset, midway through closing, lift onset and the current cutoff. The raw run keeps every frame. Pose and policy monitors use their native signals through the same cutoff. In the delayed condition the VLM still sees live images. Simulator contacts are reserved for grading. |
| How will we compare them? | Join predictions on the same attempt ID and cutoff. Compare accuracy, the fraction of no-contact attempts flagged, false alarms on actual contacts, and decision time including processing. The headline timing table uses attempts eligible at all four cutoffs. Confidence intervals resample whole episodes. |

**Example.** The fingers start closing at 0.0 s, one finger brushes the target at 1.2 s, and the robot commands a lift at 1.5 s. This is a contact success even if the hand comes up empty. The monitors answer at 1.5, 1.75, 2.0 and 2.5 s, when those observations are available. This example illustrates the rule and is separate from the planned recordings.

## What to open

- `shared_libero_grasps.ipynb` is the exact Colab notebook. Its cells can be reviewed without executing them.
- `analysis/` contains readable copies of the notebook’s four scripts, including the prompts and model revisions for Qwen2.5-VL-7B, Guardian Vanilla, Guardian Thinking and I-FailSense. This run uses frozen checkpoints, including the released CALVIN I-FailSense head.
- `TEAM_HANDOFF.md` explains how the pose and policy teams can use the recorded attempt IDs, submit predictions and verify the shared data. The notebook generates blank prediction templates when it exports the dataset.
- `baseline/world_model_monitor-main.zip` is the original group source archive. Its existing results belong to earlier experiments. The notebook fetches the pinned commit and submodule in Colab.
- `SHA256SUMS` lists the hashes of the files in this review package.

## Feedback requested before collection

1. Does a brief one-finger touch count as success for this first experiment, including contact already present when closing starts?
2. Is the proposed upward-command threshold a reasonable point to start the clock, and should closes without a distinct lift stay outside this comparison?
3. Can each team produce a verdict and processing time for the same attempt IDs and cutoffs using its available signals? In particular, is everyone comfortable with the VLM receiving live camera views in the delayed-policy condition?

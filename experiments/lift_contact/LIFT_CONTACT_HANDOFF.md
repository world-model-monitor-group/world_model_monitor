# Score another monitor on the shared LIBERO contact attempts

Use the raw baseline run, its frozen contact dataset, and `evaluate_lift_contact.py` from the same experiment. Each prediction answers “Did either gripper finger pad touch the designated target during the closing phase, by the start of the upward command?” Lift success and final task completion are separate outcomes.

## Find each observation

After receiving the run, verify the shared export and its source logs. The command reads the complete camera archives and checks every stored digest.

```bash
python evaluate_lift_contact.py verify --dataset <shared-dataset> --run <baseline-run>
```

1. Read `dataset_info.json` for the baseline commit, control rate, lift threshold, anchor rule and camera feed. `raw_files.jsonl` lists the SHA-256 hashes of the source files in the baseline run.
2. Read `queries.jsonl`. Its keys are the exact `(event_id, cutoff_steps)` pairs to score. Each row identifies the episode, close step, lift step and observation step. The four supplied main/wrist snapshots come from the recorded `frame_steps`. For a state-based monitor, use the matching episode NPZ under the run's `states/` directory. State and frame row `j` represent the instant before action row `j` executes. The fixed query at the lift command includes that command. A decision cannot use the state or frame produced by an action beyond the stated observation step.
3. `attempts.jsonl` records all candidate closes, including those with no anchor or an unavailable later cutoff. Score exactly the issued queries at 0, 5, 10 and 20 control steps after the lift anchor. Use `labels.jsonl` only during scoring. Exclude both pad-contact flags, `contact_any`, ground-truth outcome fields and first-contact timestamps from model inputs.
4. Preserve the native inputs for your monitor. In delayed-camera conditions the VLM sees the live main and wrist images. The raw logs also identify the frames the controlling policy actually received. Record which stream your method uses. If you tune a prompt or a threshold, document the calibration split and keep each calibration episode separate from the episodes you score.

## Submit predictions

Generate a separate label-free CSV for each method. Preserve the exported SHA-256, event IDs, observation steps and cutoffs.

```bash
python evaluate_lift_contact.py template --dataset <shared-dataset> --monitor pose --out pose.csv
```

Fill `classification` with `CONTACT`, `NO_CONTACT`, `UNCERTAIN`, or `UNAVAILABLE`. Fill `total_latency_ms` with the elapsed processing time after the observation is available, including any policy computation your monitor still needs before it can issue a verdict. Leave timing blank if unmeasured. A pose monitor calibrated against a different grasp definition may need recalibration.

```bash
python evaluate_lift_contact.py score --dataset <shared-dataset> \
  --vlm-runs <qwen-dir> <guardian-vanilla-dir> <guardian-thinking-dir> <ifailsense-dir> \
  --team-predictions pose.csv policy.csv --out-dir <comparison-directory>
```

Use `--team-predictions` alone for a first pass on teammates' monitors. Omit that option when scoring just the VLMs.

## Read the comparison

- `comparison.csv` gives accuracy, the fraction of no-contact attempts flagged, and the fraction of actual contacts falsely flagged. Counts expose abstentions, parse failures, unavailable predictions and the number of timed observations. Abstentions and parse failures earn zero correct predictions and issue no alarm. Unavailable predictions withhold the corresponding rates. The 95% percentile intervals resample whole episodes, and require at least two contributing episodes.
- For the pooled rows, select `policy=ALL` and `setting=ALL`. The `eligible_at_cutoff` cohort uses every common query at that cutoff. The `same_four_cutoffs` cohort uses the same attempts at all four times so that a timing trend cannot come from changes in which attempts are observed.
- `first_correct.csv` gives the first matching verdict per attempt, whether a later verdict reversed it, and the first NO_CONTACT alarm. `first_correct_independent_s` assumes independent cutoff queries with processing latency added. `first_correct_fifo_s` models the four checks sharing one worker and processing in order. These are times from the lift anchor, conditional on the recorded independent inference latencies. A first correct verdict measures an answer matching the simulator. A model that always guesses one class can also match that class early, so interpret this file alongside accuracy and false alarms.

# Calibrate the VLM alarms on the Table 3 rollouts

Use the original zero-shot scores to ask how many failures a VLM detects after tuning its alarm threshold on successful grasps. Model weights, prompts, images and original zero-shot results stay fixed. This calculation runs on CPU.

The [SmolVLA comparison](../../results/smolvla_vlm/) includes Qwen A/B, I-FailSense, Guardian Vanilla, and Guardian Thinking at all three cutoffs. For Guardian, the [A100 runner](SMOLVLA_RUN.md) records a continuous failure score in addition to the generated verdict. The CPU example below uses the scores already available for Qwen A/B and I-FailSense in the original release.

## Inputs

Use the frozen five-trial rollout benchmark. Its 689 attempts span 197 episodes with attempts. Failure means both finger pads were **not simultaneously touching** the target at the one-second label check. The three observations are at 5, 10 and 20 control steps after the **close command** (0.25, 0.50 and 1.00 seconds). These paths and split rules were verified on the v1.0-data release (source commit `ea6bad1560ae66015359b1d57eb8714ad8d2e4d8`).

* **Attempt manifest (CSV).** Supply one row per attempt with `event_id,episode_id,policy,fold,label,calibration_eligible`. Use globally unique episode IDs and copy the original policy monitor's fold assignments. Every attempt in one episode has the same fold. Use `smolvla` and `openvla` as policies and `SUCCESS` and `FAILURE` as labels. The default benchmark check expects 110 successes and 200 failures for SmolVLA and 42 successes and 337 failures for OpenVLA.
* **Reference calibration pool.** The release's native SmolVLA plan and OpenVLA entropy thresholds use all successes from the other fold of the same policy: 55 and 21 successes, respectively, per fold. The manifest builder reproduces the released episode-grouped split and checks the reconstructed thresholds against all 2,067 native policy records. The half-split in the release is used for the multi-term combined score only.
* **Model scores (CSV or JSONL).** Supply scores for one model per invocation. Each row needs `event_id`, `cutoff_steps` (or integer `observation_steps`) and `failure_score`. Higher scores indicate greater evidence of failure. For Qwen use the A/B readout's mismatch-minus-success log probability. For I-FailSense use the recorded failure vote fraction. A generic `score` column can be a binary copy of the verdict in older exports. Verify its provenance before mapping it to `failure_score`. Aggregate metrics, confidence in the predicted class and hard Guardian or Qwen direct verdicts cannot recover the original model scores.

## Reproduce the release run

Run in a fresh working directory. Set `scripts` to this directory containing the Python tools. The example reads the original predictions archive from Downloads. It uses only the standard Python library and takes no GPU time.

```bash
archive="$HOME/Downloads/monitor_predictions.tar.gz"
scripts="/path/to/experiments/rollout_calibration"
python3 "$scripts/prepare_release_manifest.py" --predictions-archive "$archive" --out attempts.csv
for family in qwen7b_ab ifailsense; do
  for cutoff in 05 10 20; do
    tar -xOzf "$archive" "monitor_predictions/vlm_rollouts_5trials/${family}_t${cutoff}/predictions.jsonl" > "${family}_${cutoff}.jsonl"
  done
done
python3 "$scripts/calibrate_vlm.py" --manifest attempts.csv --model qwen-ab \
    --predictions qwen7b_ab_05.jsonl qwen7b_ab_10.jsonl qwen7b_ab_20.jsonl --out qwen-ab
python3 "$scripts/calibrate_vlm.py" --manifest attempts.csv --model ifailsense \
    --predictions ifailsense_05.jsonl ifailsense_10.jsonl ifailsense_20.jsonl --out ifailsense
```

Give each invocation a new output directory. The default minimum is eight training successes per policy in the opposite fold, counted before any split into single-term and combined calibration pools. If the baseline uses a different minimum, match it with `--min-calibration`. The threshold uses the eligible successes for that policy and cutoff. A missing score from this required calibration pool withholds that threshold and its held-out decisions. Use `--allow-subset` only for smoke tests; that mode allows a smaller manifest and optional calibration eligibility flags.

The nominal calibration target is 5% false alarms. The paper's evaluation target permits up to 10% false alarms alongside at least 80% recall and an alarm within one second. Report actual held-out performance. Discrete votes can tie at the I-FailSense threshold, so the strict greater-than alarm rule can yield fewer alarms than the nominal target.

## Read the outputs

* `thresholds.csv` records calibration sample sizes, order-statistic ranks and fitted thresholds.
* `decisions.csv` records individual held-out decisions for matching to other monitors by event ID and cutoff. Check unavailable attempts and missing predictions before comparing methods.
* `summary.csv` reports coverage, failure recall and false-alarm rates with 95% episode-bootstrap intervals. A blank rate means the corresponding class lacks complete coverage or has no examples. Present the calibrated results alongside the original zero-shot rows and identify any incomplete coverage.
* If the input supplies `total_latency_ms` for each prediction, the summary also counts true and false alarms ready by one second for each individual cutoff. Those counts use each observation time plus its measured processing time. They are blank if timing or decisions are incomplete.

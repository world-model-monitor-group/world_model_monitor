# world_model_monitor

Frozen vision-language-action policies (SmolVLA, OpenVLA) on LIBERO-Object, with and without
LIBERO-VPro camera staleness, and external action–effect monitors that flag when a grasp did not have
its expected effect.  The monitors include simulator-pose and FoundationPose baselines plus VLM
observers (Qwen2.5-VL, Guardian-FailCot and I-FailSense).

## Setup

On an ARC cluster node:

```bash
git clone --recurse-submodules git@github.com:adamtrnguyen/world_model_monitor.git
cd world_model_monitor
direnv allow
bash setup.sh
```

## Reproduce

Run from the repo root. `bash reproduce.sh` runs steps A–G in order and keeps an existing `data/events/`;
or run one step, with no arguments:

```bash
uv run --no-sync --project third_party/ray-env python <script>.py
```

Without the Ray cluster (a Colab GPU, a workstation) set `WMM_LOCAL=1` and the same commands run their jobs
here, one at a time: `docs/COLAB.md`.  Results are bit-reproducible on the same CPU and GPU type (the reported runs: Intel Xeon Platinum 8562Y+,
NVIDIA H200), timing columns aside, except `foundation_pose`: its GPU estimator varies run to run (AUROC
within 0.014, false-alarm rate within 0.035).

| Step | Script | Produces | Needs |
|---|---|---|---|
| A | `gen_events.py` | `data/events/` — scripted grasp and transport events, with renders | — |
| B | `libero_baseline.py` | `results/libero_baseline.*` — policy success, Normal vs stale cameras | — |
| C | `oracle.py` | `results/oracle.*` — monitor with ground-truth pose | A |
| D | `oracle_degraded.py` | `results/oracle_degraded.*` — monitor under pose noise, dropout, lag | A |
| E | `foundation_pose.py` | `results/foundation_pose.*` — FoundationPose error; monitor with its poses | A |
| F | `oracle_rollouts.py` | `results/oracle_rollouts.*` — monitor on the policies' own grasps | B |
| G | `policy_monitor.py` | `results/policy_monitor.*` — the policy's own predictions as the monitor, same grasps as F | B |

The VLM deliverable uses the separately frozen `events_v1` benchmark rather than `data/events`, so it
is not part of `reproduce.sh` (which must run without external data).  Put the 69-event archive at
`data/events_v1/` and verify its published archive SHA-256
`d3f73129aff041d1322c08ed18cad2c22da795ac7f3c24fc9dd681b67c10ebb9`.  Then run Qwen or a specialist
at the three observation cutoffs and import their logs into the common results schema:

```bash
python vlm_run.py --dataset_dir data/events_v1 --variant B --cameras agentview,wrist \
  --cutoff_steps 5 --out_dir outputs/vlm --run_name qwen7b_direct_agent_wrist_t05
python vlm_run_specialist.py --dataset_dir data/events_v1 --specialist guardian-thinking \
  --cameras agentview,wrist --cutoff_steps 5 --out_dir outputs/vlm
python vlm_results.py data/events_v1 outputs/vlm/*
```

Repeat with cutoffs 10 and 20 (0.5 and 1.0 s).  `vlm_run_specialist.py --help` documents the pinned
I-FailSense checkout/checkpoint arguments.  The tracked `results/vlm_monitor.*` files contain the
confirmed Nexus runs; see `docs/VLM_MONITOR.md` for protocol, limitations and interpretation.

For a paired monitor comparison, use `data/events` instead of `data/events_v1`.  `gen_events.py`
already writes the same exact grasp/transport events in both the pose-monitor and VLM formats.  The
VLM loaders read `inputs.jsonl` only during inference and join `labels.jsonl` afterward:

```bash
COMMON_OUT=outputs/vlm_common
for K in 5 10 20; do
  python vlm_run.py --dataset_dir data/events --variant B --cameras agentview,wrist \
    --cutoff_steps "$K" --out_dir "$COMMON_OUT" --run_name "qwen_common_t$(printf '%02d' "$K")"
  python vlm_run_specialist.py --dataset_dir data/events --specialist guardian-thinking \
    --cameras agentview,wrist --cutoff_steps "$K" --out_dir "$COMMON_OUT"
done
python vlm_results.py data/events "$COMMON_OUT"/* --tag paired_events
```

These runs are directly paired with `oracle.py` and `foundation_pose.py`: identical event IDs,
images, labels and cutoffs.  The importer refuses to score the run if the input, label, pose and
prediction ID sets differ.

Each deliverable writes `results/<script>.csv` (every number in its tables), `results/<script>_*.tex`
and `results/<script>_numbers.tex` (`\res{...}` macros). Raw runs go to `outputs/<script>/<run_id>/`.

## Layout

| Path | |
|---|---|
| `*.py` | the seven scripts above, VLM inference/evaluation scripts, plus shared policy/state/results helpers |
| `docs/EXPERIMENTS.md` | what each deliverable measures and how |
| `docs/RESULTS_FORMAT.md` | file formats of `outputs/` and `results/` |
| `docs/VLM_MONITOR.md` | VLM benchmark, models, prompts and confirmed results |
| `docs/POLICY_MONITOR.md` | policy-based monitor: signals, what the state logs must contain, how to read it against F |
| `docs/COLAB.md`, `docs/colab.ipynb` | running without the cluster (`WMM_LOCAL=1`, Google Colab) |
| `third_party/LIBERO-VPro` | LIBERO-VPro, unmodified |
| `third_party/openvla-env`, `third_party/ray-env` | the OpenVLA and Ray environments |

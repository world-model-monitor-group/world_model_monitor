# world_model_monitor

Frozen vision-language-action policies (SmolVLA, OpenVLA) on LIBERO-Object, with and without
LIBERO-VPro camera staleness, and an action–effect monitor that flags when a grasp did not have its
expected effect on the object.

## Setup

On an ARC cluster node:

```bash
git clone --recurse-submodules git@github.com:adamtrnguyen/world_model_monitor.git
cd world_model_monitor
direnv allow
bash setup.sh
```

## Reproduce

Run from the repo root. `bash reproduce.sh` runs steps A–F in order and keeps an existing `data/events/`;
or run one step, with no arguments:

```bash
uv run --no-sync --project third_party/ray-env python <script>.py
```

Results are bit-reproducible on the same CPU and GPU type (the reported runs: Intel Xeon Platinum 8562Y+,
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

Each deliverable writes `results/<script>.csv` (every number in its tables), `results/<script>_*.tex`
and `results/<script>_numbers.tex` (`\res{...}` macros). Raw runs go to `outputs/<script>/<run_id>/`.

## Layout

| Path | |
|---|---|
| `*.py` | the six scripts above, plus `vla.py` (policy rollouts with LIBERO-VPro), `openvla_server.py`, `state.py`, `results.py` |
| `docs/EXPERIMENTS.md` | what each deliverable measures and how |
| `docs/RESULTS_FORMAT.md` | file formats of `outputs/` and `results/` |
| `third_party/LIBERO-VPro` | LIBERO-VPro, unmodified |
| `third_party/openvla-env`, `third_party/ray-env` | the OpenVLA and Ray environments |

# Early Detection of Robot Action Mismatch (`world_model_monitor`)

Unified, latency-aware evaluation of four passive action--effect monitor families on LIBERO-Object:

1. **VLM monitors (zero-shot):** Qwen2.5-VL-7B (`direct` JSON + teacher-forced `A/B score`), Guardian Vanilla, Guardian Thinking, and I-FailSense.
2. **Pose monitors:** Simulator oracle pose (rollouts + scripted events) and RGB-D FoundationPose (256 px, scripted events).
3. **Finger-opening proprioception:** Zero-cost robot-only jaw-width monitor $R_k = |w_k - \bar{w}_k|$.
4. **Policy-based monitors:** Frozen SmolVLA action-chunk drift (`plan`, `step`) and OpenVLA token `entropy` (pooled as `Policy, native`), plus a joint-tracking proprioceptive ablation (`motion`).

All monitors are scored on identical grasp attempts (689 attempts across 200 SmolVLA/OpenVLA rollouts, 5 trials/task under `Normal` and LIBERO-VPro `B1.delay0.5s_agent`) with non-circular pure pad-contact labels, alongside 209 scored scripted physical-fault events (including 36 injected mid-transport drops).

## Quick Regenerate Tables & Figures (No GPUs Required)

Every paper table and figure can be regenerated directly from the committed `results/unified.csv` in seconds:

```bash
uv run --no-sync python table_a.py --csv results/unified.csv --out results
uv run --no-sync python table_b.py --csv results/unified.csv --out results
uv run --no-sync python fig_table_a.py --csv results/unified.csv --out results
uv run --no-sync python fig_table_b_drops.py --csv results/unified.csv --out results
```

## Setup

On a Linux GPU / ARC cluster node (UV only):

```bash
git clone --recurse-submodules https://github.com/world-model-monitor-group/world_model_monitor.git
cd world_model_monitor
direnv allow
bash setup.sh
```

> **Note on Guardian (InternVL3):** The main `.venv` uses `transformers>=5.x` (required by `lerobot`/SmolVLA), whereas Guardian's InternVL3 remote code requires `transformers==4.51.3`. Place an isolated Guardian venv at `$WMM_VLM_ASSETS/guardian-env` (with `transformers==4.51.3`, `peft==0.14.0`, `timm==1.0.9`, `torch`, `torchvision`, `einops`, `pillow`, `accelerate`) and `reproduce.sh` / `unified.py run-vlms --guardian-python` will dispatch Guardian jobs to it automatically.

## Full End-to-End Reproduction

Run from the repo root with `.envrc` loaded. `bash reproduce.sh` runs steps A–K in order and preserves an existing `data/events/`. Set `WMM_LOCAL=1` to run jobs sequentially on a single workstation/Colab GPU instead of Ray actors (`docs/COLAB.md`).

| Step | Script | Produces | Needs |
|---|---|---|---|
| A | `gen_events.py` | `data/events/` — 251 scripted events (209 scored, 36 drops, 42 held faults) + RGB-D renders | — |
| B | `libero_baseline.py` | `results/libero_baseline.*` — 200 episodes (SmolVLA & OpenVLA, 5 trials/task, Normal + 0.5 s delay) | — |
| C | `oracle.py` | `results/oracle.*` — oracle pose & finger-opening monitor on scripted events | A |
| D | `oracle_degraded.py` | `results/oracle_degraded.*` — simulated Gaussian pose-noise / dropout / lag ablations | A |
| E | `foundation_pose.py` | `results/foundation_pose.*` — 256 px RGB-D FoundationPose tracking & monitor | A |
| F | `oracle_rollouts.py` | `results/oracle_rollouts.*` — oracle pose & finger opening on 689 rollout grasp attempts | B |
| G | `policy_monitor.py` | `results/policy_monitor.*` — SmolVLA chunk drift & OpenVLA entropy on identical 689 attempts | B |
| H | `oracle_rollouts.py export` | `data/rollout_grasps/` — live 4-image VLM dataset with exact `event_id` parity | B, F |
| I | `unified.py run-vlms` | `outputs/vlm_rollouts/`, `outputs/vlm_events/` — all 4 VLMs (5 readouts $\times$ 3 cutoffs) | A, H |
| J | `unified.py build` | `results/unified.csv`, `results/unified_summary.md` — parity-checked join with bootstrap & Wilson CIs | C, E, F, G, I |
| K | `table_a.py`, `table_b.py`, `fig_table_a.py`, `fig_table_b_drops.py` | Publication LaTeX tables (`\ci{...}`) and PDF/PNG figures from `results/unified.csv` | J |

## Tests

```bash
uv run --no-sync pytest tests/
```

Covers repo layout & pin checks (`test_repo.py`), episode-grouped conformal calibration (`test_policy_monitor.py`), VLM prompt/parser/readout logic (`test_vlm.py`), and end-to-end synthetic `unified.py` + table + figure generation (`test_unified.py`).

## Dataset & Monitor Predictions (GitHub Release `v1.0-data`)

The full 5-trial rollout dataset, 251 scripted physical-fault events, and raw per-attempt/per-event monitor predictions are attached to GitHub Release [`v1.0-data`](https://github.com/world-model-monitor-group/world_model_monitor/releases/tag/v1.0-data):

- `monitor_predictions.tar.gz` (1.3 MB) — raw predictions from all pose, proprioception, policy, FoundationPose, and VLM monitors needed to rebuild `results/unified.csv`, all tables, and all figures on CPU via `unified.py build`.
- `rollouts_5trials_states.tar.gz` (37 MB) — per-episode state trajectories, SmolVLA action chunks, OpenVLA token entropies, and rollout manifests needed to reproduce `policy_monitor.py` (Table 2) and `oracle_rollouts.py` locally on CPU.
- `rollouts_5trials_vlm_dataset.tar` (424 MB) — live RGB frames (`agentview` + `wrist`), inputs, and pure pad-contact labels for the 689 rollout grasp attempts used by all VLM monitors.
- `scripted_events_251.tar` (230 MB) — RGB frames, poses, inputs, and labels for the 251 scripted physical-fault events (209 scored, including 36 mid-transport drops).

Example — reproduce Table 2 (`policy_monitor.py`) locally on CPU without GPUs or Ray:

```bash
tar -xzf rollouts_5trials_states.tar.gz
WMM_LOCAL=1 uv run --no-sync python policy_monitor.py --libero rollouts_5trials --out /tmp/pm_out
```

## SmolVLA grasp-monitor comparison

The [SmolVLA results](results/smolvla_vlm/) compare four VLMs with the native policy, finger-opening, and combined oracle-pose monitors on the same 310 grasp attempts. Results are broken out by regular and delayed camera conditions at 0.25, 0.50, and 1.00 seconds after gripper close. The VLM rows include both zero-shot verdicts and thresholds calibrated on held-out episode splits. See the [calibration protocol](experiments/rollout_calibration/) for the fold and scoring rules.

## Repository Layout

| Path | Description |
|---|---|
| `*.py` | Flat root scripts for steps A–K plus shared helpers (`vla.py`, `state.py`, `results.py`, `vlm_*.py`) |
| `results/` | Committed CSVs, summary markdown, LaTeX tables, and rendered figures |
| `tests/` | Automated unit and end-to-end tests (`pytest`) |
| `docs/` | Detailed experiment designs (`EXPERIMENTS.md`, `RESULTS_FORMAT.md`, `VLM_MONITOR.md`, `POLICY_MONITOR.md`, `COLAB.md`) |
| `third_party/` | Unmodified `LIBERO-VPro` submodule plus isolated `openvla-env` and `ray-env` environments |

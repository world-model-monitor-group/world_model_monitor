# Early Detection of Robot Action Mismatch

Code, data release, and reproduction scripts for comparing four passive action-effect monitors on LIBERO-Object:

- **VLM monitors:** Qwen2.5-VL-7B Direct, Qwen2.5-VL-7B A/B, Guardian Vanilla, Guardian Thinking, and I-FailSense (zero-shot and 2-fold calibrated).
- **Pose monitors:** simulator oracle pose and simulated RGB-D FoundationPose (256 px).
- **Finger-opening proprioception:** gripper-width residual from robot joint state.
- **Policy-based monitors:** SmolVLA action-chunk drift (`plan`, `step`, `combined`) and an end-effector tracking ablation (`motion`).

All four families are evaluated on the same **310 SmolVLA grasp attempts** across 100 LIBERO-Object episodes (50 normal camera, 50 with 0.5 s camera delay), labeled by two-pad contact at 1.00 s. Pose, finger opening, and VLMs are also evaluated on **209 scored scripted physical-fault events**, including 36 mid-transport drops, with 42 non-failing perturbations kept separate from FAR.

## Reproduce on CPU (No GPU)

Download the [`v1.0-data`](https://github.com/world-model-monitor-group/world_model_monitor/releases/tag/v1.0-data) release (~460 MB), verify checksums, re-run CPU scoring and 2-fold VLM calibration, regenerate the quantitative LaTeX tables and Figures 2–4, and check parity against `results/unified.csv` (~1 minute):

```bash
bash reproduce_cpu.sh
```

Pass a local directory to skip re-downloading (`bash reproduce_cpu.sh /path/to/v1.0-data`). To regenerate only the LaTeX tables and Figures 2–4 from the committed `results/unified.csv` (~2 seconds):

```bash
for s in table_a table_b table_policy; do python3 "$s.py" --csv results/unified.csv --out results; done
for s in fig_table_a fig_table_b_drops fig_policy_vlm_cal; do uv run --no-project --with matplotlib --with numpy python3 "$s.py" --csv results/unified.csv --out results; done
```

## Data Release (`v1.0-data`)

- `monitor_predictions.tar.gz` (0.8 MB): per-attempt and per-event predictions for all monitors, including A100 Guardian margins and timings.
- `smolvla_rollouts_states.tar.gz` (33 MB): state logs, SmolVLA action chunks, and timings for the 100 episodes.
- `smolvla_rollouts_vlm_dataset.tar` (194 MB): live agentview/wrist RGB frames and pad-contact labels for the 310 grasp attempts.
- `scripted_events_251.tar` (230 MB): RGB frames, poses, and labels for the 251 scripted events (209 scored, 42 non-failing perturbations).
- `SHA256SUMS.txt`: SHA-256 checksums for all four archives.

## Full GPU Reproduction

```bash
git clone --recurse-submodules https://github.com/world-model-monitor-group/world_model_monitor.git
cd world_model_monitor
direnv allow && bash setup.sh && bash reproduce.sh
```

`.envrc` and `setup.sh` are configured for our Slurm/Ray A100 cluster (`third_party/ray-env`). On a single Linux GPU without Ray, run `WMM_LOCAL=1 bash reproduce.sh` after setting `LIBERO_CONFIG_PATH`, pointing `WMM_VLM_ASSETS` to local VLM weights, and pointing `WMM_GUARDIAN_PYTHON` to a venv with `transformers==4.51.3` and `peft==0.14.0` (required by Guardian's InternVL3 code). See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the step-by-step pipeline.

## Tests

```bash
uv run --no-project --with pytest --with numpy --with pandas --with jinja2 --with matplotlib pytest tests/
```

## Layout

- `*.py` — data generation, monitors, calibration (`vlm_calibrate.py`, `vlm_guardian_margin.py`), `unified.py`, and table/figure scripts.
- `reproduce_cpu.sh`, `reproduce.sh` — CPU and full GPU reproduction entry points.
- `results/` — committed `unified.csv`, `unified_summary.md`, LaTeX tables, and PDF/PNG figures.
- `tests/` — unit and end-to-end checks for repo layout, signals, conformal splits, VLM calibration, and table/figure generation.
- `docs/` — experiment protocol ([EXPERIMENTS.md](docs/EXPERIMENTS.md)) and CSV schemas ([RESULTS_FORMAT.md](docs/RESULTS_FORMAT.md)).
- `policy/`, `third_party/` — shared signal/calibration helpers and `LIBERO-VPro` / `ray-env` environments (`openvla_server.py` and `third_party/openvla-env/` are kept as legacy scripts unused by the main tables).

# Reproduce the SmolVLA monitor runs

The published comparison uses the Qwen A/B and I-FailSense predictions from
v1.0-data and fresh Guardian Vanilla and Guardian Thinking predictions on A100.
Each model covers the same 310 SmolVLA attempts at 0.25, 0.50 and 1.00 seconds
after the gripper starts closing. SmolVLA used the regular agent camera on 89
attempts and a camera delayed by half a second on 221. The VLMs saw the
live recorded views in both conditions.

## Prepare the run directory on CPU

Download `rollouts_5trials_vlm_dataset.tar`, `monitor_predictions.tar.gz`
and the source code ZIP (`world_model_monitor-1.0-data.zip`) from the
[data release](https://github.com/world-model-monitor-group/world_model_monitor/releases/tag/v1.0-data).
From the repository root, run:

```bash
python3 experiments/rollout_calibration/prepare_smolvla_run.py \
    --downloads "$HOME/Downloads" --out "$PWD/smolvla-run"
```

The command verifies the archives and builds a portable directory with the original
2,456 image files, per-model configs, scoring code and episode folds. On a
cluster, choose a new directory in scratch or copy this directory there.
Use the CPU calibration instructions in [README.md](README.md) for the
released Qwen and I-FailSense scores and select their SmolVLA decisions.

## Score the six Guardian configurations

On Linux with an allocated NVIDIA A100, Bash, Python 3, git, curl and flock:

```bash
cd smolvla-run
bash run.sh guardian
```

The first run downloads weights and Python dependencies. If compute nodes lack
network access, run `bash run.sh guardian prepare` on a compatible
internet-connected Linux machine with access to the same working directory.
You can set `WMM_MODEL_ASSETS` to reuse the model cache or `WMM_PYTHON` to
reuse an existing Python environment. The returned Guardian runs recorded
torch 2.15.0+cu132 and transformers 4.51.3. The bundled requirements preserve
the original handoff defaults. Each run records its actual software and GPU.

The runner writes the per-attempt zero-shot classifications, per-fold thresholds,
held-out decisions and camera-specific summaries under `results/<model>_t<steps>/`.
It measures generation time and the additional forward pass used for the
calibrated Guardian score. Re-running the same command resumes saved attempts.

For fresh A100 measurements of **all four VLMs**, run `bash run.sh all`.
I-FailSense requires Hugging Face access to `google/paligemma2-3b-mix-224`.
All twelve completed configurations produce `results/comparison.csv`.

# world_model_monitor

Runtime monitoring of a learned world model on the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) robot-manipulation benchmark.

## What this is

A world model predicts how the scene will evolve under the robot's actions. This project
builds a monitor that watches those predictions at runtime and flags when they diverge from
reality, so a downstream controller can stop, re-plan, or hand off to a fallback before the
robot acts on a hallucinated future.

The monitoring signal is object and end-effector pose: the simulator (robosuite + MuJoCo)
exposes ground-truth poses, so predicted-vs-observed pose error is a cheap, interpretable
per-step signal that does not require decoding images.

## Layout

| Path | Purpose |
| --- | --- |
| `pose_tracking/` | Pose extraction and pose-error monitoring code (in progress). |
| `scripts/` | Smoke tests and Slurm templates for the environment stack. |
| `tests/` | Dependency-free regression checks on the cluster configuration. |
| `third_party/LIBERO` | Git submodule: official LIBERO source. |
| `third_party/LIBERO-PRO` | Git submodule: LIBERO-PRO perturbed evaluation suites. |
| `third_party/LIBERO-plus` | Git submodule: LIBERO-plus (7 perturbation dimensions). Opt-in via `WMM_LIBERO_VARIANT=plus`. |
| `third_party/libero_plus_shim` | Import shim so `import libero` resolves to LIBERO-plus without uninstalling hf-libero. |
| `pyproject.toml`, `uv.lock` | UV-managed dependencies. Runtime LIBERO comes from the `hf-libero` package; the eval harness is `lerobot[libero]`. |
| `.envrc` | direnv: scratch caches, headless `MUJOCO_GL=egl`, repo-local LIBERO config, variant toggle. |

## Setup (ARC / Tinkercliffs)

```bash
git clone --recurse-submodules git@github.com:adamtrnguyen/world_model_monitor.git ~/Research/world_model_monitor
cd ~/Research/world_model_monitor
direnv allow
uv sync
bash scripts/write_libero_config.sh      # rerun after any Python bump; paths are absolute
sbatch scripts/smoke_libero.sbatch       # verify the environment on a compute node
```

Python is managed with [uv](https://docs.astral.sh/uv/). Do not use `pip` directly.

Notes:
- Login nodes cannot run the simulator (`import cv2` segfaults under their 8 GB virtual-memory
  limit). Run anything that touches the environment inside a Slurm job; the templates in
  `scripts/` already set `--propagate=NONE` so that limit is not inherited.
- LIBERO prompts interactively on first import unless `$LIBERO_CONFIG_PATH/config.yaml` exists;
  `.envrc` points that at a gitignored directory and `scripts/write_libero_config.sh` writes it.
- LIBERO-plus needs its 6.4 GB asset pack (HF dataset `Sylvest/LIBERO-plus`, `assets.zip`)
  unpacked to `third_party/LIBERO-plus/libero/libero/assets`, plus the `ImageMagick` module,
  which `.envrc` loads when `WMM_LIBERO_VARIANT=plus`.
- Datasets live on scratch under `$WMM_SCRATCH/datasets` (`libero_10` is there). Scratch purges
  by file mtime; treat it as rebuild input.

## Evaluation protocol

Official LIBERO: 20 rollouts per task, 600 max steps, success = all BDDL goal predicates true.
VLA-community (OpenVLA / openpi): 50 rollouts per task, suite-specific horizons
(spatial 220, object 280, goal 300, libero_10 520), 3 seeds. lerobot: `lerobot-eval --env.type=libero`,
10 episodes per task. Pick one and state it in every results table.

## Status

- [x] Repo, submodules, ARC environment (Python 3.12, lerobot 0.6.1, hf-libero 0.1.4, mujoco 3.8.1)
- [x] Environment and lerobot wrapper verified on a compute node; LIBERO-plus verified
- [ ] 20-episode eval loop for an external policy / world model
- [ ] Pose-error monitor implementation
- [ ] VPro-style observation perturbations (no upstream code release)

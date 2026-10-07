# world_model_monitor

Runtime monitoring of a learned world model on the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) robot-manipulation benchmark.

## What this is

A world model predicts how the scene will evolve under the robot's actions. This project
builds a **monitor** that watches those predictions at runtime and flags when they diverge
from reality, so a downstream controller can be stopped, re-planned, or handed to a fallback
before the robot acts on a hallucinated future.

The monitoring signal is **object and end-effector pose**: the simulator (robosuite + MuJoCo)
exposes ground-truth poses, so predicted vs. observed pose error is a cheap, interpretable
per-step signal that does not require decoding images. See
[`docs/pose_tracking_justification.md`](docs/pose_tracking_justification.md) for the
argument and citations.

## Layout

| Path | Purpose |
| --- | --- |
| `docs/libero_eval_setup.md` | Install on ARC, datasets, the official success-rate protocol, metrics, and which observation keys carry ground-truth poses. |
| `docs/pose_tracking_justification.md` | Why pose tracking is the monitoring signal, with cited evidence. |
| `pose_tracking/` | Pose extraction and pose-error monitoring code (in progress). |
| `third_party/LIBERO` | Git submodule: official LIBERO source (reference / fork target). |
| `third_party/LIBERO-PRO` | Git submodule: LIBERO-PRO perturbed evaluation suites. |
| `third_party/LIBERO-plus` | Git submodule: LIBERO-plus (7 perturbation dimensions, ~10k task variants). Opt-in via `WMM_LIBERO_VARIANT=plus`; see `docs/libero_eval_setup.md` §7b. |
| `third_party/libero_plus_shim` | One-file import shim that makes `import libero` resolve to LIBERO-plus without uninstalling hf-libero. |
| `pyproject.toml`, `uv.lock` | UV-managed dependencies. Runtime LIBERO comes from the `hf-libero` PyPI package. |
| `.envrc` | direnv: scratch caches, headless `MUJOCO_GL=egl`, repo-local LIBERO config. |

## Where it runs

**ARC (Tinkercliffs)** is the only supported target. The official LIBERO dependency pins do not
build on macOS arm64 and the datasets are multi-GB; see `docs/libero_eval_setup.md` §2 for the
measured incompatibilities. Do not `uv sync` on the Mac.

```bash
ssh tc2
git clone --recurse-submodules git@github.com:adamtrnguyen/world_model_monitor.git ~/Research/world_model_monitor
cd ~/Research/world_model_monitor
direnv allow
uv sync
bash scripts/write_libero_config.sh   # rerun after any Python bump; paths are absolute
```

Tests (`uv run pytest`) are stdlib-only regression checks on the cluster config; the simulator is
exercised by the Slurm smoke scripts, not by pytest.

Python is managed with [uv](https://docs.astral.sh/uv/). Never use `pip` directly.

LIBERO's `import` calls `input()` on first run unless `$LIBERO_CONFIG_PATH/config.yaml` exists;
`.envrc` points that at `.libero/` in the repo (gitignored). The exact file to write is in
`docs/libero_eval_setup.md` §3.

Login nodes cannot run the simulator: `import cv2` segfaults under their 8 GB virtual-memory
hard limit. Run anything that touches the environment inside a Slurm job.

## Status

- [x] GitHub repo
- [x] LIBERO + LIBERO-PRO submodules
- [x] ARC environment resolves (`uv sync`, Python 3.12, lerobot 0.6.1, hf-libero 0.1.4, mujoco 3.8.1, robosuite 1.4.0, torch 2.11.0)
- [x] lerobot's `LiberoEnv` wrapper verified on a compute node (`scripts/smoke_lerobot_libero.sbatch`); object poses must be read from the underlying env, see `docs/libero_eval_setup.md` §7b
- [x] Environment smoke test on a compute node (`scripts/smoke_libero.sbatch`; log in `docs/libero_eval_setup.md` §8)
- [x] `libero_10` dataset on scratch (`/scratch/$USER/world_model_monitor/datasets/libero_10`, 13 GB)
- [x] Pose-tracking justification (`docs/pose_tracking_justification.md`)
- [x] LIBERO-plus installed and verified on a compute node (`scripts/smoke_libero_plus.sbatch`); assets (11 GB) live in the submodule tree on ARC, not in git
- [ ] 20-episode eval loop for an external policy / world model
- [ ] Pose-error monitor implementation
- [ ] Decide whether to fork LIBERO / LIBERO-PRO (needed only if we must patch env observables, e.g. fixture joints)

Scripts: `scripts/smoke_libero.py` and `scripts/smoke_libero.sbatch`. Submit with
`sbatch scripts/smoke_libero.sbatch`; it needs `--propagate=NONE` (already set) because batch
jobs otherwise inherit the login node's 8 GB virtual-memory limit and MuJoCo fails to compile.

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
| `docs/libero_eval_setup.md` | How to install LIBERO, download datasets, and run the official success-rate evaluation. |
| `docs/pose_tracking_justification.md` | Why pose tracking is the monitoring signal, with cited evidence. |
| `pose_tracking/` | Pose extraction and pose-error monitoring code (in progress). |
| `pyproject.toml` | UV-managed project metadata and dependencies. |

## Setup

Python is managed with [uv](https://docs.astral.sh/uv/). Never use `pip` directly.

```bash
uv sync
```

LIBERO itself depends on robosuite and MuJoCo. Platform notes and the full install
procedure are in `docs/libero_eval_setup.md`.

## Status

- [x] GitHub repo
- [ ] LIBERO evaluation setup (`docs/libero_eval_setup.md`)
- [ ] Pose-tracking justification (`docs/pose_tracking_justification.md`)
- [ ] Pose-error monitor implementation

"""Smoke test for lerobot's LIBERO gym wrapper inside this repo's environment.

Proves three things the monitor depends on:
1. `lerobot.envs.libero.LiberoEnv` builds on top of hf-libero here.
2. Its observation is {"pixels": {...}, "robot_state": {...}}; object poses are NOT in it.
3. The underlying LIBERO env is reachable as `env._env`, and its raw observation dict carries
   `<obj>_pos` / `<obj>_quat`, so the monitor can read ground truth without patching lerobot.

Run inside a Slurm job (scripts/smoke_lerobot_libero.sbatch).
"""

import os
import time

import numpy as np

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
import importlib.metadata as m  # noqa: E402

print("lerobot", m.version("lerobot"), "| hf-libero", m.version("hf-libero"), "| torch", m.version("torch"))

from libero.libero import benchmark  # noqa: E402
from lerobot.envs.libero import LiberoEnv  # noqa: E402

SUITE = os.environ.get("WMM_SUITE", "libero_10")
TASK_ID = int(os.environ.get("WMM_TASK_ID", "0"))

suite = benchmark.get_benchmark_dict()[SUITE]()
env = LiberoEnv(
    task_suite=suite,
    task_id=TASK_ID,
    task_suite_name=SUITE,
    obs_type="pixels_agent_pos",
    observation_width=128,
    observation_height=128,
    init_states=True,
    num_steps_wait=10,
)
print("task:", suite.get_task(TASK_ID).language)
print("observation_space keys:", list(env.observation_space.spaces.keys()))

obs, info = env.reset(seed=0)
print("pixels:", {k: v.shape for k, v in obs["pixels"].items()})
print("robot_state:", {k: np.shape(v) for k, v in obs["robot_state"].items()})

t0 = time.time()
for _ in range(20):
    obs, reward, terminated, truncated, info = env.step(np.zeros(7, dtype=np.float32))
print("step rate Hz: %.1f" % (20 / (time.time() - t0)))
print("reward", reward, "| terminated", terminated, "| truncated", truncated, "| info keys", sorted(info)[:8])

raw = env._env.env._get_observations()  # underlying OffScreenRenderEnv -> robosuite env
pose_keys = sorted(k for k in raw if k.endswith("_pos") or k.endswith("_quat"))
print("raw pose keys (%d):" % len(pose_keys), pose_keys)
print("obj_of_interest:", env._env.obj_of_interest)
env.close()
print("LEROBOT SMOKE OK")

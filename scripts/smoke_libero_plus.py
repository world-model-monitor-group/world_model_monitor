"""Smoke test for LIBERO-plus through lerobot's wrapper, with the plus variant active.

Expects WMM_LIBERO_VARIANT=plus (see .envrc): `import libero` must resolve to
third_party/LIBERO-plus via the shim, not to hf-libero in the venv.
Run inside a Slurm job (scripts/smoke_libero_plus.sbatch).
"""

import os
import time

import numpy as np

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"), "| WMM_LIBERO_VARIANT =", os.environ.get("WMM_LIBERO_VARIANT"))

import libero  # noqa: E402

print("libero resolves to:", libero.__path__[0])
assert "LIBERO-plus" in libero.__path__[0], "shim not active: libero resolved to the venv package"

import wand.version  # noqa: E402  (ImageMagick binding needed by LIBERO-plus env_wrapper)

print("wand/ImageMagick:", wand.version.MAGICK_VERSION)

from libero.libero import benchmark  # noqa: E402
from lerobot.envs.libero import LiberoEnv  # noqa: E402

SUITE = os.environ.get("WMM_SUITE", "libero_spatial")
TASK_ID = int(os.environ.get("WMM_TASK_ID", "0"))

suite = benchmark.get_benchmark_dict()[SUITE]()
print(f"{SUITE}: {suite.n_tasks} tasks (LIBERO-plus; standard LIBERO has 10)")
task = suite.get_task(TASK_ID)
print(f"task {TASK_ID}:", task.name, "|", task.language)

env = LiberoEnv(
    task_suite=suite,
    task_id=TASK_ID,
    task_suite_name=SUITE,
    obs_type="pixels_agent_pos",
    observation_width=128,
    observation_height=128,
    init_states=True,
    num_steps_wait=10,
    is_libero_plus=True,
)
obs, info = env.reset(seed=0)
print("pixels:", {k: v.shape for k, v in obs["pixels"].items()})
t0 = time.time()
for _ in range(20):
    obs, reward, terminated, truncated, info = env.step(np.zeros(7, dtype=np.float32))
print("step rate Hz: %.1f" % (20 / (time.time() - t0)))
img = obs["pixels"]["image"]
print("image mean %.1f" % img.mean())
raw = env._env.env._get_observations()
print("raw pose keys:", len([k for k in raw if k.endswith("_pos") or k.endswith("_quat")]))
print("obj_of_interest:", env._env.obj_of_interest)
env.close()
print("LIBERO-PLUS SMOKE OK")

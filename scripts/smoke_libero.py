"""Smoke test: build one LIBERO task env, reset to a benchmark init state, step, and dump pose keys.

Run inside a Slurm job (see scripts/smoke_libero.sbatch). Login nodes segfault on `import cv2`
and their 8 GB virtual-memory limit propagates into batch jobs unless `--propagate=NONE` is set.
"""

import os
import time

import numpy as np

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
import importlib.metadata as m  # noqa: E402

print(
    "hf-libero", m.version("hf-libero"),
    "| robosuite", m.version("robosuite"),
    "| mujoco", m.version("mujoco"),
    "| torch", m.version("torch"),
)

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

SUITE = os.environ.get("WMM_SUITE", "libero_10")
TASK_ID = int(os.environ.get("WMM_TASK_ID", "0"))

print("suites:", list(benchmark.get_benchmark_dict().keys()))
suite = benchmark.get_benchmark_dict()[SUITE]()
task = suite.get_task(TASK_ID)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"{SUITE}[{TASK_ID}]:", task.name, "|", task.language)

env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
env.seed(0)
env.reset()
init_states = suite.get_task_init_states(TASK_ID)
print("init_states:", tuple(init_states.shape))
obs = env.set_init_state(init_states[0])
for _ in range(5):  # settle physics, as the official eval loop does
    obs, r, d, i = env.step(np.zeros(7))

t0 = time.time()
for _ in range(20):
    obs, r, d, i = env.step(np.zeros(7))
print("step rate Hz: %.1f" % (20 / (time.time() - t0)))

img = obs["agentview_image"]
print("agentview_image", img.shape, img.dtype, "mean %.1f" % img.mean())
for k in sorted(obs):
    if k.endswith("_pos") or k.endswith("_quat"):
        print("  %-40s %s" % (k, np.round(obs[k], 3)))
print("obj_of_interest:", env.obj_of_interest, "| success:", env.check_success(), "| done:", d)
env.close()
print("SMOKE OK")

"""Ground-truth pose reader for lerobot's LiberoEnv (no torch, plain numpy)."""

import numpy as np
from robosuite.utils import camera_utils


def _raw_obs(env):
    """Raw robosuite observation dict of the underlying LIBERO env."""
    return env._env.env._get_observations()


def read_state(env) -> dict:
    """Ground-truth poses: {obj: {pos, quat}, eef, gripper_qpos, obj_of_interest}."""
    raw = _raw_obs(env)
    state = {}
    for key in raw:
        if key.endswith("_pos") and key[:-4] + "_quat" in raw:
            name = key[:-4]
            if name.startswith("robot0_"):
                continue
            state[name] = {
                "pos": np.asarray(raw[key], dtype=np.float64).copy(),
                "quat": np.asarray(raw[name + "_quat"], dtype=np.float64).copy(),
            }
    state["eef"] = {
        "pos": np.asarray(raw["robot0_eef_pos"], dtype=np.float64).copy(),
        "quat": np.asarray(raw["robot0_eef_quat"], dtype=np.float64).copy(),
    }
    state["gripper_qpos"] = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float64).copy()
    state["obj_of_interest"] = list(env._env.obj_of_interest)
    return state


def project_to_pixels(env, world_pos, camera_name="agentview", height=256, width=256):
    """Project a world point to (u, v) = (column, row) in the image lerobot returns.

    Uses robosuite's camera transform. robosuite's projection puts row 0 at the bottom, while
    the frames lerobot returns have row 0 at the top (verified by overlay, smoke_pose_state.py),
    so v is flipped: v = height - 1 - row. No clipping: off-image points fall outside [0, size).
    """
    sim = env._env.env.sim
    world_to_pixel = camera_utils.get_camera_transform_matrix(sim, camera_name, height, width)
    p = world_to_pixel @ np.append(np.asarray(world_pos, dtype=np.float64), 1.0)
    return float(p[0] / p[2]), float(height - 1 - p[1] / p[2])

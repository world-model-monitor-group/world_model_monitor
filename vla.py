"""Frozen VLA policies on LIBERO with LIBERO-VPro perturbations applied per policy decision.

LIBERO-VPro settings -> per-replan observation transforms. The transforms come from LIBERO-VPro's own
code in `third_party/LIBERO-VPro/source/_shared_core` (imported through sys.path; the package is not
installed). What is reimplemented here is only the glue: reading
`runnable_settings/settings/<cat>/<id>/setting.json`, picking the config file, and calling the
shared-core object once per policy decision.

Protocol (LIBERO-VPro `source/B1_camera_staleness/README.md`): staleness is counted in zero-based
policy decisions (replans), not simulator steps; the history advances once per replan; the
unselected view stays current; simulator state is unchanged.

Frame orientation: the transforms receive the frames exactly as lerobot's LiberoEnv returns them in
`obs["pixels"]`, which are the raw robosuite camera buffers (`agentview_image`,
`robot0_eye_in_hand_image`, OpenGL orientation). That is the same array VPro's FastWAM runner
hands to `DecisionPerturbationController.apply_camera` (it flips 180 degrees only afterwards, in
`get_libero_image`). lerobot's LiberoProcessorStep applies the same 180-degree flip after the
transform, so the transform sees the same orientation in both pipelines.

Policies have an explicit action-chunk boundary: a VPro replan (policy decision) is one call to
`predict_chunk`. The rollout executes the returned actions open-loop and calls `predict_chunk` again
when they run out, so the replan index is exactly "number of chunks predicted so far". For lerobot
policies this reproduces `select_action`'s queue (`predict_action_chunk(batch)[:, :n_action_steps]`,
consumed one action per env step), with the boundary visible to the caller.

`run_episode` matches LIBERO-VPro's FastWAM reference loop (`source/fastwam_reference/eval_libero_single.py`
`run_single_episode`) where it is model-agnostic:
  * trial i uses the task's official initial state i (`initial_states[trial_idx]`);
  * `num_steps_wait` no-op settle steps, then at most `VPRO_SUITE_MAX_STEPS[suite]` policy steps;
  * a new policy decision (replan) happens only when the pending action chunk is empty; the
    transform is applied to the observation at that moment and only then;
  * success = LIBERO's task-success check after a step (lerobot's `info["is_success"]`, which is
    the same `check_success()` the reference uses through `done`); the episode stops on success.
Model-specific (as in the reference, which takes `replan_steps` from the model config): how many
actions of each chunk are executed (`n_action_steps`), the settle-step count, the image pipeline.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
VPRO_ROOT = REPO_ROOT / "third_party" / "LIBERO-VPro"  # LIBERO-VPro submodule, unmodified
OPENVLA_PYTHON = REPO_ROOT / "third_party" / "openvla-env" / ".venv" / "bin" / "python"  # OpenVLA server env
VPRO_SUITE_MAX_STEPS = {  # LIBERO-VPro's FastWAM runner `_get_max_steps` (policy steps, excluding settle steps)
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
    "libero_90": 700,
}
VIEWS = ("agentview", "wrist")  # our camera names
RAW_KEYS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}  # VPro's raw observation keys
IMAGE_SIZE = 256  # rendered camera resolution (the policies' training resolution)


# ---- LIBERO-VPro settings and transforms


def _shared_core():
    """Import LIBERO-VPro's shared-core modules (camera_staleness, robust_libero_perturbations)."""
    core = VPRO_ROOT / "source" / "_shared_core"
    if not core.is_dir():
        raise FileNotFoundError(f"LIBERO-VPro shared core not found: {core}")
    if str(core) not in sys.path:
        sys.path.insert(0, str(core))
    import camera_staleness  # noqa: E402  (VPro code)
    import robust_libero_perturbations  # noqa: E402  (VPro code; imports cv2)

    return camera_staleness, robust_libero_perturbations


def list_settings() -> list[dict[str, Any]]:
    index = json.loads((VPRO_ROOT / "runnable_settings" / "index.json").read_text())
    return list(index["settings"])


@dataclass
class Setting:
    setting_id: str
    category: str
    setting_json: dict[str, Any] = field(default_factory=dict)
    config_paths: list[Path] = field(default_factory=list)
    spec: dict[str, Any] | None = None  # parsed first config file


def load_setting(setting_id: str) -> Setting:
    """`Normal` or a LIBERO-VPro id such as `B1.freeze_agent`."""
    if setting_id == "Normal":
        return Setting(setting_id="Normal", category="Normal")
    entry = next((s for s in list_settings() if s["id"] == setting_id), None)
    if entry is None:
        raise KeyError(f"unknown LIBERO-VPro setting {setting_id!r}")
    setting_dir = VPRO_ROOT / "runnable_settings" / entry["path"]
    payload = json.loads((setting_dir / "setting.json").read_text())
    configs = [VPRO_ROOT / p for p in payload.get("config_files", [])]
    spec = json.loads(configs[0].read_text()) if configs else None
    return Setting(
        setting_id=payload["setting_id"],
        category=payload["category"],
        setting_json=payload,
        config_paths=configs,
        spec=spec,
    )


class ReplanTransform:
    """Call `apply` exactly once per policy decision, with the unperturbed current frames."""

    name = "base"

    def reset(self) -> None:
        pass

    def apply(self, replan: int, agentview: np.ndarray, wrist: np.ndarray, env=None):
        """Return (agentview_in, wrist_in, entries); entries[view] = {source, staleness, perturbed, mode}."""
        raise NotImplementedError


class CleanTransform(ReplanTransform):
    name = "Normal"

    def apply(self, replan, agentview, wrist, env=None):
        entries = {
            v: {"mode": "clean", "source": int(replan), "staleness": 0, "perturbed": False} for v in VIEWS
        }
        return agentview, wrist, entries


class CameraStalenessTransform(ReplanTransform):
    """B1. Uses `robust_libero_perturbations.DecisionPerturbationController.apply_camera`, the call
    VPro's FastWAM runner makes at every decision, and cross-checks each source index against
    `camera_staleness.PerViewReplanBuffer._source_index` (the documented B1 reference)."""

    def __init__(self, setting: Setting):
        self.name = setting.setting_id
        self.spec = dict(setting.spec or {})
        self._cs, self._rlp = _shared_core()
        # Validates the spec exactly as VPro does (exactly one stale view, legal mode/params).
        self._reference = self._cs.PerViewReplanBuffer(self.spec)
        cams = dict(self.spec.get("camera") or {})
        self.stale_view = self._cs._canonical_view(next(iter(cams)))
        self.view_cfg = self._reference.spec[self.stale_view]
        self.reset()

    def reset(self):
        self.controller = self._rlp.DecisionPerturbationController(self.spec)
        self._next = 0

    def apply(self, replan, agentview, wrist, env=None):
        replan = int(replan)
        if replan != self._next:
            raise RuntimeError(f"non-sequential replan {replan}, expected {self._next}")
        self._next += 1
        raw = {RAW_KEYS["agentview"]: agentview, RAW_KEYS["wrist"]: wrist}
        out = self.controller.apply_camera(raw, replan)
        log = self.controller.log[-1]
        source = int(log["fed_decision"])
        expected = int(self._reference._source_index(replan, self.view_cfg))
        if source != expected:
            raise RuntimeError(
                f"VPro implementations disagree at replan {replan}: controller={source} reference={expected}"
            )
        entries = {}
        for view in VIEWS:
            if view == self.stale_view:
                entries[view] = {
                    "mode": str(self.view_cfg["mode"]),
                    "source": source,
                    "staleness": replan - source,
                    "perturbed": source != replan,
                }
            else:
                entries[view] = {"mode": "clean", "source": replan, "staleness": 0, "perturbed": False}
        return out[RAW_KEYS["agentview"]], out[RAW_KEYS["wrist"]], entries


_BUILDERS = {"Normal": lambda s: CleanTransform(), "B1": CameraStalenessTransform}


def build_transform(setting: Setting) -> ReplanTransform:
    builder = _BUILDERS.get(setting.category)
    if builder is None:
        raise NotImplementedError(f"category {setting.category} is out of scope for this adapter")
    return builder(setting)


def selftest(max_replans: int = 60) -> list[str]:
    """Check every B1 setting: controller vs reference indices, history uses unperturbed frames only."""
    lines = []
    for entry in list_settings():
        if not entry["id"].startswith("B1."):
            continue
        tr = build_transform(load_setting(entry["id"]))
        sources = []
        for r in range(max_replans):
            # frame r is filled with value r so the output identifies its source replan
            a = np.full((4, 4, 3), r % 256, np.uint8)
            w = np.full((4, 4, 3), (r + 100) % 256, np.uint8)
            a_in, w_in, ent = tr.apply(r, a, w)
            got = {"agentview": int(a_in[0, 0, 0]), "wrist": int(w_in[0, 0, 0]) - 100}
            for v in VIEWS:
                assert got[v] == ent[v]["source"], (entry["id"], r, v, got, ent)
            sources.append(ent[tr.stale_view]["source"])
        lines.append(f"{entry['id']:18s} stale={tr.stale_view:9s} sources[0:12]={sources[:12]}")
    return lines


# ---- policies


def _batched(tree):
    if isinstance(tree, dict):
        return {k: _batched(v) for k, v in tree.items()}
    if isinstance(tree, np.ndarray):
        return tree[None]
    return tree


class LerobotChunkPolicy:
    """Frozen lerobot policy evaluated through the same processor stack as `lerobot-eval`."""

    def __init__(self, hf_id: str, suite: str):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies import make_policy, make_pre_post_processors

        self.torch = torch
        self.hf_id = hf_id
        cfg = PreTrainedConfig.from_pretrained(hf_id)
        cfg.pretrained_path = hf_id
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg.compile_model = False  # max-autotune compile costs minutes per job; inference-only here
        self.cfg = cfg
        env_cfg = LiberoEnvConfig(task=suite, observation_height=IMAGE_SIZE, observation_width=IMAGE_SIZE)
        self.policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map={})
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=hf_id,
            preprocessor_overrides={
                "device_processor": {"device": str(self.policy.config.device)},
                "rename_observations_processor": {"rename_map": {}},
            },
        )
        self.env_preprocessor, self.env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
        self.n_action_steps = int(cfg.n_action_steps)
        self.chunk_size = int(cfg.chunk_size)
        self.device = str(self.policy.config.device)

    def describe(self) -> dict[str, Any]:
        return {
            "family": "lerobot",
            "hf_id": self.hf_id,
            "type": self.cfg.type,
            "chunk_size": self.chunk_size,
            "n_action_steps": self.n_action_steps,
            "device": self.device,
            "input_features": sorted(self.cfg.input_features),
        }

    def reset(self) -> None:
        self.policy.reset()

    def predict_chunk(self, obs: dict, task: str) -> list[np.ndarray]:
        """obs: LiberoEnv observation whose pixels may already be perturbed."""
        from lerobot.envs.utils import preprocess_observation
        from lerobot.utils.constants import ACTION

        torch = self.torch
        batch = preprocess_observation(_batched(obs))
        batch["task"] = [task]
        batch = self.env_preprocessor(batch)
        batch = self.preprocessor(batch)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)[:, : self.n_action_steps]
        actions = []
        for k in range(chunk.shape[1]):
            a = self.postprocessor(chunk[:, k])
            a = self.env_postprocessor({ACTION: a})[ACTION]
            actions.append(a.to("cpu").float().numpy()[0])
        return actions


class OpenVLAPolicy:
    """OpenVLA-7B (one action per call) served from the separate openvla-env (see openvla_server.py).

    Replan semantics: OpenVLA predicts a single action per forward pass, so every env step is a
    policy decision and the VPro replan index advances every step (chunk_size = n_action_steps = 1).
    OpenVLA sees only agentview, so the `*_wrist` B1 settings leave its input unchanged.
    """

    def __init__(self, checkpoint: str, suite: str):
        from openvla_server import read_msg, write_msg

        self._read, self._write = read_msg, write_msg
        self.hf_id = checkpoint
        env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT"}}
        env["PYTHONPATH"] = str(REPO_ROOT)
        self.proc = subprocess.Popen(
            [str(OPENVLA_PYTHON), "-u", "-m", "openvla_server", "--checkpoint", checkpoint, "--suite", suite],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(REPO_ROOT), env=env,
        )
        hello, _ = self._read(self.proc.stdout)
        if not hello or not hello.get("ok"):
            raise RuntimeError(f"openvla server failed to start: {hello}")
        self.unnorm_key = hello["unnorm_key"]
        self.attn = hello["attn"]
        self.n_action_steps = self.chunk_size = 1

    def describe(self) -> dict[str, Any]:
        return {"family": "openvla", "hf_id": self.hf_id, "type": "openvla", "chunk_size": 1,
                "n_action_steps": 1, "unnorm_key": self.unnorm_key, "attn": self.attn,
                "views_used": ["agentview"], "center_crop": True}

    def reset(self) -> None:
        pass

    def predict_chunk(self, obs: dict, task: str) -> list[np.ndarray]:
        return self.predict_chunk_scores(obs, task, scores=False)[0]

    def predict_chunk_scores(self, obs: dict, task: str, scores: bool = True):
        """(actions, info). With scores, info holds OpenVLA's own uncertainty per action token (openvla_server.py:
        entropy, action_std, top1_prob, action_mass, each a list of 7); the action is unchanged."""
        img = np.ascontiguousarray(obs["pixels"]["image"], np.uint8)
        header = {"cmd": "act", "task": task, "shape": list(img.shape), **({"scores": True} if scores else {})}
        self._write(self.proc.stdin, header, img.tobytes())
        reply, _ = self._read(self.proc.stdout)
        if reply is None:
            raise RuntimeError("openvla server died")
        info = {k: v for k, v in reply.items() if k != "action"}
        return [np.asarray(reply["action"], np.float32)], info

    def close(self) -> None:
        try:
            self._write(self.proc.stdin, {"cmd": "quit"})
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.terminate()


def make_policy(hf_id: str, suite: str):
    if hf_id.startswith("openvla/"):
        return OpenVLAPolicy(hf_id, suite)
    return LerobotChunkPolicy(hf_id, suite)


# ---- rollout


def make_env(suite_name: str, task_id: int, trial: int, num_steps_wait: int, max_steps: int):
    from lerobot.envs.libero import LiberoEnv
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[suite_name]()
    env = LiberoEnv(
        task_suite=suite,
        task_id=task_id,
        task_suite_name=suite_name,
        episode_length=max_steps,
        obs_type="pixels_agent_pos",
        observation_width=IMAGE_SIZE,
        observation_height=IMAGE_SIZE,
        init_states=True,
        episode_index=trial,  # init_state_id = trial on the first reset -> official init state `trial`
        num_steps_wait=num_steps_wait,
    )
    return env, suite.get_task(task_id).language


def run_episode(policy, transform: ReplanTransform, *, suite: str, task_id: int, trial: int, seed: int,
                num_steps_wait: int) -> dict[str, Any]:
    from lerobot.utils.random_utils import set_seed

    max_steps = VPRO_SUITE_MAX_STEPS[suite]
    t0 = time.time()
    env, task_description = make_env(suite, task_id, trial, num_steps_wait, max_steps)
    obs, _ = env.reset(seed=seed)
    n_init = len(env._init_states)
    assert (env.init_state_id - 1) % n_init == trial % n_init, "init-state indexing drifted"
    transform.reset()
    policy.reset()
    set_seed(seed * 1000 + trial)  # same policy noise for every setting of a (task, trial): Normal vs perturbed are paired

    pending: list[np.ndarray] = []
    replan = -1
    success = False
    step = 0
    policy_time = 0.0
    while step < max_steps:
        if not pending:
            replan += 1
            a_in, w_in, _ = transform.apply(replan, obs["pixels"]["image"], obs["pixels"]["image2"], env=env)
            policy_obs = dict(obs)
            policy_obs["pixels"] = {"image": a_in, "image2": w_in}
            tp = time.time()
            pending = list(policy.predict_chunk(policy_obs, task_description))
            policy_time += time.time() - tp
        action = pending.pop(0)
        obs, _, terminated, _, info = env.step(np.asarray(action, np.float32))
        step += 1
        if info.get("is_success"):
            success = True
            break
        if terminated:
            break
    env.close()
    return {
        "task_description": task_description,
        "success": bool(success),
        "steps": step,
        "replans": replan + 1,
        "max_steps": max_steps,
        "num_steps_wait": num_steps_wait,
        "seed": seed,
        "wall_s": round(time.time() - t0, 2),
        "policy_s": round(policy_time, 2),
    }

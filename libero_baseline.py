"""Frozen VLAs on LIBERO-Object: Normal vs LIBERO-VPro B1 camera staleness (deliverable 1).

SmolVLA and OpenVLA run Normal and B1 settings (OpenVLA sees only agentview, so `*_wrist` settings
are skipped for it). Trial i of task t starts from official init state i with seed SEED * 1000 + i
in every setting, so each setting is paired with Normal trial by trial.

Rendering is OSMesa on the CPU in every setting: NVIDIA EGL faults (Xid 31) when it shares the GPU
with CUDA, including the policy's own. Each Ray job is one process that steps up to BATCH[policy] LIBERO
envs together: SmolVLA one (a batched forward is not bitwise equal to N=1, so batch partners would change
outcomes), OpenVLA several (called per env); the episodes of each policy are dealt round-robin over
--smolvla-procs / --openvla-procs such jobs. Episodes run
trial-major and in the priority order of --settings (each argument is a comma-separated group), and
a job stops starting episodes after --budget-s. A blank frame fails the episode as invalid (never a
policy failure). Every env step logs ground-truth state (no extra rendering) to
states/<policy>__<setting>__t<task>__r<trial>.npz, schema in run.json config. The log also keeps what the policy
predicted and did not execute (policy_monitor.py's input): SmolVLA's full action chunk at every decision (the
rollout executes only its first action) and OpenVLA's action-token uncertainty; neither changes the executed
actions (`--no-chunk-log` turns this off). The live (unperturbed) agentview and wrist frames of every step go to
frames/<same name>.npz, row-aligned with the state log, so image monitors (the VLMs) can be scored on the same
grasp attempts as the pose and policy monitors (`--no-frame-log` turns this off; about 150 MB raw per 400-step episode
before compression).

    direnv exec . uv run --no-sync --project third_party/ray-env python libero_baseline.py [--trials 1]
    WMM_LOCAL=1 uv run python libero_baseline.py ...       (no Ray: one process per policy on this machine; docs/COLAB.md)
    python libero_baseline.py rollouts <run_dir> ...   (one Ray job; main venv)
    python libero_baseline.py check <out_dir>          (VPro selftest; batched N=1 vs vla.run_episode, log overhead)
    python libero_baseline.py report <run_dir>         (episodes -> metrics, results/libero_baseline*)

Rerunning the driver with --run-dir <run_dir> resumes it (or adds trials): finished episodes are skipped.
Reports success (Wilson 95% CI), drop vs Normal (paired bootstrap 95% CI over (task, trial) pairs)
and flips (pairs that succeed under Normal and fail under the setting, and the reverse).
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent

# ---- setup: the reported protocol; argparse defaults read from here
NAME = "libero_baseline"  # experiment name, outputs/<NAME>/, results/<NAME>*
TAG = "libero_object_b1"  # run tag
SUITE = "libero_object"  # LIBERO suite
TASKS = list(range(10))  # task ids
TRIALS = 1  # trials per (policy, setting, task); trial i uses official init state i
SEED = 7  # env reset seed; SmolVLA noise seed = SEED * 1000 + trial
NUM_STEPS_WAIT = 30  # settle steps before the first policy step
MAX_STEPS = 400  # policy steps per episode (LIBERO-VPro episode limit)
CONTROL_HZ = 20  # LIBERO control rate
N_BOOT = 2000  # bootstrap resamples for the paired drop
POLICIES = {"smolvla": "HuggingFaceVLA/smolvla_libero", "openvla": "openvla/openvla-7b-finetuned-libero-object"}
SETTING_GROUPS = ["Normal,B1.freeze_agent", "B1.delay5_agent", "B1.delay1_agent", "B1.delay0.5s_agent",
                  "B1.delay2.5s_agent", "B1.freeze_both,B1.delay5_both,B1.delay1_both,B1.delay0.5s_both,B1.delay2.5s_both"]
# *_both (SmolVLA only) is NOT a LIBERO-VPro B1 setting (B1 defines exactly one stale camera): it is our
# extension that applies VPro's own *_agent schedule to the wrist camera too, through VPro's
# DecisionPerturbationController, so SmolVLA loses all live vision as OpenVLA (agentview only) does under
# *_agent; the robot joint state stays live
DECISION_S = 0.05  # both policies decide every env step (20 Hz)
# VPro's reference policy replans every 10 env steps, so its delay1 / delay5 are 0.5 s / 2.5 s;
# these settings reproduce that timing for our per-step policies (lag in decisions, VPro delay spec)
TIME_MATCHED = {"B1.delay0.5s_agent": 10, "B1.delay2.5s_agent": 50}
LAG_S = {"delay1": 0.05, "delay5": 0.25, "delay0.5s": 0.5, "delay2.5s": 2.5}  # lag in seconds per schedule
# table row order: Normal, then lag ascending (agentview before both), then freeze
CONDITION_ORDER = ["normal" if c == "Normal" else c for c in sorted(
    (c for g in SETTING_GROUPS for c in g.split(",")),
    key=lambda c: (c != "Normal", LAG_S.get(c.removeprefix("B1.").rsplit("_", 1)[0], float("inf")), c.endswith("_both")))]

# ---- Ray pool: GPU claim per process = cluster.gpu_fraction(PEAK_MIB)
PEAK_MIB = {"smolvla": 2108, "openvla": 15634}  # measured nvidia-smi peak per process (run 20261029-001323)
PROCS = {"smolvla": 8, "openvla": 4}  # Ray jobs per policy
BATCH = {"smolvla": 1, "openvla": 4}  # envs stepped together in one process; SmolVLA 1: equal to vla.run_episode
CPUS_PER_ENV = 2  # Ray CPUs per env (OSMesa renders on the CPU)
THREADS = 4  # torch threads per Ray job
BUDGET_S = 3 * 3600  # a job stops starting episodes after this
RENDERER = "OSMesa (llvmpipe, CPU; ARC Mesa module loaded by .envrc)"
STATE_SCHEMA = {
    "file": "states/<policy>__<setting>__t<task:02d>__r<trial:02d>.npz (np.savez_compressed)",
    "rows": "k = 0..T: k = 0 is the state after the settle steps, k > 0 the state after env step k",
    "t": "(T+1,) int, k", "target": "() str, obj_of_interest[0]",
    "obj_pos": "(T+1, 3) target position, m", "obj_quat": "(T+1, 4) target quaternion (robosuite order)",
    "eef_pos": "(T+1, 3) end-effector position, m", "gripper_qpos": "(T+1, 2) finger joint positions",
    "contact_finger1": "(T+1,) bool, finger-1 pad touches the target (gen_events.contact_flags)",
    "contact_finger2": "(T+1,) bool, finger-2 pad touches the target",
    "contact_any": "(T+1,) bool, any robot geom touches the target",
    "success": "(T+1,) bool, LIBERO check_success after step k (False at k = 0)",
    "action": "(T, 7) action executed at step k+1 (action[:, 6] is the gripper command)",
    "src_agent": "(T,) int, policy decision whose agentview frame the policy saw at step k+1 (VPro)",
    "src_wrist": "(T,) int, same for the wrist view",
    "decision": "(T,) int, policy decision index in effect at step k+1",
    "chunk": "(T, C, 7) the full post-processed action chunk of the decision in effect at step k+1 (C = chunk_size: "
             "SmolVLA 50, OpenVLA 1); chunk[k, 0] == action[k] when n_action_steps = 1. Absent with --no-chunk-log",
    "entropy": "(T, 7) OpenVLA: entropy (nats) of each action token's distribution over the 256 action bins at that "
               "decision; NaN for SmolVLA. Absent with --no-chunk-log",
    "action_std": "(T, 7) OpenVLA: std of the normalized action (bin centres in [-1, 1]) under that distribution; "
                  "NaN for SmolVLA. Absent with --no-chunk-log",
}
FRAME_SCHEMA = {
    "file": "frames/<policy>__<setting>__t<task:02d>__r<trial:02d>.npz (np.savez_compressed); absent with "
            "--no-frame-log or --no-state-log",
    "rows": "k = 0..T, the rows of the state log: frame k shows the state in states/ row k",
    "agent": "(T+1, 256, 256, 3) uint8 RGB, agentview", "wrist": "(T+1, 256, 256, 3) uint8 RGB, wrist camera",
    "content": "the live camera at step k, before the VPro staleness transform, in every setting (also the wrist "
               "view for OpenVLA, which does not consume it). The frame the policy was fed for the action of step "
               "k+1 is frame src_agent[k] / src_wrist[k] (both policies decide every step, so a decision index is a "
               "row index)",
    "orientation": "native lerobot / MuJoCo GL buffer (obs['pixels']), upside-down. frame[::-1] is upright, the "
                   "orientation of data/events/images (gen_events.py IMAGE ORIENTATION); frame[::-1, ::-1] is what "
                   "the policy sees",
}

TABLES = [
    {"name": "success", "query": "group == 'all' and metric in ['success_rate', 'success_at_280']",
     "index": ["condition"], "order": CONDITION_ORDER,
     "columns": ["subject", "metric"], "percent": True, "ci": True,
     "caption": "LIBERO-Object task success (\\%) of frozen VLAs under Normal and LIBERO-VPro B1 camera "
                "staleness, Wilson 95\\% intervals. Rows name the stale cameras; both (agentview and wrist, "
                "SmolVLA only) is our extension, not a B1 setting. @400 / @280: success within a 400- / "
                "280-step limit."},
    {"name": "drop", "query": "group == 'all' and metric in ['drop', 'flip_s_to_f', 'flip_f_to_s']",
     "index": ["subject", "condition"], "order": CONDITION_ORDER,
     "columns": ["metric"], "percent": True, "ci": True,
     "caption": "Success loss from Normal (pp) with paired bootstrap 95\\% intervals over (task, trial) "
                "pairs, and the share of pairs that flip success to failure (S$\\to$F) or failure to "
                "success (F$\\to$S)."},
]
TABLES.append(
    {"name": "no_live_vision", "query": "group.str.startswith('lag=') and metric in ['success_rate', 'drop']",
     "index": ["group"], "columns": ["subject", "metric"], "percent": True, "ci": True,
     "caption": "No live camera: OpenVLA (agentview only) under the B1 *\\_agent settings vs SmolVLA under "
                "*\\_both (agentview and wrist stale on the same schedule, joint state live; our extension, not "
                "a B1 setting). Success@400 (\\%) with Wilson 95\\% intervals; success loss from Normal (pp) "
                "with paired bootstrap 95\\% intervals."})
LABELS = {"smolvla": "SmolVLA", "openvla": "OpenVLA", "normal": "Normal", "success_rate": "@400 (\\%)",
          "success_at_280": "@280 (\\%)", "lag=0.00s": "Normal", "lag=0.05s": "delay 0.05 s",
          "lag=0.25s": "delay 0.25 s", "lag=0.50s": "delay 0.5 s", "lag=2.50s": "delay 2.5 s",
          "lag=freeze": "freeze at decision 2", "group": "Camera delay", "flip_s_to_f": "S$\\to$F (\\%)", "flip_f_to_s": "F$\\to$S (\\%)",
          "subject": "Policy", "drop": "Loss (pp)"}
PROTOCOL = (
    "Frozen checkpoints, no tuning. LIBERO-Object; trial i of task t uses official init state i in every setting. "
    "30 settle steps (upstream OpenVLA/lerobot eval 10, LIBERO-VPro 30), env seed 7 (upstream 0), 256 px render "
    "(the training resolution; lerobot's default is 360), episode limit 400 policy steps at 20 Hz (= LIBERO-VPro; "
    "upstream 280, reported as success@280 from the step count). Success = LIBERO check_success. B1 agentview "
    "staleness from LIBERO-VPro _shared_core DecisionPerturbationController.apply_camera at every policy "
    "decision (SmolVLA n_action_steps=1 and OpenVLA both decide every step, so delayN lags N x 50 ms; the "
    "time-matched delay 0.5 s / 2.5 s use VPro's delay spec with lag 10 / 50). The *_both settings (SmolVLA only) "
    "are NOT LIBERO-VPro B1 settings (B1 defines exactly one stale camera): they are our extension that applies "
    "VPro's own per-view schedule to both cameras (the *_agent entry copied to robot0_eye_in_hand) through its "
    "DecisionPerturbationController, checked per camera against camera_staleness.PerViewReplanBuffer; robot joint "
    "state stays live. Rendering OSMesa (CPU) in every "
    "setting. Drops and flips are paired against Normal by (task, trial). Only complete trial rounds count."
)


def plan(policies, groups, tasks, trials):
    """Trial-major; within a trial, setting groups in priority order, then tasks, settings, policies."""
    keys = []
    for trial in range(trials):
        for group in groups:
            for task in tasks:
                for setting in group.split(","):
                    for policy in policies:
                        if not (policy == "openvla" and setting.endswith(("_wrist", "_both"))):
                            keys.append((policy, setting, task, trial))
    return keys


def load_setting(setting_id):
    """A LIBERO-VPro setting. The time-matched delays are VPro's delay5_agent spec with a different lag;
    *_both is the *_agent spec with the same entry on VPro's wrist camera (robot0_eye_in_hand)."""
    import copy

    import vla

    if setting_id.endswith("_both"):
        agent = load_setting(setting_id.replace("_both", "_agent"))
        spec = copy.deepcopy(agent.spec)
        spec["camera"]["robot0_eye_in_hand"] = dict(spec["camera"]["agentview"])
        spec["scenario"] = f"B1_staleness_{setting_id.removeprefix('B1.')}"
        return vla.Setting(setting_id=setting_id, category="B1", setting_json=agent.setting_json,
                            config_paths=agent.config_paths, spec=spec)
    if setting_id not in TIME_MATCHED:
        return vla.load_setting(setting_id)
    base = vla.load_setting("B1.delay5_agent")
    spec = copy.deepcopy(base.spec)
    spec["camera"]["agentview"]["lag"] = TIME_MATCHED[setting_id]
    spec["scenario"] = f"B1_staleness_{setting_id.removeprefix('B1.')}"
    return vla.Setting(setting_id=setting_id, category="B1", setting_json=base.setting_json,
                        config_paths=base.config_paths, spec=spec)


class BothCamerasTransform:
    """B1 staleness on both cameras through VPro's DecisionPerturbationController.apply_camera, which takes
    any set of views. VPro's reference camera_staleness.PerViewReplanBuffer accepts one view per spec, so
    each camera's source index is cross-checked against its own single-view reference (as vla.py does)."""

    def __init__(self, setting):
        import vla

        self.name, self.spec, self.raw_keys = setting.setting_id, setting.spec, vla.RAW_KEYS
        self._cs, self._rlp = vla._shared_core()
        self._refs = {}
        for raw_view, cfg in self.spec["camera"].items():
            ref = self._cs.PerViewReplanBuffer({"camera": {raw_view: cfg}})
            self._refs[self._cs._canonical_view(raw_view)] = (ref, ref.spec[self._cs._canonical_view(raw_view)])
        self.reset()

    def reset(self):
        self.controller = self._rlp.DecisionPerturbationController(self.spec)
        self._next = 0

    def apply(self, replan, agentview, wrist, env=None):
        replan = int(replan)
        if replan != self._next:
            raise RuntimeError(f"non-sequential replan {replan}, expected {self._next}")
        self._next += 1
        out = self.controller.apply_camera({self.raw_keys["agentview"]: agentview, self.raw_keys["wrist"]: wrist},
                                           replan)
        entries = {}
        for log in self.controller.log[-len(self._refs):]:
            view = self._cs._canonical_view(log["view"])
            ref, cfg = self._refs[view]
            source, expected = int(log["fed_decision"]), int(ref._source_index(replan, cfg))
            if source != expected:
                raise RuntimeError(f"VPro implementations disagree on {view} at replan {replan}: "
                                   f"controller={source} reference={expected}")
            entries[view] = {"mode": cfg["mode"], "source": source, "staleness": replan - source,
                             "perturbed": source != replan}
        return out[self.raw_keys["agentview"]], out[self.raw_keys["wrist"]], entries


def build_transform(setting):
    import vla

    if len((setting.spec or {}).get("camera", {})) > 1:
        return BothCamerasTransform(setting)
    return vla.build_transform(setting)


def stale_cameras(setting_id):
    return "none" if setting_id == "Normal" else "both" if setting_id.endswith("_both") else "agentview"


def setting_label(setting_id):
    if setting_id == "Normal":
        return "Normal"
    schedule = setting_id.removeprefix("B1.").rsplit("_", 1)[0]
    lag = "freeze at decision 2" if schedule == "freeze" else f"delay {LAG_S[schedule]:g} s ({schedule})"
    return f"{lag}, {stale_cameras(setting_id)}"


def lag_group(setting_id):
    """Shared row key for comparing settings with the same schedule across stale-camera sets."""
    if setting_id == "Normal":
        return "lag=0.00s"
    schedule = setting_id.removeprefix("B1.").rsplit("_", 1)[0]
    return "lag=freeze" if schedule == "freeze" else f"lag={LAG_S[schedule]:.2f}s"


def key_name(key):
    policy, setting, task, trial = key
    return f"{policy}__{setting}__t{task:02d}__r{trial:02d}"


def _gpu_mib(pids):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout
    return sum(int(m) for p, m in (line.split(", ") for line in out.splitlines() if line.strip()) if int(p) in pids)


class BlankFrame(RuntimeError):
    pass


def _make_current(env):
    # robosuite renders into whichever GL context is current; with several envs in one process,
    # select this env's context before anything that renders or frees GL resources
    env._env.env.sim._render_context_offscreen.gl_ctx.make_current()


class Episode:
    """One LIBERO episode stepped from outside, matching vla.run_episode step for step."""

    def __init__(self, key, policy, log_state, log_chunks=True, log_frames=True):
        import torch

        import vla
        from gen_events import collect_geoms
        from state import read_state

        self.key, self.policy, self.log_chunks = key, policy, log_chunks
        self.name, (self.policy_name, self.setting, self.task, self.trial) = key_name(key), key
        self.t0 = time.time()
        self.max_steps = vla.VPRO_SUITE_MAX_STEPS[SUITE]
        self.env, self.text = vla.make_env(SUITE, self.task, self.trial, NUM_STEPS_WAIT, self.max_steps)
        self.obs, _ = self.env.reset(seed=SEED)
        n_init = len(self.env._init_states)
        assert (self.env.init_state_id - 1) % n_init == self.trial % n_init, "init-state indexing drifted"
        self.transform = build_transform(load_setting(self.setting))
        self.transform.reset()
        self.policy.reset()
        # SmolVLA's flow-matching noise, drawn per env: the same stream vla.run_episode gets from
        # set_seed(seed * 1000 + trial), independent of which other envs share the batch
        self.noise = torch.Generator(device=getattr(policy, "device", "cpu")).manual_seed(SEED * 1000 + self.trial)
        self.pending, self.decision, self.steps, self.success, self.policy_s = [], -1, 0, False, 0.0
        self.chunk = self.entropy = self.action_std = None  # the current decision's full chunk and uncertainty
        self.frames = hashlib.sha1()  # digest of the unperturbed agentview frames 0..20, to compare runs
        self.frames.update(self.obs["pixels"]["image"].tobytes())
        self.frame0 = self.frames.hexdigest()[:12]
        self.entries, self.min_std, self.log, self.frame_log = None, float("inf"), None, None
        if log_state:
            self.read_state = read_state
            self.target = read_state(self.env)["obj_of_interest"][0]
            self.geoms = collect_geoms(self.env._env.env.sim, self.target)
            self.log = {k: [] for k in ("obj_pos", "obj_quat", "eef_pos", "gripper_qpos", "contact_finger1",
                                        "contact_finger2", "contact_any", "success", "action", "src_agent",
                                        "src_wrist", "decision", *(("chunk", "entropy", "action_std") if log_chunks else ()))}
            if log_frames:
                self.frame_log = {"agent": [], "wrist": []}
            self._record()

    def _record(self):
        from gen_events import contact_flags

        st = self.read_state(self.env)
        tgt, robot, _, pads = self.geoms
        flags = contact_flags(self.env._env.env.sim, tgt, robot, pads)
        for k, v in (("obj_pos", st[self.target]["pos"]), ("obj_quat", st[self.target]["quat"]),
                     ("eef_pos", st["eef"]["pos"]), ("gripper_qpos", st["gripper_qpos"]),
                     ("contact_finger1", flags[1]), ("contact_finger2", flags[2]), ("contact_any", flags["any"]),
                     ("success", self.success)):
            self.log[k].append(v)
        if self.frame_log is not None:  # the live frames of this row, copied: the env may reuse its buffers
            self.frame_log["agent"].append(self.obs["pixels"]["image"].copy())
            self.frame_log["wrist"].append(self.obs["pixels"]["image2"].copy())

    def policy_input(self):
        """Advance the VPro transform for a new decision; return the (possibly stale) observation."""
        self.decision += 1
        clean_a, clean_w = self.obs["pixels"]["image"], self.obs["pixels"]["image2"]
        a_in, w_in, self.entries = self.transform.apply(self.decision, clean_a, clean_w, env=self.env)
        std = min(float(a_in.std()), float(w_in.std()))
        self.min_std = min(self.min_std, std)
        if std < 1.0:
            raise BlankFrame(f"{self.name}: blank frame at decision {self.decision} (std {std:.3f})")
        return dict(self.obs, pixels={"image": a_in, "image2": w_in})

    def set_pending(self, actions, chunk=None, info=None):
        """A new decision: the actions to execute, the full chunk they came from (default: the actions
        themselves) and the policy's uncertainty info (openvla_server.py; default: NaN)."""
        import numpy as np

        self.pending = list(actions)
        self.chunk = np.asarray(chunk if chunk is not None else np.stack(self.pending), np.float32)
        info = info or {}
        self.entropy = np.asarray(info.get("entropy", [np.nan] * 7), np.float32)
        self.action_std = np.asarray(info.get("action_std", [np.nan] * 7), np.float32)

    def step(self):
        import numpy as np

        action = np.asarray(self.pending.pop(0), np.float32)
        _make_current(self.env)
        self.obs, _, terminated, _, info = self.env.step(action)
        self.steps += 1
        if self.steps <= 20:
            self.frames.update(self.obs["pixels"]["image"].tobytes())
        self.success = bool(info.get("is_success"))
        if self.log is not None:
            self.log["action"].append(action)
            self.log["src_agent"].append(self.entries["agentview"]["source"])
            self.log["src_wrist"].append(self.entries["wrist"]["source"])
            self.log["decision"].append(self.decision)
            if self.log_chunks:
                self.log["chunk"].append(self.chunk)
                self.log["entropy"].append(self.entropy)
                self.log["action_std"].append(self.action_std)
            self._record()
        return self.success or terminated or self.steps >= self.max_steps

    def finish(self, states_dir, gpu):
        import numpy as np

        row = {"policy": self.policy_name, "hf_id": POLICIES[self.policy_name], "setting": self.setting,
               "suite": SUITE, "task": self.task, "trial": self.trial, "task_description": self.text,
               "success": self.success, "steps": self.steps, "replans": self.decision + 1,
               "max_steps": self.max_steps, "num_steps_wait": NUM_STEPS_WAIT, "seed": SEED,
               "n_action_steps": self.policy.n_action_steps, "chunk_size": self.policy.chunk_size,
               "gpu": gpu, "wall_s": round(time.time() - self.t0, 2), "policy_s": round(self.policy_s, 2),
               "frame0_sha1": self.frame0, "frames20_sha1": self.frames.hexdigest()[:12],
               "min_frame_std": round(self.min_std, 3)}
        if self.log is not None and states_dir is not None:
            states_dir.mkdir(parents=True, exist_ok=True)
            arrays = {k: np.asarray(v) for k, v in self.log.items()}
            np.savez_compressed(states_dir / f"{self.name}.npz", t=np.arange(len(self.log["success"])),
                                target=np.asarray(self.target), **arrays)
            if self.frame_log is not None:
                frames_dir = states_dir.with_name("frames")
                frames_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(frames_dir / f"{self.name}.npz",
                                    **{k: np.asarray(v, np.uint8) for k, v in self.frame_log.items()})
        _make_current(self.env)
        self.env.close()
        return row


def smolvla_chunks(policy, observations, texts, generators, full=False):
    """LerobotChunkPolicy.predict_chunk for a batch of envs, with each env's own noise generator: per env the
    actions to execute (the chunk's first n_action_steps), and with `full` also the whole post-processed chunk
    (chunk_size, 7) per env. The executed actions are computed exactly as without `full`."""
    import numpy as np
    import torch
    from lerobot.envs.utils import preprocess_observation
    from lerobot.utils.constants import ACTION

    def stack(trees):
        if isinstance(trees[0], dict):
            return {k: stack([t[k] for t in trees]) for k in trees[0]}
        return np.stack(trees)

    batch = preprocess_observation(stack(observations))
    batch["task"] = list(texts)
    batch = policy.preprocessor(policy.env_preprocessor(batch))
    cfg = policy.policy.config
    noise = torch.cat([torch.normal(0.0, 1.0, (1, cfg.chunk_size, cfg.max_action_dim), generator=g,
                                    device=g.device) for g in generators])
    with torch.inference_mode():
        whole = policy.policy.predict_action_chunk(batch, noise=noise)
    chunk = whole[:, : policy.n_action_steps]
    out = [[] for _ in observations]
    for k in range(chunk.shape[1]):
        a = policy.env_postprocessor({ACTION: policy.postprocessor(chunk[:, k])})[ACTION]
        for i, row in enumerate(a.to("cpu").float().numpy()):
            out[i].append(row)
    if not full:
        return out
    fulls = [[] for _ in observations]
    for k in range(whole.shape[1]):
        a = policy.env_postprocessor({ACTION: policy.postprocessor(whole[:, k])})[ACTION]
        for i, row in enumerate(a.to("cpu").float().numpy()):
            fulls[i].append(row)
    return out, [np.stack(f) for f in fulls]


def load_policies(names):
    from vla import make_policy

    loaded = {}
    for name in names:
        t0 = time.time()
        loaded[name] = make_policy(POLICIES[name], SUITE)
        print(f"policy {name}: {json.dumps(loaded[name].describe())} load_s={time.time() - t0:.1f}", flush=True)
    return loaded


def run_batch(keys, policies, batch, out_jsonl, states_dir, log_state=True, budget_s=None, log_chunks=True,
              log_frames=True):
    """Run `keys` with up to `batch` envs stepped together; append one JSON row per episode."""
    t0, queue, active, total_steps, rows = time.time(), list(keys), [], 0, []
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pids = {os.getpid()} | {p.proc.pid for p in policies.values() if hasattr(p, "proc")}
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True, check=False).stdout.strip().splitlines()[:1] or ["cpu"]
    gpu_mib = 0

    def emit(row):
        rows.append(row)
        with out_jsonl.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    while queue or active:
        while queue and len(active) < batch and (budget_s is None or time.time() - t0 < budget_s):
            key = queue.pop(0)
            active.append(Episode(key, policies[key[0]], log_state, log_chunks, log_frames))
            if len(rows) + len(active) == 1:
                from OpenGL import GL

                print(f"GL_RENDERER {GL.glGetString(GL.GL_RENDERER).decode()} "
                      f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}", flush=True)
        if not active:
            print(f"BUDGET reached after {time.time() - t0:.0f} s; {len(queue)} episodes not started", flush=True)
            break
        deciding, inputs = [], {}
        for e in [e for e in active if not e.pending]:
            try:
                inputs[id(e)] = e.policy_input()
                deciding.append(e)
            except BlankFrame as err:
                print(f"INVALID {err}", flush=True)
                active.remove(e)
                emit(dict(e.finish(None, gpu[0]), success=None, invalid=str(err)))
        smol = [e for e in deciding if e.policy_name == "smolvla"]
        if smol:
            tp = time.time()
            chunks = smolvla_chunks(policies["smolvla"], [inputs[id(e)] for e in smol], [e.text for e in smol],
                                    [e.noise for e in smol], full=log_chunks)
            chunks, fulls = chunks if log_chunks else (chunks, [None] * len(smol))
            for e, chunk, whole in zip(smol, chunks, fulls):
                e.set_pending(chunk, whole)
                e.policy_s += (time.time() - tp) / len(smol)
        for e in deciding:
            if e.policy_name != "smolvla":
                tp = time.time()
                if log_chunks and hasattr(e.policy, "predict_chunk_scores"):
                    actions, info = e.policy.predict_chunk_scores(inputs[id(e)], e.text)
                    e.set_pending(actions, info=info)  # chunk defaults to the actions themselves (chunk_size 1)
                else:
                    e.set_pending(e.policy.predict_chunk(inputs[id(e)], e.text))
                e.policy_s += time.time() - tp
        for e in list(active):
            total_steps += 1
            if e.step():
                active.remove(e)
                row = e.finish(states_dir, gpu[0])
                emit(row)
                gpu_mib = max(gpu_mib, _gpu_mib(pids))
                elapsed = time.time() - t0
                print(f"EPISODE {e.name} success={row['success']} steps={row['steps']} wall_s={row['wall_s']} "
                      f"| done={len(rows)} left={len(queue) + len(active)} elapsed_s={elapsed:.0f} "
                      f"steps_per_s={total_steps / elapsed:.2f} gpu_mib={gpu_mib}", flush=True)
    return rows


def read_episodes(run_dir):
    """Valid episode rows of a run, keyed (policy, setting, task, trial); the last row of a key wins."""
    eps = {}
    for f in sorted(run_dir.glob("episodes*.jsonl")):
        for e in map(json.loads, filter(str.strip, f.read_text().splitlines())):
            if not e.get("invalid"):
                eps[(e["policy"], e["setting"], e["task"], e["trial"])] = e
    return eps


def rollouts(a):
    import torch

    torch.set_num_threads(a.threads)
    done = read_episodes(a.run_dir)
    keys = [k for k in plan(a.policies, a.settings, a.tasks, a.trials)[a.shard::a.shards] if k not in done]
    print(f"shard {a.shard}/{a.shards}: {len(keys)} episodes to run ({len(done)} done in the run), "
          f"batch={a.batch}", flush=True)
    if not keys:
        return 0
    policies = load_policies(sorted({k[0] for k in keys}, key=list(POLICIES).index))
    t0 = time.time()
    rows = run_batch(keys, policies, a.batch, a.run_dir / f"episodes_{'_'.join(a.policies)}{a.shard}.jsonl",
                     a.run_dir / "states", log_state=not a.no_state_log, budget_s=a.budget_s,
                     log_chunks=not a.no_chunk_log, log_frames=not a.no_frame_log)
    wall, steps = time.time() - t0, sum(r["steps"] for r in rows)
    invalid = sum(bool(r.get("invalid")) for r in rows)
    print(f"ROLLOUTS episodes={len(rows)} invalid={invalid} steps={steps} wall_s={wall:.0f} "
          f"steps_per_s={steps / wall:.2f} min_frame_std={min(r['min_frame_std'] for r in rows)}", flush=True)
    torch_gib = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"GPU_PEAK torch_max_allocated_gib={torch_gib:.2f}", flush=True)
    for p in policies.values():
        if hasattr(p, "close"):
            p.close()
    return 1 if invalid else 0


def check(a):
    """VPro selftest, then batched N=1 must reproduce vla.run_episode (success, steps); also times the state logging.

    Then all episodes run together at N=--batch: the first frame must match N=1 for every env (each env
    renders into its own GL context), and for OpenVLA (greedy) the first 20 frames too. SmolVLA's
    batched forward is not bitwise equal to N=1, so its later frames and outcomes are only reported.
    """
    import numpy as np
    import torch
    from OpenGL import GL
    from PIL import Image

    import vla

    print(*vla.selftest(), sep="\n", flush=True)
    torch.set_num_threads(a.threads)
    keys = plan(a.policies, a.settings, a.tasks, a.trials)
    policies = load_policies(a.policies)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ep = Episode(keys[0], policies[keys[0][0]], log_state=False)
    print(f"GL_RENDERER {GL.glGetString(GL.GL_RENDERER).decode()} | GL_VERSION {GL.glGetString(GL.GL_VERSION).decode()}",
          flush=True)
    for view in ("image", "image2"):  # as the policy sees it (LiberoProcessorStep's 180-degree flip)
        Image.fromarray(ep.obs["pixels"][view][::-1, ::-1]).save(a.out_dir / f"frame0_{ep.name}_{view}.png")
    ep.finish(None, "")
    timings, ok, single, all_rows = {}, True, {}, []
    for key in keys:
        policy, setting, task, trial = key
        t0 = time.time()
        ref = vla.run_episode(policies[policy], build_transform(load_setting(setting)), suite=SUITE,
                          task_id=task, trial=trial, seed=SEED, num_steps_wait=NUM_STEPS_WAIT)
        timings.setdefault((policy, "vla.run_episode"), []).append((time.time() - t0, ref["steps"]))
        for log_state in (True, False):
            t0 = time.time()
            [row] = run_batch([key], policies, 1, a.out_dir / f"check_log{int(log_state)}.jsonl",
                              a.out_dir / "states", log_state=log_state)
            timings.setdefault((policy, f"batched N=1 state_log={log_state}"), []).append(
                (time.time() - t0, row["steps"]))
            same = (row["success"], row["steps"]) == (ref["success"], ref["steps"])
            ok &= same
            if log_state:  # the saved frames: one per state row, and frames 0..20 are the ones the digest saw
                fr = np.load(a.out_dir / "frames" / f"{key_name(key)}.npz")
                digest = hashlib.sha1()
                for f in fr["agent"][:21]:
                    digest.update(f.tobytes())
                frames_ok = (len(fr["agent"]) == len(fr["wrist"]) == row["steps"] + 1
                             and digest.hexdigest()[:12] == row["frames20_sha1"])
                ok &= frames_ok
                print(f"CHECK {key_name(key)} frame log: {len(fr['agent'])} frames for {row['steps']} steps, "
                      f"frames0-20 digest {'MATCH' if frames_ok else 'DIFFER'}", flush=True)
            single.setdefault(key, row)
            all_rows.append(row)
            print(f"CHECK {key_name(key)} state_log={log_state}: rollout success={ref['success']} "
                  f"steps={ref['steps']} | batched success={row['success']} steps={row['steps']} "
                  f"-> {'MATCH' if same else 'DIFFER'}", flush=True)
    for (policy, how), v in timings.items():
        wall, steps = sum(w for w, _ in v), sum(s for _, s in v)
        print(f"TIMING {policy} {how}: {steps} steps in {wall:.1f} s = {wall / steps:.3f} s/step", flush=True)
    if a.batch > 1:
        t0 = time.time()
        rows = run_batch(keys, policies, a.batch, a.out_dir / f"check_batch{a.batch}.jsonl", a.out_dir / "states")
        all_rows += rows
        wall = time.time() - t0
        print(f"TIMING batched N={a.batch}: {len(rows)} episodes, {sum(r['steps'] for r in rows)} steps in "
              f"{wall:.1f} s = {sum(r['steps'] for r in rows) / wall:.2f} steps/s", flush=True)
        for row in rows:
            ref = single[(row["policy"], row["setting"], row["task"], row["trial"])]
            frame0 = row["frame0_sha1"] == ref["frame0_sha1"]
            frames20 = row["frames20_sha1"] == ref["frames20_sha1"]
            ok &= frame0 and (frames20 or row["policy"] == "smolvla")
            print(f"CHECK N={a.batch} vs N=1 {row['policy']} {row['setting']} t{row['task']}: frame0 "
                  f"{'MATCH' if frame0 else 'DIFFER'}, frames0-20 {'MATCH' if frames20 else 'DIFFER'}, "
                  f"success {ref['success']}->{row['success']}, steps {ref['steps']}->{row['steps']}", flush=True)
    for p in policies.values():
        if hasattr(p, "close"):
            p.close()
    invalid = [r for r in all_rows if r.get("invalid")]
    ok &= not invalid
    print(f"FRAMES min per-image std over {len(all_rows)} batched episodes: "
          f"{min(r['min_frame_std'] for r in all_rows)}; invalid episodes: {len(invalid)}", flush=True)
    print("CHECK OK" if ok else "CHECK FAILED", flush=True)
    return 0 if ok else 1


def _pairs(eps, policy, setting):
    normal = {(e["task"], e["trial"]): e["success"] for e in eps if e["policy"] == policy and e["setting"] == "Normal"}
    other = {(e["task"], e["trial"]): e["success"] for e in eps if e["policy"] == policy and e["setting"] == setting}
    return [(int(normal[k]), int(other[k])) for k in sorted(normal.keys() & other.keys())]


def _add_metrics(run, eps, policy, setting, n_boot):
    from results import bootstrap_ci, wilson_ci

    group = [e for e in eps if e["policy"] == policy and e["setting"] == setting]
    if not group:
        return
    common = {"split": "test", "subject_type": "policy", "subject": policy,
              "condition": "normal" if setting == "Normal" else setting}
    k, n = sum(bool(e["success"]) for e in group), len(group)
    ci = wilson_ci(k, n)
    run.add_metric(dataset="libero" if setting == "Normal" else "libero_vpro", metric="success_rate",
                   value=k / n, n=n, ci=ci, **common)
    # all live vision removed: OpenVLA sees only agentview, so its *_agent pairs with SmolVLA's *_both
    compare = stale_cameras(setting) in ("none", {"openvla": "agentview", "smolvla": "both"}[policy])
    if compare:
        run.add_metric(dataset="libero" if setting == "Normal" else "libero_vpro", metric="success_rate",
                       value=k / n, n=n, ci=ci, **dict(common, group=lag_group(setting)))
    k280 = sum(bool(e["success"]) and e["steps"] <= 280 for e in group)
    run.add_metric(dataset="libero" if setting == "Normal" else "libero_vpro", metric="success_at_280",
                   value=k280 / n, n=n, ci=wilson_ci(k280, n), **common)
    line = f"RESULT {policy:8s} {setting:18s} success@400 {k}/{n} = {100 * k / n:5.1f}% "
    line += f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] success@280 {k280}/{n}"
    pairs = _pairs(eps, policy, setting)
    if setting != "Normal" and pairs:
        m = len(pairs)
        drop = sum(x - y for x, y in pairs) / m
        lo, hi = bootstrap_ci(lambda b: sum(x - y for x, y in b) / len(b), pairs, n_boot=n_boot, seed=0)
        s_to_f, f_to_s = sum(x > y for x, y in pairs), sum(x < y for x, y in pairs)
        run.add_metric(dataset="libero_vpro", metric="drop", value=drop, n=m, ci=(lo, hi),
                       notes="paired bootstrap over (task, trial)", **common)
        if compare:
            run.add_metric(dataset="libero_vpro", metric="drop", value=drop, n=m, ci=(lo, hi),
                           notes="paired bootstrap over (task, trial)", **dict(common, group=lag_group(setting)))
        run.add_metric(dataset="libero_vpro", metric="flip_s_to_f", value=s_to_f / m, n=m, **common)
        run.add_metric(dataset="libero_vpro", metric="flip_f_to_s", value=f_to_s / m, n=m, **common)
        line += f" | drop {100 * drop:+.1f} pp [{100 * lo:.1f}, {100 * hi:.1f}] pairs={m} | S->F {s_to_f} F->S {f_to_s}"
    print(line)


def report(a):
    import results
    from results import Run

    results.LABELS.update(LABELS, **{s: setting_label(s) for g in SETTING_GROUPS for s in g.split(",")})
    results.METRIC_ORDER.extend(["success_at_280", "flip_s_to_f", "flip_f_to_s"])
    record = json.loads((a.run_dir / "run.json").read_text())
    run = Run(record["experiment"], record["tag"], a.run_dir, record)
    eps = read_episodes(a.run_dir)
    cfg = record["config"]
    # only complete trial rounds count, so every cell has the same n
    planned = plan(cfg["policies"], cfg["setting_groups"], cfg["tasks"], cfg["trials"])
    rounds = 0
    while rounds < cfg["trials"] and all(k in eps for k in planned if k[3] == rounds):
        rounds += 1
    counted = sorted((e for e in eps.values() if e["trial"] < rounds),
                     key=lambda e: (e["policy"], e["setting"] != "Normal", e["setting"], e["task"], e["trial"]))
    print(f"{rounds} complete trial round(s): {len(counted)} episodes counted, {len(eps) - len(counted)} left out")
    cfg["complete_rounds"] = rounds
    record["protocol"] = PROTOCOL
    cfg["settings_note"] = ("Normal and the *_agent settings are LIBERO-VPro B1 (delay0.5s/delay2.5s with lag 10/50 "
                            "in VPro's delay spec). *_both (SmolVLA only) is not a LIBERO-VPro B1 setting (B1 stales "
                            "exactly one camera): it is our extension applying VPro's own per-view schedule to both "
                            "cameras through its DecisionPerturbationController.")
    gpus = ", ".join(sorted({f"cuda:{e['gpu']}" for e in counted if e.get("gpu")}))
    record["hardware"] = f"{gpus or 'cuda'} (policies); CPU (OSMesa rendering)"
    run.write_units("episodes", [{
        "policy": e["policy"], "suite": e["suite"], "task_id": e["task"], "trial": e["trial"],
        "condition": "normal" if e["setting"] == "Normal" else e["setting"],
        "category": "normal" if e["setting"] == "Normal" else e["setting"].split(".")[0],
        "success": bool(e["success"]), "steps": e["steps"], "max_steps": e["max_steps"],
        "replan_steps": e["n_action_steps"], "wall_s": e["wall_s"], "seed": e["seed"],
    } for e in counted])
    for p in cfg["policies"]:
        for s in (s for g in cfg["setting_groups"] for s in g.split(",")):
            _add_metrics(run, counted, p, s, a.n_boot)
    out = run.finish(status="complete" if rounds == cfg["trials"] else "partial")
    print("RUN_DIR", out)
    print("RESULTS", results.write_tables([out], TABLES, NAME, results_dir=a.results_dir))
    return 0


def driver(a):
    from results import Run, dataset_ref, local_mode, run_local

    local = local_mode()  # WMM_LOCAL=1: one process per policy, on this machine; no Ray
    if local:
        run_all = run_local
        gpu_fraction = lambda peak_mib: None  # noqa: E731  (no Ray claim to compute)
    else:
        import cluster

        run_all, gpu_fraction = cluster.run_all, cluster.gpu_fraction

    if a.run_dir:
        run_dir = a.run_dir
        record = json.loads((run_dir / "run.json").read_text())
        cfg = record["config"]
        cfg["trials"] = max(a.trials, cfg["trials"])
        cfg["setting_groups"] += [g for g in a.settings if g not in cfg["setting_groups"]]
    else:
        cfg = {
            "suite": SUITE, "policies": a.policies, "checkpoints": {p: POLICIES[p] for p in a.policies},
            "setting_groups": a.settings, "tasks": a.tasks, "trials": a.trials, "seed": SEED,
            "episode_seed": "env reset seed = seed; SmolVLA noise generator per env seeded seed * 1000 + trial",
            "num_steps_wait": NUM_STEPS_WAIT, "max_steps": MAX_STEPS, "image_size": 256, "control_hz": CONTROL_HZ,
            "budget_s": a.budget_s, "order": "trial-major, then setting group, task, setting, policy",
            "smolvla_n_action_steps": 1, "openvla_views": ["agentview"], "rgbd_recording": False,
            "renderer": f"{RENDERER} for every setting; NVIDIA EGL faults (Xid 31) next to CUDA on cluster GPU nodes",
            "blank_frame_guard": "an episode whose policy input has a frame with std < 1 is invalid, not a failure",
            "states": STATE_SCHEMA, "chunk_log": not a.no_chunk_log,
            "frames": FRAME_SCHEMA, "frame_log": not (a.no_frame_log or a.no_state_log),
            "bootstrap": {"resamples": a.n_boot, "seed": 0, "unit": "(task, trial) pair"},
            "skipped": "openvla B1.*_wrist: OpenVLA consumes only agentview, so wrist staleness is a no-op",
            "launches": [],
        }
        record = None
    cfg["time_matched_lags"] = {k: f"{v} decisions = {v * DECISION_S:g} s" for k, v in TIME_MATCHED.items()}
    cfg["batching"] = ("SmolVLA one env per process (equal to vla.run_episode, independent of how episodes are "
                       "dealt to processes); OpenVLA up to `batch` envs per process, called per env (bit-identical)")
    procs = {"smolvla": 1, "openvla": 1} if local else {"smolvla": a.smolvla_procs, "openvla": a.openvla_procs}
    batch = {"smolvla": a.smolvla_batch, "openvla": a.openvla_batch}
    gpus = {p: gpu_fraction(PEAK_MIB[p]) for p in POLICIES}
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    launch = {"started_utc": stamp, "batch": batch, "processes": procs, "peak_mib": PEAK_MIB, "gpus": gpus,
              "cpus_per_process": {q: CPUS_PER_ENV * batch[q] for q in batch}, "settings": cfg["setting_groups"],
              "trials": cfg["trials"], "local": local}
    if record is None:
        cfg["launches"].append(launch)
        out_root = a.out / "outputs" if a.out else None
        run_dir = Run.start(NAME, a.tag, config=cfg, protocol=PROTOCOL, hardware="cuda", out_root=out_root,
                            datasets=[dataset_ref("libero_vpro", REPO / "third_party" / "LIBERO-VPro")]).dir
    else:
        cfg.setdefault("launches", []).append(launch)
        (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print("RUN_DIR", run_dir, flush=True)
    print("LAUNCH", json.dumps(launch), flush=True)
    script = str(Path(__file__).resolve())
    log_dir = run_dir / "logs" / stamp

    def run_policy(policy):
        jobs = {f"{policy}{i}": [script, "rollouts", str(run_dir), "--policies", policy, "--shard", str(i),
                                 "--shards", str(procs[policy]), "--settings", *cfg["setting_groups"],
                                 "--tasks", *map(str, cfg["tasks"]), "--trials", str(cfg["trials"]),
                                 "--batch", str(batch[policy]), "--budget-s", str(a.budget_s), "--threads", str(THREADS),
                                 *(["--no-state-log"] if a.no_state_log else []),
                                 *(["--no-chunk-log"] if a.no_chunk_log else []),
                                 *(["--no-frame-log"] if a.no_frame_log else [])] for i in range(procs[policy])}
        if local:
            return run_local(jobs, log_dir)
        return run_all(jobs, log_dir, gpus=gpus[policy], cpus=CPUS_PER_ENV * batch[policy])

    run_all({}, log_dir)  # ray.init once, before the threads share it (no-op locally)
    with ThreadPoolExecutor(len(cfg["policies"])) as pool:  # local too: one process per policy, side by side on the GPU
        done = [r for rs in pool.map(run_policy, cfg["policies"]) for r in rs]
    rc = max((code for _, code in done), default=0)
    print(f"rollout jobs: {done}", flush=True)
    if a.no_report:
        return rc
    results_dir = a.out / "results" if a.out else REPO / "results"
    [(_, rc_report)] = run_all({"report": [script, "report", str(run_dir), "--results-dir", str(results_dir)]}, log_dir)
    print((log_dir / "report.log").read_text(), flush=True)
    return rc or rc_report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    def episode_args(q):
        q.add_argument("--policies", nargs="+", choices=list(POLICIES), default=list(POLICIES))
        q.add_argument("--settings", nargs="+", default=SETTING_GROUPS,
                       help="setting groups in priority order, each comma-separated, e.g. Normal,B1.freeze_agent")
        q.add_argument("--tasks", type=int, nargs="+", default=TASKS)
        q.add_argument("--trials", type=int, default=TRIALS, help="trials per cell (trial indices 0..trials-1)")
        q.add_argument("--threads", type=int, default=THREADS)

    episode_args(p)
    p.add_argument("--run-dir", type=Path, default=None, help="resume or extend an existing run")
    p.add_argument("--out", type=Path, default=None,
                   help="write the run to OUT/outputs/ and tables to OUT/results/ (default: the repo's)")
    p.add_argument("--tag", default=TAG)
    p.add_argument("--smolvla-batch", type=int, default=BATCH["smolvla"],
                   help=f"envs stepped together in each process ({CPUS_PER_ENV} Ray CPUs each)")
    p.add_argument("--openvla-batch", type=int, default=BATCH["openvla"])
    p.add_argument("--smolvla-procs", type=int, default=PROCS["smolvla"])
    p.add_argument("--openvla-procs", type=int, default=PROCS["openvla"])
    p.add_argument("--budget-s", type=float, default=BUDGET_S, help="stop starting episodes after this")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--no-state-log", action="store_true")
    p.add_argument("--no-chunk-log", action="store_true",
                   help="do not log the policies' full action chunks / token uncertainty (policy_monitor.py needs them)")
    p.add_argument("--no-frame-log", action="store_true",
                   help="do not save the per-step camera frames (the VLM monitors need them on the policies' attempts)")
    p.add_argument("--no-report", action="store_true")
    r = sub.add_parser("rollouts")
    r.add_argument("run_dir", type=Path)
    episode_args(r)
    r.add_argument("--batch", type=int, default=1)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--budget-s", type=float, default=None)
    r.add_argument("--no-state-log", action="store_true")
    r.add_argument("--no-chunk-log", action="store_true")
    r.add_argument("--no-frame-log", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("out_dir", type=Path)
    episode_args(c)
    c.add_argument("--batch", type=int, default=BATCH["openvla"], help="also run all episodes together at this N")
    rep = sub.add_parser("report")
    rep.add_argument("run_dir", type=Path)
    rep.add_argument("--results-dir", type=Path, default=None)
    rep.add_argument("--n-boot", type=int, default=N_BOOT)
    a = p.parse_args()
    return {"rollouts": rollouts, "check": check, "report": report}.get(a.cmd, driver)(a)


if __name__ == "__main__":
    raise SystemExit(main())

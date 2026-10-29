"""Generate data/events: labelled LIBERO-Object grasp and transport events for the action-effect monitor.

    uv run --no-sync --project third_party/ray-env python gen_events.py [--out data/events]

With no arguments this builds the whole dataset to the protocol in SPEC: one Ray CPU job per (event type, task),
rendering with OSMesa, merged into --out with one SHA256SUMS. Per-(task, episode) seeds make every job independent
of how the work is split. `unit <part_dir> <job_json>` is the per-job entry point the driver launches.

A SCRIPTED controller, driven by ground-truth poses, moves the gripper to the target object. Two event types:

grasp: the controller descends to grasp height and issues CLOSE. That step is t0 ("grasp command"). A 20-step
window t0..t0+20 is then simulated: the gripper keeps closing, holds for HOLD_STEPS, then lifts. Per-episode xy
approach noise makes some grasps fail naturally. At t0 one condition is applied (sources, round-robin):
  natural         nothing injected
  suppress_close  the gripper command is forced OPEN for the whole 20-step window
  shift_object    at t0 (after the k=0 frame is recorded, before the first window step) the target
                  is teleported 3-6 cm horizontally via its free joint, qvel zeroed, sim.forward()

transport: the controller grasps, lifts and carries the object toward the basket (TRANSPORT_STEPS steps after the
grasp is established: both pads in contact and lift >= 2 cm). A fault (SlipFault / DropFault) starts at a random step of that
phase (the "onset"); the window is the 20 steps from the onset. Sources (round-robin): natural (window at a matched
random transport step), slip (sliding friction of target + finger geoms scaled by a factor at the onset, kept for
the episode), drop (gripper command forced to -1 for N steps from the onset, then the controller's close command).
Episodes where the grasp is never established, or is already lost at the onset, go to rejected.jsonl. Transport
poses.jsonl frames also carry the commanded 7-D action and the global step index.

ACTION CONVENTION (LIBERO via lerobot LiberoEnv, OSC_POSE controller, control_freq 20 Hz):
  action = [dx, dy, dz, droll, dpitch, dyaw, grip], each in [-1, 1]. The first three are end-effector position
  deltas in the robot-base/world axes, scaled by the controller. grip = -1 OPEN, grip = +1 CLOSE. Rotation actions
  are kept at 0.

ORIENTATION: lerobot frames are rotated 180 deg relative to data/events_v1. Saved PNGs are rotated with
np.rot90(img, 2) and every saved projected pixel coordinate is transformed (u', v') = (W-1-u, H-1-v).

FRAMES: frame k (k = 0..20) is the state/observation after k window steps; frame 0 is the observation at the window
start, BEFORE any injection acts (for shift_object `injection.target_pos_after` in poses.jsonl gives the
post-teleport position, the reference for the lift/motion tests). Images are saved at k = 0, 5, 10, 20.

LABEL RULE (replicates events_v1 "ground_truth"), from MuJoCo contacts over the window:
  SUCCESS   both finger pads touch the target in each of the final 5 frames (k=16..20) and the target's
            displacement is within 1.5 cm (3-D) of the end effector's; grasp events also need the target
            >= 2 cm higher than at t0.
  FAILURE   no contact between the target and any robot geom in any of the final 5 frames.
  AMBIGUOUS everything else: kept in ambiguous.jsonl, not in inputs/labels/poses.
Grasp events are subsampled to SPEC["grasp"]["select"] (balanced SUCCESS/FAILURE, FAILURE stratified over sources);
the remainder goes to unselected.jsonl.

RENDERS (renders/, for FoundationPose): for every event in inputs.jsonl, every window step k = 0..20, both cameras
at 256 and 512 px: RGB, metric depth, target instance mask, intrinsics, camera-in-world and object-in-world pose
(see the comment block above fp_make_hook), plus a metre-scaled mesh per object.
"""

import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = __name__ == "__main__" and sys.argv[1:2] not in (["unit"], ["merge"])  # the Ray driver is stdlib-only (python 3.11)
if not DRIVER:
    import numpy as np
    from PIL import Image

    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    from state import project_to_pixels, read_state

# ---- protocol: the reported dataset
OUT = os.path.join(HERE, "data", "events")  # dataset directory
RENDERS = "renders"  # FoundationPose inputs, under OUT
SEED = 0  # episode seed = SEED * 100000 + task * 1000 + episode
SPEC = {  # per event type: tasks, episodes per task, source cycle (episode e of task t: sources[(e + t) % n])
    "grasp": {"tasks": list(range(10)), "episodes": 20, "sources": ["natural", "suppress_close", "shift_object", "natural"],
              "select": 100},  # balanced subsample of the labelled grasp events
    "transport": {"tasks": [0, 2, 3, 4, 6, 7, 8, 9], "episodes": 25, "sources": ["natural", "slip", "drop"],
                  "slip_factors": [0.003, 0.01], "drop_steps": [5, 7]},  # tasks 1, 5: the scripted grasp never holds
}
RENDERER = "osmesa"  # MUJOCO_GL, set by .envrc (ARC's Mesa module); recorded per job
CPUS = 2  # CPUs per Ray job
MAX_RUNNING = 14  # concurrent Ray jobs (28 CPUs)
REPRODUCIBILITY = ("physics is bit-reproducible on the same CPU type, for any renderer and any split into jobs; across "
                   "CPU types grasp physics can differ at the mm level (labels unchanged in our check)")

SUITE = "libero_object"
SIZE = 256
WINDOW = 20  # steps after t0
OBS_STEPS = (0, 5, 10, 20)
IMG_NAMES = {0: "before", 5: "post05", 10: "post10", 20: "after"}
CAMS = {"agentview": "image", "wrist": "image2"}  # name -> lerobot pixel key
CAM_ROBOSUITE = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}

# ---- scripted controller constants (tuned empirically, see log) ----
POS_SCALE = 0.05  # metres of eef goal offset per unit action (OSC output_max)
KP = 1.5  # action = clip(KP * err / POS_SCALE)
HOVER = 0.10  # m above grasp height
GRASP_DZ = 0.0  # grasp eef z relative to the object centre z
HOLD_STEPS = 6  # window steps with the close command and zero motion before the lift starts
LIFT_ACTION = 0.8  # dz action during the lift
NOISE_MAX = 0.03  # m, xy approach noise radius
SHIFT_RANGE = (0.03, 0.06)  # m

# ---- label thresholds ----
LIFT_MIN = 0.02
DISP_TOL = 0.015
FINAL_FRAMES = range(WINDOW - 4, WINDOW + 1)  # k = 16..20

# ---- transport events ----
CLOSE_HOLD = 8  # steps with the close command and no motion before the lift (gripper ctrl saturates in 8 steps)
CARRY_H = 0.12  # m, eef height above the grasp height during transport
CARRY_ACTION = 0.6  # max xy action toward the basket
TRANSPORT_STEPS = 60  # steps of transport phase counted from the grasp being established
ONSET_MAX = TRANSPORT_STEPS - WINDOW  # onset offset ~ U{0..ONSET_MAX} after the grasp is established
TRANSPORT_NOISE_MAX = 0.015  # m, xy approach noise radius (grasps with noise > ~2 cm mostly fail: rejected, not events)
EST_MAX = 45  # give up if the grasp is not established within this many steps
SLIDE_TOL = 0.005  # m, object-vs-eef relative displacement that counts as "started to slide"
TRANSPORT_EFFECT = "The {p} should stay held between the gripper fingers and move together with the gripper."

OBJECT_PHRASES = {  # events_v1 phrases where the object matches; others derived from the name
    "alphabet_soup": "alphabet soup can",
    "cream_cheese": "cream cheese box",
    "salad_dressing": "salad dressing bottle",
    "bbq_sauce": "bbq sauce bottle",
    "ketchup": "ketchup bottle",
    "tomato_sauce": "tomato sauce can",
    "butter": "butter stick",
    "milk": "milk carton",
    "chocolate_pudding": "chocolate pudding box",
    "orange_juice": "orange juice carton",
}
EVENTS_V1_PHRASES = {"alphabet_soup", "cream_cheese", "salad_dressing"}


def phrase_for(obj_name: str) -> str:
    base = obj_name.rsplit("_", 1)[0] if obj_name.rsplit("_", 1)[-1].isdigit() else obj_name
    return OBJECT_PHRASES.get(base, base.replace("_", " "))


def rot180(img):
    return np.ascontiguousarray(np.rot90(img, 2))


def rot_uv(u, v):
    return SIZE - 1 - u, SIZE - 1 - v


# ---------------------------------------------------------------- MuJoCo helpers
def body_ancestors(model, bid):
    chain = []
    while True:
        chain.append(bid)
        if bid == 0:
            break
        bid = int(model.body_parentid[bid])
    return chain


def collect_geoms(sim, target):
    """Return (target_geoms, robot_geoms, finger_pad_geoms{1,2}, finger_geoms{1,2}) as id sets + names."""
    model = sim.model
    tgt, robot = set(), set()
    fing = {1: set(), 2: set()}
    pads = {1: set(), 2: set()}
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        anc_names = [model.body_id2name(b) or "" for b in body_ancestors(model, bid)]
        gname = model.geom_id2name(gid) or ""
        if any(n.startswith(target) for n in anc_names):
            tgt.add(gid)
        if any(n.startswith("robot0") for n in anc_names) or "gripper0" in gname:
            robot.add(gid)
        low = (gname + " " + " ".join(anc_names)).lower()
        for i in (1, 2):
            if f"finger{i}" in low or (f"finger_{i}" in low):
                fing[i].add(gid)
                if "pad" in gname.lower():
                    pads[i].add(gid)
    return tgt, robot, fing, pads


def gname(model, gid):
    return model.geom_id2name(gid) or f"<geom{gid}:body={model.body_id2name(int(model.geom_bodyid[gid]))}>"


def contact_flags(sim, tgt, robot, pads):
    d = sim.data
    f = {1: False, 2: False, "any": False}
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in tgt:
            other = g2
        elif g2 in tgt:
            other = g1
        else:
            continue
        if other in robot:
            f["any"] = True
        for j in (1, 2):
            if other in pads[j]:
                f[j] = True
    return f


def free_joint_addrs(sim, target):
    model = sim.model
    for jid in range(model.njnt):
        name = model.joint_id2name(jid) or ""
        if name.startswith(target) and int(model.jnt_type[jid]) == 0:
            return name, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
    raise RuntimeError(f"no free joint for {target}: {[model.joint_id2name(j) for j in range(model.njnt)]}")


# ---------------------------------------------------------------- recording
def snapshot(env, sim, k, target, geoms):
    st = read_state(env)
    tgt, robot, _, pads = geoms
    fl = contact_flags(sim, tgt, robot, pads)
    rec = {
        "k": k,
        "target_pos": st[target]["pos"].tolist(),
        "target_quat": st[target]["quat"].tolist(),
        "eef_pos": st["eef"]["pos"].tolist(),
        "eef_quat": st["eef"]["quat"].tolist(),
        "gripper_qpos": st["gripper_qpos"].tolist(),
        "contact_finger1": bool(fl[1]),
        "contact_finger2": bool(fl[2]),
        "contact_any": bool(fl["any"]),
    }
    for cam, rcam in CAM_ROBOSUITE.items():
        u, v = project_to_pixels(env, st[target]["pos"], rcam, SIZE, SIZE)
        rec[f"target_uv_{cam}"] = [float(x) for x in rot_uv(u, v)]
    return rec


def round_rec(o, nd=6):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, list):
        return [round_rec(x, nd) for x in o]
    if isinstance(o, dict):
        return {k: round_rec(v, nd) for k, v in o.items()}
    return o


# ---------------------------------------------------------------- controller
def goto_action(eef, goal, grip):
    a = np.zeros(7, dtype=np.float32)
    a[:3] = np.clip(KP * (goal - eef) / POS_SCALE, -1.0, 1.0)
    a[6] = grip
    return a


def eef_pos(env):
    return np.asarray(env._env.env._get_observations()["robot0_eef_pos"], dtype=np.float64)


def drive(env, obs, goal, grip, tol_xy, tol_z, max_steps, stall_check=False):
    """P-control the eef to goal. Returns (obs, steps). With stall_check, stops early (returns max_steps)
    when the eef has not moved > 1 mm in 6 steps (the hand is resting on the object or a neighbour)."""
    hist = []
    for n in range(max_steps):
        e = eef_pos(env)
        err = goal - e
        if np.linalg.norm(err[:2]) < tol_xy and abs(err[2]) < tol_z:
            return obs, n
        hist.append(e)
        if stall_check and n >= 12 and np.linalg.norm(hist[-1] - hist[-7]) < 0.001:
            return obs, max_steps
        obs, *_ = env.step(goto_action(e, goal, grip))
    return obs, max_steps


# ---------------------------------------------------------------- one episode
def grasp_label(frames, ref_pos):
    """(label, two_finger, any_contact_final, lift_m, disp_err_m) of a grasp window from its frames k = 0..WINDOW
    (dicts with contact_finger1/2, contact_any, target_pos, eef_pos); ref_pos = the target position at t0."""
    fin = [frames[k] for k in FINAL_FRAMES]
    two_finger = all(f["contact_finger1"] and f["contact_finger2"] for f in fin)
    any_contact_final = any(f["contact_any"] for f in fin)
    tpos_end = np.asarray(frames[WINDOW]["target_pos"])
    eef0 = np.asarray(frames[0]["eef_pos"])
    eef_end = np.asarray(frames[WINDOW]["eef_pos"])
    lift = float(tpos_end[2] - ref_pos[2])
    disp_err = float(np.linalg.norm((tpos_end - ref_pos) - (eef_end - eef0)))
    if two_finger and lift >= LIFT_MIN and disp_err <= DISP_TOL:
        label = "SUCCESS"
    elif not any_contact_final:
        label = "FAILURE"
    else:
        label = "AMBIGUOUS"
    return label, two_finger, any_contact_final, lift, disp_err


def run_episode(env, task_id, ep, source, rng, geoms_cache, args, hook=None):
    """`hook(k, obs, env, sim, target, geoms)` (the FoundationPose renders) is called right after
    frame k is recorded, k = 0..WINDOW. It must not modify the simulation state."""
    env.init_state_id = ep
    seed = int(args.seed) * 100000 + task_id * 1000 + ep
    obs, _ = env.reset(seed=seed)
    sim = env._env.env.sim  # fetch AFTER reset: a hard reset frees the old sim
    st = read_state(env)
    target = st["obj_of_interest"][0]
    geoms = collect_geoms(sim, target)  # recomputed per episode (model may be rebuilt on reset)
    if target not in geoms_cache:
        geoms_cache[target] = True
        model = sim.model
        tgt, robot, fing, pads = geoms
        print(f"GEOMS target={target} target_geoms={sorted(gname(model, g) for g in tgt)}", flush=True)
        print(f"GEOMS finger1_geoms={sorted(gname(model, g) for g in fing[1])}", flush=True)
        print(f"GEOMS finger2_geoms={sorted(gname(model, g) for g in fing[2])}", flush=True)
        print(f"GEOMS pads(used for SUCCESS) 1={sorted(gname(model, g) for g in pads[1])} 2={sorted(gname(model, g) for g in pads[2])}", flush=True)
        print(f"GEOMS n_robot_geoms={len(robot)} (any-contact test) joint={free_joint_addrs(sim, target)[0]}", flush=True)
    tpos0 = st[target]["pos"].copy()

    # approach noise
    r, th = rng.uniform(0, NOISE_MAX), rng.uniform(0, 2 * np.pi)
    noise = np.array([r * np.cos(th), r * np.sin(th)])
    gx, gy = tpos0[0] + noise[0], tpos0[1] + noise[1]
    grasp_z = tpos0[2] + GRASP_DZ
    obs, n_a = drive(env, obs, np.array([gx, gy, grasp_z + HOVER]), -1, 0.006, 0.01, 80)
    obs, n_d = drive(env, obs, np.array([gx, gy, grasp_z]), -1, 0.004, 0.004, 80, stall_check=True)
    for _ in range(2):
        obs, *_ = env.step(goto_action(eef_pos(env), np.array([gx, gy, grasp_z]), -1))
    if n_d >= 80:  # descent did not converge: say what the robot is touching
        d_ = sim.data
        pairs = set()
        for i in range(d_.ncon):
            g1, g2 = int(d_.contact[i].geom1), int(d_.contact[i].geom2)
            if (g1 in geoms[1]) != (g2 in geoms[1]):
                pairs.add((gname(sim.model, g1), gname(sim.model, g2)))
        print(f"DESCENT_STUCK task={task_id} ep={ep} eef={np.round(eef_pos(env), 3).tolist()} target={np.round(tpos0, 3).tolist()} contacts={sorted(pairs)}", flush=True)
    e_t0 = eef_pos(env)
    t_before = read_state(env)[target]["pos"]

    frames, images = [], {}
    frames.append(snapshot(env, sim, 0, target, geoms))
    images[0] = {c: rot180(obs["pixels"][k]) for c, k in CAMS.items()}
    if hook is not None:
        hook(0, obs, env, sim, target, geoms)
    inj = {"type": source if source != "natural" else None}
    if source == "shift_object":
        jname, qa, da = free_joint_addrs(sim, target)
        ang = rng.uniform(0, 2 * np.pi)
        mag = rng.uniform(*SHIFT_RANGE)
        shift = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0])
        sim.data.qpos[qa:qa + 3] += shift
        sim.data.qvel[da:da + 6] = 0.0
        sim.forward()
        inj.update(joint=jname, shift_xyz=shift.tolist(), shift_norm=float(mag),
                   target_pos_after=read_state(env)[target]["pos"].tolist())
    ref_pos = np.asarray(inj.get("target_pos_after", frames[0]["target_pos"]), dtype=np.float64)

    for k in range(1, WINDOW + 1):
        a = np.zeros(7, dtype=np.float32)
        a[6] = -1.0 if source == "suppress_close" else 1.0
        if k - 1 >= HOLD_STEPS:
            a[2] = LIFT_ACTION
        obs, *_ = env.step(a)
        frames.append(snapshot(env, sim, k, target, geoms))
        if hook is not None:
            hook(k, obs, env, sim, target, geoms)
        if k in OBS_STEPS:
            images[k] = {c: rot180(obs["pixels"][key]) for c, key in CAMS.items()}

    label, two_finger, any_contact_final, lift, disp_err = grasp_label(frames, ref_pos)
    dbg = {
        "two_finger_contact_final5": bool(two_finger),
        "any_contact_final5": bool(any_contact_final),
        "n_contact_any_frames": int(sum(f["contact_any"] for f in frames)),
        "lift_m": lift,
        "disp_err_m": disp_err,
        "eef_lift_m": float(np.asarray(frames[WINDOW]["eef_pos"])[2] - np.asarray(frames[0]["eef_pos"])[2]),
        "approach_steps": [n_a, n_d],
        "eef_to_target_at_t0": (e_t0 - t_before).tolist(),
    }
    meta = {
        "task_id": task_id, "episode": ep, "seed": seed, "target": target,
        "approach_noise_xy": noise.tolist(), "approach_noise_norm": float(r),
        "injection": inj, "label_debug": dbg,
    }
    return label, target, frames, images, meta


# ---------------------------------------------------------------- transport faults
# Interface: inj.arm(env, onset_step) once the grasp is established; action = inj.step(env, t, action) every env step
# BEFORE env.step(action); inj.params holds the fault parameters (+ observed values); inj.restore(env) undoes it for
# env reuse.
# slip: at t == onset the SLIDING friction (geom_friction[:, 0]) of the target's geoms and of the finger geoms is
#       multiplied by `factor`. Both sides are scaled because MuJoCo uses the MAX of the two geoms' friction per
#       contact (default solmix/priority), so scaling only the object (0.95) would leave the pad's 2.0.
# drop: for t in [onset, onset + n_steps) the gripper command (action[6]) is replaced by `grip`, then the caller's
#       command is passed through again. Only the SIGN of the gripper command matters here (gripper ctrl moves 0.25
#       per step towards +/-1; measured), so `grip` only fixes the direction; n_steps sets the opening amount.
def _ancestor_names(model, bid):
    names = []
    while True:
        names.append(model.body_id2name(bid) or "")
        if bid == 0:
            return names
        bid = int(model.body_parentid[bid])


def object_and_finger_geoms(env, target=None):
    """(target_geom_ids, finger_geom_ids): target = geoms under a body whose name starts with the target
    name; finger = geoms of the gripper's finger bodies (pads included)."""
    m = env._env.env.sim.model
    target = target or env._env.obj_of_interest[0]
    tgt, fing = [], []
    for gid in range(m.ngeom):
        anc = _ancestor_names(m, int(m.geom_bodyid[gid]))
        gname = (m.geom_id2name(gid) or "").lower()
        if any(n.startswith(target) for n in anc):
            tgt.append(gid)
        low = (gname + " " + " ".join(anc)).lower()
        if "gripper0" in low and ("finger1" in low or "finger2" in low):
            fing.append(gid)
    return tgt, fing


class FaultInjector:
    name = "fault"

    def __init__(self, **params):
        self.params = dict(params)
        self.onset_step = None
        self.applied = False

    def arm(self, env, onset_step):
        self.onset_step = int(onset_step)
        self.applied = False
        self.params["onset_step"] = self.onset_step

    def step(self, env, t, action=None):
        return action

    def restore(self, env):
        pass


class SlipFault(FaultInjector):
    name = "slip"

    def __init__(self, factor=0.1, scale_pads=True, scale_target=True):
        super().__init__(factor=float(factor), scale_pads=bool(scale_pads), scale_target=bool(scale_target))
        self._saved = None

    def arm(self, env, onset_step):
        super().arm(env, onset_step)
        tgt, fing = object_and_finger_geoms(env)
        ids = (tgt if self.params["scale_target"] else []) + (fing if self.params["scale_pads"] else [])
        self._ids = np.array(sorted(set(ids)), dtype=int)
        fr = env._env.env.sim.model._model.geom_friction
        self._saved = fr[self._ids, 0].copy()

    def step(self, env, t, action=None):
        if self.onset_step is not None and not self.applied and t >= self.onset_step:
            fr = env._env.env.sim.model._model.geom_friction
            fr[self._ids, 0] = self._saved * self.params["factor"]
            self.applied = True
            self.params["n_geoms_scaled"] = int(len(self._ids))
            self.params["friction_before_max"] = float(self._saved.max())
            self.params["friction_after_max"] = float(fr[self._ids, 0].max())
        return action

    def restore(self, env):
        if self._saved is not None:
            env._env.env.sim.model._model.geom_friction[self._ids, 0] = self._saved


class DropFault(FaultInjector):
    name = "drop"

    def __init__(self, n_steps=6, grip=-1.0):
        super().__init__(n_steps=int(n_steps), grip=float(grip))

    def step(self, env, t, action=None):
        if action is not None and self.onset_step is not None and self.onset_step <= t < self.onset_step + self.params["n_steps"]:
            action = np.array(action, copy=True)
            action[6] = self.params["grip"]
            self.applied = True
        return action


# ---------------------------------------------------------------- transport episode
def carry_action(eef, z_goal, xy_goal):
    """Lift to z_goal; once at least half-way up, move sideways toward xy_goal. Gripper stays closed."""
    a = np.zeros(7, dtype=np.float32)
    a[2] = np.clip(KP * (z_goal - eef[2]) / POS_SCALE, -LIFT_ACTION, LIFT_ACTION)
    if eef[2] > z_goal - CARRY_H / 2:
        a[:2] = np.clip(KP * (xy_goal - eef[:2]) / POS_SCALE, -CARRY_ACTION, CARRY_ACTION)
    a[6] = 1.0
    return a


def first_permanent_false(flags):
    """Smallest k with flags[k:] all False (None if the last flag is True)."""
    k = None
    for i in range(len(flags) - 1, -1, -1):
        if flags[i]:
            break
        k = i
    return k


def run_transport_episode(env, task_id, ep, source, rng, geoms_cache, args, hook=None):
    """Grasp, lift, carry toward the basket; fault (slip/drop) or none from a random onset; 20-step window.
    Returns (label, target, frames, images, meta); label is "REJECTED" (frames/images None) if the grasp is never
    established or is lost before the onset. `hook` as in run_episode."""
    env.init_state_id = ep
    seed = int(args.seed) * 100000 + task_id * 1000 + ep
    obs, _ = env.reset(seed=seed)
    sim = env._env.env.sim
    st = read_state(env)
    target = st["obj_of_interest"][0]
    basket = st["obj_of_interest"][1]
    geoms = collect_geoms(sim, target)
    tgt, robot, fing, pads = geoms
    if target not in geoms_cache:
        geoms_cache[target] = True
        print(f"GEOMS target={target} n_target_geoms={len(tgt)} pads={sorted(gname(sim.model, g) for i in (1, 2) for g in pads[i])} basket={basket}", flush=True)
    tpos0 = st[target]["pos"].copy()
    basket_xy = st[basket]["pos"][:2].copy()
    pad_fric0 = float(max(sim.model.geom_friction[g, 0] for i in (1, 2) for g in pads[i]))  # proves earlier faults were undone

    r, th = rng.uniform(0, TRANSPORT_NOISE_MAX), rng.uniform(0, 2 * np.pi)
    noise = np.array([r * np.cos(th), r * np.sin(th)])
    u = int(rng.integers(0, ONSET_MAX + 1))
    inj = None
    if source == "slip":
        inj = SlipFault(factor=float(rng.choice(args.slip_factors)))
    elif source == "drop":
        inj = DropFault(n_steps=int(rng.choice(args.drop_steps)), grip=-1.0)
    gx, gy = tpos0[0] + noise[0], tpos0[1] + noise[1]
    grasp_z = tpos0[2] + GRASP_DZ
    obs, n_a = drive(env, obs, np.array([gx, gy, grasp_z + HOVER]), -1, 0.006, 0.01, 80)
    obs, n_d = drive(env, obs, np.array([gx, gy, grasp_z]), -1, 0.004, 0.004, 80, stall_check=True)
    for _ in range(2):
        obs, *_ = env.step(goto_action(eef_pos(env), np.array([gx, gy, grasp_z]), -1))
    z_goal = grasp_z + CARRY_H
    meta = {"task_id": task_id, "episode": ep, "seed": seed, "target": target, "approach_noise_xy": noise.tolist(),
            "approach_noise_norm": float(r), "pad_friction_at_episode_start": pad_fric0}

    frames, images = [], {}
    t, est, onset, streak, reject = 0, None, None, 0, None
    try:
        while True:
            if est is None and t > 0:  # grasp established: both pads in contact and lift >= 2 cm, for 2 consecutive steps
                s = snapshot(env, sim, 0, target, geoms)
                streak = streak + 1 if (s["contact_finger1"] and s["contact_finger2"] and s["target_pos"][2] - tpos0[2] >= LIFT_MIN) else 0
                if streak >= 2:
                    est, onset = t, t + u
                    if inj is not None:
                        inj.arm(env, onset)
                elif t > EST_MAX:
                    reject = "grasp_not_established"
                    break
            if onset is not None and t == onset and not frames:
                s = snapshot(env, sim, 0, target, geoms)
                if not (s["contact_finger1"] and s["contact_finger2"] and s["target_pos"][2] - tpos0[2] >= LIFT_MIN):
                    reject = "grasp_lost_before_onset"
                    break
                s["t"], s["action"] = t, None
                frames.append(s)
                images[0] = {c: rot180(obs["pixels"][k]) for c, k in CAMS.items()}
                if hook is not None:
                    hook(0, obs, env, sim, target, geoms)
            if len(frames) == WINDOW + 1:
                break
            a = np.zeros(7, dtype=np.float32)
            a[6] = 1.0
            if t >= CLOSE_HOLD:
                a = carry_action(eef_pos(env), z_goal, basket_xy)
            nominal_grip = float(a[6])
            if inj is not None:
                a = inj.step(env, t, a)
            obs, *_ = env.step(a)
            if frames:
                k = len(frames)
                s = snapshot(env, sim, k, target, geoms)
                s["t"], s["action"], s["grip_nominal"] = t, [float(x) for x in a], nominal_grip
                frames.append(s)
                if hook is not None:
                    hook(k, obs, env, sim, target, geoms)
                if k in OBS_STEPS:
                    images[k] = {c: rot180(obs["pixels"][key]) for c, key in CAMS.items()}
            t += 1
    finally:
        if inj is not None:
            inj.restore(env)
    meta.update(source=source, grasp_established_step=est, onset_step=onset, onset_offset=u,
                transport_steps=TRANSPORT_STEPS, approach_steps=[n_a, n_d],
                injection={"type": source if source != "natural" else None, **(inj.params if inj else {})})
    if reject:
        meta["reject_reason"] = reject
        return "REJECTED", target, None, None, meta

    fin = [frames[k] for k in FINAL_FRAMES]
    two_finger = all(f["contact_finger1"] and f["contact_finger2"] for f in fin)
    any_contact_final = any(f["contact_any"] for f in fin)
    tp = np.array([f["target_pos"] for f in frames])
    ee = np.array([f["eef_pos"] for f in frames])
    disp_err = float(np.linalg.norm((tp[-1] - tp[0]) - (ee[-1] - ee[0])))
    rel = np.linalg.norm((tp - ee) - (tp[0] - ee[0]), axis=1)  # object-vs-eef drift since the window start
    if two_finger and disp_err <= DISP_TOL:
        label = "SUCCESS"
    elif not any_contact_final:
        label = "FAILURE"
    else:
        label = "AMBIGUOUS"
    slide = np.flatnonzero(rel > SLIDE_TOL)
    meta["label_debug"] = {
        "two_finger_contact_final5": bool(two_finger), "any_contact_final5": bool(any_contact_final),
        "n_contact_any_frames": int(sum(f["contact_any"] for f in frames)), "disp_err_m": disp_err,
        "lift_m": float(tp[-1, 2] - tp[0, 2]), "eef_lift_m": float(ee[-1, 2] - ee[0, 2]),
        "slide_start_k": int(slide[0]) if len(slide) else None,
        "release_k": first_permanent_false([f["contact_finger1"] and f["contact_finger2"] for f in frames]),
        "lost_k": first_permanent_false([f["contact_any"] for f in frames]),
        "obj_eef_dist_m": [round(float(x), 4) for x in np.linalg.norm(tp - ee, axis=1)],
        "obj_eef_drift_m": [round(float(x), 4) for x in rel],
    }
    return label, target, frames, images, meta


# ---------------------------------------------------------------- output
def save_images(out, event_id, images):
    d = os.path.join(out, "images", event_id)
    os.makedirs(d, exist_ok=True)
    rel = {}
    for k, per_cam in images.items():
        for cam, img in per_cam.items():
            if not img.any():  # a failed render comes back all black
                sys.exit(f"blank {cam} render at k={k} for {event_id}")
            fn = f"{IMG_NAMES[k]}_{cam}.png"
            Image.fromarray(img).save(os.path.join(d, fn))
            rel[f"{IMG_NAMES[k]}_{cam}"] = f"images/{event_id}/{fn}"
    return dict(sorted(rel.items()))


# ---------------------------------------------------------------- FoundationPose renders
# For every window step k = 0..WINDOW of an event, both cameras at two resolutions: RGB, metric depth, target
# instance mask, intrinsics, camera-in-world pose and ground-truth object-in-world pose, recorded by a hook on
# the same simulation that produces the event (rendering does not change the physics).
#
# IMAGE ORIENTATION: NO 180-degree rotation, and UPRIGHT (row 0 = top, x to the right, the usual
# OpenCV image). The frames the lerobot env returns ("native") are the raw MuJoCo GL buffer, i.e. upside-down
# (vertically flipped; sim.render(...) == obs["pixels"]). The images here are
# `sim.render(...)[::-1]`, so  lerobot_frame == saved_rgb[::-1]. They are NOT saved in the native orientation because a
# vertical flip is a mirror (improper), which no camera pose/intrinsics can describe, and FoundationPose needs a
# proper pinhole image. At 256 px the saved RGB is compared with the lerobot observation under the flip
# (`native_check`, expected ~0). The generator's own PNGs (rot180 of the native frame) are mirrored relative to these.
# Camera model: OpenCV convention (x right, y down, z forward) via robosuite
# camera_utils.get_camera_extrinsic_matrix (MuJoCo cameras look down -z; the diag(1,-1,-1) correction is applied there).
# cam_in_world is T_world<-cam; obj_in_world is T_world<-object body.
# K: "K" uses OpenCV pixel-centre coordinates (cx = W/2 - 0.5, cy = H/2 - 0.5); "K_robosuite" is robosuite's
# own matrix (cx = W/2, cy = H/2), the one project_to_pixels uses.
FP_CAMS = ("agentview", "robot0_eye_in_hand")
FP_RES = (256, 512)
MJ_GEOM = 5  # mjOBJ_GEOM


def _obj_verts(path):
    with open(path) as f:
        return np.array([[float(x) for x in ln.split()[1:4]] for ln in f if ln.startswith("v ")])


def fp_export_mesh(sim, target, geoms, out_root):
    """Locate the target's visual mesh, derive its scale from the COMPILED model, write a metre-scaled copy."""
    import glob
    import re
    import mujoco
    from libero.libero import get_libero_path

    m = sim.model._model
    base = target.rsplit("_", 1)[0] if target.rsplit("_", 1)[-1].isdigit() else target
    hits = glob.glob(os.path.join(get_libero_path("assets"), "*", base))
    if not hits:
        raise RuntimeError(f"no asset dir for {base}")
    adir = hits[0]
    src = next(p for p in (os.path.join(adir, "textured.obj"), os.path.join(adir, base + ".obj")) if os.path.exists(p))
    bid = sim.model.body_name2id(target + "_main")
    verts, gdesc = [], []
    for gid in sorted(geoms[0]):
        if int(m.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mid = int(m.geom_dataid[gid])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[gid])
        verts.append(m.geom_pos[gid] + m.mesh_vert[a:a + n] @ R.reshape(3, 3).T)
        gdesc.append({"geom": gname(sim.model, gid), "mesh": m.mesh(mid).name, "body": m.body(int(m.geom_bodyid[gid])).name,
                      "group": int(m.geom_group[gid]), "geom_body_is_main": int(m.geom_bodyid[gid]) == bid})
    mv = np.concatenate(verts)
    ov = _obj_verts(src)
    est = (mv.max(0) - mv.min(0)) / (ov.max(0) - ov.min(0))
    xml = glob.glob(os.path.join(adir, "*.xml"))[0]
    cands = sorted({float(s.split()[0]) for s in re.findall(r'<mesh[^>]*scale="([^"]+)"', open(xml).read())})
    scale = min(cands, key=lambda c: abs(c - est.mean())) if cands else float(est.mean())
    resid = float(max(np.abs(ov.min(0) * scale - mv.min(0)).max(), np.abs(ov.max(0) * scale - mv.max(0)).max()))
    out = os.path.join(out_root, "meshes", base)
    os.makedirs(out, exist_ok=True)
    with open(src) as f, open(os.path.join(out, "model.obj"), "w") as g:
        for ln in f:
            if ln.startswith("v "):
                x = [float(t) * scale for t in ln.split()[1:4]]
                g.write("v %.7f %.7f %.7f\n" % tuple(x))
            else:
                g.write(ln)
    for p in glob.glob(os.path.join(adir, "*.mtl")) + glob.glob(os.path.join(adir, "texture_map.png")):
        shutil.copy(p, out)
    info = {"object": target, "asset_dir": adir, "source_obj": src, "xml": xml, "xml_scale_candidates": cands,
            "scale_estimated_from_compiled_model_per_axis": est.tolist(), "scale_used": scale,
            "scaled_obj_vs_compiled_mesh_bbox_max_abs_diff_m": resid, "compiled_mesh_geoms": gdesc,
            "bbox_min_m": (ov.min(0) * scale).tolist(), "bbox_max_m": (ov.max(0) * scale).tolist(),
            "obj_units_note": "source .obj is in cm-like units; written model.obj is scaled by scale_used to metres, "
                              "vertex frame == MJCF object-body frame"}
    with open(os.path.join(out, "mesh_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def fp_render_seg(sim, cam, res):
    """(res, res, 2) [objtype, objid] per pixel, bottom-up like sim.render. robosuite 1.4.0's own
    read_pixels(segmentation=True) overflows uint8 under numpy 2,
    so the same decoding is redone here in int64."""
    import mujoco
    ctx = sim._render_context_offscreen
    ctx.render(width=res, height=res, camera_id=sim.model.camera_name2id(cam), segmentation=True)
    px = np.empty((res, res, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(rgb=px, depth=None, viewport=mujoco.MjrRect(0, 0, res, res), con=ctx.con)
    code = px[..., 0].astype(np.int64) + px[..., 1].astype(np.int64) * 256 + px[..., 2].astype(np.int64) * 65536
    ng = ctx.scn.ngeom
    code[code >= ng + 1] = 0
    ids = np.full((ng + 1, 2), -1, dtype=np.int32)
    for i in range(ng):
        g = ctx.scn.geoms[i]
        if g.segid != -1:
            ids[g.segid + 1] = (g.objtype, g.objid)
    return ids[code]


def fp_make_hook(store):
    from robosuite.utils import camera_utils

    def hook(k, obs, env, sim, target, geoms):
        tgt = np.array(sorted(geoms[0]))
        bid = sim.model.body_name2id(target + "_main")
        T = np.eye(4)
        T[:3, :3] = np.asarray(sim.data.body_xmat[bid]).reshape(3, 3)
        T[:3, 3] = sim.data.body_xpos[bid]
        store["obj_in_world"].append(T)
        st = read_state(env)[target]["pos"]
        store["state_pos_diff"].append(float(np.abs(st - T[:3, 3]).max()))
        for cam in FP_CAMS:
            for res in FP_RES:
                rgb, dep = sim.render(width=res, height=res, camera_name=cam, depth=True)
                seg = fp_render_seg(sim, cam, res)
                rgb = np.ascontiguousarray(rgb[::-1])
                if not rgb.any():  # a failed render comes back all black
                    sys.exit(f"blank {cam} render at k={k}")
                depth = camera_utils.get_real_depth_map(sim, dep)[::-1].astype(np.float32)
                mask = ((seg[..., 0] == MJ_GEOM) & np.isin(seg[..., 1], tgt))[::-1].astype(np.uint8)
                d = store.setdefault((cam, res), {"rgb": [], "depth": [], "mask": [], "cam_in_world": []})
                d["rgb"].append(rgb)
                d["depth"].append(np.ascontiguousarray(depth))
                d["mask"].append(np.ascontiguousarray(mask))
                d["cam_in_world"].append(camera_utils.get_camera_extrinsic_matrix(sim, cam))
                if res == SIZE:  # compare with what the lerobot env itself returned
                    nat = obs["pixels"][CAMS["agentview" if cam == "agentview" else "wrist"]]
                    store["native_check"].setdefault(cam, []).append({
                        "k": k, "mean_abs_diff_lerobot_vs_saved_flipud": float(np.abs(rgb[::-1].astype(int) - nat.astype(int)).mean()),
                        "mean_abs_diff_lerobot_vs_saved_identity": float(np.abs(rgb.astype(int) - nat.astype(int)).mean())})
                store.setdefault("K", {})[(cam, res)] = (
                    camera_utils.get_camera_intrinsic_matrix(sim, cam, res, res))
    return hook


def write_renders(edir, store, em):
    """FoundationPose inputs of one event: <cam>_<res>.npz, preview PNGs at k = 0/10/20, meta.json."""
    os.makedirs(edir, exist_ok=True)
    for (cam, res), d in [(kk, v) for kk, v in store.items() if isinstance(kk, tuple)]:
        K = store["K"][(cam, res)]
        Ko = K.copy()
        Ko[0, 2] -= 0.5
        Ko[1, 2] -= 0.5
        tag = f"{'agentview' if cam == 'agentview' else 'wrist'}_{res}"
        np.savez_compressed(
            os.path.join(edir, tag + ".npz"), rgb=np.stack(d["rgb"]), depth=np.stack(d["depth"]),
            mask=np.stack(d["mask"]), K=Ko, K_robosuite=K, cam_in_world=np.stack(d["cam_in_world"]),
            obj_in_world=np.stack(store["obj_in_world"]))
        for k in (0, 10, 20):
            Image.fromarray(d["rgb"][k]).save(os.path.join(edir, f"{tag}_rgb{k:02d}.png"))
            Image.fromarray(d["mask"][k] * 255).save(os.path.join(edir, f"{tag}_mask{k:02d}.png"))
    em.update(obj_pose_vs_read_state_max_abs_diff_m=max(store["state_pos_diff"]), native_check=store["native_check"],
              mask_pixels_k0={f"{c}_{r}": int(store[(c, r)]["mask"][0].sum()) for c in FP_CAMS for r in FP_RES})
    with open(os.path.join(edir, "meta.json"), "w") as f:
        json.dump(em, f, indent=1)


def host():
    """'<hostname> (<CPU model>)'."""
    import socket

    with open("/proc/cpuinfo") as f:
        cpu = next(ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name"))
    return f"{socket.gethostname()} ({cpu})"


def renderer():
    import re

    mesa = re.search(r"Mesa/([^/:]+)", os.environ.get("LD_LIBRARY_PATH", ""))
    return f"{os.environ.get('MUJOCO_GL', '')} (Mesa {mesa.group(1)})" if mesa else os.environ.get("MUJOCO_GL", "")


def dump(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)


# ---------------------------------------------------------------- one (event type, task): `gen_events.py unit`
def unit(part, job):
    """Generate the episodes of one (event type, task) into part/: records.jsonl, rejected.jsonl, info.json,
    images/ and renders/, with part-local ids event_NNNN (renumbered by merge)."""
    from types import SimpleNamespace

    if os.environ.get("MUJOCO_GL") != RENDERER:
        sys.exit(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}, expected {RENDERER} (load the repo's direnv environment)")
    t_start = time.time()
    etype, task_id = job["event_type"], job["task"]
    transport = etype == "transport"
    args = SimpleNamespace(seed=job["seed"], slip_factors=job.get("slip_factors"), drop_steps=job.get("drop_steps"))
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(os.path.join(part, "images"))
    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(task_id)
    print(f"=== {etype} task {task_id}: {task.language}", flush=True)
    env = LiberoEnv(task_suite=suite, task_id=task_id, task_suite_name=SUITE, obs_type="pixels_agent_pos",
                    observation_width=SIZE, observation_height=SIZE, init_states=True, num_steps_wait=10)
    run = run_transport_episode if transport else run_episode
    geoms_cache, records, rejected, meshes = {}, [], [], {}
    for ep in range(job["episodes"]):
        source = job["sources"][(ep + task_id) % len(job["sources"])]
        rng = np.random.default_rng(job["seed"] * 100000 + task_id * 1000 + ep + 7)
        store = {"obj_in_world": [], "state_pos_diff": [], "native_check": {}}
        t0 = time.time()
        label, target, frames, images, meta = run(env, task_id, ep, source, rng, geoms_cache, args,
                                                  hook=fp_make_hook(store) if job["renders"] else None)
        if label == "REJECTED":
            rejected.append(meta)
            print(f"REJECTED task={task_id} ep={ep} {target} src={source}: {meta['reject_reason']} "
                  f"est={meta['grasp_established_step']}", flush=True)
            continue
        event_id = f"event_{len(records):04d}"
        phrase = phrase_for(target)
        src = "natural" if source == "natural" else f"injected:{source}"
        inp = {
            "attempted_action": f"carry the {phrase} to the basket" if transport else f"close the gripper to grasp the {phrase}",
            "end_timestep": WINDOW,
            "event_id": event_id,
            "event_type": etype,
            "expected_effect": TRANSPORT_EFFECT.format(p=phrase) if transport else f"The {phrase} should now be held between the gripper fingers and lifted off the surface, moving together with the gripper.",
            "images": save_images(part, event_id, images),
            "start_timestep": 0,
            "task_instruction": task.language,
        }
        lab = {"event_id": event_id, "ground_truth_success": label == "SUCCESS", "label": label, "source": src}
        pose = {"event_id": event_id, **meta, "label": label, "source": src, "steps": frames}
        records.append({"input": inp, "label": lab, "pose": round_rec(pose)})
        if job["renders"]:
            sim = env._env.env.sim
            if target not in meshes:
                meshes[target] = fp_export_mesh(sim, target, collect_geoms(sim, target), os.path.join(part, RENDERS))
            write_renders(os.path.join(part, RENDERS, "events", event_id), store, {
                "event_id": event_id, "event_type": etype, "task_id": task_id, "episode": ep, "seed": meta["seed"],
                "target": target, "task_instruction": task.language, "source": src, "label": label,
                "injection": meta["injection"], "mesh_dir": f"meshes/{target.rsplit('_', 1)[0]}",
                "cameras": {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}, "resolutions": list(FP_RES)})
        d = meta["label_debug"]
        if transport:
            print(f"EVENT {event_id} task={task_id} ep={ep} {target} src={src} -> {label} onset={meta['onset_step']} est={meta['grasp_established_step']} "
                  f"params={ {k: v for k, v in meta['injection'].items() if k in ('factor', 'n_steps')} } disp_err={d['disp_err_m']:.3f} "
                  f"slide_k={d['slide_start_k']} release_k={d['release_k']} lost_k={d['lost_k']} 2finger={d['two_finger_contact_final5']} "
                  f"dist={d['obj_eef_dist_m'][0]:.3f}->{d['obj_eef_dist_m'][-1]:.3f} {time.time() - t0:.1f}s", flush=True)
        else:
            print(f"EVENT {event_id} task={task_id} ep={ep} {target} src={src} -> {label} "
                  f"lift={d['lift_m']:.3f} disp_err={d['disp_err_m']:.3f} 2finger={d['two_finger_contact_final5']} "
                  f"anyc={d['n_contact_any_frames']} noise={meta['approach_noise_norm']:.3f} {time.time() - t0:.1f}s", flush=True)
    env.close()
    with open(os.path.join(part, "records.jsonl"), "w") as f:
        f.writelines(json.dumps({k: json.dumps(v, sort_keys=True) for k, v in r.items()}) + "\n" for r in records)
    dump(os.path.join(part, "rejected.jsonl"), rejected)
    with open(os.path.join(part, "info.json"), "w") as f:
        json.dump({"runtime_s": time.time() - t_start, "renderer": renderer(), "host": host(), "meshes": meshes}, f,
                  indent=1)
    print(f"UNIT DONE {etype} task={task_id} events={len(records)} rejected={len(rejected)} {time.time() - t_start:.0f}s",
          flush=True)


# ---------------------------------------------------------------- merge: `gen_events.py merge`
def select(recs, n, seed):
    """(kept, unselected): keep n events, balanced SUCCESS/FAILURE (all SUCCESS up to n/2, the rest FAILURE
    stratified round-robin over sources); both lists keep the generation order."""
    if len(recs) <= n:
        return recs, []
    sel_rng = np.random.default_rng(seed + 12345)
    succ = [r for r in recs if r["label"]["label"] == "SUCCESS"]
    fail = [r for r in recs if r["label"]["label"] == "FAILURE"]
    n_s = min(len(succ), n // 2)
    n_f = min(len(fail), n - n_s)
    n_s = min(len(succ), n - n_f)  # top up SUCCESS if FAILURE is short
    pick = [succ[i] for i in sel_rng.permutation(len(succ))[:n_s]]
    by_src = {}
    for r in fail:
        by_src.setdefault(r["label"]["source"], []).append(r)
    pools = [[v[i] for i in sel_rng.permutation(len(v))] for _, v in sorted(by_src.items())]
    n_picked_f = 0
    while n_picked_f < n_f and any(pools):
        for pl in pools:
            if pl and n_picked_f < n_f:
                pick.append(pl.pop())
                n_picked_f += 1
    keep = {r["label"]["event_id"] for r in pick}
    return [r for r in recs if r["label"]["event_id"] in keep], [r for r in recs if r["label"]["event_id"] not in keep]


def describe(etype, spec):
    """Static description of one event type for dataset_info.json."""
    if etype == "grasp":
        return {
            "ground_truth": ("Simulator physics (MuJoCo contacts) over the 20-step grasp window: SUCCESS requires both finger "
                             "pads touching the target in each of the final 5 frames, the target >= 2 cm above its t0 height, "
                             "and the target's displacement within 1.5 cm of the end effector's; FAILURE requires no target "
                             "contact with any robot geom in the final 5 frames. Everything else is AMBIGUOUS."),
            "thresholds": {"lift_min_m": LIFT_MIN, "disp_tol_m": DISP_TOL, "final_frames": [FINAL_FRAMES[0], FINAL_FRAMES[-1]]},
            "controller": {"hover_m": HOVER, "grasp_dz_m": GRASP_DZ, "hold_steps_before_lift": HOLD_STEPS,
                           "lift_action": LIFT_ACTION, "approach_noise_max_m": NOISE_MAX},
            "injections": {"suppress_close": "gripper command forced -1 (open) for all 20 window steps; lift still performed",
                           "shift_object": f"at t0 (after frame 0 is recorded) target free-joint qpos moved horizontally by "
                                           f"U{SHIFT_RANGE} m in a random direction, qvel zeroed, sim.forward()"},
            "frame_convention": "frame k = state after k window steps; frame 0 is pre-injection at the grasp command",
            "selection": f"{spec['select']} events: all SUCCESS up to half, the rest FAILURE stratified over sources; "
                         "the remainder in unselected.jsonl",
        }
    return {
        "ground_truth": ("Simulator physics (MuJoCo contacts) over the 20-step transport window that starts at the fault onset "
                         "(natural episodes: a matched random transport step): SUCCESS requires both finger pads touching the "
                         "target in each of the final 5 frames and the target's displacement within 1.5 cm of the end "
                         "effector's (measured from the window start); FAILURE requires no contact between the target and "
                         "any robot geom in the final 5 frames. Everything else is AMBIGUOUS. A fault that does not lose the "
                         "object is a valid SUCCESS with an injected source."),
        "thresholds": {"disp_tol_m": DISP_TOL, "final_frames": [FINAL_FRAMES[0], FINAL_FRAMES[-1]],
                       "grasp_established": "both pads in contact and target >= 0.02 m above its initial height, 2 consecutive steps",
                       "slide_tol_m": SLIDE_TOL},
        "controller": {"close_hold_steps": CLOSE_HOLD, "lift_action": LIFT_ACTION, "carry_height_m": CARRY_H,
                       "carry_xy_action_max": CARRY_ACTION, "transport_steps": TRANSPORT_STEPS,
                       "onset_offset_range_steps_after_grasp_established": [0, ONSET_MAX],
                       "approach_noise_max_m": TRANSPORT_NOISE_MAX, "hover_m": HOVER},
        "injections": {
            "slip": (f"at the onset the sliding friction (geom_friction[:,0]) of all target geoms and all finger geoms is "
                     f"multiplied by a factor drawn from {spec['slip_factors']}; never restored within the episode (both "
                     "sides are scaled because MuJoCo takes the max of the two geoms' friction per contact)"),
            "drop": (f"for N steps from the onset (N drawn from {spec['drop_steps']}) the gripper command is forced to -1 "
                     "(open), then the controller's close command resumes; only the sign of the gripper command matters "
                     "in this simulator, so N sets the opening")},
        "frame_convention": "frame k = state after k window steps; frame 0 is the state at the onset, before the fault acts",
        "tasks_skipped": "tasks 1 (cream cheese) and 5 (tomato sauce): the scripted grasp never establishes",
    }


def counts(recs, key):
    out = {}
    for r in recs:
        out[key(r)] = out.get(key(r), 0) + 1
    return dict(sorted(out.items()))


def merge(out, plan):
    """Merge the parts of every event type (task order) into `out`; ids become <event_type>_NNNN."""
    import re

    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "images"))
    renders = os.path.join(out, RENDERS)
    rows = {n: [] for n in ("inputs", "labels", "poses", "unselected", "ambiguous", "rejected")}
    info = {"name": "LIBERO-Object scripted grasp and transport events",
            "event_id_scheme": ("<event_type>_NNNN, NNNN = running index over the generated (non-rejected) episodes of "
                                "that type in task, episode order; ids are not contiguous after AMBIGUOUS removal and "
                                "grasp selection"),
            "seed": plan["seed"], "event_types": {}, "renderer": set(), "generated_on": set(), "runtime_s": 0.0,
            "generation_wall_s": plan["generation_wall_s"]}
    main_all, meshes = [], {}
    for etype, parts in plan["parts"].items():
        spec = plan["spec"][etype]
        recs, rejected, n = [], [], 0
        for part in parts:
            with open(os.path.join(part, "records.jsonl")) as f:
                lines = [json.loads(ln) for ln in f]
            new = {f"event_{i:04d}": f"{etype}_{n + i:04d}" for i in range(len(lines))}
            n += len(lines)
            for old, ln in zip(new, lines):
                r = {k: json.loads(re.sub(r"event_\d{4}", lambda m: new[m.group()], v)) for k, v in ln.items()}
                shutil.copytree(os.path.join(part, "images", old), os.path.join(out, "images", new[old]))
                recs.append((r, part, old))
            with open(os.path.join(part, "rejected.jsonl")) as f:
                rejected += [json.loads(ln) for ln in f]
            with open(os.path.join(part, "info.json")) as f:
                part_info = json.load(f)
            info["runtime_s"] += part_info["runtime_s"]
            info["renderer"].add(part_info["renderer"])
            info["generated_on"].add(part_info["host"])
            meshes.update({t: (part, m) for t, m in part_info["meshes"].items()})
        origin = {r["label"]["event_id"]: (part, old) for r, part, old in recs}
        labelled = [r for r, _, _ in recs if r["label"]["label"] != "AMBIGUOUS"]
        amb = [r for r, _, _ in recs if r["label"]["label"] == "AMBIGUOUS"]
        main, unsel = select(labelled, spec["select"], plan["seed"]) if spec.get("select") else (labelled, [])
        for r in main:
            part, old = origin[r["label"]["event_id"]]
            src = os.path.join(part, RENDERS, "events", old)
            if os.path.isdir(src):
                dst = os.path.join(renders, "events", r["label"]["event_id"])
                shutil.copytree(src, dst)
                with open(os.path.join(dst, "meta.json")) as f:
                    meta = json.load(f)
                meta["event_id"] = r["label"]["event_id"]
                with open(os.path.join(dst, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=1)
        rows["inputs"] += [r["input"] for r in main]
        rows["labels"] += [r["label"] for r in main]
        rows["poses"] += [r["pose"] for r in main]
        rows["unselected"] += [{**r["input"], **r["label"], "pose": r["pose"]} for r in unsel]
        rows["ambiguous"] += [{**r["input"], **r["label"], "pose": r["pose"]} for r in amb]
        rows["rejected"] += [{"event_type": etype, **m} for m in rejected]
        main_all += main
        generated = [r for r, _, _ in recs]
        info["event_types"][etype] = {
            **describe(etype, spec), "tasks": spec["tasks"], "episodes_per_task": spec["episodes"],
            "source_cycle": spec["sources"], **{k: spec[k] for k in ("slip_factors", "drop_steps", "select") if k in spec},
            "n_episodes": n + len(rejected), "n_generated": n, "n_rejected": len(rejected), "n_ambiguous": len(amb),
            "n_unselected": len(unsel), "n_events": len(main),
            "rejected_reasons": counts(rejected, lambda m: f"{m['source']}/{m['reject_reason']}"),
            "label_source_counts_incl_ambiguous": counts(generated, lambda r: f"{r['label']['label']}/{r['label']['source']}"),
        }
    for name, rs in rows.items():
        dump(os.path.join(out, f"{name}.jsonl"), rs)
    if os.path.isdir(renders):
        for target, (part, m) in sorted(meshes.items()):
            base = target.rsplit("_", 1)[0]
            shutil.copytree(os.path.join(part, RENDERS, "meshes", base), os.path.join(renders, "meshes", base),
                            dirs_exist_ok=True)
        with open(os.path.join(renders, "manifest.json"), "w") as f:
            json.dump({"events": sorted(os.listdir(os.path.join(renders, "events"))),
                       "meshes": {t: m for t, (_, m) in sorted(meshes.items())}}, f, indent=1)
    info.update({
        "n_events": len(main_all),
        "label_counts": counts(main_all, lambda r: f"{r['input']['event_type']}/{r['label']['label']}"),
        "label_source_counts": counts(main_all, lambda r: f"{r['input']['event_type']}/{r['label']['label']}/{r['label']['source']}"),
        "renderer": " + ".join(sorted(info["renderer"])),
        "generated_on": " + ".join(sorted(info["generated_on"])),
        "reproducibility": REPRODUCIBILITY,
        "renders": {"dir": RENDERS, "events": "every event in inputs.jsonl" if os.path.isdir(renders) else "none",
                    "resolutions": list(FP_RES), "cameras": list(FP_CAMS)},
        "control_frequency_hz": 20, "observation_steps": list(OBS_STEPS),
        "observation_times_s": [s / 20 for s in OBS_STEPS], "cameras": list(CAMS),
        "image_orientation": "PNGs rotated 180 deg (np.rot90(img,2)) to match events_v1; target_uv_* in poses.jsonl transformed (W-1-u, H-1-v)",
        "action_convention": ("7-D OSC delta [dx,dy,dz,droll,dpitch,dyaw,grip] in [-1,1], 20 Hz; grip -1 = open, +1 = close; "
                              f"position action scaled by controller (POS_SCALE={POS_SCALE} m per unit used for P-control, KP={KP})."),
        "privacy_note": "Event IDs and image paths are anonymized; ground truth is never intended as model input.",
    })
    with open(os.path.join(out, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    finish(out, info, rows["inputs"], rows["labels"])
    print("COUNTS", json.dumps(info["label_source_counts"], indent=1), flush=True)
    print(f"MERGED events={info['n_events']} -> {out}", flush=True)


def finish(out, info, inputs, labels):
    """dataset.jsonl (inputs + labels, as in events_v1), README.md, SHA256SUMS."""
    import hashlib

    by_id = {r["event_id"]: r for r in labels}
    dump(os.path.join(out, "dataset.jsonl"), [{**r, **by_id[r["event_id"]]} for r in inputs])
    count_rows = "\n".join(f"| {key.replace('/', ' | ')} | {n} |" for key, n in sorted(info["label_source_counts"].items()))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(f"""# {info['name']}

{info['n_events']} LIBERO-Object events from a scripted controller, in the events_v1 format plus ground-truth
state: grasp events (close the gripper on the object) and transport events (carry it to the basket, with slip
and drop faults). Built by `gen_events.py` (no arguments); `dataset_info.json` has the construction, counts,
thresholds and conventions.

Files:

- `inputs.jsonl`: model inputs only (events_v1 fields; `event_type` is grasp or transport).
- `labels.jsonl`: held-out labels and sources (events_v1 fields).
- `dataset.jsonl`: inputs and labels combined (as in events_v1).
- `poses.jsonl`: ground-truth target and gripper state for every step (not in events_v1).
  Contains labels and contact flags: never give it to a monitor except the oracle's pose fields.
- `ambiguous.jsonl`, `unselected.jsonl`, `rejected.jsonl`: excluded, held-back and rejected episodes.
- `images/`: the four observation frames per event, both cameras.
- `renders/`: FoundationPose inputs for every event (RGB, depth, mask, intrinsics, poses per step) and meshes.
  Optional: only pose estimators need it, and it is most of the size. To share for a VLM or image monitor,
  copy everything except `renders/`.
- `SHA256SUMS`.

Scoring, to match this repo's results:

- FAILURE is the positive class. Negatives are natural successes: label SUCCESS, source `natural`.
- Held faults are SUCCESS events with an injected source: the fault ran but the object stayed held. Leave them
  out of calibration and the false-alarm rate, and report their alarm rate separately.
- AMBIGUOUS events are not in the main files: they are in `ambiguous.jsonl`.
- Decide at 5, 10 or 20 steps after the command (0.25, 0.5, 1 s); 0.25 s is the headline cutoff.

Event ids: {info['event_id_scheme']}.

Renderer: {info['renderer']}. Generated on {info['generated_on']}; {info['reproducibility']}.

| Event type | Label | Source | Events |
|---|---|---|---|
{count_rows}
""")
    lines = []
    for root, _, files in sorted(os.walk(out)):
        for name in sorted(files):
            path = os.path.join(root, name)
            if path == os.path.join(out, "SHA256SUMS"):
                continue
            with open(path, "rb") as f:
                lines.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {os.path.relpath(path, out)}")
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sorted(lines, key=lambda ln: ln.split("  ", 1)[1])) + "\n")


# ---------------------------------------------------------------- Ray driver (default)


def ray_main():
    ap = argparse.ArgumentParser(description="Build data/events (see the module docstring). Arguments override SPEC "
                                             "for test runs.")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--event-types", default=",".join(SPEC))
    ap.add_argument("--tasks", default=None, help="comma list; replaces the SPEC tasks of every event type")
    ap.add_argument("--episodes-per-task", type=int, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-renders", action="store_true")
    args = ap.parse_args()
    import cluster

    out = os.path.abspath(args.out)
    scratch = os.path.join(os.environ["WMM_SCRATCH"], "gen_events", os.path.basename(out))
    logs = os.path.join(scratch, "logs")
    jobs, plan = {}, {"parts": {}, "spec": {}, "seed": args.seed}
    for etype in args.event_types.split(","):
        spec = {**SPEC[etype], "episodes": args.episodes_per_task or SPEC[etype]["episodes"]}
        if args.tasks:
            spec["tasks"] = [int(t) for t in args.tasks.split(",")]
        plan["spec"][etype] = spec
        for t in spec["tasks"]:
            part = os.path.join(scratch, f"{etype}_{t}")
            job = {**spec, "event_type": etype, "task": t, "seed": args.seed, "renders": not args.no_renders}
            jobs[f"{etype}_{t}"] = ["gen_events.py", "unit", part, json.dumps(job)]
            plan["parts"].setdefault(etype, []).append(part)
    t0 = time.time()
    failed = [name for name, rc in cluster.run_all(jobs, logs, cpus=CPUS, max_running=MAX_RUNNING) if rc]
    if failed:
        sys.exit(f"failed jobs {failed}; logs in {logs}")
    plan["generation_wall_s"] = time.time() - t0
    [(_, rc)] = cluster.run_all({"merge": ["gen_events.py", "merge", out, json.dumps(plan)]}, logs, cpus=CPUS)
    with open(os.path.join(logs, "merge.log")) as f:
        print(f.read()[-4000:])
    print(f"wall {time.time() - t0:.0f}s", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    if DRIVER:
        ray_main()
    elif sys.argv[1] == "unit":
        unit(sys.argv[2], json.loads(sys.argv[3]))
    else:
        merge(sys.argv[2], json.loads(sys.argv[3]))

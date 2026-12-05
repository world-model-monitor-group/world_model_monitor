"""The policy monitor's signals on one attempt, observed from the close command to an observation step.

A window is state/action rows close..obs of one episode's state log. Row j is the instant before action j executes,
and action j is the command the policy chose from observation j, so a verdict at observation step `obs` may read
rows up to and including `obs` and nothing later. The only arrays read are the policy's own outputs and the robot's
proprioception (INPUT_KEYS): never object pose, contact flags or the episode outcome.

Midterm terms (policy_monitor.raw_terms, unchanged; `combined` is built from these only):
- plan, step   SmolVLA: executed actions vs the chunk predicted at the close / at the previous decision
- entropy      OpenVLA: mean action-token entropy over the window
- motion       both: realized vs commanded end-effector displacement

Added from the 2026 literature, reported as separate rows:
- overlap       SmolVLA. Consistency of consecutive chunks on the steps both predict, divided by the commanded
                speed and smoothed over decisions, so one replan does not fire but persistent replanning does
                (after the action-chunk-consistency score of VLA-FAIL, arXiv 2606.21386; STAC is its sampled
                relative). Our form: translation dimensions, mean absolute difference over the shared horizon /
                max(mean |command| per dimension, V_MIN), EMA with ALPHA from the close, max over the window.
- entropy_peak  OpenVLA. Max over PEAK_W-step window means of the per-step token entropy, instead of the mean over
                the whole window, so a brief spike is not averaged away (after arXiv 2603.18342).

Proprioceptive floor, not a policy signal (`proprio.gripper`):
- gripper       finger opening at the observation step, oracle.observed's definition (q0 - q1); scored in
                calibrate.py as |opening - median opening of calibration successes|, the pose monitor's robot term.

ALPHA, V_MIN and PEAK_W are fixed here and are not tuned on any outcome.
"""

import numpy as np

import policy_monitor as pm

ALPHA = 0.9  # EMA weight on the past in `overlap`
V_MIN = 0.05  # floor on the mean |command| per dimension (normalized action units) in `overlap`
PEAK_W = 5  # steps (0.25 s at 20 Hz) per window in `entropy_peak`
BASE = ("plan", "step", "entropy", "motion")  # the midterm's terms; `combined` = max of these / tau
EXTRA = ("overlap", "entropy_peak")
INPUT_KEYS = ("action", "chunk", "entropy", "eef_pos", "gripper_qpos")
# terms that read the action/chunk/entropy at the observation step: the policy's own forward pass must finish first
NEEDS_POLICY_STEP = frozenset({"plan", "step", "entropy", "overlap", "entropy_peak", "combined"})


def window(states, close, obs):
    """Rows close..obs of one episode's arrays (the action row at obs is missing only at the episode end)."""
    if not 0 <= close <= obs:
        raise ValueError(f"invalid window: close={close}, obs={obs}")
    sl = slice(close, obs + 1)
    return {"action": np.asarray(states["action"][sl], float), "chunk": np.asarray(states["chunk"][sl], float),
            "entropy": np.asarray(states["entropy"][sl], float), "eef": np.asarray(states["eef_pos"][sl], float),
            "grip": np.asarray(states["gripper_qpos"][sl], float)}


def overlap(w):
    """Smoothed, speed-normalized disagreement of consecutive chunks; None if the policy predicts no chunk."""
    ch = w["chunk"][:, :, :3]
    if ch.shape[1] < 3:
        return None
    ema, best = None, 0.0
    for i in range(1, len(ch)):
        prev, cur = ch[i - 1, 1:], ch[i, :-1]  # both predict the same future steps
        speed = np.maximum(np.abs(cur).mean(axis=0), V_MIN)
        raw = float((np.abs(cur - prev).mean(axis=0) / speed).mean())
        ema = raw if ema is None else ALPHA * ema + (1 - ALPHA) * raw
        best = max(best, ema)
    return best


def entropy_peak(w):
    """Max PEAK_W-step window mean of the per-step token entropy; None if the policy has no token distribution."""
    e = w["entropy"]
    if not len(e) or np.isnan(e[0, 0]):
        return None
    per_step = np.nanmean(e, axis=1)
    if len(per_step) <= PEAK_W:
        return float(per_step.mean())
    c = np.r_[0.0, np.cumsum(per_step)]
    return float(((c[PEAK_W:] - c[:-PEAK_W]) / PEAK_W).max())


def opening(w):
    """Finger opening at the observation step (m)."""
    q = w["grip"][-1]
    return float(q[0] - q[1])


def length(w):
    """Steps from the close to the observation step."""
    return len(w["eef"]) - 1


def raw(w, gain):
    """{term: score} for the terms this window's policy provides; higher = less like a grasp that worked."""
    out = pm.raw_terms(w, length(w), gain)
    for name, value in (("overlap", overlap(w)), ("entropy_peak", entropy_peak(w))):
        if value is not None:
            out[name] = value
    return out

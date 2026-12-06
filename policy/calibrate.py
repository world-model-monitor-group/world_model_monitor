"""Thresholds for the policy monitor on a shared attempt set, with calibration episodes kept apart from scored ones.

Thresholds are conformal (oracle.conformal, 95 %) on SUCCESS attempts of the same policy at the same cutoff, as in
policy_monitor.py. What changes is the split:

- cross   K-fold over (task, trial) groups. Trial i of task t starts from the same initial state in every setting,
          so a group holds every episode of that scene; an attempt is scored with thresholds fitted on other
          groups only. Every attempt gets a verdict. (policy_monitor.py split by attempt id, which let two attempts
          of one episode fall on both sides.)
- normal  fitted on the policy's Normal-setting successes, applied to the other settings; Normal attempts are
          UNAVAILABLE. A transfer test: calibrate on clean rollouts, deploy under camera staleness.

Within a calibration pool the per-term thresholds, the motion gain and the reference finger opening come from one
crc32 half of the attempts and the combined threshold from the other (policy_monitor.fit's convention). A pool with
fewer than MIN_SUCCESS successes, or an empty half, gives no threshold and the verdict is UNAVAILABLE.

Labels are whatever the shared dataset's labels.jsonl says; only calibration attempts' labels are read here.
"""

import zlib

import numpy as np

import policy_monitor as pm
from oracle import conformal

from . import signals

FOLDS = 5
MIN_SUCCESS = pm.MIN_SUCCESS
SPLIT = {"cross": "K-fold over (task, trial) groups, per policy and cutoff: an attempt is scored with thresholds fitted "
                  "on SUCCESS attempts of other groups only; a group holds every setting's episode of one initial state.",
         "normal": "Per policy and cutoff, fitted on Normal-setting SUCCESS attempts and applied to the other settings; "
                   "Normal attempts are UNAVAILABLE."}
TERMS = (*signals.BASE, "combined", *signals.EXTRA, "gripper")


def parts(event_id):
    """(policy, setting, group) of `<policy>__<setting>__t<task>__r<trial>__j<step>`; group = task and trial."""
    policy, setting, task, trial, _ = event_id.split("__")
    return policy, setting, f"{task}__{trial}"


def assign_folds(event_ids, k=FOLDS):
    """{group: fold}, balanced and independent of the order of the ids."""
    groups = sorted({parts(i)[2] for i in event_ids}, key=lambda g: (zlib.crc32(g.encode()), g))
    k = max(1, min(k, len(groups)))
    return {g: n % k for n, g in enumerate(groups)}


def fit_gain(windows):
    """Least-squares g with realized ~ g * commanded end-effector displacement (1 if nothing was commanded)."""
    if not windows:
        return 1.0
    c = np.stack([pm.commanded(w, signals.length(w)) for w in windows])
    r = np.stack([pm.realized(w, signals.length(w)) for w in windows])
    cc = float((c * c).sum())
    return float((r * c).sum() / cc) if cc > 0 else 1.0


def combined(s, tau):
    """The midterm's combined score: max over the policy's midterm terms of term / threshold."""
    return max(s[t] / max(tau[t], 1e-9) for t in signals.BASE if t in s)


def fit(windows, calib):
    """(model, info) from calibration attempts, or (None, info) if the pool is too small. windows = {id: window}."""
    half = {i: (zlib.crc32(i.encode()) >> 1) % 2 for i in calib}
    a, b = [i for i in calib if half[i] == 0], [i for i in calib if half[i] == 1]
    info = {"n_success": len(calib), "n_terms_half": len(a), "n_combined_half": len(b)}
    if len(calib) < MIN_SUCCESS or not a or not b:
        return None, dict(info, fitted=False)
    gain = fit_gain([windows[i] for i in a])
    raw = {i: signals.raw(windows[i], gain) for i in calib}
    w_ref = float(np.median([signals.opening(windows[i]) for i in a]))
    tau = {}
    for t in raw[a[0]]:
        tau[t], rank, n = conformal([raw[i][t] for i in a])
        info[t] = {"tau": float(tau[t]), "n": n, "rank": rank, "capped_at_max": rank > n}
    tau["gripper"], rank, n = conformal([abs(signals.opening(windows[i]) - w_ref) for i in a])
    info["gripper"] = {"tau": float(tau["gripper"]), "n": n, "rank": rank, "capped_at_max": rank > n}
    tau["combined"], rank, n = conformal([combined(raw[i], tau) for i in b])
    info["combined"] = {"tau": float(tau["combined"]), "n": n, "rank": rank, "capped_at_max": rank > n}
    return {"gain": gain, "w_ref": w_ref, "tau": tau}, dict(info, fitted=True, gain=gain, opening_ref_m=w_ref)


def score(w, model):
    """{term: (score, threshold, alarm)} for one window under a fitted model."""
    s = signals.raw(w, model["gain"])
    s["combined"] = combined(s, model["tau"])
    s["gripper"] = abs(signals.opening(w) - model["w_ref"])
    return {t: (float(v), float(model["tau"][t]), bool(v > model["tau"][t])) for t, v in s.items()}


def run(windows, labels, mode="cross", folds=FOLDS):
    """(records, info). windows = {(event_id, cutoff): window}; labels = {event_id: "SUCCESS" | "FAILURE"}.

    One record per (event, cutoff, term): score, threshold and alarm, or alarm None with a reason when the policy
    does not provide the term or no threshold could be fitted."""
    if mode not in ("cross", "normal"):
        raise ValueError(f"unknown calibration mode {mode!r}")
    fold_of = assign_folds({i for i, _ in windows}, folds)
    n_folds = max(fold_of.values(), default=0) + 1
    info = {"mode": mode, "folds": {g: f for g, f in sorted(fold_of.items())} if mode == "cross" else None, "fits": {}}
    records = []

    def emit(i, k, scores, reason):
        for t in TERMS:
            if scores is not None and t in scores:
                s, tau, alarm = scores[t]
                records.append({"event_id": i, "cutoff_steps": k, "term": t, "score": s, "threshold": tau,
                                "alarm": alarm, "reason": ""})
            else:
                records.append({"event_id": i, "cutoff_steps": k, "term": t, "score": None, "threshold": None,
                                "alarm": None, "reason": reason if scores is None else "term not provided by this policy"})

    for policy in sorted({parts(i)[0] for i, _ in windows}):
        for k in sorted({k for i, k in windows if parts(i)[0] == policy}):
            at = {i: w for (i, kk), w in windows.items() if kk == k and parts(i)[0] == policy}
            success = [i for i in at if labels[i] == "SUCCESS"]
            if mode == "cross":
                plans = [(f"fold={f}", [i for i in success if fold_of[parts(i)[2]] != f],
                          [i for i in at if fold_of[parts(i)[2]] == f]) for f in range(n_folds)]
            else:
                normal = [i for i in at if parts(i)[1] == "Normal"]
                plans = [("normal", [i for i in success if parts(i)[1] == "Normal"], [i for i in at if i not in set(normal)])]
                for i in normal:
                    emit(i, k, None, "calibration setting, not scored")
            for name, calib, targets in plans:
                model, fit_info = fit(at, sorted(calib))
                info["fits"][f"policy={policy},k={k},{name}"] = dict(
                    fit_info, calibration_groups=sorted({parts(i)[2] for i in calib}),
                    scored_groups=sorted({parts(i)[2] for i in targets}))
                for i in targets:
                    emit(i, k, score(at[i], model) if model else None,
                         f"fewer than {MIN_SUCCESS} calibration successes or an empty half")
    return records, info

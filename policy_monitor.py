"""Policy-based monitor: the policy's own predictions as the action-effect signal, on the VLAs' grasp attempts.

No pose, no second model. The monitor reads only what the frozen policy already computes and the robot's own
state: at every decision SmolVLA predicts a 50-step action chunk and executes its first action (libero_baseline
logs the whole chunk); OpenVLA emits 7 action tokens whose distributions give its uncertainty (logged as entropy).
A policy whose later actions depart from its earlier plan, or whose action distribution spreads out, is a policy
whose observations stopped matching what it expected.

Attempts and labels are oracle_rollouts.py's: the same 20-step windows (state rows j..j+20, j = the step whose
action closes the gripper) from the same libero_baseline run, labelled by oracle_rollouts.contact_label, so every event id
here scores the same physical attempt as oracle_rollouts' `thresholds=cross-fitted` rows. Terms at cutoff k:
- plan     max_{i=1..k} || a_{j+i} - chunk_j[i] ||       actions executed after the close vs the chunk predicted at
                                                        the close (SmolVLA; chunk_size > 1)
- step     max_{i=1..k} || a_{j+i} - chunk_{j+i-1}[1] || one-step-ahead version: each action vs the previous
                                                        decision's prediction of it (SmolVLA)
- entropy  mean_{i=0..k} mean_d H(a_{j+i}[d])           OpenVLA's action-token entropy over the window (nats)
- motion   || (eef_{j+k} - eef_j) - g * POS_SCALE * sum_{i<k} a_{j+i}[:3] ||  realized vs commanded end-effector
                                                        displacement (both policies; g fitted on calibration)
- combined max over the policy's terms of term / tau_term
a_{j+k} is the action the policy chose from the observation at cutoff k, so decision-ready time for plan, step and
entropy adds the policy's own per-step inference time (it is spent anyway; the monitor adds no model).

Scores are not comparable across policies, so thresholds are fitted per policy on its SUCCESS attempts (conformal,
oracle.conformal): `thresholds=cross-fitted` = oracle.py's 2-fold cross-fitting pooled over settings;
`thresholds=normal` = fitted on the policy's Normal-setting successes and applied to the camera-staleness settings
(a transfer test: deployment-time calibration on clean rollouts). Intervals resample episodes (oracle_rollouts).

    uv run --no-sync --project third_party/ray-env python policy_monitor.py [--libero RUN] [--out DIR]

Needs a libero_baseline run with chunk logging (the default; `--no-chunk-log` disables it). Runs go to
<out>/outputs/policy_monitor/<run_id>/, tables and CSV to <out>/results/. Subcommands: (default) driver;
`unit <run_dir> <part>` (part: cross_fitted, normal, episodes); `report <run_dir>`.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from libero_baseline import CONDITION_ORDER, POLICIES, read_episodes
from oracle import (CONTROL_HZ, CUTOFFS, FOLDS, HEADLINE_CUTOFF, LABELS, THRESHOLD_PCT, WINDOW, balanced_split,
                    conformal, launch, open_run, tables)
from oracle_rollouts import LIBERO_ROOT, episode, groups_of, label_attempts, newest_complete, row, with_episode_ci
from results import REPO, Run, wilson_ci

NAME = "policy_monitor"
POS_SCALE = 0.05  # m of end-effector goal offset per unit action (LIBERO OSC_POSE output_max; gen_events.POS_SCALE)
TERMS = ("plan", "step", "entropy", "motion", "combined")  # subjects policy.<term>; a policy has the ones it supports
MIN_SUCCESS = 8  # fewer SUCCESS attempts than this in a calibration pool: that condition is not scored for the policy
CROSS, NORMAL = "thresholds=cross-fitted", "thresholds=normal"
RATES = ["auroc", "failure_recall", "false_alarm_rate", "accuracy", "failure_precision", "f1"]
CELL_ORDER = [f"cell={p}/{'Normal' if c == 'normal' else c}" for p in POLICIES for c in CONDITION_ORDER]
LABELS.update({CROSS: "Cross-fitted", NORMAL: "Normal-calibrated", "policy.plan": "Policy, plan", "policy.step": "Policy, step",
               "policy.entropy": "Policy, entropy", "policy.motion": "Policy, motion", "policy.combined": "Policy, combined",
               "policy=smolvla": "SmolVLA", "policy=openvla": "OpenVLA", "approach=off_target": "off target",
               "approach=on_target": "on target", "episode_recall": "Episode recall", "coverage": "Coverage",
               "false_alarm_episode_rate": "False-alarm episode rate", "decision_ready_s": "Decision-ready (s)",
               "accuracy": "Accuracy", "failure_precision": "Failure precision", "f1": "F1",
               "any_alarm_far_k5": "Any-alarm false-alarm rate, $\\le$0.25\\,s",
               "any_alarm_far": "Any-alarm false-alarm rate, $\\le$1\\,s"})

TABLES = [
    {"name": "detection", "query": f"group.str.startswith('policy=') and subject_type == 'monitor' and metric in "
                                   f"{RATES + ['decision_ready_s']}",
     "index": ["group", "condition", "subject", "cutoff_steps"], "columns": ["metric"],
     "caption": "Policy-based monitor on the VLAs' grasp attempts (FAILURE positive; false alarms on SUCCESS attempts; "
                "thresholds per policy; 95\\% episode-bootstrap intervals in the CSV). Decision-ready time for plan, "
                "step and entropy includes the policy's own per-step inference time."},
    {"name": "any_alarm", "query": "group.str.startswith('policy=') and metric in ['any_alarm_far_k5', 'any_alarm_far']",
     "index": ["group", "condition", "subject"], "columns": ["metric"],
     "caption": "Sequential rule: SUCCESS attempts with a per-step alarm at any step up to 0.25\\,s and up to 1\\,s; "
                "the per-cutoff conformal bound does not cover this rule."},
    {"name": "by_setting", "query": f"group.str.startswith('cell=') and cutoff_steps == '{HEADLINE_CUTOFF}' and "
                                    "metric in ['auroc', 'failure_recall', 'false_alarm_rate']",
     "index": ["condition", "group", "subject"], "order": CELL_ORDER, "columns": ["metric"],
     "caption": "Policy-based monitor at 0.25\\,s by policy and setting. Normal-calibrated rows apply thresholds "
                "fitted on the policy's Normal successes to its camera-staleness settings."},
    {"name": "coverage", "query": f"(subject == 'episodes' and metric == 'coverage') or (subject == 'policy.combined' and "
                                  f"cutoff_steps == '{HEADLINE_CUTOFF}' and metric in ['episode_recall', "
                                  "'false_alarm_episode_rate'])",
     "index": ["group", "condition"], "columns": ["metric"],
     "caption": "Episode level, combined score at 0.25\\,s: coverage = failed episodes with a scored grasp attempt; "
                "episode recall = failed episodes with an alarm on a scored attempt."},
]


# ---- the policy's window: actions, chunks, uncertainty, end-effector


def windows_of(path, ep):
    """{event id: observed window} for the attempts oracle_rollouts.episode found in this states file."""
    import numpy as np

    d = np.load(path)
    if "chunk" not in d:
        sys.exit(f"{path.name} has no chunk log: rerun libero_baseline.py without --no-chunk-log")
    out = {}
    for w in ep["windows"]:
        j = int(w["event_id"].rsplit("__j", 1)[1])
        sl = slice(j, j + WINDOW + 1)  # action rows j..j+WINDOW (the last may be missing at the episode end)
        out[w["event_id"]] = {"action": d["action"][sl].astype(float), "chunk": d["chunk"][sl].astype(float),
                              "entropy": d["entropy"][sl].astype(float), "eef": d["eef_pos"][sl].astype(float)}
    return out


def supported(w):
    """The terms this window's policy provides (plus combined)."""
    terms = ["motion"]
    if w["chunk"].shape[1] > 1:
        terms = ["plan", "step"] + terms
    if not math.isnan(float(w["entropy"][0, 0])):
        terms = ["entropy"] + terms
    return terms


def commanded(w, k):
    """Commanded end-effector displacement over window steps 1..k (m): the actions executed at those steps."""
    return POS_SCALE * w["action"][:k, :3].sum(axis=0)


def realized(w, k):
    return w["eef"][k] - w["eef"][0]


def raw_terms(w, k, gain):
    """{term: score} at cutoff k (no thresholds); gain = the motion term's fitted g."""
    import numpy as np

    a, ch = w["action"], w["chunk"]
    n = min(k, len(a) - 1)  # actions a_{j+1..j+n} exist (a_{j+k} is missing only when the episode ended at step k)
    out = {}
    if ch.shape[1] > 1:
        horizon = min(n, ch.shape[1] - 1)
        out["plan"] = max((float(np.linalg.norm(a[i] - ch[0, i])) for i in range(1, horizon + 1)), default=0.0)
        out["step"] = max((float(np.linalg.norm(a[i] - ch[i - 1, 1])) for i in range(1, n + 1)), default=0.0)
    if not math.isnan(float(w["entropy"][0, 0])):
        out["entropy"] = float(np.nanmean(w["entropy"][: k + 1]))
    out["motion"] = float(np.linalg.norm(realized(w, k) - gain * commanded(w, k)))
    return out


def fit_gain(obs, ids, k):
    """Least-squares g with realized ~ g * commanded over the calibration events at cutoff k (1 if no motion)."""
    import numpy as np

    c = np.stack([commanded(obs[i], k) for i in ids]) if ids else np.zeros((0, 3))
    r = np.stack([realized(obs[i], k) for i in ids]) if ids else np.zeros((0, 3))
    cc = float((c * c).sum())
    return float((r * c).sum() / cc) if cc > 0 else 1.0


def combined(s, tau):
    # Combine the policy's own prediction signals (plan/step/entropy); motion is reported separately as an ablation
    # because unnormalized controller tracking error is larger when lifting an object than when missing in free air.
    keys = [t for t in s if t != "motion"] or list(s)
    return max(s[t] / max(tau[t], 1e-9) for t in keys)


def fit(obs, calib, k, half=None, groups=None):
    """(gain, tau, info) from calibration events: single-term thresholds and motion gain use all of `calib`;
    tau["combined"] uses a balanced 50/50 split (keeping `groups` intact unless `half` is supplied)."""
    gain = fit_gain(obs, calib, k)
    raw = {i: raw_terms(obs[i], k, gain) for i in calib}
    names = supported(obs[calib[0]])
    tau, info = {}, {"gain": gain}
    for t in names:
        tau[t], rank, n = conformal([raw[i][t] for i in calib])
        info[t] = {"n": n, "rank": rank, "capped_at_max": rank > n}
    comb_keys = [t for t in names if t != "motion"] or list(names)
    if len(comb_keys) == 1:
        # Single-term policy (e.g. OpenVLA entropy): combined is that term, so no second-stage split is needed.
        t0 = comb_keys[0]
        tau["_scale"] = {t0: tau[t0]}
        tau["combined"] = 1.0
        info["combined"] = dict(info[t0], n_scale=len(calib))
    else:
        half = half if half is not None else balanced_split(calib, groups=groups, n_folds=2)
        terms_ids = [i for i in calib if half[i] == 0]
        comb_ids = [i for i in calib if half[i] == 1]
        if not terms_ids or not comb_ids:
            terms_ids, comb_ids = list(calib), list(calib)
        scale = {t: conformal([raw[i][t] for i in terms_ids])[0] for t in names}
        tau["_scale"] = scale
        tau["combined"], rank, n = conformal([combined(raw[i], scale) for i in comb_ids])
        info["combined"] = {"n": n, "rank": rank, "capped_at_max": rank > n, "n_scale": len(terms_ids)}
    return gain, tau, info


def scored(i, k, s, tau, label):
    scale = tau.get("_scale", tau)
    s = dict(s, combined=combined(s, scale))
    return [{"event_id": i, "cutoff_steps": k, "term": t, "score": s[t], "threshold": float(tau[t]), "alarm": s[t] > tau[t],
             "label": label["label"], "source": label["source"]} for t in s]


def is_success(label):
    return label["label"] == "SUCCESS"


def score_cross_fitted(obs, labels, steps, fold=None, half=None, groups=None):
    """oracle.score_steps for these terms: FOLDS-fold episode-grouped cross-fitting on SUCCESS attempts, within one policy.

    All folds must meet MIN_SUCCESS; partial single-fold scoring is never emitted.
    """
    ids = list(obs)
    fold = fold if fold is not None else balanced_split(
        ids, groups=groups, n_folds=FOLDS, positive=lambda i: is_success(labels[i]))
    calibs = [[i for i in ids if fold[i] != f and is_success(labels[i])] for f in range(FOLDS)]
    if any(len(c) < MIN_SUCCESS for c in calibs):
        return [], {}
    records, info = [], {}
    for k in steps:
        for f in range(FOLDS):
            gain, tau, info[f"k={k},fold={f}"] = fit(obs, calibs[f], k, half, groups=groups)
            for i in ids:
                if fold[i] == f:
                    records += scored(i, k, raw_terms(obs[i], k, gain), tau, labels[i])
    return records, info


def score_transfer(obs, labels, calib, targets, steps, groups=None):
    """Thresholds fitted once on `calib` (Normal successes), applied to `targets`."""
    records, info = [], {}
    if len(calib) < MIN_SUCCESS:
        return records, info
    for k in steps:
        gain, tau, info[f"k={k}"] = fit(obs, calib, k, groups=groups)
        for i in targets:
            records += scored(i, k, raw_terms(obs[i], k, gain), tau, labels[i])
    return records, info


# ---- metrics (oracle_rollouts' layout; subjects policy.<term>)


def policy_latency(libero_dir):
    """{policy: mean policy inference seconds per step} over the run's valid episodes."""
    per = {}
    for e in read_episodes(Path(libero_dir)).values():
        if e.get("steps"):
            per.setdefault(e["policy"], []).append(e["policy_s"] / e["steps"])
    return {p: sum(v) / len(v) for p, v in per.items()}


def by_group(records, ep_of, off):
    out = {}
    for r in records:
        for g in groups_of(ep_of[r["event_id"]], off[r["event_id"]]):
            out.setdefault(g, []).append(r)
    return out


def detection_rows(run, condition, records, ep_of, off, inference_s, latency):
    rows = []
    for group, rs in by_group(records, ep_of, off).items():
        for term in TERMS:
            for k in CUTOFFS:
                sel = [r for r in rs if r["term"] == term and r["cutoff_steps"] == k]
                if not sel:
                    continue
                for metric, value, n, ci in with_episode_ci(sel, ep_of):
                    rows.append(row(run, condition, f"policy.{term}", group, metric, value, n, k, ci))
                if group.startswith("policy="):
                    extra = 0.0 if term == "motion" else latency.get(group.split("=", 1)[1], 0.0)
                    rows.append(row(run, condition, f"policy.{term}", group, "decision_ready_s",
                                    k / CONTROL_HZ + inference_s + extra, len(sel), k))
    return rows


def any_alarm_rows(run, condition, step_records, labels, ep_of, off):
    """SUCCESS attempts with a per-step alarm at any k <= HEADLINE_CUTOFF / WINDOW, with episode-bootstrap intervals."""
    first = {}
    for r in sorted(step_records, key=lambda r: r["cutoff_steps"]):
        if r["alarm"]:
            first.setdefault((r["term"], r["event_id"]), r["cutoff_steps"])
    seen = {(r["term"], r["event_id"]) for r in step_records}
    rows = []
    for term in TERMS:
        success = [i for i, lab in labels.items() if is_success(lab) and (term, i) in seen]
        for metric, last in (("any_alarm_far_k5", HEADLINE_CUTOFF), ("any_alarm_far", WINDOW)):
            recs = [{"event_id": i, "score": 0.0, "label": "SUCCESS", "alarm": first.get((term, i), WINDOW + 1) <= last}
                    for i in success]
            for group, rs in by_group(recs, ep_of, off).items():
                for m, value, n, ci in with_episode_ci(rs, ep_of):
                    if m == "false_alarm_rate":
                        rows.append(row(run, condition, f"policy.{term}", group, metric, value, n, None, ci))
    return rows


def episode_alarm_rows(run, condition, episodes, records, ep_of):
    """Per term x cutoff: failed episodes with an alarm on a scored attempt, successful episodes with an alarm."""
    alarmed, scored_eps = {}, {}
    for r in records:
        scored_eps.setdefault((r["term"], r["cutoff_steps"]), set()).add(ep_of[r["event_id"]]["episode"])
        if r["alarm"]:
            alarmed.setdefault((r["term"], r["cutoff_steps"]), set()).add(ep_of[r["event_id"]]["episode"])
    rows = []
    cells = {}
    for ep in episodes:
        for g in groups_of(ep):
            cells.setdefault(g, []).append(ep)
    for group, eps in cells.items():
        for term in TERMS:
            for k in CUTOFFS:
                if not any(ep["episode"] in scored_eps.get((term, k), set()) for ep in eps):
                    continue
                hit = alarmed.get((term, k), set())
                for metric, pool in (("episode_recall", [ep for ep in eps if not ep["success"]]),
                                     ("false_alarm_episode_rate", [ep for ep in eps if ep["success"]])):
                    if pool:
                        h = sum(ep["episode"] in hit for ep in pool)
                        rows.append(row(run, condition, f"policy.{term}", group, metric, h / len(pool), len(pool), k,
                                        wilson_ci(h, len(pool))))
    return rows


def episode_rows(run, episodes, labels, ep_of, off, obs):
    """Attempt counts, coverage and the terms each policy supports, per group."""
    rows = []
    scored_eps = {ep_of[i]["episode"] for i in labels}
    cells = {}
    for ep in episodes:
        for g in groups_of(ep):
            cells.setdefault(g, []).append(ep)
    for group, eps in cells.items():
        names = {ep["episode"] for ep in eps}
        ids = [i for i in labels if ep_of[i]["episode"] in names]
        failed = [ep for ep in eps if not ep["success"]]
        covered = sum(ep["episode"] in scored_eps for ep in failed)
        counts = {"n_episodes": len(eps), "n_failed_episodes": len(failed), "n_failed_with_attempt": covered,
                  "n_attempts": sum(ep["n_attempts"] for ep in eps), "n_scored": len(ids),
                  "n_success": sum(is_success(labels[i]) for i in ids),
                  "n_failure": sum(labels[i]["label"] == "FAILURE" for i in ids), "n_off_target": sum(off[i] for i in ids)}
        rows += [row(run, "normal", "attempts", group, m, v, v, subject_type="dataset") for m, v in counts.items()]
        if failed:
            rows.append(row(run, "normal", "episodes", group, "coverage", covered / len(failed), len(failed),
                            ci=wilson_ci(covered, len(failed)), subject_type="dataset"))
        if group.startswith("policy=") and ids:
            for t in supported(obs[ids[0]]):
                rows.append(row(run, "normal", f"policy.{t}", group, "supported", 1.0, len(ids), subject_type="dataset"))
    return rows


# ---- Ray units


def load_attempts(run):
    """(episodes, events, labels, ep_of, off, obs) from the libero_baseline run's state logs."""
    paths = sorted((Path(run.record["config"]["libero_run"]) / "states").glob("*.npz"))
    episodes = [episode(p) for p in paths]
    events, labels, ep_of, off = label_attempts(episodes)
    obs = {}
    for p, ep in zip(paths, episodes):
        obs.update({i: w for i, w in windows_of(p, ep).items() if i in labels})
    return episodes, events, labels, ep_of, off, obs


def unit(run_dir, part):
    run, _ = open_run(run_dir)
    episodes, events, labels, ep_of, off, obs = load_attempts(run)
    out = {"metrics": [], "event_scores": [], "calibration": {}}
    if part == "episodes":
        out["metrics"] = episode_rows(run, episodes, labels, ep_of, off, obs)
    else:
        condition = CROSS if part == "cross_fitted" else NORMAL
        latency = policy_latency(run.record["config"]["libero_run"])
        records, step_records, n_scored, t0 = [], [], 0, time.perf_counter()
        for policy in POLICIES:
            ids = [i for i in obs if ep_of[i]["policy"] == policy]
            if not ids:
                continue
            pobs = {i: obs[i] for i in ids}
            ep_groups = {i: ep_of[i]["episode"] for i in ids}
            if part == "cross_fitted":
                recs, info = score_cross_fitted(pobs, labels, CUTOFFS, groups=ep_groups)
                steps = score_cross_fitted(pobs, labels, range(1, WINDOW + 1), groups=ep_groups)[0]
            else:
                normal = [i for i in ids if ep_of[i]["cell"].endswith("/Normal")]
                calib = [i for i in normal if is_success(labels[i])]
                targets = [i for i in ids if i not in set(normal)]
                recs, info = score_transfer(pobs, labels, calib, targets, CUTOFFS, groups=ep_groups)
                steps = score_transfer(pobs, labels, calib, targets, range(1, WINDOW + 1), groups=ep_groups)[0]
            out["calibration"][policy] = info
            records += recs
            step_records += steps
            n_scored += len({r["event_id"] for r in recs})
        inference_s = (time.perf_counter() - t0) / max(1, n_scored * (len(CUTOFFS) + WINDOW))
        out["metrics"] += detection_rows(run, condition, records, ep_of, off, inference_s, latency)
        out["metrics"] += any_alarm_rows(run, condition, step_records, labels, ep_of, off)
        out["metrics"] += episode_alarm_rows(run, condition, episodes, records, ep_of)
        out["event_scores"] = [{**r, "score": float(r["score"]), "alarm": bool(r["alarm"]), "monitor": f"policy.{r['term']}",
                                "dataset": run.record["config"]["libero_run_id"], "condition": condition,
                                "inference_s": inference_s} for r in records]
        out["inference_s"], out["policy_latency_s"] = inference_s, latency
    (run_dir / "units").mkdir(exist_ok=True)
    (run_dir / "units" / f"{part}.json").write_text(json.dumps(out))


def report(run_dir):
    run, _ = open_run(run_dir)
    parts = {p: json.loads((run_dir / "units" / f"{p}.json").read_text()) for p in ("cross_fitted", "normal", "episodes")}
    run.record["config"]["calibration"] = {p: parts[p]["calibration"] for p in ("cross_fitted", "normal")}
    run.record["config"]["policy_latency_s"] = parts["cross_fitted"].get("policy_latency_s", {})
    run.write_units("event_scores", parts["cross_fitted"]["event_scores"] + parts["normal"]["event_scores"])
    for part in parts.values():
        for m in part["metrics"]:
            run.add_metric(**m)
            if m["group"].startswith("cell="):
                LABELS[m["group"]] = m["group"].split("=", 1)[1].replace("_", "\\_")
    run.finish()
    for m in parts["episodes"]["metrics"]:
        if m["subject"] in ("attempts", "episodes") or m["metric"] == "supported":
            print(f"{m['group']:<34} {m['subject']:<16} {m['metric']:<22} {m['value']}")
    for part in ("cross_fitted", "normal"):
        for m in parts[part]["metrics"]:
            if m["group"].startswith("policy=") and m["cutoff_steps"] == HEADLINE_CUTOFF:
                ci = "" if m["ci"][0] is None else f"[{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"
                print(f"{m['condition']:<26} {m['group']:<16} {m['subject']:<16} {m['metric']:<24} {m['value']:.4f} {ci} "
                      f"n={m['n']}")
    print(f"tables -> {tables(run, TABLES)}\nwrote {run.dir}")


def main():
    if sys.argv[1:2] == ["unit"]:
        return unit(Path(sys.argv[2]), sys.argv[3])
    if sys.argv[1:2] == ["report"]:
        return report(Path(sys.argv[2]))
    ap = argparse.ArgumentParser(description="policy_monitor.py: see the module docstring")
    ap.add_argument("--libero", type=Path, default=None, help="libero_baseline run dir (default: newest complete)")
    ap.add_argument("--out", type=Path, default=REPO, help="runs go to OUT/outputs/, tables to OUT/results/")
    args = ap.parse_args()
    libero = (args.libero or newest_complete(LIBERO_ROOT)).resolve()
    record = json.loads((libero / "run.json").read_text())
    if not record["config"].get("chunk_log", False):
        sys.exit(f"{libero} was run without chunk logging; rerun libero_baseline.py (default logs chunks)")
    libero_ref = {"name": record["run_id"], "path": str(libero), "manifest": "run.json",
                  "manifest_sha256": hashlib.sha256((libero / "run.json").read_bytes()).hexdigest(),
                  "status": record["status"]}
    run = Run.start(NAME, record["tag"], datasets=[libero_ref], out_root=args.out.resolve() / "outputs",
                    config={"libero_run": str(libero), "libero_run_id": record["run_id"], "cutoffs": CUTOFFS,
                            "window": WINDOW, "pos_scale_m": POS_SCALE, "threshold_pct": THRESHOLD_PCT, "folds": FOLDS,
                            "min_success": MIN_SUCCESS,
                            "attempt": "oracle_rollouts.episode: identical windows and event ids to oracle_rollouts",
                            "label": "oracle_rollouts.contact_label: both finger pads on obj_of_interest[0] 1 s after the close",
                            "terms": {"plan": "max_{i<=k} ||a_{j+i} - chunk_j[i]|| (SmolVLA)",
                                      "step": "max_{i<=k} ||a_{j+i} - chunk_{j+i-1}[1]|| (SmolVLA)",
                                      "entropy": "mean over steps 0..k and the 7 action tokens of OpenVLA's token entropy",
                                      "motion": "||realized eef displacement - g * POS_SCALE * sum of commanded deltas||",
                                      "combined": "max over the policy's terms of term / tau"},
                            CROSS: f"per policy, {FOLDS}-fold cross-fitting (crc32 of the event id) on SUCCESS attempts "
                                   "pooled over settings; tau per term and the motion gain on one crc32 half, "
                                   "tau_combined on the other",
                            NORMAL: "per policy, fitted on all Normal-setting SUCCESS attempts, applied to the "
                                    "camera-staleness settings only",
                            "decision_ready": "cutoff / 20 Hz + scoring time; plan, step and entropy also add the "
                                              "policy's mean per-step inference time from the libero_baseline run"},
                    protocol=("The monitor reads only the policy's own outputs (full action chunks, action-token "
                              "entropy) and robot proprioception; no object pose, no second model. Attempts, labels "
                              "and event ids are oracle_rollouts.py's, so the two are paired attempt by attempt. "
                              "Thresholds are conformal on SUCCESS attempts of the same policy: cross-fitted rows are "
                              "not held out across settings; Normal-calibrated rows are a transfer test to the "
                              "camera-staleness settings. Attempts are not independent within an episode, so "
                              "intervals resample episodes."))
    launch(run, "policy_monitor.py", [["cross_fitted"], ["normal"], ["episodes"]])


if __name__ == "__main__":
    main()

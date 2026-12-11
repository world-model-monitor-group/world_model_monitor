"""Oracle monitor on an event dataset: did the command have its expected effect?

Two terms, from ground-truth state:
- robot term R_k: finger opening at step k vs the median opening of calibration successes. Comes from
  proprioception, so it is exact on a real robot too and is never degraded.
- object term O_k: || (p_obj(k) - p_obj(0)) - (p_eef(k) - p_eef(0)) ||, i.e. how far the object
  failed to move with the gripper. This is the term pose estimation feeds (see oracle_degraded.py).
Combined C_k = max(O_k / tau_O, R_k / tau_R).

The monitor sees only target_pos, eef_pos and gripper_qpos per step. FAILURE is the positive class.
Thresholds are conformal: each tau is the ceil(THRESHOLD_PCT/100 * (n+1))-th smallest score of n calibration
events, the NATURAL SUCCESS events of the other fold (FOLDS-fold cross-fitting by crc32 of the event id).
tau_O, tau_R (and the median opening) come from one half of those events and tau_C from the other half
(crc32 split), so the combined threshold is not fitted on the events that set its scale. Injected faults that
did not lose the object ("held faults") are reported as their own group (alarm rate); they are neither
calibration events nor counted in the false-alarm rate, which is over natural successes only. AMBIGUOUS
events are not scored; two extra rows score them as FAILURE and as SUCCESS.

    uv run --no-sync --project third_party/ray-env python oracle.py [--data data/events] [--out DIR]

Runs go to <out>/outputs/oracle/<run_id>/, tables and CSV to <out>/results/ (default out: the repo).
Subcommands: (default) driver; `unit <run_dir>` scores the events; `report <run_dir>` writes the run.
"""

import argparse
import json
import math
import sys
import random
import time
import zlib
from pathlib import Path

from results import LABELS, REPO, Run, bootstrap_ci, dataset_ref, local_mode, run_local, wilson_ci, write_tables

DATA = REPO / "data" / "events"  # scored event dataset
CUTOFFS = (5, 10, 20)  # observation cutoffs, steps at CONTROL_HZ
HEADLINE_CUTOFF = 5  # 0.25 s: the detection result; 10 and 20 are a label sanity check
WINDOW = 20  # steps scored for time-to-detect (k = 1..WINDOW)
CONTROL_HZ = 20  # LIBERO control rate
THRESHOLD_PCT = 95  # conformal rank ceil(THRESHOLD_PCT/100 * (n+1)) over calibration scores
FOLDS = 2  # cross-fitting folds, by crc32 of the event id
TERMS = ("object", "robot", "combined")  # monitor terms
RESPLITS = 500  # random fold re-assignments for the split-to-split spread of the false-alarm rate

DETECTION = ["auroc", "failure_recall", "false_alarm_rate", "held_fault_alarm_rate", "accuracy", "failure_precision",
             "f1", "decision_ready_s"]
TIME_TO_DETECT = ["time_to_detect_median_steps", "time_to_detect_p25_steps", "time_to_detect_p75_steps",
                  "detected_by_window", "any_alarm_far_k5", "any_alarm_far"]  # per-step (sequential) alarms
AMBIGUOUS_AS = {"ambiguous_as_failure": "FAILURE", "ambiguous_as_success": "SUCCESS"}  # extra rows for AMBIGUOUS events
LABELS.update({
    "accuracy": "Accuracy", "failure_precision": "Failure precision", "f1": "F1", "decision_ready_s": "Decision-ready (s)",
    "held_fault_alarm_rate": "Held-fault alarm rate", "time_to_detect_median_steps": "Time to detect, median (steps)",
    "time_to_detect_p25_steps": "Time to detect, p25 (steps)", "time_to_detect_p75_steps": "Time to detect, p75 (steps)",
    "detected_by_window": "Detected by 1\\,s", "any_alarm_far_k5": "Any-alarm false-alarm rate, $\\le$0.25\\,s",
    "any_alarm_far": "Any-alarm false-alarm rate, $\\le$1\\,s", "false_alarm_rate_resplits": "False-alarm rate over fold re-splits",
    "event_type=grasp": "Grasp", "event_type=transport": "Transport", "grasp_without_shift_object": "Grasp w/o shift\\_object",
    "ambiguous_as_failure": "AMBIGUOUS as FAILURE", "ambiguous_as_success": "AMBIGUOUS as SUCCESS"})

TABLES = [
    {"name": "headline", "query": f"group == 'all' and condition == 'normal' and ((cutoff_steps == '{HEADLINE_CUTOFF}' "
                                  f"and metric in {DETECTION}) or metric in {TIME_TO_DETECT})",
     "index": ["subject"], "columns": ["metric"],
     "caption": "Oracle monitor at 0.25\\,s. False alarms on natural successes; held faults separate. Conformal "
                "thresholds (n = {n}): $\\le${far_bound}\\% expected false-alarm rate per single check."},
    {"name": "by_event_type", "query": f"condition == 'normal' and (group.str.startswith('event_type=') or group == "
                                       f"'grasp_without_shift_object') and ((cutoff_steps == '{HEADLINE_CUTOFF}' and "
                                       f"metric in ['auroc', 'failure_recall', 'false_alarm_rate', "
                                       f"'held_fault_alarm_rate']) or metric == 'time_to_detect_median_steps')",
     "index": ["group", "subject"], "columns": ["metric"],
     "caption": "Oracle monitor at 0.25\\,s by event type (thresholds pooled over all events). AMBIGUOUS events are "
                "excluded; extra rows scoring AMBIGUOUS as FAILURE / SUCCESS are reported separately."},
    {"name": "by_source", "query": f"condition == 'normal' and cutoff_steps == '{HEADLINE_CUTOFF}' and "
                                   "group.str.startswith('source=') and metric in ['failure_recall', "
                                   "'false_alarm_rate', 'held_fault_alarm_rate']",
     "index": ["group", "subject"], "columns": ["metric"],
     "caption": "Oracle monitor at 0.25\\,s by event type and source."},
    {"name": "label_sanity", "query": "condition == 'normal' and cutoff_steps in ['10', '20'] and (group == 'all' or "
                                      "group.str.startswith('event_type=')) and metric in ['auroc', 'failure_recall', "
                                      "'false_alarm_rate']",
     "index": ["group", "subject", "cutoff_steps"], "columns": ["metric"],
     "caption": "Label sanity check at 0.5\\,s and 1\\,s: the labels are defined from the same object-vs-gripper "
                "displacement the object term measures, so these cutoffs check the labels, not the monitor."},
    {"name": "ambiguous_sensitivity", "query": f"condition != 'normal' and group == 'all' and cutoff_steps == "
                                               f"'{HEADLINE_CUTOFF}' and metric in ['auroc', 'failure_recall', "
                                               "'false_alarm_rate']",
     "index": ["condition", "subject"], "columns": ["metric"],
     "caption": "Oracle monitor at 0.25\\,s: extra rows scoring AMBIGUOUS as FAILURE / SUCCESS."},
]


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load(data):
    """(events, labels, n_ambiguous): pose records of the scored events; AMBIGUOUS labels are dropped."""
    labels = {r["event_id"]: r for r in load_jsonl(data / "labels.jsonl")}
    events = [e for e in load_jsonl(data / "poses.jsonl") if e["event_id"] in labels]
    scored = [e for e in events if labels[e["event_id"]]["label"] != "AMBIGUOUS"]
    return scored, labels, len(events) - len(scored)


def load_ambiguous(data):
    """(events, labels) of ambiguous.jsonl."""
    rows = load_jsonl(data / "ambiguous.jsonl") if (data / "ambiguous.jsonl").exists() else []
    return [r["pose"] for r in rows], {r["event_id"]: {"label": r["label"], "source": r["source"]} for r in rows}


def event_types(data):
    rows = load_jsonl(data / "inputs.jsonl")
    if (data / "ambiguous.jsonl").exists():
        rows += load_jsonl(data / "ambiguous.jsonl")
    return {r["event_id"]: r["event_type"] for r in rows}


def natural_success(label):
    return label["label"] == "SUCCESS" and label["source"] == "natural"


def held_fault(label):
    return label["label"] == "SUCCESS" and label["source"] != "natural"


def observed(event):
    """The only fields the monitor may see, as arrays over steps 0..20."""
    import numpy as np

    steps = sorted(event["steps"], key=lambda s: s["k"])
    obj = np.array([s["target_pos"] for s in steps], dtype=float)
    eef = np.array([s["eef_pos"] for s in steps], dtype=float)
    q = np.array([s["gripper_qpos"] for s in steps], dtype=float)
    return obj, eef, q[:, 0] - q[:, 1]  # opening width of the two fingers


def degrade(obj, rng, noise_m=0.0, drop_p=0.0, lag=0):
    import numpy as np

    out = obj.copy()
    if lag:
        out = np.concatenate([np.repeat(out[:1], lag, axis=0), out[:-lag]])
    if noise_m:
        out = out + rng.normal(0.0, noise_m, out.shape)
    if drop_p:
        for t in range(1, len(out)):
            if rng.random() < drop_p:
                out[t] = out[t - 1]
    return out


def object_term(obj, eef, k):
    import numpy as np

    return float(np.linalg.norm((obj[k] - obj[0]) - (eef[k] - eef[0])))


def auroc(pairs):
    """pairs: (score, is_failure). P(failure score > success score), ties count half."""
    from bisect import bisect_left, bisect_right

    fail = [s for s, f in pairs if f]
    succ = sorted(s for s, f in pairs if not f)
    if not fail or not succ:
        return float("nan")
    below = (bisect_left(succ, f) + 0.5 * (bisect_right(succ, f) - bisect_left(succ, f)) for f in fail)
    return sum(below) / (len(fail) * len(succ))


# ---- thresholds


def balanced_split(ids, groups=None, n_folds=2, positive=None):
    """Deterministic balanced assignment of `ids` to `0..n_folds-1` keeping each group intact.

    Groups (e.g. episodes; default one group per id) are ordered by positive count descending then crc32
    and assigned greedily to the fold with the fewest positives, preventing both group leakage and lopsided splits.
    """
    by_group = {}
    for i in ids:
        g = groups[i] if groups is not None else i
        by_group.setdefault(g, []).append(i)
    pos_fn = positive or (lambda _: True)
    ordered = sorted(
        by_group.items(),
        key=lambda kv: (-sum(bool(pos_fn(i)) for i in kv[1]), -len(kv[1]), zlib.crc32(str(kv[0]).encode())),
    )
    fold_pos, fold_tot, out = [0] * n_folds, [0] * n_folds, {}
    for _, members in ordered:
        f = min(range(n_folds), key=lambda idx: (fold_pos[idx], fold_tot[idx], idx))
        for i in members:
            out[i] = f
        fold_pos[f] += sum(bool(pos_fn(i)) for i in members)
        fold_tot[f] += len(members)
    return out


def conformal(values):
    """(tau, rank, n): the ceil(THRESHOLD_PCT/100 * (n+1))-th smallest value; rank capped at n (the max)."""
    n = len(values)
    rank = math.ceil(THRESHOLD_PCT / 100 * (n + 1))
    return sorted(values)[min(rank, n) - 1], rank, n


def term_inputs(obs, ids, k):
    """({id: O_k}, {id: finger opening at k})."""
    return {i: object_term(obs[i][0], obs[i][1], k) for i in ids}, {i: obs[i][2][k] for i in ids}


def fit(O, width, calib, half=None, groups=None):
    """(w_ref, tau, info) from calibration events `calib`.

    Single-term thresholds (object, robot) and `w_ref` use all of `calib`. For `combined`, `calib` is split
    into a balanced 50/50 pair (keeping `groups` intact unless `half` is supplied): half 0 sets the scaling
    thresholds and half 1 fits `tau["combined"]` so the combined threshold is not fitted on the events that
    set its scale.
    """
    import numpy as np

    w_ref = float(np.median([width[i] for i in calib]))
    tau, info = {}, {}
    for name, vals in (("object", [O[i] for i in calib]), ("robot", [abs(width[i] - w_ref) for i in calib])):
        tau[name], rank, n = conformal(vals)
        info[name] = {"n": n, "rank": rank, "capped_at_max": rank > n}
    half = half if half is not None else balanced_split(calib, groups=groups, n_folds=2)
    terms = [i for i in calib if half[i] == 0]
    comb = [i for i in calib if half[i] == 1]
    if not terms or not comb:
        terms, comb = list(calib), list(calib)
    w_c = float(np.median([width[i] for i in terms]))
    scale = {
        "w_ref": w_c,
        "object": conformal([O[i] for i in terms])[0],
        "robot": conformal([abs(width[i] - w_c) for i in terms])[0],
    }
    tau["_scale"] = scale
    tau["combined"], rank, n = conformal([scores(O[i], width[i], w_ref, tau)["combined"] for i in comb])
    info["combined"] = {"n": n, "rank": rank, "capped_at_max": rank > n, "n_scale": len(terms)}
    return w_ref, tau, info


def scores(o, width, w_ref, tau):
    s = {"object": o, "robot": abs(width - w_ref)}
    sc = tau.get("_scale")
    if sc is not None:
        s["combined"] = max(o / max(sc["object"], 1e-9), abs(width - sc["w_ref"]) / max(sc["robot"], 1e-9))
    else:
        s["combined"] = max(s["object"] / max(tau["object"], 1e-9), s["robot"] / max(tau["robot"], 1e-9))
    return s


def scored(i, k, s, tau, label):
    return [{"event_id": i, "cutoff_steps": k, "term": term, "score": s[term], "threshold": float(tau[term]),
             "alarm": s[term] > tau[term], "label": label["label"], "source": label["source"]} for term in TERMS]


def score_steps(events, labels, obs, steps, fold=None, half=None, groups=None):
    """(records, calibration info) at each step in `steps`, FOLDS-fold cross-fitted on natural successes;
    fold = {event id: fold} (default: balanced split, keeping `groups` intact), half as in fit."""
    ids = [e["event_id"] for e in events]
    fold = fold if fold is not None else balanced_split(
        ids, groups=groups, n_folds=FOLDS, positive=lambda i: natural_success(labels[i]))
    records, info = [], {}
    for k in steps:
        O, width = term_inputs(obs, ids, k)
        for f in range(FOLDS):
            calib = [i for i in ids if fold[i] != f and natural_success(labels[i])]
            w_ref, tau, info[f"k={k},fold={f}"] = fit(O, width, calib, half, groups=groups)
            for i in ids:
                if fold[i] == f:
                    records += scored(i, k, scores(O[i], width[i], w_ref, tau), tau, labels[i])
    return records, info


def score_events(events, labels, obs):
    """Per-event, per-cutoff, per-term score, threshold and alarm, with FOLDS-fold cross-fitting."""
    return score_steps(events, labels, obs, CUTOFFS)[0]


def summarise(records, term, k):
    """FAILURE vs natural SUCCESS (held faults excluded): AUROC, recall, false-alarm rate, and recall by failure source."""
    rs = [r for r in records if r["term"] == term and r["cutoff_steps"] == k and not held_fault(r)]
    pairs = [(r["score"], r["label"] == "FAILURE") for r in rs]
    fails = [r for r in rs if r["label"] == "FAILURE"]
    succs = [r for r in rs if r["label"] != "FAILURE"]
    out = {"auroc": (auroc(pairs), len(rs), pairs),
           "failure_recall": (sum(r["alarm"] for r in fails), len(fails)),
           "false_alarm_rate": (sum(r["alarm"] for r in succs), len(succs))}
    by_source = {}
    for src in sorted({r["source"] for r in fails}):
        hits = [r["alarm"] for r in fails if r["source"] == src]
        by_source[src] = (sum(hits), len(hits))
    return out, by_source


def first_alarms(events, labels, obs):
    """{term: {event id: first k in 1..WINDOW whose per-step alarm fires, or None}} for every event."""
    records, _ = score_steps(events, labels, obs, range(1, WINDOW + 1))
    first = {term: {e["event_id"]: None for e in events} for term in TERMS}
    for r in sorted(records, key=lambda r: r["cutoff_steps"]):
        if r["alarm"] and first[r["term"]][r["event_id"]] is None:
            first[r["term"]][r["event_id"]] = r["cutoff_steps"]
    return first


def time_to_detect(events, labels, obs):
    """{term: {failure event id: first k in 1..WINDOW whose per-step alarm fires, or None}}."""
    first = first_alarms(events, labels, obs)
    return {term: {i: k for i, k in f.items() if labels[i]["label"] == "FAILURE"} for term, f in first.items()}


def resplit_far(events, labels, obs, k, n):
    """{term: [false-alarm rate on natural successes at cutoff k]} over n random re-draws (seeds 0..n-1) of both arbitrary
    splits: the cross-fitting fold and the half that fits tau_O/tau_R vs tau_C."""
    out = {term: [] for term in TERMS}
    for seed in range(n):
        rng = random.Random(seed)
        fold = {e["event_id"]: rng.randrange(FOLDS) for e in events}
        half = {e["event_id"]: rng.randrange(2) for e in events}
        records, _ = score_steps(events, labels, obs, [k], fold, half)
        for term in TERMS:
            alarms = [r["alarm"] for r in records if r["term"] == term and natural_success(r)]
            out[term].append(sum(alarms) / len(alarms))
    return out


# ---- metrics


def detection(rs, inference_s=None):
    """[(metric, value, n, ci)] over one term x cutoff's records rs: FAILURE positive, natural SUCCESS negative,
    held faults as their own alarm rate. Wilson CIs for proportions, bootstrap for AUROC."""
    held = [r for r in rs if held_fault(r)]
    rs = [r for r in rs if not held_fault(r)]
    pairs = [(r["score"], r["label"] == "FAILURE") for r in rs]
    tp = int(sum(bool(r["alarm"]) and f for r, (_, f) in zip(rs, pairs)))
    fp = int(sum(bool(r["alarm"]) and not f for r, (_, f) in zip(rs, pairs)))
    pos = sum(f for _, f in pairs)
    fn, tn = pos - tp, len(rs) - pos - fp
    out = []
    if 0 < pos < len(rs):
        out.append(("auroc", auroc(pairs), len(rs), bootstrap_ci(auroc, pairs)))
    held_hits = int(sum(bool(r["alarm"]) for r in held))
    for metric, hits, m in (("failure_recall", tp, pos), ("false_alarm_rate", fp, fp + tn),
                            ("held_fault_alarm_rate", held_hits, len(held)),
                            ("accuracy", tp + tn, len(rs)), ("failure_precision", tp, tp + fp)):
        if m:
            out.append((metric, hits / m, m, wilson_ci(hits, m)))
    if 2 * tp + fp + fn:
        out.append(("f1", 2 * tp / (2 * tp + fp + fn), len(rs), (None, None)))
    if inference_s is not None and rs:
        out.append(("decision_ready_s", rs[0]["cutoff_steps"] / CONTROL_HZ + inference_s, len(rs), (None, None)))
    return out


def ttd_metrics(first):
    """[(metric, value, n, ci)] from {event: first step or None}: median and IQR over detected events, and the
    fraction detected by k = WINDOW."""
    import numpy as np

    hit = [k for k in first.values() if k is not None]
    out = [("detected_by_window", len(hit) / len(first), len(first), wilson_ci(len(hit), len(first)))] if first else []
    if hit:
        out += [(f"time_to_detect_{name}_steps", float(np.percentile(hit, q)), len(hit), (None, None))
                for name, q in (("median", 50), ("p25", 25), ("p75", 75))]
    return out


def groups(ids, types, labels):
    """{group: set of event ids}: all, per event type, grasp without shift_object, per (event type, source)."""
    out = {"all": set(ids)}
    for i in ids:
        t, src = types[i], labels[i]["source"]
        out.setdefault(f"event_type={t}", set()).add(i)
        if t == "grasp" and src != "injected:shift_object":
            out.setdefault("grasp_without_shift_object", set()).add(i)
        out.setdefault(f"source={t}/{src}", set()).add(i)
    return out


def group_label(group):
    t, src = group.removeprefix("source=").split("/")
    return f"{t}: {src.removeprefix('injected:')}".replace("_", "\\_")


# ---- Ray plumbing shared with oracle_degraded.py and oracle_rollouts.py


def cli(script):
    """(data, out) from --data / --out."""
    ap = argparse.ArgumentParser(description=f"{script}: see the module docstring")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=REPO, help="runs go to OUT/outputs/, tables to OUT/results/")
    args = ap.parse_args()
    return args.data.resolve(), args.out.resolve()


def start(experiment, data, out, config, protocol):
    events, labels, n_amb = load(data)
    n_amb_file = len(load_ambiguous(data)[0])
    config = {**config, "n_events_scored": len(events),
              "ambiguous_not_scored": {"labels.jsonl": n_amb, "ambiguous.jsonl": n_amb_file}}
    return Run.start(experiment, data.name, config=config, datasets=[dataset_ref(data.name, data)],
                     protocol=protocol, out_root=out / "outputs")


def launch(run, script, units):
    """Run each unit (a list of extra args) as a Ray CPU job, then `report` as one more.

    With WMM_LOCAL=1 (results.local_mode) the same jobs run one after another in this environment's Python, for a
    machine without the Ray cluster (Colab, a workstation); logs land in the same place.
    """
    if local_mode():
        run_all = run_local
    else:
        import cluster

        run_all = cluster.run_all
    logs = run.dir / "logs"
    jobs = {"_".join([script.removesuffix(".py"), *u]): [script, "unit", str(run.dir), *u] for u in units}
    failed = [name for name, rc in run_all(jobs, logs) if rc]
    if failed:
        sys.exit(f"failed units {failed}; logs in {logs}")
    [(_, rc)] = run_all({"report": [script, "report", str(run.dir)]}, logs)
    print((logs / "report.log").read_text())
    sys.exit(rc)


def open_run(run_dir):
    record = json.loads((run_dir / "run.json").read_text())
    return Run(record["experiment"], record["tag"], run_dir, record), Path(record["datasets"][0]["path"])


def tables(run, specs):
    """Write <out>/results/<experiment>* from the newest complete run per tag of this run's experiment."""
    latest = {}
    for path in sorted(run.dir.parent.glob("*/run.json")):
        record = json.loads(path.read_text())
        if record["status"] == "complete":
            latest[record["tag"]] = path.parent
    return write_tables(list(latest.values()), specs, run.experiment, results_dir=run.dir.parents[2] / "results")


# ---- oracle with exact pose


def metric_row(dataset, subject, group, metric, value, n, k, ci, condition="normal", notes=""):
    return {"dataset": dataset, "split": "dev", "subject_type": "monitor", "subject": subject, "group": group,
            "condition": condition, "metric": metric, "value": value, "n": n, "cutoff_steps": k, "ci": ci,
            "notes": notes}


def unit(run_dir):
    _, data = open_run(run_dir)
    events, labels, _ = load(data)
    types = event_types(data)
    obs = {e["event_id"]: observed(e) for e in events}
    t0 = time.perf_counter()
    records, calibration = score_steps(events, labels, obs, CUTOFFS)
    inference_s = (time.perf_counter() - t0) / (len(events) * len(CUTOFFS))
    first = first_alarms(events, labels, obs)
    metrics = []
    for group, ids in groups(list(obs), types, labels).items():
        for term in TERMS:
            for k in CUTOFFS:
                sel = [r for r in records if r["term"] == term and r["cutoff_steps"] == k and r["event_id"] in ids]
                for metric, value, n, ci in detection(sel, inference_s if group == "all" else None):
                    notes = ("inference_s = score_events wall time per event x cutoff, incl. threshold fitting"
                             if metric == "decision_ready_s" else "")
                    metrics.append(metric_row(data.name, f"oracle.{term}", group, metric, value, n, k, ci, notes=notes))
            if group.startswith("source="):
                continue
            fails = {i: s for i, s in first[term].items() if i in ids and labels[i]["label"] == "FAILURE"}
            for metric, value, n, ci in ttd_metrics(fails):
                metrics.append(metric_row(data.name, f"oracle.{term}", group, metric, value, n, None, ci,
                                          notes="first step k = 1..20 whose per-step alarm fires; median/IQR over "
                                                "detected FAILURE events"))
            succ = [s for i, s in first[term].items() if i in ids and natural_success(labels[i])]
            for metric, last in (("any_alarm_far_k5", HEADLINE_CUTOFF), ("any_alarm_far", WINDOW)):
                hits = sum(s is not None and s <= last for s in succ)
                metrics.append(metric_row(data.name, f"oracle.{term}", group, metric, hits / len(succ), len(succ),
                                          None, wilson_ci(hits, len(succ)),
                                          notes=f"natural successes with a per-step alarm at any k = 1..{last}"))
    for term, fars in resplit_far(events, labels, obs, HEADLINE_CUTOFF, RESPLITS).items():
        fars = sorted(fars)
        metrics.append(metric_row(data.name, f"oracle.{term}", "all", "false_alarm_rate_resplits",
                                  sum(fars) / len(fars), RESPLITS, HEADLINE_CUTOFF,
                                  (fars[int(0.025 * RESPLITS)], fars[int(0.975 * RESPLITS) - 1]),
                                  notes=f"mean over {RESPLITS} random fold assignments; ci = 2.5-97.5 pct range"))
    amb_events, amb_labels = load_ambiguous(data)
    for condition, as_label in AMBIGUOUS_AS.items():
        lab = {**labels, **{i: {**a, "label": as_label} for i, a in amb_labels.items()}}
        evs = events + amb_events
        obs_all = {**obs, **{e["event_id"]: observed(e) for e in amb_events}}
        recs = score_events(evs, lab, obs_all)
        for group, ids in groups(list(obs_all), types, lab).items():
            if group.startswith("source=") or group == "grasp_without_shift_object":
                continue
            for term in TERMS:
                for k in CUTOFFS:
                    sel = [r for r in recs if r["term"] == term and r["cutoff_steps"] == k and r["event_id"] in ids]
                    for metric, value, n, ci in detection(sel):
                        metrics.append(metric_row(data.name, f"oracle.{term}", group, metric, value, n, k, ci,
                                                  condition=condition))
    rows = [{**r, "score": float(r["score"]), "alarm": bool(r["alarm"]), "monitor": f"oracle.{r['term']}",
             "dataset": data.name, "condition": "normal", "inference_s": inference_s} for r in records]
    (run_dir / "units").mkdir(exist_ok=True)
    (run_dir / "units" / "oracle.json").write_text(json.dumps(
        {"metrics": metrics, "event_scores": rows, "inference_s": inference_s, "calibration": calibration,
         "n_ambiguous": len(amb_events)}))


def value(result, metric, subject="oracle.combined", group="all", k=None, condition="normal"):
    """The metric row matching the filters (cutoff k=None matches rows without a cutoff)."""
    return next(m for m in result["metrics"] if m["metric"] == metric and m["subject"] == subject
                and m["group"] == group and m["cutoff_steps"] == k and m["condition"] == condition)


def pct(v):
    return f"{100 * v:.1f}\\%"


def calibration_sizes(result):
    """(min, max) number of held-out natural successes behind the headline-cutoff thresholds."""
    ns = [c["n"] for key, cal in result["calibration"].items() if key.startswith(f"k={HEADLINE_CUTOFF},")
          for c in cal.values()]
    return min(ns), max(ns)


def far_sentence(result):
    """The false-alarm claim, from this run's numbers (LaTeX)."""
    ns = calibration_sizes(result)
    far = {t: value(result, "false_alarm_rate", f"oracle.{t}", k=HEADLINE_CUTOFF) for t in TERMS}
    c, rs = far["combined"], value(result, "false_alarm_rate_resplits", k=HEADLINE_CUTOFF)
    inside = rs["ci"][0] <= c["value"] <= rs["ci"][1]
    return (f"Each threshold is a conformal bound: the ceil({THRESHOLD_PCT / 100:g}(n+1))-th smallest score of "
            f"n = {min(ns)}-{max(ns)} held-out natural successes, which bounds the expected false-alarm rate at "
            f"{100 - THRESHOLD_PCT}\\% (here about 1/(n+1), {100 / (max(ns) + 1):.0f}-{100 / (min(ns) + 1):.0f}\\%) for "
            f"a single check at a fixed cutoff. Observed at {HEADLINE_CUTOFF / CONTROL_HZ:g}\\,s on {c['n']} natural "
            f"successes: object {pct(far['object']['value'])}, robot {pct(far['robot']['value'])}, combined "
            f"{pct(c['value'])} [{pct(c['ci'][0])}, {pct(c['ci'][1])}] ({round(c['value'] * c['n'])}/{c['n']}); over "
            f"{RESPLITS} random re-splits of the calibration folds and halves combined false-alarm rate averages {pct(rs['value'])} (95\\% range {pct(rs['ci'][0])}-"
            f"{pct(rs['ci'][1])}), so {pct(c['value'])} is {'within' if inside else 'outside'} split-to-split "
            f"variation. Alarming at any step up to {WINDOW / CONTROL_HZ:g}\\,s false-alarms on "
            f"{pct(value(result, 'any_alarm_far')['value'])} of natural successes (combined).")


def transport_sentence(result):
    """Transport-fault timing of the object and robot terms, from this run's numbers (LaTeX)."""
    g, s = "event_type=transport", lambda k: f"{k / CONTROL_HZ:g}\\,s"
    obj = {k: value(result, "auroc", "oracle.object", g, k)["value"] for k in CUTOFFS}
    rob = {k: value(result, "auroc", "oracle.robot", g, k)["value"] for k in CUTOFFS}
    ttd = {q: value(result, f"time_to_detect_{q}_steps", "oracle.object", g)["value"] for q in ("median", "p75")}
    drop = {k: value(result, "failure_recall", "oracle.robot", "source=transport/injected:drop", k)["value"]
            for k in CUTOFFS[:2]}
    return (f"On transport faults the object term detects failures at a median {s(ttd['median'])} (75th percentile "
            f"{s(ttd['p75'])}); its AUROC is {obj[CUTOFFS[0]]:.3f} at {s(CUTOFFS[0])} and {obj[CUTOFFS[1]]:.3f} at "
            f"{s(CUTOFFS[1])}. The robot term trails (AUROC {rob[CUTOFFS[0]]:.3f}, {rob[CUTOFFS[1]]:.3f}, "
            f"{rob[CUTOFFS[2]]:.3f} at {s(CUTOFFS[0])}, {s(CUTOFFS[1])}, {s(CUTOFFS[2])}), mainly on drop faults "
            f"(recall {drop[CUTOFFS[0]]:.3f} and {drop[CUTOFFS[1]]:.3f} at {s(CUTOFFS[0])} and {s(CUTOFFS[1])}). "
            f"Labels are defined from the same object-vs-gripper displacement, so AUROC at $\\ge${s(CUTOFFS[1])} is "
            "close to definitional; borderline (AMBIGUOUS) events are excluded and reported in a separate row.")


def report(run_dir):
    run, data = open_run(run_dir)
    result = json.loads((run_dir / "units" / "oracle.json").read_text())
    run.record["config"]["calibration"] = result["calibration"]
    run.write_units("event_scores", result["event_scores"])
    for m in result["metrics"]:
        run.add_metric(**m)
        if m["group"].startswith("source="):
            LABELS[m["group"]] = group_label(m["group"])
    far, transport = far_sentence(result), transport_sentence(result)
    extra = f" {far} {transport}".replace("\\%", "%").replace("\\,", " ").replace("$\\ge$", ">= ")
    if not run.record["protocol"].endswith(extra):  # a re-report must not append it twice
        run.record["protocol"] += extra
    run.finish()
    TABLES[0]["caption"] = TABLES[0]["caption"].format(n="--".join(map(str, calibration_sizes(result))),
                                                       far_bound=100 - THRESHOLD_PCT)
    print(f"{data.name}: {run.record['config']['n_events_scored']} events scored, {result['n_ambiguous']} AMBIGUOUS "
          f"(separate rows only); inference {result['inference_s']:.3g} s/event/cutoff")
    cal = {k: {t: (v["n"], v["rank"]) for t, v in c.items()} for k, c in result["calibration"].items()
           if k.startswith(f"k={HEADLINE_CUTOFF},")}
    print(f"calibration (n, rank) at k={HEADLINE_CUTOFF}: {cal}")
    print(f"{'oracle':<18} {'condition':<22} {'group':<34} {'metric':<28} value  [ci]  n")
    for m in result["metrics"]:
        if m["group"].startswith("source=") and m["cutoff_steps"] != HEADLINE_CUTOFF:
            continue
        ci = "" if m["ci"][0] is None else f"[{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"
        name = f"{m['subject']}@{m['cutoff_steps']}"
        print(f"{name:<18} {m['condition']:<22} {m['group']:<34} {m['metric']:<28} {m['value']:.6f} {ci} {m['n']}")
    print(f"tables -> {tables(run, TABLES)}\nwrote {run.dir}")


def main():
    if sys.argv[1:2] in (["unit"], ["report"]):
        return {"unit": unit, "report": report}[sys.argv[1]](Path(sys.argv[2]))
    data, out = cli("oracle.py")
    run = start("oracle", data, out,
                config={"cutoffs": CUTOFFS, "headline_cutoff": HEADLINE_CUTOFF, "folds": FOLDS,
                        "control_hz": CONTROL_HZ, "threshold_pct": THRESHOLD_PCT,
                        "threshold": (f"conformal: ceil({THRESHOLD_PCT}/100*(n+1))-th smallest calibration score (no "
                                      "interpolation; capped at the max); calibration = natural SUCCESS events of the "
                                      "other fold; tau_O, tau_R and the median opening on one crc32 half, tau_C on the "
                                      "other half"),
                        "negatives": "natural SUCCESS only; held faults (injected source, SUCCESS) reported separately",
                        "pooling": "one monitor over all event types; metrics also by event type and source",
                        "ambiguous": "not scored; two extra rows score them as FAILURE / as SUCCESS"},
                protocol=(f"Development set, 2-fold cross-fitted: thresholds are fitted on natural successes of the "
                          f"other fold and applied unchanged. The result is the {HEADLINE_CUTOFF}-step (0.25 s) "
                          "cutoff. Labels are computed from the same simulator displacement the object term "
                          "measures, so the 10- and 20-step cutoffs are a label sanity check, not evidence of "
                          "detection. The object term uses ground-truth pose; it is an upper bound for a pose "
                          "estimator."))
    launch(run, "oracle.py", [[]])


if __name__ == "__main__":
    main()

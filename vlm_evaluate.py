"""
vlm_evaluate.py  (Milestones 5 + 6)

Compares monitor predictions with simulator ground truth. Positive class = FAILURE (an action-effect
mismatch actually happened); a MISMATCH prediction is an alarm.

Raw predictions are first counted in four separate categories: SUCCESS, MISMATCH, UNCERTAIN (a valid
abstention) and PARSE_FAIL (output that was not valid JSON; parse_output maps it to UNCERTAIN). UNCERTAIN
is an abstention, not a failure prediction. For binary metrics it is scored three ways, always reported
together with the raw counts:
    uncertain_excluded   : metrics over SUCCESS/MISMATCH predictions only, plus coverage = decided / all
    uncertain_as_alarm   : UNCERTAIN/PARSE_FAIL count as an alarm (a deployment that stops when unsure)
    uncertain_as_success : UNCERTAIN/PARSE_FAIL count as no alarm (a deployment that stays silent)

Metrics per run x uncertain-policy x subset (all / grasp / place / per source):
    accuracy, precision, recall, F1 (failure class), false-alarm rate = FP/(FP+TN),
    missed-failure rate = FN/(TP+FN), coverage, uncertain rate, parse-failure rate, latency mean/median/p95,
    4x2 confusion matrix (pred SUCCESS/MISMATCH/UNCERTAIN/PARSE_FAIL x gt SUCCESS/FAILURE),
    bootstrap 95% CIs for recall, false-alarm rate and F1 (small datasets -> wide intervals; report them).
Example galleries: correct_detection / missed_failure / false_alarm / uncertain (before|after image + JSON).

    python vlm_evaluate.py --dataset_dir $WORK/events_v1 \
        --runs $WORK/monitor_runs/Qwen2.5-VL-7B-Instruct_A_agentview $WORK/monitor_runs/Qwen2.5-VL-7B-Instruct_B_agentview \
        --out_dir $WORK/results_v1
"""

import argparse
import csv
import json
import os
from collections import Counter

import imageio.v2 as imageio
import numpy as np

POLICIES = ("uncertain_excluded", "uncertain_as_alarm", "uncertain_as_success")
CATEGORIES = ("SUCCESS", "MISMATCH", "UNCERTAIN", "PARSE_FAIL")


def category(p):
    """Raw prediction category; parse failures are kept separate from genuine UNCERTAIN answers."""
    return "PARSE_FAIL" if not p["parse_ok"] else p["classification"]


def binarize(pred, policy):
    if pred == "MISMATCH":
        return 1
    if pred == "UNCERTAIN":
        return 1 if policy == "uncertain_as_alarm" else 0
    return 0


def core_metrics(y, a):
    y, a = np.asarray(y), np.asarray(a)
    tp, fp = int(((a == 1) & (y == 1)).sum()), int(((a == 1) & (y == 0)).sum())
    fn, tn = int(((a == 0) & (y == 1)).sum()), int(((a == 0) & (y == 0)).sum())
    div = lambda n, d: (n / d) if d else float("nan")
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * prec * rec, prec + rec) if tp else (0.0 if (tp + fn) else float("nan"))
    return {"n": len(y), "n_failures": int(y.sum()), "n_successes": int((1 - y).sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": div(tp + tn, len(y)), "precision": prec, "recall": rec, "f1": f1,
            "false_alarm_rate": div(fp, fp + tn), "missed_failure_rate": div(fn, fn + tp)}


def bootstrap_ci(y, a, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, a = np.asarray(y), np.asarray(a)
    stats = {"recall": [], "false_alarm_rate": [], "f1": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        m = core_metrics(y[i], a[i])
        for k in stats:
            stats[k].append(m[k])
    return {f"{k}_ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in stats.items()}


def roc_auc(y, scores):
    """Exact binary AUROC via average ranks; higher score means more likely FAILURE."""
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def bootstrap_auc_ci(y, scores, n_boot=2000, seed=0):
    """Stratified bootstrap CI, keeping both ground-truth classes in every resample."""
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    pos_scores, neg_scores = scores[y == 1], scores[y == 0]
    if not len(pos_scores) or not len(neg_scores):
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    values = []
    labels = np.r_[np.ones(len(pos_scores), dtype=int), np.zeros(len(neg_scores), dtype=int)]
    for _ in range(n_boot):
        sample = np.r_[rng.choice(pos_scores, len(pos_scores), replace=True),
                       rng.choice(neg_scores, len(neg_scores), replace=True)]
        values.append(roc_auc(labels, sample))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def evaluate(preds, policy):
    cats = Counter(category(p) for p in preds)
    decided = [p for p in preds if category(p) in ("SUCCESS", "MISMATCH")]
    scored = decided if policy == "uncertain_excluded" else preds
    y = [0 if p["gt_label"] == "SUCCESS" else 1 for p in scored]
    a = [binarize(p["classification"], policy) for p in scored]
    m = core_metrics(y, a)
    m.update(bootstrap_ci(y, a) if len(y) >= 5 else {})
    generation_lat = np.array([p.get("generation_latency_ms", p["latency_ms"]) for p in preds], dtype=float)
    total_lat = np.array([p.get("total_latency_ms", p["latency_ms"]) for p in preds], dtype=float)
    m.update({
        "n_all": len(preds), **{f"n_pred_{c.lower()}": cats.get(c, 0) for c in CATEGORIES},
        "coverage": len(decided) / len(preds),
        "uncertain_rate": cats.get("UNCERTAIN", 0) / len(preds),
        "parse_failure_rate": cats.get("PARSE_FAIL", 0) / len(preds),
        # latency_ms_* remains generation-only for compatibility with old result files.
        "latency_ms_mean": float(generation_lat.mean()), "latency_ms_median": float(np.median(generation_lat)),
        "latency_ms_p95": float(np.percentile(generation_lat, 95)),
        "total_latency_ms_mean": float(total_lat.mean()), "total_latency_ms_median": float(np.median(total_lat)),
        "total_latency_ms_p95": float(np.percentile(total_lat, 95)),
        "confusion": {c: {gt: sum(category(p) == c and p["gt_label"] == gt for p in preds)
                          for gt in ("SUCCESS", "FAILURE")} for c in CATEGORIES},
    })
    for score_name in ("failure_score", "failure_score_mean_logp"):
        scored_failure = [p for p in preds
                          if isinstance(p.get(score_name), (int, float)) and np.isfinite(p[score_name])]
        m[f"{score_name}_n"] = len(scored_failure)
        if len(scored_failure) == len(preds):
            score_y = [int(p["gt_label"] == "FAILURE") for p in scored_failure]
            score_values = [float(p[score_name]) for p in scored_failure]
            m[f"{score_name}_auroc"] = roc_auc(score_y, score_values)
            m[f"{score_name}_auroc_ci95"] = bootstrap_auc_ci(score_y, score_values)
    return m


def save_examples(preds, events, dataset_dir, out_dir, per_bucket):
    buckets = {"correct_detection": [], "missed_failure": [], "false_alarm": [], "uncertain": []}
    for p in preds:
        c = category(p)
        if c in ("UNCERTAIN", "PARSE_FAIL"):
            buckets["uncertain"].append(p)
        elif p["gt_label"] == "FAILURE" and c == "MISMATCH":
            buckets["correct_detection"].append(p)
        elif p["gt_label"] == "FAILURE":
            buckets["missed_failure"].append(p)
        elif c == "MISMATCH":
            buckets["false_alarm"].append(p)
    for name, items in buckets.items():
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        for p in items[:per_bucket]:
            ev = events[p["event_id"]]
            row = [imageio.imread(os.path.join(dataset_dir, ev["images"][k]))
                   for k in ("before_agentview", "after_agentview", "before_wrist", "after_wrist")]
            imageio.imwrite(os.path.join(d, f"{p['event_id']}.png"), np.concatenate(row, axis=1))
            json.dump({"event": {k: ev[k] for k in ("event_id", "event_type", "task_instruction", "attempted_action",
                                                    "expected_effect", "label", "label_diagnostics", "source")},
                       "prediction": p}, open(os.path.join(d, f"{p['event_id']}.json"), "w"), indent=2)
    return {k: len(v) for k, v in buckets.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="run directories containing predictions.jsonl")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--examples_per_bucket", type=int, default=10)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    events = {json.loads(l)["event_id"]: json.loads(l) for l in open(os.path.join(args.dataset_dir, "dataset.jsonl"))}
    rows, full = [], {}
    for run_dir in args.runs:
        run = os.path.basename(os.path.normpath(run_dir))
        raw = [json.loads(l) for l in open(os.path.join(run_dir, "predictions.jsonl"))]
        ids = [q["event_id"] for q in raw]
        unknown = sorted(set(ids) - set(events))
        if unknown or len(ids) != len(set(ids)):
            raise SystemExit(f"{run}: predictions do not match dataset.jsonl "
                             f"({len(unknown)} unknown event_ids, {len(ids) - len(set(ids))} duplicates)")
        # ground truth is taken ONLY from the frozen dataset; copied fields in the log are ignored
        n_disagree = sum(q.get("gt_label") != events[q["event_id"]]["label"] for q in raw)
        if n_disagree:
            print(f"WARNING {run}: {n_disagree} predictions carry a gt_label that differs from dataset.jsonl; "
                  f"using dataset.jsonl")
        preds = [{**q, "gt_label": events[q["event_id"]]["label"], "event_type": events[q["event_id"]]["event_type"],
                  "source": events[q["event_id"]]["source"]} for q in raw]
        missing = set(events) - {q["event_id"] for q in preds}
        if missing:
            print(f"WARNING {run}: {len(missing)} dataset events have no prediction; metrics cover {len(preds)} events")
        subsets = {"all": preds}
        for key in ("event_type", "source"):
            for val in sorted({q[key] for q in preds}):
                subsets[f"{key}={val}"] = [q for q in preds if q[key] == val]
        full[run] = {"n_predictions": len(preds), "n_dataset": len(events), "metrics": {}}
        for pol in POLICIES:
            for sname, sp in subsets.items():
                m = evaluate(sp, pol)
                full[run]["metrics"][f"{pol}/{sname}"] = m
                rows.append({"run": run, "uncertain_policy": pol, "subset": sname,
                             **{k: v for k, v in m.items() if k != "confusion"}})
        full[run]["example_counts"] = save_examples(preds, events, args.dataset_dir,
                                                    os.path.join(args.out_dir, "examples", run), args.examples_per_bucket)

    json.dump(full, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=2)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    print("\nRaw prediction counts, subset=all (rows=prediction, cols=ground truth)")
    for run, v in full.items():
        conf = v["metrics"]["uncertain_excluded/all"]["confusion"]
        print(f"{run}")
        for c in CATEGORIES:
            print(f"  {c:10s} gt SUCCESS={conf[c]['SUCCESS']:3d}  gt FAILURE={conf[c]['FAILURE']:3d}  "
                  f"total={conf[c]['SUCCESS'] + conf[c]['FAILURE']:3d}")
    cols = ["n", "coverage", "accuracy", "precision", "recall", "f1", "false_alarm_rate", "missed_failure_rate",
            "latency_ms_mean", "total_latency_ms_mean"]
    for pol in POLICIES:
        print(f"\n{pol}, subset=all  (n = events scored)")
        print(f"{'run':45s} " + " ".join(f"{c[:10]:>10s}" for c in cols))
        for r in rows:
            if r["subset"] == "all" and r["uncertain_policy"] == pol:
                print(f"{r['run'][:45]:45s} " + " ".join(f"{fmt(r[c]):>10s}" for c in cols))
    score_runs = [(run, value["metrics"]["uncertain_excluded/all"]) for run, value in full.items()
                  if "failure_score_auroc" in value["metrics"]["uncertain_excluded/all"]]
    if score_runs:
        print("\nFailure-score ranking (no threshold selected on this dataset)")
        has_mean_score = any("failure_score_mean_logp_auroc" in metrics for _, metrics in score_runs)
        if has_mean_score:
            print(f"{'run':45s} {'primary':>10s} {'bootstrap 95% CI':>22s} "
                  f"{'mean-token':>11s} {'mean CI':>18s}")
        else:
            print(f"{'run':45s} {'AUROC':>10s} {'bootstrap 95% CI':>22s}")
        for run, metrics in score_runs:
            lo, hi = metrics["failure_score_auroc_ci95"]
            line = f"{run[:45]:45s} {metrics['failure_score_auroc']:10.3f} [{lo:.3f}, {hi:.3f}]"
            if has_mean_score:
                mean_auc = metrics.get("failure_score_mean_logp_auroc", float("nan"))
                mean_lo, mean_hi = metrics.get("failure_score_mean_logp_auroc_ci95", [float("nan")] * 2)
                line += f" {mean_auc:11.3f} [{mean_lo:.3f}, {mean_hi:.3f}]"
            print(line)
    print(f"\nWrote {args.out_dir}/metrics.json, metrics.csv, examples/")


if __name__ == "__main__":
    main()



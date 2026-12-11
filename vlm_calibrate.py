"""Episode-grouped 2-fold conformal calibration for frozen VLM failure scores.

Uses the exact same balanced episode-grouped split and conformal order statistic
as oracle.py and policy_monitor.py (nominal 5% false-alarm rate, strict score > tau).
Standard library only; runs on CPU.
"""

import argparse
import csv
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from oracle import CONTROL_HZ, CUTOFFS, FOLDS, balanced_split, conformal

MIN_CALIBRATION = 8
VLM_CALIBRATED_SPECS = (
    ("guardian_vanilla", "Guardian Vanilla (2-fold CV)"),
    ("guardian_thinking", "Guardian Thinking (2-fold CV)"),
    ("qwen7b_ab", "Qwen2.5-VL-7B A/B (2-fold CV)"),
    ("ifailsense", "I-FailSense (2-fold CV)"),
)


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        if Path(path).suffix.lower() == ".jsonl":
            yield from (json.loads(line) for line in stream if line.strip())
        else:
            yield from csv.DictReader(stream)


def _flag(value):
    token = str(value).lower().strip()
    if token not in ("true", "1", "false", "0"):
        raise ValueError(f"Invalid Boolean flag: {value!r}")
    return token in ("true", "1")


def build_folds(ep_of, labels):
    """Assign each attempt to one of 2 episode-grouped balanced folds.

    Matches oracle.balanced_split / policy_monitor.score_cross_fitted exactly.
    """
    ids = sorted(labels)
    ep_groups = {i: ep_of[i]["episode"] for i in ids}
    return balanced_split(ids, groups=ep_groups, n_folds=FOLDS, positive=lambda i: labels[i]["label"] == "SUCCESS")


def calibrate_predictions(raw_rows_by_k, ep_of, labels, min_calibration=MIN_CALIBRATION, cutoffs=CUTOFFS):
    """Run episode-grouped 2-fold conformal calibration on one VLM's predictions.

    raw_rows_by_k: {cutoff_steps: [prediction_dicts]}
    Returns {k: (records, mean_ready_latency_s, threshold_info)} where each record matches
    unified.py's schema: {event_id, score, alarm, label, source}.
    Returns {} if required failure_score values are missing or invalid.
    """
    folds = build_folds(ep_of, labels)
    ids = sorted(labels)
    out = {}

    for k in cutoffs:
        raw_rows = raw_rows_by_k.get(k)
        if not raw_rows:
            continue
        by_id = {r["event_id"]: r for r in raw_rows}
        if set(by_id) != set(ids):
            continue

        scores = {}
        lats = []
        valid_all = True
        for eid in ids:
            r = by_id[eid]
            sc = r.get("failure_score")
            has_margin = bool(r.get("failure_score_readout"))
            if (not has_margin and not _flag(r.get("parse_ok", True))) or sc in (None, ""):
                valid_all = False
                break
            val = float(sc)
            if not math.isfinite(val):
                valid_all = False
                break
            scores[eid] = val
            # Use calibrated_total_latency_ms when recorded (Guardian margin forward pass); else total_latency_ms.
            lat_ms = r.get("calibrated_total_latency_ms")
            if lat_ms is None:
                for key in ("total_latency_ms", "inference_latency_ms", "generation_latency_ms", "latency_ms"):
                    if r.get(key) is not None:
                        lat_ms = r[key]
                        break
            lats.append(float(lat_ms) / 1000.0 if lat_ms is not None else 0.0)
        if not valid_all:
            continue

        calibs = [[i for i in ids if folds[i] != f and labels[i]["label"] == "SUCCESS"] for f in range(FOLDS)]
        if any(len(c) < min_calibration for c in calibs):
            continue

        recs = []
        thr_info = {}
        for f in range(FOLDS):
            tau, rank, n = conformal([scores[i] for i in calibs[f]])
            thr_info[f] = {"n": n, "rank": rank, "threshold": float(tau)}
            for eid in ids:
                if folds[eid] == f:
                    recs.append({
                        "event_id": eid,
                        "score": scores[eid],
                        "alarm": scores[eid] > tau,
                        "label": labels[eid]["label"],
                        "source": labels[eid].get("source", "natural"),
                    })
        mean_lat = sum(lats) / len(lats) if lats else 0.0
        out[k] = (recs, mean_lat, thr_info)
    return out


def attempts_from(path):
    """Read an attempt manifest CSV with columns event_id,episode_id,policy,fold,label[,calibration_eligible]."""
    attempts, episodes = {}, {}
    for row in _rows(path):
        event = row["event_id"].strip()
        episode = row["episode_id"].strip()
        policy = row["policy"].strip().lower()
        label = row["label"].strip().upper()
        fold = str(row["fold"]).strip()
        if not all((event, episode, policy, fold)) or event in attempts or label not in ("SUCCESS", "FAILURE"):
            raise ValueError(f"Invalid or duplicate manifest entry: {event!r}")
        if episodes.setdefault(episode, (policy, fold)) != (policy, fold):
            raise ValueError(f"Episode spans policies or folds: {episode}")
        eligible = _flag(row["calibration_eligible"]) if "calibration_eligible" in row else (label == "SUCCESS")
        if eligible and label != "SUCCESS":
            raise ValueError(f"Failure marked as calibration success: {event}")
        attempts[event] = dict(
            event_id=event, episode_id=episode, policy=policy,
            label=label, fold=fold, calibration_eligible=eligible,
        )
    if len({r["fold"] for r in attempts.values()}) != FOLDS:
        raise ValueError(f"Expected {FOLDS} episode-grouped folds")
    return attempts


def read_scores(paths, attempts, model):
    """Read per-attempt failure scores and decision-ready times from JSONL or CSV files."""
    scores = {}
    for path in paths:
        for row in _rows(path):
            event = row["event_id"]
            step = int(str(row.get("cutoff_steps") or row["observation_steps"]))
            key = (event, step)
            if key in scores or event not in attempts or step not in CUTOFFS:
                raise ValueError(f"Duplicate or out-of-benchmark prediction: {key}")
            if row.get("gt_label") and row["gt_label"] != attempts[event]["label"]:
                raise ValueError(f"Conflicting label: {key}")
            score = None
            if _flag(row.get("parse_ok", True)) and row.get("failure_score") not in (None, ""):
                score = float(row["failure_score"])
                if not math.isfinite(score) or (model == "ifailsense" and not 0.0 <= score <= 1.0):
                    raise ValueError(f"Invalid {model} failure_score: {key}")
            lat = row.get("calibrated_total_latency_ms")
            if lat in (None, ""):
                lat = row.get("total_latency_ms")
            ready = None
            if lat not in (None, ""):
                lat_f = float(lat)
                if not math.isfinite(lat_f) or lat_f < 0:
                    raise ValueError(f"Invalid latency: {key}")
                ready = step / CONTROL_HZ + lat_f / 1000.0
            scores[key] = (score, ready)
    if not scores:
        raise ValueError("No predictions found")
    return scores


def cross_fit(attempts, scores, model, minimum=MIN_CALIBRATION, cutoffs=CUTOFFS):
    """Cross-fit conformal thresholds across supplied folds per policy and cutoff."""
    thresholds, decisions = [], []
    groups = defaultdict(list)
    for attempt in attempts.values():
        groups[attempt["policy"], attempt["fold"]].append(attempt)
    for (policy, fold), held_out in sorted(groups.items()):
        train = [
            r for (p, f), group in groups.items() if p == policy and f != fold
            for r in group if r["label"] == "SUCCESS"
        ]
        for step in cutoffs:
            pool = [scores.get((r["event_id"], step), (None, None))[0] for r in train if r["calibration_eligible"]]
            valid = sorted(v for v in pool if v is not None)
            rank = math.ceil(0.95 * (len(pool) + 1))
            tau = None
            if len(train) >= minimum and valid and len(valid) == len(pool):
                tau = valid[min(rank, len(valid)) - 1]
            thresholds.append(dict(
                model=model, policy=policy, held_out_fold=fold, cutoff_steps=step,
                n_training_success=len(train), n_calibration=len(pool), n_valid=len(valid),
                nominal_far=0.05, rank=rank, threshold=tau,
            ))
            for row in held_out:
                score, ready = scores.get((row["event_id"], step), (None, None))
                alarm = None if tau is None or score is None else int(score > tau)
                decisions.append(dict(
                    model=model, **row, cutoff_steps=step, failure_score=score,
                    threshold=tau, alarm=alarm, decision_ready_s=ready,
                ))
    return thresholds, decisions


def _rates_and_ci(group, summary):
    episodes = defaultdict(lambda: [0, 0, 0, 0])
    missing = Counter()
    for r in group:
        off = 0 if r["label"] == "FAILURE" else 2
        counts = episodes[r["episode_id"]]
        counts[off + 1] += 1
        if r["alarm"] is None:
            missing[off] += 1
        else:
            counts[off] += r["alarm"]
    values = [episodes[e] for e in sorted(episodes)]
    rng = random.Random(0)
    boot = {0: [], 2: []}
    for _ in range(1000):
        totals = list(map(sum, zip(*(rng.choice(values) for _ in values))))
        for off in boot:
            if totals[off + 1] and not missing[off]:
                boot[off].append(totals[off] / totals[off + 1])
    totals = list(map(sum, zip(*values)))
    for off, name in ((0, "failure_recall"), (2, "false_alarm_rate")):
        num, den = totals[off:off + 2]
        summary[name] = num / den if den and not missing[off] else None
        lo = hi = None
        if sum(v[off + 1] > 0 for v in values) >= 2 and len(boot[off]) > 1:
            draws = sorted(boot[off])
            lo, hi = draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws))]
        summary[name + "_lo95"], summary[name + "_hi95"] = lo, hi


def summaries(decisions):
    """Aggregate per-policy and pooled summary metrics with episode-bootstrap 95% CIs."""
    groups = defaultdict(list)
    for r in decisions:
        for policy in ("ALL", r["policy"]):
            groups[policy, r["cutoff_steps"]].append(r)
    for (policy, step), group in sorted(groups.items()):
        alarms = Counter(r["label"] for r in group if r["alarm"] == 1)
        ready = [r["decision_ready_s"] for r in group if r["decision_ready_s"] is not None and r["alarm"] is not None]
        complete_timing = len(ready) == len(group)
        result = dict(
            model=group[0]["model"], policy=policy, cutoff_steps=step, cutoff_s=step / CONTROL_HZ,
            n_eligible=len(group),
            n_success=sum(r["label"] == "SUCCESS" for r in group),
            n_failure=sum(r["label"] == "FAILURE" for r in group),
            n_failure_alarms=alarms["FAILURE"],
            n_false_alarms=alarms["SUCCESS"],
            n_unavailable=sum(r["alarm"] is None for r in group),
            mean_decision_ready_s=mean(ready) if complete_timing else None,
        )
        _rates_and_ci(group, result)
        yield result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--predictions", required=True, nargs="+", type=Path)
    ap.add_argument("--model", required=True, choices=["qwen7b_ab", "ifailsense", "guardian_vanilla", "guardian_thinking"])
    ap.add_argument("--cutoff-steps", type=int, choices=CUTOFFS)
    ap.add_argument("--min-calibration", type=int, default=MIN_CALIBRATION)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.min_calibration < 1 or args.out.exists():
        ap.error("Use a positive minimum and a new output directory")
    attempts = attempts_from(args.manifest)
    scores = read_scores(args.predictions, attempts, args.model)
    cutoffs = CUTOFFS if args.cutoff_steps is None else (args.cutoff_steps,)
    thresholds, decisions = cross_fit(attempts, scores, args.model, args.min_calibration, cutoffs)
    summary = list(summaries(decisions))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        dest = Path(stage) / "out"
        dest.mkdir()
        for name, recs in (("decisions", decisions), ("thresholds", thresholds), ("summary", summary)):
            with (dest / f"{name}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(recs[0]))
                w.writeheader()
                w.writerows(recs)
        dest.replace(args.out)


if __name__ == "__main__":
    main()

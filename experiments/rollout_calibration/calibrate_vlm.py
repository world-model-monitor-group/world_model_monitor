"""Cross-fit one frozen VLM readout on the Table 3 rollout attempts."""
import argparse
import csv
import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

CUTOFFS = (5, 10, 20)
# Counts in Tables 2 and 3 of the December 6 report.
EXPECTED = {("smolvla", "SUCCESS"): 110, ("smolvla", "FAILURE"): 200,
            ("openvla", "SUCCESS"): 42, ("openvla", "FAILURE"): 337}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".jsonl":
            yield from (json.loads(line) for line in stream if line.strip())
        else:
            yield from csv.DictReader(stream)


def flag(value):
    token = str(value).lower().strip()
    if token not in ("true", "1", "false", "0"):
        raise ValueError(f"Invalid Boolean flag: {value!r}")
    return token in ("true", "1")


def attempts_from(path, subset):
    attempts, episodes = {}, {}
    for row in rows(path):
        event = row["event_id"].strip()
        episode = row["episode_id"].strip()
        policy = row["policy"].strip().lower()
        label = row["label"].strip().upper()
        fold = str(row["fold"]).strip()
        if not all((event, episode, fold)) or event in attempts or (policy, label) not in EXPECTED:
            raise ValueError(f"Invalid or duplicate manifest entry: {event!r}")
        if episodes.setdefault(episode, (policy, fold)) != (policy, fold):
            raise ValueError(f"Episode spans policies or folds: {episode}")
        eligible = label == "SUCCESS"
        if not subset and "calibration_eligible" not in row:
            raise ValueError("Supply calibration_eligible from the baseline's calibration split")
        if "calibration_eligible" in row:
            eligible = flag(row["calibration_eligible"])
        if eligible and label != "SUCCESS":
            raise ValueError(f"Failure marked as calibration success: {event}")
        attempts[event] = dict(event_id=event, episode_id=episode, policy=policy,
                               label=label, fold=fold, calibration_eligible=eligible)
    if len({r["fold"] for r in attempts.values()}) != 2:
        raise ValueError("Expected two supplied episode-grouped folds")
    counts = Counter((r["policy"], r["label"]) for r in attempts.values())
    if not subset and (counts != EXPECTED or len(episodes) != 197):
        raise ValueError(f"Manifest does not match Table 3: {counts}, {len(episodes)} episodes")
    return attempts


def read_scores(paths, attempts, model):
    scores = {}
    for path in paths:
        for row in rows(path):
            event = row["event_id"]
            step = int(str(row.get("cutoff_steps") or row["observation_steps"]))
            key = (event, step)
            if key in scores or event not in attempts or step not in CUTOFFS:
                raise ValueError(f"Duplicate or out-of-benchmark prediction: {key}")
            if row.get("observation_steps") and int(str(row["observation_steps"])) != step:
                raise ValueError(f"Conflicting cutoff: {key}")
            if row.get("gt_label") and row["gt_label"] != attempts[event]["label"]:
                raise ValueError(f"Conflicting label: {key}")
            if model == "qwen-ab":
                if row.get("readout", "score") != "score" or row.get("score_choices", "ab") != "ab":
                    raise ValueError(f"Expected the Qwen A/B score: {key}")
            elif model == "ifailsense":
                if row.get("monitor_family", "ifailsense") != "ifailsense" or row.get(
                        "readout", "classifier_and_vlm_vote") != "classifier_and_vlm_vote":
                    raise ValueError(f"Expected an I-FailSense voting score: {key}")
            elif row.get("specialist") != model or row.get("readout") != "released_prefix_false_minus_true":
                raise ValueError(f"Expected a Guardian Boolean log-probability margin: {key}")
            score = None
            if flag(row.get("parse_ok", True)) and row["failure_score"] not in (None, ""):
                score = float(row["failure_score"])
                if not math.isfinite(score) or (model == "ifailsense" and not 0 <= score <= 1):
                    raise ValueError(f"Invalid {model} failure_score: {key}")
            latency = row.get("total_latency_ms")
            ready = None
            if latency not in (None, ""):
                latency = float(latency)
                if not math.isfinite(latency) or latency < 0:
                    raise ValueError(f"Invalid total_latency_ms: {key}")
                ready = step / 20 + latency / 1000
            scores[key] = (score, ready)
    if not scores:
        raise ValueError("No predictions found")
    return scores


def cross_fit(attempts, scores, model, minimum, cutoffs=CUTOFFS):
    thresholds, decisions = [], []
    groups = defaultdict(list)
    for attempt in attempts.values():
        groups[attempt["policy"], attempt["fold"]].append(attempt)
    for (policy, fold), held_out in sorted(groups.items()):
        train = [r for (p, f), group in groups.items() if p == policy and f != fold
                 for r in group if r["label"] == "SUCCESS"]
        for step in cutoffs:
            pool = [scores.get((r["event_id"], step), (None, None))[0]
                    for r in train if r["calibration_eligible"]]
            valid = sorted(value for value in pool if value is not None)
            # Same capped order statistic and strict tie rule as oracle.conformal.
            rank = math.ceil(.95 * (len(pool) + 1))
            tau = None
            if len(train) >= minimum and valid and len(valid) == len(pool):
                tau = valid[min(rank, len(valid)) - 1]
            thresholds.append(dict(model=model, policy=policy, held_out_fold=fold, cutoff_steps=step,
                                   n_training_success=len(train), n_calibration=len(pool),
                                   n_valid=len(valid), nominal_far=.05, rank=rank, threshold=tau))
            for row in held_out:
                score, ready = scores.get((row["event_id"], step), (None, None))
                alarm = None if tau is None or score is None else int(score > tau)
                decisions.append(dict(model=model, **row, cutoff_steps=step, failure_score=score,
                                      threshold=tau, alarm=alarm, decision_ready_s=ready))
    return thresholds, decisions


def rates_and_ci(group, summary):
    # Resample episodes jointly for both rates, conditional on the out-of-fold decisions.
    episodes = defaultdict(lambda: [0, 0, 0, 0])
    missing = Counter()
    for r in group:
        offset = 0 if r["label"] == "FAILURE" else 2
        counts = episodes[r["episode_id"]]
        counts[offset + 1] += 1
        if r["alarm"] is None:
            missing[offset] += 1
        else:
            counts[offset] += r["alarm"]
    values = [episodes[episode] for episode in sorted(episodes)]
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
        low = high = None
        if sum(v[off + 1] > 0 for v in values) >= 2 and len(boot[off]) > 1:
            draws = sorted(boot[off])
            low = draws[int(.025 * len(draws))]
            high = draws[int(.975 * len(draws))]
        summary[name + "_lo95"], summary[name + "_hi95"] = low, high


def summaries(decisions):
    groups = defaultdict(list)
    for r in decisions:
        for policy in ("ALL", r["policy"]):
            groups[policy, r["cutoff_steps"]].append(r)
    for (policy, step), group in sorted(groups.items()):
        alarms = Counter(r["label"] for r in group if r["alarm"] == 1)
        ready = [r["decision_ready_s"] for r in group if r["decision_ready_s"] is not None
                 and r["alarm"] is not None]
        timely = Counter(r["label"] for r in group if r["alarm"] == 1
                         and r["decision_ready_s"] is not None and r["decision_ready_s"] <= 1)
        complete_timing = len(ready) == len(group)
        result = dict(model=group[0]["model"], policy=policy, cutoff_steps=step, cutoff_s=step / 20,
                      n_eligible=len(group), n_success=sum(r["label"] == "SUCCESS" for r in group),
                      n_failure=sum(r["label"] == "FAILURE" for r in group),
                      n_failure_alarms=alarms["FAILURE"], n_false_alarms=alarms["SUCCESS"],
                      n_unavailable=sum(r["alarm"] is None for r in group),
                      n_timed=len(ready), mean_decision_ready_s=mean(ready) if complete_timing else None,
                      n_failures_alarmed_by_1s=timely["FAILURE"] if complete_timing else None,
                      n_successes_alarmed_by_1s=timely["SUCCESS"] if complete_timing else None)
        rates_and_ci(group, result)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, nargs="+", type=Path)
    parser.add_argument("--model", required=True, choices=["qwen-ab", "ifailsense", "guardian-vanilla", "guardian-thinking"])
    parser.add_argument("--cutoff-steps", type=int, choices=CUTOFFS, help="Evaluate one observation cutoff")
    parser.add_argument("--min-calibration", type=int, default=8)
    parser.add_argument("--allow-subset", action="store_true", help="Disable release counts for fixture runs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.min_calibration < 1 or args.out.exists():
        parser.error("Use a positive minimum and a new output directory")
    try:
        attempts = attempts_from(args.manifest, args.allow_subset)
        scores = read_scores(args.predictions, attempts, args.model)
        cutoffs = CUTOFFS if args.cutoff_steps is None else (args.cutoff_steps,)
        thresholds, decisions = cross_fit(attempts, scores, args.model, args.min_calibration, cutoffs)
        summary = list(summaries(decisions))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Calibration input error: {exc}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        dest = Path(stage) / "results"
        dest.mkdir()
        for filename, records in (("decisions", decisions), ("thresholds", thresholds), ("summary", summary)):
            with (dest / (filename + ".csv")).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
        os.rename(dest, args.out)


if __name__ == "__main__":
    main()

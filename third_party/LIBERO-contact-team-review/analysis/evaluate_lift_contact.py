"""Compare contact verdicts at the lift command and at +0.25, +0.50 and +1.00 s.

Examples:
  python evaluate_lift_contact.py template --dataset shared --monitor pose --out pose_template.csv
  python evaluate_lift_contact.py score --dataset shared --vlm-runs runs/* --out-dir scores
  python evaluate_lift_contact.py score --dataset shared --vlm-runs runs/* --team-predictions pose.csv policy.csv --out-dir scores

One template row represents one eligible attempt and cutoff. For predictions, use CONTACT,
NO_CONTACT, UNCERTAIN or UNAVAILABLE. NO_CONTACT raises a failure alarm. Latency is elapsed
milliseconds from receiving the cutoff's evidence through returning a verdict. Leave it blank if
unmeasured. At evaluation time truth comes from labels.jsonl, independently of the submitted rows.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles

CUTOFFS = (0, 5, 10, 20)
CANONICAL = {"SUCCESS": "CONTACT", "MISMATCH": "NO_CONTACT", "CONTACT": "CONTACT",
             "NO_CONTACT": "NO_CONTACT", "UNCERTAIN": "UNCERTAIN", "UNAVAILABLE": "UNAVAILABLE"}


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def verify(args):
    """Stream-check the frozen benchmark and the original raw files, including every camera frame."""
    seen = set()

    def check(base, name, expected_hash, size=None):
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or (base, rel) in seen:
            raise ValueError(f"Duplicate or invalid checksum path: {name}")
        seen.add((base, rel))
        path = base / rel
        if size is not None and path.stat().st_size != size:
            raise ValueError(f"Size mismatch: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for buf in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(buf)
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"SHA-256 mismatch: {path}")

    frozen = (args.dataset / "SHA256SUMS").read_bytes()
    for line in frozen.decode().splitlines():
        expected, name = line.split("  ", 1)
        check(args.dataset, name, expected)
    n_package = len(seen)
    required = {"queries.jsonl", "labels.jsonl", "attempts.jsonl", "raw_files.jsonl", "dataset_info.json"}
    if not all((args.dataset, Path(name)) in seen for name in required):
        raise ValueError("Frozen package is missing required contact manifests")
    for record in read_jsonl(args.dataset / "raw_files.jsonl"):
        check(args.run, record["path"], record["sha256"], record["size_bytes"])
    n_raw = len(seen) - n_package
    if not n_raw:
        raise ValueError("Raw file manifest is empty")
    print(f"Verified {n_package} benchmark files and {n_raw} source files. "
          f"Dataset SHA-256: {hashlib.sha256(frozen).hexdigest()}")


def load_queries(dataset):
    checksum_path = dataset / "SHA256SUMS"
    checksum_bytes = checksum_path.read_bytes()
    listed = dict(line.split("  ", 1)[::-1] for line in checksum_bytes.decode().splitlines())
    info_bytes = (dataset / "dataset_info.json").read_bytes()
    info = json.loads(info_bytes)
    if (listed.get("dataset_info.json") != hashlib.sha256(info_bytes).hexdigest()
            or info.get("protocol") != "target_contact_by_lift_v1" or info.get("control_hz") != 20):
        raise ValueError("Expected the frozen 20 Hz target_contact_by_lift_v1 dataset")
    if listed.get("queries.jsonl") != hashlib.sha256((dataset / "queries.jsonl").read_bytes()).hexdigest():
        raise ValueError("queries.jsonl does not match the frozen dataset")
    queries = {}
    for q in read_jsonl(dataset / "queries.jsonl"):
        key = (q["event_id"], q["cutoff_steps"])
        frames = q["frame_steps"]
        if (key in queries or key[1] not in CUTOFFS or q["observation_step"] != q["lift_step"] + key[1]
                or q["close_step"] > q["lift_step"]
                or frames != [q["close_step"], (q["close_step"] + q["lift_step"]) // 2,
                              q["lift_step"], q["observation_step"]]):
            raise ValueError(f"Invalid query {key}")
        queries[key] = q
    if not queries:
        raise ValueError("The dataset contains no eligible contact queries")
    return queries, hashlib.sha256(checksum_bytes).hexdigest(), listed


def load_labels(dataset, queries, listed):
    path = dataset / "labels.jsonl"
    if listed.get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("labels.jsonl does not match the frozen dataset")
    truth = {}
    for row in read_jsonl(path):
        event = row["event_id"]
        if event in truth or row["label"] not in {"SUCCESS", "FAILURE"}:
            raise ValueError(f"Duplicate event or invalid contact label: {event}")
        truth[event] = row
    if set(truth) != {i for i, _ in queries}:
        raise ValueError("Labels and eligible queries describe different attempts")
    for (i, _), q in queries.items():
        if any(q[name] != truth[i][name] for name in ("episode", "close_step", "lift_step")):
            raise ValueError(f"Attempt timing or episode differs across manifests: {i}")
    return truth


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def template(args):
    qs, digest, _ = load_queries(args.dataset)
    if args.out.exists():
        raise ValueError(f"Template output already exists: {args.out}")
    write_csv(args.out, ({"dataset_sha256": digest, "monitor": args.monitor, "event_id": i,
                         "cutoff_steps": k, "observation_step": q["observation_step"],
                         "classification": "", "total_latency_ms": ""}
                        for (i, k), q in qs.items()))
    print(f"Wrote {len(qs)} eligible rows to {args.out}")


def load_predictions(args, qs, digest):
    by_method = defaultdict(dict)

    def store(method, r, vlm=False):
        method = method.strip()
        if not method:
            raise ValueError("Missing monitor name")
        key = (r["event_id"], int(r["cutoff_steps"]))
        if key not in qs or key in by_method[method]:
            raise ValueError(f"{method}: duplicate or ineligible query {key}")
        if int(r["observation_step"]) != qs[key]["observation_step"]:
            raise ValueError(f"{method}: mismatched observation time at {key}")
        if vlm and r["frame_steps"] != qs[key]["frame_steps"]:
            raise ValueError(f"{method}: mismatched camera frames at {key}")
        raw = r["classification"].strip()
        if vlm and type(r.get("parse_ok")) is not bool:
            raise ValueError(f"{method}: missing parse status for {key}")
        if vlm and not r["parse_ok"]:
            pred = "INVALID"
        elif raw in CANONICAL:
            pred = CANONICAL[raw]
        else:
            raise ValueError(f"{method}: invalid verdict {raw!r} at {key}")
        ms = r.get("total_latency_ms")
        latency = None if ms in (None, "") else float(ms) / 1000
        if latency is not None and (not math.isfinite(latency) or latency < 0):
            raise ValueError(f"{method}: invalid latency at {key}")
        by_method[method][key] = (pred, latency)

    used = set()
    for folder in args.vlm_runs:
        cfg = json.loads((folder / "run_config.json").read_text())
        method = cfg["model"]
        if method in used or cfg["dataset_sha256"] != digest:
            raise ValueError(f"Duplicate model or incompatible dataset at {folder}")
        used.add(method)
        by_method[method] = {}
        for row in read_jsonl(folder / "predictions.jsonl"):
            store(method, row, vlm=True)
    for path in args.team_predictions:
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["dataset_sha256"] != digest or r["monitor"].strip() in used:
                    raise ValueError(f"Dataset mismatch or method name overlaps with a VLM at {path}")
                store(r["monitor"], r)
    if not by_method:
        raise ValueError("Supply at least one VLM run or team prediction file")
    for method, predictions in by_method.items():
        missing = qs.keys() - predictions.keys()
        if missing and not args.allow_partial:
            raise ValueError(f"{method}: {len(missing)} eligible predictions missing, including {min(missing)}")
    return by_method


def metrics(counts, draws):
    # Vectors per episode contain: all, correct, no-contact cases, true alarms, contact cases, false alarms.
    def ratios(total):
        return [total[n] / total[d] if total[d] else None for n, d in ((1, 0), (3, 2), (5, 4))]
    names = ("accuracy", "failure_recall", "false_alarm_rate")
    denoms = (0, 2, 4)
    zeros = (0,) * 6
    totals = list(map(sum, zip(*counts))) if counts else zeros
    result = {}
    samples = [[], [], []]
    variable = [sum(row[d] > 0 for row in counts) >= 2 for d in denoms]
    if any(variable):
        rng = random.Random(2026)
        for _ in range(draws):
            values = ratios(list(map(sum, zip(*rng.choices(counts, k=len(counts))))))
            for i, value in enumerate(values):
                if variable[i] and value is not None:
                    samples[i].append(value)
    for i, (name, value) in enumerate(zip(names, ratios(totals))):
        cuts = quantiles(samples[i], n=40, method="inclusive") if len(samples[i]) > 1 else []
        result.update({name: value, name + "_lo95": cuts[0] if cuts else None,
                       name + "_hi95": cuts[-1] if cuts else None})
    return result


def summarize(qs, labels, by_method, digest, draws):
    groups = defaultdict(list)
    all_cutoffs = {i for i in labels if all((i, k) in qs for k in CUTOFFS)}
    for key in qs:
        i, k = key
        t = labels[i]
        for policy, setting in (("ALL", "ALL"), (t["policy"], "ALL"), (t["policy"], t["setting"])):
            groups["eligible_at_cutoff", policy, setting, k].append(key)
            if i in all_cutoffs:
                groups["same_four_cutoffs", policy, setting, k].append(key)
    for method, preds in sorted(by_method.items()):
        for (cohort, policy, setting, k), keys in sorted(groups.items()):
            counts, times = Counter(), []
            episodes = defaultdict(lambda: [0] * 6)
            for key in keys:
                truth = labels[key[0]]
                failed = truth["label"] == "FAILURE"
                pred, sec = preds.get(key, ("MISSING", None))
                correct = pred == ("NO_CONTACT" if failed else "CONTACT")
                alarm = pred == "NO_CONTACT"
                v = episodes[truth["episode"]]
                v[0] += 1
                v[1] += correct
                v[2] += failed
                v[3] += alarm and failed
                v[4] += not failed
                v[5] += alarm and not failed
                counts[pred] += 1
                if sec is not None:
                    ready = k / 20 + sec
                    times.append(ready)
                    if alarm and ready <= 1:
                        counts["timely_failure" if failed else "timely_success"] += 1
            complete = not (counts["MISSING"] or counts["UNAVAILABLE"])
            n, good, failures, caught, successes, false = map(sum, zip(*episodes.values()))
            timed = complete and len(times) == n
            yield dict(dataset_sha256=digest, monitor=method, cohort=cohort, policy=policy, setting=setting,
                       cutoff_steps=k, cutoff_s=k/20, n_eligible=n, n_episodes=len(episodes),
                       n_contact=successes, n_no_contact=failures, n_correct=good, n_failure_alarms=caught,
                       n_false_alarms=false, n_abstain=counts["UNCERTAIN"], n_invalid=counts["INVALID"],
                       n_missing=counts["MISSING"], n_unavailable=counts["UNAVAILABLE"],
                       **metrics(list(episodes.values()) if complete else [], draws),
                       n_timed=len(times), mean_decision_ready_s=mean(times) if times else None,
                       n_failures_alarmed_by_1s=counts["timely_failure"] if timed else None,
                       n_successes_alarmed_by_1s=counts["timely_success"] if timed else None)


def first_correct(qs, labels, by_method, digest):
    per_event = defaultdict(list)
    for i, k in qs:
        per_event[i].append(k)
    for method, preds in sorted(by_method.items()):
        for event, ks in sorted(per_event.items()):
            t = labels[event]
            expected = "CONTACT" if t["label"] == "SUCCESS" else "NO_CONTACT"
            correct, ready, fifo_ready = [], [], []
            first_alarm, clock, complete_timing, changed = None, 0.0, True, False
            complete = True
            for k in sorted(ks):
                pred, sec = preds.get((event, k), ("MISSING", None))
                if pred in ("MISSING", "UNAVAILABLE"):
                    complete = False
                if sec is None:
                    complete_timing = False
                else:
                    clock = max(clock, k / 20) + sec
                if pred == "NO_CONTACT" and first_alarm is None:
                    first_alarm = k
                if pred == expected:
                    correct.append(k)
                    if sec is not None:
                        ready.append(k / 20 + sec)
                    if complete_timing:
                        fifo_ready.append(clock)
                elif correct and pred in ("NO_CONTACT", "CONTACT"):
                    changed = True
            yield dict(dataset_sha256=digest, monitor=method, event_id=event, episode=t["episode"],
                       policy=t["policy"], setting=t["setting"], label=t["label"], n_eligible=len(ks),
                       all_predictions_available=complete,
                       ever_correct=bool(correct) if complete else None,
                       first_correct_cutoff_steps=min(correct) if complete and correct else None,
                       first_correct_independent_s=min(ready) if complete and correct and len(ready)==len(correct) else None,
                       first_correct_fifo_s=fifo_ready[0] if complete and fifo_ready else None,
                       later_incorrect_verdict=changed if complete and correct else None,
                       first_failure_alarm_cutoff_steps=first_alarm if complete else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("template", help="write a label-free CSV template for another monitor")
    p.add_argument("--monitor", required=True)
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score", help="score per-query VLM and/or teammate predictions")
    v = sub.add_parser("verify", help="stream-verify a shared benchmark and its original raw run")
    v.add_argument("--run", required=True, type=Path)
    for item in (p, s, v):
        item.add_argument("--dataset", type=Path, required=True)
    s.add_argument("--vlm-runs", type=Path, nargs="+", default=[])
    s.add_argument("--team-predictions", type=Path, nargs="+", default=[])
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--draws", type=int, default=2000)
    s.add_argument("--allow-partial", action="store_true", help="show missing counts, withhold incomplete rates")
    args = parser.parse_args()
    if args.action == "template":
        return template(args)
    if args.action == "verify":
        return verify(args)
    if args.draws < 2:
        parser.error("--draws must be at least two")
    qs, digest, listed = load_queries(args.dataset)
    labels = load_labels(args.dataset, qs, listed)
    preds = load_predictions(args, qs, digest)
    write_csv(args.out_dir / "comparison.csv", summarize(qs, labels, preds, digest, args.draws))
    write_csv(args.out_dir / "first_correct.csv", first_correct(qs, labels, preds, digest))
    n_all = sum(all((i, k) in qs for k in CUTOFFS) for i in labels)
    print(f"Scored {len(preds)} monitors on {len(labels)} attempts and {len(qs)} eligible checks. "
          f"Attempts eligible at all four cutoffs: {n_all}.")


if __name__ == "__main__":
    main()

"""Policy-monitor verdicts for a shared attempt set, as the prediction files its scorer reads.

    python -m policy.shared --dataset <shared-dataset> --run <baseline-run> --out <dir> [--mode cross|normal]

Run from the repo root. <shared-dataset> is the frozen export (queries.jsonl, labels.jsonl, SHA256SUMS);
<baseline-run> is the libero_baseline run it was exported from (states/*.npz with chunk logging, episodes*.jsonl).

Each query (event_id, cutoff_steps) names an episode, its close step and an observation step. The monitor reads
that episode's state log from the close through the observation step (policy/signals.py), thresholds come from
other episodes' successes (policy/calibrate.py), and an alarm is written as NO_CONTACT, no alarm as CONTACT,
no threshold or an unsupported term as UNAVAILABLE. Nothing here depends on how the dataset defines success or
where it anchors the clock: both are read from the dataset.

Writes to <dir>:
  <monitor>.csv      one per monitor, the scorer's template columns, one row per query in the dataset's order
  scores.csv         raw score, threshold and alarm per query and term (no labels)
  calibration.json   the split, pool sizes, thresholds, constants and input hashes

Monitors: policy.plan, policy.step, policy.entropy, policy.motion, policy.combined (the midterm's definitions),
policy.overlap, policy.entropy_peak (added), proprio.gripper (finger-opening floor). In `normal` mode the names
end in `.normal_cal` so both modes can be scored together.

total_latency_ms = this script's scoring time for the query, plus the policy's mean per-step inference time for the
terms that read the policy's output at the observation step (the policy must finish that forward pass first; the
monitor adds no model). motion and gripper read state only.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import calibrate, signals

COLUMNS = ("dataset_sha256", "monitor", "event_id", "cutoff_steps", "observation_step", "classification",
           "total_latency_ms")
MONITOR = {t: ("proprio.gripper" if t == "gripper" else f"policy.{t}") for t in calibrate.TERMS}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(dataset):
    """(queries in file order, {event_id: label}, dataset digest); the digest is the scorer's: sha256(SHA256SUMS)."""
    sums = dataset / "SHA256SUMS"
    listed = dict(line.split("  ", 1)[::-1] for line in sums.read_text().splitlines())
    for name in ("queries.jsonl", "labels.jsonl"):
        if listed.get(name) != sha256(dataset / name):
            raise ValueError(f"{name} does not match the dataset's SHA256SUMS")
    queries = read_jsonl(dataset / "queries.jsonl")
    keys = [(q["event_id"], q["cutoff_steps"]) for q in queries]
    if not queries or len(set(keys)) != len(keys):
        raise ValueError("queries.jsonl is empty or repeats an (event_id, cutoff_steps) pair")
    labels = {r["event_id"]: r["label"] for r in read_jsonl(dataset / "labels.jsonl")}
    if {i for i, _ in keys} - labels.keys():
        raise ValueError("labels.jsonl is missing queried attempts")
    return queries, labels, sha256(sums)


def load_windows(run, queries):
    """({(event_id, cutoff): window}, {key: seconds spent building the window})."""
    by_episode = {}
    for q in queries:
        by_episode.setdefault(q["episode"], []).append(q)
    windows, seconds = {}, {}
    for name, qs in sorted(by_episode.items()):
        with np.load(run / "states" / f"{name}.npz") as d:
            if "chunk" not in d.files:
                sys.exit(f"{name}.npz has no chunk log: rerun libero_baseline.py without --no-chunk-log")
            states = {key: d[key] for key in signals.INPUT_KEYS}
        for q in qs:
            if q["event_id"].rsplit("__j", 1)[0] != name or q["observation_step"] >= len(states["eef_pos"]):
                raise ValueError(f"query {q['event_id']} does not fit episode {name}")
            t0 = time.perf_counter()
            key = (q["event_id"], q["cutoff_steps"])
            windows[key] = signals.window(states, q["close_step"], q["observation_step"])
            seconds[key] = time.perf_counter() - t0
    return windows, seconds


def policy_step_ms(run):
    """{policy: mean policy inference milliseconds per step} over the run's valid episodes."""
    from libero_baseline import read_episodes

    per = {}
    for e in read_episodes(run).values():
        if e.get("steps"):
            per.setdefault(e["policy"], []).append(1000 * e["policy_s"] / e["steps"])
    return {p: sum(v) / len(v) for p, v in per.items()}


def scoring_ms(windows, seconds):
    """{key: milliseconds to build the window and compute every signal on it} (the gain does not change the cost)."""
    out = {}
    for key, w in windows.items():
        t0 = time.perf_counter()
        signals.raw(w, 1.0)
        signals.opening(w)
        out[key] = 1000 * (seconds[key] + time.perf_counter() - t0)
    return out


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def export(dataset, run, out, mode="cross", folds=calibrate.FOLDS):
    queries, labels, digest = load_dataset(dataset)
    windows, seconds = load_windows(run, queries)
    records, info = calibrate.run(windows, labels, mode, folds)
    cost, step_ms = scoring_ms(windows, seconds), policy_step_ms(run)
    by = {(r["event_id"], r["cutoff_steps"], r["term"]): r for r in records}
    suffix = ".normal_cal" if mode == "normal" else ""
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for term in calibrate.TERMS:
        name = MONITOR[term] + suffix
        rows = []
        for q in queries:
            key = (q["event_id"], q["cutoff_steps"])
            r = by[(*key, term)]
            if r["alarm"] is None:
                verdict, latency = "UNAVAILABLE", ""
            else:
                verdict = "NO_CONTACT" if r["alarm"] else "CONTACT"
                extra = step_ms.get(calibrate.parts(key[0])[0], 0.0) if term in signals.NEEDS_POLICY_STEP else 0.0
                latency = round(cost[key] + extra, 3)
            rows.append({"dataset_sha256": digest, "monitor": name, "event_id": key[0], "cutoff_steps": key[1],
                         "observation_step": q["observation_step"], "classification": verdict,
                         "total_latency_ms": latency})
        write_csv(out / f"{name}.csv", COLUMNS, rows)
        counts[name] = {v: sum(r["classification"] == v for r in rows) for v in ("CONTACT", "NO_CONTACT", "UNAVAILABLE")}
    write_csv(out / "scores.csv", ("monitor", "event_id", "cutoff_steps", "score", "threshold", "alarm", "reason"),
              ({"monitor": MONITOR[r["term"]] + suffix, **{k: ("" if r[k] is None else r[k]) for k in
                ("event_id", "cutoff_steps", "score", "threshold", "alarm", "reason")}} for r in records))
    here = Path(__file__).parent
    record = {"dataset": str(dataset), "dataset_sha256": digest, "baseline_run": str(run),
              "n_queries": len(queries), "n_attempts": len({q["event_id"] for q in queries}),
              "label_counts": {v: sum(labels[i] == v for i in {q["event_id"] for q in queries})
                               for v in sorted(set(labels.values()))},
              "split": calibrate.SPLIT[mode], "min_success": calibrate.MIN_SUCCESS,
              "constants": {"overlap_ema_alpha": signals.ALPHA, "overlap_v_min": signals.V_MIN,
                            "entropy_peak_window_steps": signals.PEAK_W},
              "inputs_read": list(signals.INPUT_KEYS), "policy_step_ms": step_ms,
              "verdict_counts": counts, "calibration": info,
              "code_sha256": {p.name: sha256(p) for p in sorted(here.glob("*.py"))}}
    (out / "calibration.json").write_text(json.dumps(record, indent=2) + "\n")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="frozen shared dataset directory")
    ap.add_argument("--run", type=Path, required=True, help="libero_baseline run the dataset was exported from")
    ap.add_argument("--out", type=Path, required=True, help="directory for the prediction files")
    ap.add_argument("--mode", choices=("cross", "normal"), default="cross")
    ap.add_argument("--folds", type=int, default=calibrate.FOLDS)
    args = ap.parse_args()
    for name, c in export(args.dataset, args.run, args.out, args.mode, args.folds).items():
        print(f"{name:<34} CONTACT {c['CONTACT']:>4}  NO_CONTACT {c['NO_CONTACT']:>4}  UNAVAILABLE {c['UNAVAILABLE']:>4}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Rebuild and check the Table 3 policy folds from the v1.0-data predictions archive."""
import argparse
import csv
import io
import json
import math
import tarfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from calibrate_vlm import CUTOFFS, EXPECTED


def release_folds(attempts):
    """Match v1.0-data oracle.balanced_split called per policy with success as positive."""
    episodes = defaultdict(list)
    for event, row in attempts.items():
        episodes[row["episode_id"]].append(event)
    folds = {}
    for policy in ("smolvla", "openvla"):
        ordered = []
        for episode, events in episodes.items():
            if attempts[events[0]]["policy"] == policy:
                positives = sum(attempts[i]["label"] == "SUCCESS" for i in events)
                ordered.append((-positives, -len(events), zlib.crc32(episode.encode()), events))
        counts = [(0, 0), (0, 0)]
        for neg_pos, neg_total, _, events in sorted(ordered, key=lambda group: group[:3]):
            fold = min(range(2), key=lambda f: (counts[f], f))
            counts[fold] = (counts[fold][0] - neg_pos, counts[fold][1] - neg_total)
            folds.update((event, fold) for event in events)
    return folds


def build_manifest(path):
    root = "monitor_predictions/policy_monitor/"
    with tarfile.open(path, mode="r:*") as archive:
        with archive.extractfile(root + "run.json") as f:
            config = json.load(f)["config"]
        with io.TextIOWrapper(archive.extractfile(root + "event_scores.csv"), encoding="utf-8") as f:
            native = [r for r in csv.DictReader(f) if r["condition"] == "thresholds=cross-fitted"
                      and r["monitor"] in ("policy.plan", "policy.entropy")]
    if config["threshold_pct"] != 95 or config["folds"] != 2 or config["min_success"] != 8:
        raise ValueError("Unexpected calibration settings in the release policy run")
    attempts, scores = {}, {}
    for r in native:
        event = r["event_id"]
        episode, step = event.rsplit("__j", 1)
        policy = episode.split("__")[0]
        if not step.isdigit() or r["monitor"] != {"smolvla": "policy.plan", "openvla": "policy.entropy"}[policy]:
            raise ValueError(f"Unexpected native policy row for {event}")
        attempt = dict(event_id=event, episode_id=episode, policy=policy, label=r["label"])
        if attempts.setdefault(event, attempt) != attempt:
            raise ValueError(f"Inconsistent metadata for {event}")
        key = (event, int(r["cutoff_steps"]))
        if key in scores:
            raise ValueError(f"Duplicate released decision: {key}")
        scores[key] = (float(r["score"]), float(r["threshold"]))
    counts = Counter((r["policy"], r["label"]) for r in attempts.values())
    if counts != EXPECTED or len({r["episode_id"] for r in attempts.values()}) != 197:
        raise ValueError(f"Input does not match the published cohort: {counts}")
    if set(scores) != {(i, k) for i in attempts for k in CUTOFFS}:
        raise ValueError("Input does not cover exactly three cutoffs for every native-policy attempt")
    folds = release_folds(attempts)
    # Independent check: for every held-out decision reproduce its published
    # threshold from the opposite fold's released native-policy scores.
    for policy, term in (("smolvla", "plan"), ("openvla", "entropy")):
        for held_out in (0, 1):
            train = [i for i, r in attempts.items() if r["policy"] == policy and
                     r["label"] == "SUCCESS" and folds[i] != held_out]
            test = [i for i, r in attempts.items() if r["policy"] == policy and folds[i] == held_out]
            for k in CUTOFFS:
                saved = config["calibration"]["cross_fitted"][policy][f"k={k},fold={held_out}"][term]
                rank = math.ceil(.95 * (len(train) + 1))
                if (saved["n"], saved["rank"]) != (len(train), rank):
                    raise ValueError(f"Calibration count or rank differs for {policy}, fold {held_out}, step {k}")
                threshold = sorted(scores[i, k][0] for i in train)[min(len(train), rank) - 1]
                if any(scores[i, k][1] != threshold for i in test):
                    raise ValueError(f"Rebuilt threshold differs for {policy}, fold {held_out}, step {k}")
    return [dict(**attempts[i], fold=folds[i], calibration_eligible=attempts[i]["label"] == "SUCCESS")
            for i in sorted(attempts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Path for a new manifest CSV")
    args = parser.parse_args()
    manifest = build_manifest(args.predictions_archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Verified {len(manifest) * len(CUTOFFS)} native-policy thresholds; wrote {args.out}")


if __name__ == "__main__":
    main()

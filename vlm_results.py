"""Import VLM prediction logs into this repository's common results format.

The inference entry points are :mod:`vlm_run` (Qwen) and
:mod:`vlm_run_specialist` (Guardian / I-FailSense).  They write one JSON object
per event.  This script deliberately reads the ground-truth label from the
frozen dataset, never from the model log, and converts every run to the same
``event_scores.csv`` and long-form ``metrics.csv`` used by the pose monitors.

Example::

    python vlm_results.py data/events_v1 \
      outputs/vlm/qwen7b_direct_agent_wrist_t05 \
      outputs/vlm/guardian_thinking_aw_t05
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from results import Run, dataset_ref, wilson_ci, write_tables
from vlm_dataset import dataset_digest, load_monitor_dataset


TABLES = [
    {
        "name": "headline",
        "query": "group == 'all' and metric in ['accuracy', 'failure_recall', "
                 "'false_alarm_rate', 'f1', 'decision_ready_s']",
        "index": ["subject", "condition"],
        "columns": ["cutoff_steps", "metric"],
        "caption": ("VLM action-effect monitor results. Decision-ready time is observation cutoff plus "
                    "measured preprocessing and inference."),
        "percent": False,
        "ci": False,
        "order": [5, 10, 20],
    },
    {
        "name": "operational",
        "query": "group == 'all' and metric in ['actionable_failure_recall_by_1s', "
                 "'actionable_false_alarm_rate_by_1s']",
        "index": ["subject", "condition"],
        "columns": ["cutoff_steps", "metric"],
        "caption": ("Operational VLM alarms available by the one-second action deadline, including "
                    "measured model processing time."),
        "percent": True,
        "ci": False,
        "order": [5, 10, 20],
    },
    {
        "name": "by_event_type",
        "query": "group.str.startswith('event_type=') and metric in ['accuracy', 'failure_recall', "
                 "'false_alarm_rate', 'f1']",
        "index": ["subject", "condition", "group"],
        "columns": ["cutoff_steps", "metric"],
        "caption": "VLM results on the shared scripted dataset, separated into grasp and transport events.",
        "percent": False,
        "ci": False,
        "order": [5, 10, 20],
    },
]


def _load_dataset(dataset_dir: Path) -> dict[str, dict]:
    _, inputs, labels, _ = load_monitor_dataset(dataset_dir)
    return {event["event_id"]: {**event, **labels[event["event_id"]]} for event in inputs}


def _subject(config: dict) -> str:
    if config.get("specialist"):
        return config["specialist"]
    model = config.get("model", "unknown")
    return "qwen2.5-vl-7b" if "Qwen2.5-VL-7B" in model else model.split("/")[-1].lower()


def _condition(config: dict) -> str:
    cameras = "+".join(config.get("cameras", ["agentview", "wrist"]))
    crop = config.get("crop_mode", "none")
    input_name = "fixed_crop" if crop != "none" else "full"
    prompt = config.get("prompt_version")
    parts = [f"cameras={cameras}", f"input={input_name}"]
    if prompt:
        parts.append(f"prompt={prompt}{config.get('variant', '')}")
    return ",".join(parts)


def _latency_s(prediction: dict) -> float:
    if prediction.get("total_latency_ms") is not None:
        return float(prediction["total_latency_ms"]) / 1000.0
    if prediction.get("latency_ms") is not None:
        return float(prediction["latency_ms"]) / 1000.0
    return 0.0


def _load_predictions(run_dir: Path, events: dict[str, dict], expected_digest: str | None = None) -> tuple[dict, list[dict]]:
    config_path, predictions_path = run_dir / "run_config.json", run_dir / "predictions.jsonl"
    if not config_path.is_file() or not predictions_path.is_file():
        raise SystemExit(f"{run_dir}: expected run_config.json and predictions.jsonl")
    config = json.loads(config_path.read_text())
    if expected_digest and config.get("dataset_sha256") != expected_digest:
        raise SystemExit(f"{run_dir}: prediction dataset hash does not match the shared pose/VLM dataset")
    rows, seen = [], set()
    for line_number, line in enumerate(predictions_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        prediction = json.loads(line)
        event_id = prediction["event_id"]
        if event_id in seen:
            raise SystemExit(f"{predictions_path}:{line_number}: duplicate {event_id}")
        if event_id not in events:
            raise SystemExit(f"{predictions_path}:{line_number}: unknown {event_id}")
        seen.add(event_id)
        rows.append(prediction)
    if seen != set(events):
        raise SystemExit(f"{run_dir}: predictions cover {len(seen)}/{len(events)} events")
    return config, rows


def _ratio(successes: int, n: int) -> float:
    return successes / n if n else math.nan


def _metric_rows(events: dict[str, dict], predictions: list[dict], cutoff: int,
                 negative_policy: str = "all_success", dataset_name: str = "events_v1") -> tuple[list[dict], dict]:
    if negative_policy not in ("all_success", "natural_success"):
        raise ValueError(f"unknown negative policy {negative_policy}")
    decided, units = [], []
    for prediction in predictions:
        event = events[prediction["event_id"]]
        classification = prediction.get("classification")
        parse_ok = prediction.get("parse_ok", True)
        alarm = classification == "MISMATCH"
        if parse_ok and classification in ("SUCCESS", "MISMATCH"):
            decided.append((event, alarm, _latency_s(prediction)))
        units.append({
            "monitor": "vlm", "dataset": dataset_name, "event_id": event["event_id"],
            "condition": "prediction", "cutoff_steps": cutoff,
            "score": float(alarm) if parse_ok else None, "threshold": 0.5,
            "alarm": alarm if parse_ok else None, "label": event["label"],
            "source": event.get("source", ""), "inference_s": _latency_s(prediction),
        })
    failures = [(e, a, t) for e, a, t in decided if e["label"] == "FAILURE"]
    successes_all = [(e, a, t) for e, a, t in decided if e["label"] == "SUCCESS"]
    successes = [row for row in successes_all
                 if negative_policy == "all_success" or row[0].get("source") == "natural"]
    held_faults = [row for row in successes_all if row[0].get("source") != "natural"]
    tp = sum(a for _, a, _ in failures)
    fp = sum(a for _, a, _ in successes)
    fn, tn = len(failures) - tp, len(successes) - fp
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, len(failures))
    far = _ratio(fp, len(successes))
    primary = failures + successes
    accuracy = _ratio(tp + tn, len(primary))
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    latencies = [_latency_s(prediction) for prediction in predictions]
    mean_latency = sum(latencies) / len(latencies)
    deadline = 1.0
    ready_failure = sum(a and cutoff / 20.0 + t <= deadline for _, a, t in failures)
    ready_false = sum(a and cutoff / 20.0 + t <= deadline for _, a, t in successes)
    metrics = {
        "accuracy": (accuracy, wilson_ci(tp + tn, len(primary)), len(primary)),
        "precision": (precision, wilson_ci(tp, tp + fp), tp + fp),
        "failure_recall": (recall, wilson_ci(tp, len(failures)), len(failures)),
        "false_alarm_rate": (far, wilson_ci(fp, len(successes)), len(successes)),
        "f1": (f1, (None, None), len(primary)),
        "coverage": (_ratio(len(decided), len(events)), wilson_ci(len(decided), len(events)), len(events)),
        "inference_s": (mean_latency, (None, None), len(decided)),
        "decision_ready_s": (cutoff / 20.0 + mean_latency, (None, None), len(decided)),
        "actionable_failure_recall_by_1s": (_ratio(ready_failure, len(failures)),
                                              wilson_ci(ready_failure, len(failures)), len(failures)),
        "actionable_false_alarm_rate_by_1s": (_ratio(ready_false, len(successes)),
                                                wilson_ci(ready_false, len(successes)), len(successes)),
    }
    if held_faults:
        held_alarms = sum(alarm for _, alarm, _ in held_faults)
        metrics["held_fault_alarm_rate"] = (_ratio(held_alarms, len(held_faults)),
                                             wilson_ci(held_alarms, len(held_faults)), len(held_faults))
    return units, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--negative_policy", choices=("auto", "all_success", "natural_success"),
                        default="auto", help="auto matches oracle.py on data/events and preserves events_v1 scoring")
    args = parser.parse_args()

    events = _load_dataset(args.dataset_dir)
    paired_pose_dataset = (args.dataset_dir / "poses.jsonl").is_file()
    expected_digest = dataset_digest(args.dataset_dir) if paired_pose_dataset else None
    dataset_name = args.dataset_dir.name
    negative_policy = args.negative_policy
    if negative_policy == "auto":
        negative_policy = "natural_success" if paired_pose_dataset else "all_success"
    split = "test" if paired_pose_dataset else "dev"
    tag = args.tag or dataset_name
    run = Run.start(
        "vlm_monitor", tag,
        config={"uncertain_policy": "excluded", "action_deadline_s": 1.0,
                "negative_policy": negative_policy, "paired_pose_dataset": paired_pose_dataset,
                "prediction_runs": [str(path) for path in args.run_dirs]},
        datasets=[dataset_ref(dataset_name, args.dataset_dir)],
        protocol=(("The exact scripted grasp/transport events used by oracle and FoundationPose. "
                   "Inference reads inputs.jsonl only; labels are joined after prediction. Natural SUCCESS "
                   "events are negatives and injected faults that remain SUCCESS are held faults.")
                  if paired_pose_dataset else
                  ("Frozen OpenVLA grasp events. Each cutoff is queried independently with no future frames. "
                   "Ground truth comes only from simulator labels. events_v1 is a development set because "
                   "Qwen prompt/crop choices were revised after inspecting earlier runs.")),
        hardware="mixed; read from imported run logs",
    )
    all_units = []
    for run_dir in args.run_dirs:
        config, predictions = _load_predictions(run_dir, events, expected_digest)
        cutoff = int(config.get("cutoff_steps") or 20)
        units, metrics = _metric_rows(events, predictions, cutoff, negative_policy, dataset_name)
        subject, condition = _subject(config), _condition(config)
        for unit in units:
            unit["monitor"], unit["condition"] = subject, condition
        all_units.extend(units)
        notes = "exploratory" if config.get("exploratory") else ("paired held-out set" if split == "test"
                                                                  else "development set")
        groups = {"all": set(events)}
        for event_type in sorted({event["event_type"] for event in events.values()}):
            groups[f"event_type={event_type}"] = {
                event_id for event_id, event in events.items() if event["event_type"] == event_type}
        for group, ids in groups.items():
            if group == "all":
                group_metrics = metrics
            else:
                sub_events = {event_id: events[event_id] for event_id in ids}
                sub_predictions = [row for row in predictions if row["event_id"] in ids]
                _, group_metrics = _metric_rows(sub_events, sub_predictions, cutoff, negative_policy,
                                                dataset_name)
            for metric, (value, ci, n) in group_metrics.items():
                if math.isnan(value):
                    continue
                run.add_metric(dataset=dataset_name, split=split, subject_type="monitor",
                               subject=subject, condition=condition, group=group,
                               cutoff_steps=cutoff, metric=metric, value=value, ci=ci, n=n,
                               notes=notes)
    run.write_units("event_scores", all_units)
    run_dir = run.finish()
    out = write_tables([run_dir], TABLES, "vlm_monitor")
    print(f"tables -> {out}\nwrote {run_dir}")


if __name__ == "__main__":
    main()

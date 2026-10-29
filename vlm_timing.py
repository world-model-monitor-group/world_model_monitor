"""Evaluate when a monitor first raises a failure alarm across separate cutoff runs.

Each input run must contain the same events and exactly one positive cutoff_steps value in
run_config.json. A MISMATCH is an alarm; UNCERTAIN and parse failures are not alarms in the primary
analysis. Metrics are cumulative because a deployed robot would react to the first alarm.

Example:
    python vlm_timing.py --dataset_dir $WORK/events_v1 \
      --runs $RUNS/model_t05 $RUNS/model_t10 $RUNS/model_t20 \
      --out_dir $WORK/results/timing
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict

CONTROL_HZ = 20


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def is_alarm(pred):
    return bool(pred.get("parse_ok")) and pred.get("classification") == "MISMATCH"


def safe_div(num, den):
    return num / den if den else float("nan")


def load_visibility_annotations(path, expected_ids, valid_cutoffs, expected_dataset_sha256=None,
                                blind_id_map=None):
    """Load blinded human judgments and reduce multiple reviewers by majority vote.

    Accepted judgments are SUCCESS, FAILURE, and UNCLEAR. Blank template rows are ignored. A tied
    vote becomes UNCLEAR rather than forcing a conclusion.
    """
    if not path:
        return {}, {}
    votes = defaultdict(list)
    with open(path, newline="") as stream:
        for line_number, row in enumerate(csv.DictReader(stream), 2):
            event_id = str(row.get("event_id", "")).strip()
            blind_id = str(row.get("blind_id", "")).strip()
            if not event_id and blind_id:
                event_id = (blind_id_map or {}).get(blind_id, "")
            judgment = str(row.get("judgment", "")).strip().upper().replace("NOT_YET_CLEAR", "UNCLEAR")
            if not judgment:
                continue
            if event_id not in expected_ids:
                raise SystemExit(f"{path}:{line_number}: unknown event_id/blind_id {event_id or blind_id!r}")
            try:
                cutoff = int(row.get("cutoff_steps", ""))
            except ValueError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid cutoff_steps") from exc
            if cutoff not in valid_cutoffs:
                raise SystemExit(f"{path}:{line_number}: cutoff {cutoff} is not one of {valid_cutoffs}")
            if judgment not in ("SUCCESS", "FAILURE", "UNCLEAR"):
                raise SystemExit(f"{path}:{line_number}: judgment must be SUCCESS, FAILURE, or UNCLEAR")
            annotated_sha = str(row.get("dataset_sha256", "")).strip()
            if annotated_sha and expected_dataset_sha256 and annotated_sha != expected_dataset_sha256:
                raise SystemExit(f"{path}:{line_number}: annotations belong to a different dataset")
            votes[(event_id, cutoff)].append(judgment)

    consensus = {}
    for key, values in votes.items():
        counts = Counter(values)
        ordered = counts.most_common()
        consensus[key] = (ordered[0][0] if len(ordered) == 1 or ordered[0][1] > ordered[1][1]
                          else "UNCLEAR")
    metadata = {
        "path": os.path.abspath(path),
        "n_completed_rows": sum(len(value) for value in votes.values()),
        "n_event_cutoffs_with_consensus": len(consensus),
        "n_reviewers_max_per_item": max((len(value) for value in votes.values()), default=0),
        "consensus_rule": "majority vote; ties become UNCLEAR",
    }
    return consensus, metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--runs", nargs="+", required=True,
                   help="run directories for the same monitor at different --cutoff_steps")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--action_deadline_s", type=float,
                   help="deadline for an actionable alarm; default is the latest observation cutoff")
    p.add_argument("--visibility_annotations",
                   help="optional blinded CSV with blind_id (or event_id), cutoff_steps, and judgment")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    dataset_path = os.path.join(args.dataset_dir, "dataset.jsonl")
    event_list = load_jsonl(dataset_path)
    events = {e["event_id"]: e for e in event_list}
    expected_ids = set(events)
    by_cutoff = {}
    configs = {}

    comparable_keys = ("dataset_sha256", "variant", "prompt_version", "monitor_mode", "runtime_check",
                       "runtime_text", "model", "cameras", "dtype", "readout", "image_upscale",
                       "specialist", "input_recipe", "reference_code_revision", "crop_mode")
    config_defaults = {"monitor_mode": "direct", "runtime_text": "auto", "readout": "generate",
                       "image_upscale": 1, "specialist": None, "input_recipe": None,
                       "reference_code_revision": None, "crop_mode": "none"}
    reference = None
    for run_dir in args.runs:
        with open(os.path.join(run_dir, "run_config.json")) as f:
            config = json.load(f)
        cutoff = config.get("cutoff_steps")
        if not isinstance(cutoff, int) or cutoff <= 0:
            raise SystemExit(f"{run_dir}: run_config.json needs a positive cutoff_steps")
        if cutoff in by_cutoff:
            raise SystemExit(f"duplicate cutoff {cutoff}: {run_dir}")
        comparable = {k: config.get(k, config_defaults.get(k)) for k in comparable_keys}
        if reference is None:
            reference = comparable
        elif comparable != reference:
            diff = {k: (reference[k], comparable[k]) for k in comparable_keys if reference[k] != comparable[k]}
            raise SystemExit(f"{run_dir}: timing runs are not comparable: {diff}")

        predictions = load_jsonl(os.path.join(run_dir, "predictions.jsonl"))
        ids = [q["event_id"] for q in predictions]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{run_dir}: duplicate event IDs")
        if set(ids) != expected_ids:
            raise SystemExit(f"{run_dir}: timing evaluation requires every dataset event "
                             f"({len(expected_ids - set(ids))} missing, {len(set(ids) - expected_ids)} unknown)")
        by_cutoff[cutoff] = {q["event_id"]: q for q in predictions}
        configs[cutoff] = config

    cutoffs = sorted(by_cutoff)
    deadline_s = args.action_deadline_s if args.action_deadline_s is not None else max(cutoffs) / CONTROL_HZ
    if deadline_s <= 0:
        raise SystemExit("--action_deadline_s must be positive")
    with open(dataset_path, "rb") as stream:
        dataset_sha256 = hashlib.sha256(stream.read()).hexdigest()
    blind_id_map = {f"review_{index:03d}": event["event_id"] for index, event in enumerate(event_list)}
    visibility, visibility_metadata = load_visibility_annotations(
        args.visibility_annotations, expected_ids, set(cutoffs), dataset_sha256, blind_id_map)
    rows = []
    per_event = []
    alarm_times = {}
    query_schedules = {}
    subset_ids = {"all": set(events)}
    for source in sorted({e["source"] for e in event_list}):
        subset_ids[f"source={source}"] = {e["event_id"] for e in event_list if e["source"] == source}

    for event_id, event in events.items():
        alarms = []
        worker_available_s = 0.0
        schedules = {}
        for cutoff in cutoffs:
            pred = by_cutoff[cutoff][event_id]
            observation_s = cutoff / CONTROL_HZ
            total_ms = float(pred.get("total_latency_ms", pred.get("latency_ms", 0.0)))
            duration_s = total_ms / 1000.0
            independent_ready_s = observation_s + duration_s
            sequential_start_s = max(observation_s, worker_available_s)
            sequential_ready_s = sequential_start_s + duration_s
            worker_available_s = sequential_ready_s
            schedules[cutoff] = {
                "observation_time_s": observation_s,
                "processing_duration_s": duration_s,
                "independent_ready_time_s": independent_ready_s,
                "sequential_start_time_s": sequential_start_s,
                "sequential_ready_time_s": sequential_ready_s,
                "alarm": is_alarm(pred),
            }
            if is_alarm(pred):
                alarms.append((cutoff, independent_ready_s, sequential_ready_s))
        alarm_times[event_id] = alarms
        query_schedules[event_id] = schedules
        first = min(alarms, default=None, key=lambda x: x[0])
        first_ready = min((ready for _, ready, _ in alarms), default=None)
        first_sequential_ready = min((ready for _, _, ready in alarms), default=None)
        correct_human_cutoffs = [cutoff for cutoff in cutoffs
                                 if visibility.get((event_id, cutoff)) == event["label"]]
        per_event.append({
            "event_id": event_id,
            "gt_label": event["label"],
            "source": event["source"],
            "detected": first is not None,
            "earliest_detection_steps": first[0] if first else "",
            "earliest_observation_time_s": first[0] / CONTROL_HZ if first else "",
            "earliest_independent_decision_ready_time_s": first_ready if first_ready is not None else "",
            "earliest_sequential_decision_ready_time_s": (
                first_sequential_ready if first_sequential_ready is not None else ""),
            # Backward-compatible alias for the original independent-query calculation.
            "earliest_decision_ready_time_s": first_ready if first_ready is not None else "",
            "alarm_ready_by_action_deadline_independent": bool(
                first_ready is not None and first_ready <= deadline_s),
            "alarm_ready_by_action_deadline_sequential": bool(
                first_sequential_ready is not None and first_sequential_ready <= deadline_s),
            "earliest_human_correct_observation_time_s": (
                min(correct_human_cutoffs) / CONTROL_HZ if correct_human_cutoffs else ""),
        })

    for subset, ids in subset_ids.items():
        failures = {i for i in ids if events[i]["label"] == "FAILURE"}
        successes = {i for i in ids if events[i]["label"] == "SUCCESS"}
        alarmed_so_far = set()
        for cutoff in cutoffs:
            current = {i for i in ids if is_alarm(by_cutoff[cutoff][i])}
            new_alarms = current - alarmed_so_far
            alarmed_so_far |= current
            caught = failures & alarmed_so_far
            false = successes & alarmed_so_far
            caught_ready = [min(ready for step, ready, _ in alarm_times[i] if step <= cutoff) for i in caught]
            observation_time_s = cutoff / CONTROL_HZ
            ready_independent = {i for i in ids if any(
                step <= cutoff and ready <= observation_time_s for step, ready, _ in alarm_times[i])}
            ready_sequential = {i for i in ids if any(
                step <= cutoff and ready <= observation_time_s for step, _, ready in alarm_times[i])}
            row = {
                "subset": subset,
                "cutoff_steps": cutoff,
                "cutoff_s": cutoff / CONTROL_HZ,
                "n_failures": len(failures),
                "n_successes": len(successes),
                "new_alarms_at_cutoff": len(new_alarms),
                "failures_caught_by_cutoff": len(caught),
                "failure_recall_by_cutoff": safe_div(len(caught), len(failures)),
                "successes_false_alarmed_by_cutoff": len(false),
                "false_alarm_rate_by_cutoff": safe_div(len(false), len(successes)),
                "median_decision_ready_time_s_caught": (
                    statistics.median(caught_ready) if caught_ready else float("nan")
                ),
                "failures_alarm_ready_independent_by_cutoff": len(failures & ready_independent),
                "failure_recall_ready_independent_by_cutoff": safe_div(
                    len(failures & ready_independent), len(failures)),
                "successes_false_alarm_ready_independent_by_cutoff": len(successes & ready_independent),
                "false_alarm_rate_ready_independent_by_cutoff": safe_div(
                    len(successes & ready_independent), len(successes)),
                "failures_alarm_ready_sequential_by_cutoff": len(failures & ready_sequential),
                "failure_recall_ready_sequential_by_cutoff": safe_div(
                    len(failures & ready_sequential), len(failures)),
                "successes_false_alarm_ready_sequential_by_cutoff": len(successes & ready_sequential),
                "false_alarm_rate_ready_sequential_by_cutoff": safe_div(
                    len(successes & ready_sequential), len(successes)),
            }
            annotated_failures = {i for i in failures if (i, cutoff) in visibility}
            human_visible_failures = {i for i in failures if visibility.get((i, cutoff)) == "FAILURE"}
            model_current_alarms = {i for i in failures if is_alarm(by_cutoff[cutoff][i])}
            row.update({
                "human_annotated_failures_at_cutoff": len(annotated_failures),
                "human_visible_failures_at_cutoff": len(human_visible_failures),
                "human_failure_detectability_rate": safe_div(
                    len(human_visible_failures), len(annotated_failures)),
                "model_caught_human_visible_failures_at_cutoff": len(
                    human_visible_failures & model_current_alarms),
                "model_recall_given_human_visible": safe_div(
                    len(human_visible_failures & model_current_alarms), len(human_visible_failures)),
            })
            rows.append(row)

    operational = []
    for subset, ids in subset_ids.items():
        failures = {i for i in ids if events[i]["label"] == "FAILURE"}
        successes = {i for i in ids if events[i]["label"] == "SUCCESS"}
        for schedule_name, index in (("independent_queries", 1), ("single_gpu_fifo", 2)):
            ready = {i for i in ids if any(alarm[index] <= deadline_s for alarm in alarm_times[i])}
            operational.append({
                "subset": subset,
                "schedule": schedule_name,
                "action_deadline_s": deadline_s,
                "n_failures": len(failures),
                "n_successes": len(successes),
                "failures_alarm_ready_by_deadline": len(failures & ready),
                "failure_recall_by_deadline": safe_div(len(failures & ready), len(failures)),
                "successes_false_alarm_ready_by_deadline": len(successes & ready),
                "false_alarm_rate_by_deadline": safe_div(len(successes & ready), len(successes)),
            })

    with open(os.path.join(args.out_dir, "timing_events.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_event[0]))
        writer.writeheader()
        writer.writerows(per_event)
    with open(os.path.join(args.out_dir, "timing_summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.out_dir, "operational_summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(operational[0]))
        writer.writeheader()
        writer.writerows(operational)
    with open(os.path.join(args.out_dir, "timing_summary.json"), "w") as f:
        json.dump({
            "method": ("Each cutoff is an independent offline query. Detection is the first MISMATCH; "
                       "independent decision-ready time adds end-to-end latency to the observation cutoff. "
                       "A second FIFO schedule simulates all cutoff checks sharing one resident GPU."),
            "cutoffs": cutoffs,
            "action_deadline_s": deadline_s,
            "common_config": reference,
            "run_configs": configs,
            "visibility_annotations": visibility_metadata,
            "summary": rows,
            "operational_summary": operational,
            "events": per_event,
            "query_schedules": query_schedules,
        }, f, indent=2)

    print("\nCumulative timing results, subset=all (MISMATCH = alarm)")
    print(f"{'cutoff':>8s} {'caught':>10s} {'recall':>9s} {'false':>10s} {'FAR':>9s}")
    for row in rows:
        if row["subset"] == "all":
            print(f"{row['cutoff_s']:7.2f}s "
                  f"{row['failures_caught_by_cutoff']:3d}/{row['n_failures']:<3d} "
                  f"{row['failure_recall_by_cutoff']:9.2f} "
                  f"{row['successes_false_alarmed_by_cutoff']:3d}/{row['n_successes']:<3d} "
                  f"{row['false_alarm_rate_by_cutoff']:9.2f}")
    print(f"\nActionable alarms by {deadline_s:.2f}s (observation time + measured processing)")
    print(f"{'schedule':>20s} {'caught':>10s} {'recall':>9s} {'false':>10s} {'FAR':>9s}")
    for row in operational:
        if row["subset"] == "all":
            print(f"{row['schedule']:>20s} "
                  f"{row['failures_alarm_ready_by_deadline']:3d}/{row['n_failures']:<3d} "
                  f"{row['failure_recall_by_deadline']:9.2f} "
                  f"{row['successes_false_alarm_ready_by_deadline']:3d}/{row['n_successes']:<3d} "
                  f"{row['false_alarm_rate_by_deadline']:9.2f}")
    print(f"\nWrote {args.out_dir}/timing_summary.csv, timing_events.csv, "
          "operational_summary.csv, timing_summary.json")


if __name__ == "__main__":
    main()



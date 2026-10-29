"""VLM integration invariants; standard library only."""

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vlm_results_use_frozen_dataset_labels_and_measured_latency():
    module = _module("vlm_results")
    events = {
        "failed": {"event_id": "failed", "label": "FAILURE", "source": "natural"},
        "worked": {"event_id": "worked", "label": "SUCCESS", "source": "natural"},
    }
    # Deliberately wrong copied gt_label fields must have no effect.
    predictions = [
        {"event_id": "failed", "classification": "MISMATCH", "gt_label": "SUCCESS",
         "parse_ok": True, "total_latency_ms": 200},
        {"event_id": "worked", "classification": "SUCCESS", "gt_label": "FAILURE",
         "parse_ok": True, "total_latency_ms": 200},
    ]
    _, metrics = module._metric_rows(events, predictions, cutoff=5)
    assert metrics["accuracy"][0] == 1
    assert metrics["failure_recall"][0] == 1
    assert math.isclose(metrics["decision_ready_s"][0], 0.45)
    assert metrics["actionable_failure_recall_by_1s"][0] == 1


def test_shared_dataset_loader_hides_outcomes_and_pairs_pose_ids(tmp_path):
    module = _module("vlm_dataset")
    inputs = [{"event_id": "e0", "event_type": "grasp", "label": "FAILURE",
               "source": "injected:test", "images": {}}]
    labels = [{"event_id": "e0", "label": "FAILURE", "source": "injected:test"}]
    poses = [{"event_id": "e0", "steps": []}]
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels), ("poses.jsonl", poses)):
        (tmp_path / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    _, model_inputs, truth, _ = module.load_monitor_dataset(tmp_path)
    assert set(model_inputs[0]).isdisjoint({"label", "source", "ground_truth_success", "pose"})
    assert truth["e0"]["label"] == "FAILURE"


def test_common_scoring_excludes_held_faults_from_false_alarms():
    module = _module("vlm_results")
    events = {
        "fail": {"event_id": "fail", "event_type": "transport", "label": "FAILURE",
                 "source": "injected:drop"},
        "natural": {"event_id": "natural", "event_type": "transport", "label": "SUCCESS",
                    "source": "natural"},
        "held": {"event_id": "held", "event_type": "transport", "label": "SUCCESS",
                 "source": "injected:slip"},
    }
    predictions = [
        {"event_id": "fail", "classification": "MISMATCH", "total_latency_ms": 10},
        {"event_id": "natural", "classification": "SUCCESS", "total_latency_ms": 10},
        {"event_id": "held", "classification": "MISMATCH", "total_latency_ms": 10},
    ]
    _, metrics = module._metric_rows(events, predictions, 5, "natural_success", "events")
    assert metrics["accuracy"][0] == 1
    assert metrics["false_alarm_rate"][0] == 0
    assert metrics["held_fault_alarm_rate"][0] == 1


def test_paired_import_rejects_predictions_from_another_dataset(tmp_path):
    module = _module("vlm_results")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(json.dumps({"dataset_sha256": "wrong"}))
    (run_dir / "predictions.jsonl").write_text(json.dumps({
        "event_id": "e0", "classification": "SUCCESS"
    }) + "\n")
    events = {"e0": {"event_id": "e0", "label": "SUCCESS"}}
    try:
        module._load_predictions(run_dir, events, expected_digest="right")
    except SystemExit as exc:
        assert "dataset hash" in str(exc)
    else:
        raise AssertionError("a mismatched prediction dataset must be rejected")


def test_tracked_vlm_metrics_follow_common_schema():
    results = _module("results")
    with open(ROOT / "results" / "vlm_monitor.csv") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    assert list(rows[0]) == results.METRIC_COLUMNS + ["run_id"]
    assert {row["cutoff_steps"] for row in rows} == {"5", "10", "20"}
    assert {row["split"] for row in rows} == {"dev"}
    assert all(row["value"].lower() != "nan" for row in rows)
    assert any(row["subject"] == "guardian-thinking" for row in rows)
    assert any(row["subject"] == "qwen2.5-vl-7b" for row in rows)

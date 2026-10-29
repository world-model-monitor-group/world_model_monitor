"""VLM integration invariants; standard library only."""

import csv
import importlib.util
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

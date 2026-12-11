"""End-to-end test of unified.py build + table_*.py + fig_*.py on synthetic SmolVLA and scripted data."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fig_policy_vlm_cal
import fig_table_a
import fig_table_b_drops
import table_a
import table_b
import table_policy
import unified


def _write_csv(path, cols, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_unified_tables_and_figures(tmp_path):
    # Synthetic 32-attempt SmolVLA rollout dataset across 16 episodes (16 successes -> 8/fold)
    vlm_ds = tmp_path / "vlm_ds"
    vlm_ds.mkdir()
    inputs, labels = [], []
    or_rows, pm_rows = [], []
    for i in range(32):
        setting = "Normal" if i < 16 else "B1.delay0.5s_agent"
        ep = f"smolvla__{setting}__t{i % 8:02d}__r00"
        eid = f"{ep}__j{10 + 30 * (i // 16):03d}"
        is_fail = i % 2 == 0
        lab = "FAILURE" if is_fail else "SUCCESS"
        inputs.append({"event_id": eid, "episode": ep, "policy": "smolvla", "setting": setting, "off_target": is_fail})
        labels.append({"event_id": eid, "label": lab, "brush_label": lab, "source": "natural"})
        for k in (5, 10, 20):
            for mon in ("oracle.combined", "oracle.object", "oracle.robot"):
                for cond in ("thresholds=data/events", "thresholds=cross-fitted"):
                    or_rows.append({
                        "monitor": mon, "dataset": "sim", "event_id": eid, "condition": cond, "cutoff_steps": k,
                        "score": 1.5 if is_fail else 0.2, "threshold": 1.0, "alarm": int(is_fail),
                        "label": lab, "source": "natural", "inference_s": 0.001,
                    })
            for mon in ("policy.plan", "policy.step", "policy.motion", "policy.combined"):
                pm_rows.append({
                    "monitor": mon, "dataset": "sim", "event_id": eid, "condition": "thresholds=cross-fitted",
                    "cutoff_steps": k, "score": 1.4 if is_fail else 0.3, "threshold": 1.0, "alarm": int(is_fail),
                    "label": lab, "source": "natural", "inference_s": 0.001,
                })
            if setting == "B1.delay0.5s_agent":
                pm_rows.append({
                    "monitor": "policy.plan", "dataset": "sim", "event_id": eid, "condition": "thresholds=normal",
                    "cutoff_steps": k, "score": 1.4 if is_fail else 0.3, "threshold": 1.0, "alarm": int(is_fail),
                    "label": lab, "source": "natural", "inference_s": 0.001,
                })

    _write_jsonl(vlm_ds / "inputs.jsonl", inputs)
    _write_jsonl(vlm_ds / "labels.jsonl", labels)

    cols = ["monitor", "dataset", "event_id", "condition", "cutoff_steps", "score", "threshold", "alarm", "label", "source", "inference_s"]
    or_dir = tmp_path / "or"
    or_dir.mkdir()
    _write_csv(or_dir / "event_scores.csv", cols, or_rows)
    (or_dir / "run.json").write_text(json.dumps({"run_id": "20261208-or", "config": {}}))

    pm_dir = tmp_path / "pm"
    pm_dir.mkdir()
    _write_csv(pm_dir / "event_scores.csv", cols, pm_rows)
    (pm_dir / "run.json").write_text(json.dumps({"run_id": "20261208-pm", "config": {"policy_latency_s": {"smolvla": 0.48}}}))

    vlm_roll = tmp_path / "vlm_roll"
    for key, _ in unified.VLM_SPECS:
        for k in (5, 10, 20):
            d = vlm_roll / f"{key}_t{k:02d}"
            d.mkdir(parents=True)
            preds = []
            for idx_r, r in enumerate(labels):
                rec = {
                    "event_id": r["event_id"],
                    "classification": "SUCCESS" if key == "qwen7b_direct" else ("MISMATCH" if r["label"] == "FAILURE" else "SUCCESS"),
                    "parse_ok": True,
                    "total_latency_ms": 1800.0 if "qwen" in key else 400.0,
                }
                if key != "qwen7b_direct":
                    rec["failure_score"] = (0.8 if r["label"] == "FAILURE" else 0.2) if key == "ifailsense" else (5.0 if r["label"] == "FAILURE" else float(idx_r) * 0.01)
                    if key.startswith("guardian"):
                        rec["failure_score_readout"] = "released_prefix_false_minus_true"
                        rec["calibrated_total_latency_ms"] = 450.0
                preds.append(rec)
            _write_jsonl(d / "predictions.jsonl", preds)

    # Synthetic scripted data/events for Table B (4 natural SUCCESS + 4 injected:drop FAILURE)
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    ev_labels, oe_rows, fp_rows = [], [], []
    for i in range(8):
        eid = f"ev_{i:04d}"
        is_drop = i < 4
        lab = "FAILURE" if is_drop else "SUCCESS"
        src = "injected:drop" if is_drop else "natural"
        ev_labels.append({"event_id": eid, "label": lab, "source": src})
        for k in (5, 10, 20):
            for mon in ("oracle.combined", "oracle.object", "oracle.robot"):
                oe_rows.append({
                    "monitor": mon, "dataset": "events", "event_id": eid, "condition": "normal", "cutoff_steps": k,
                    "score": 1.0 if is_drop else 0.1, "threshold": 0.5, "alarm": int(is_drop),
                    "label": lab, "source": src, "inference_s": 0.001,
                })
            for mon in ("foundationpose.combined", "foundationpose.object"):
                fp_rows.append({
                    "monitor": mon, "dataset": "events", "event_id": eid, "condition": "camera=agentview,res=256",
                    "cutoff_steps": k, "score": 1.0 if is_drop else 0.1, "threshold": 0.5, "alarm": int(is_drop),
                    "label": lab, "source": src, "inference_s": 0.085,
                })
    _write_jsonl(ev_dir / "labels.jsonl", ev_labels)
    oe_dir = tmp_path / "oe"
    oe_dir.mkdir()
    _write_csv(oe_dir / "event_scores.csv", cols, oe_rows)
    (oe_dir / "run.json").write_text(json.dumps({"run_id": "20261208-oe", "config": {}}))
    fp_dir = tmp_path / "fp"
    fp_dir.mkdir()
    _write_csv(fp_dir / "event_scores.csv", cols, fp_rows)
    (fp_dir / "run.json").write_text(json.dumps({"run_id": "20261208-fp", "config": {}}))

    vlm_ev = tmp_path / "vlm_ev"
    for key, _ in unified.VLM_SPECS:
        for k in (5, 10, 20):
            d = vlm_ev / f"{key}_t{k:02d}"
            d.mkdir(parents=True)
            preds = [{
                "event_id": r["event_id"],
                "classification": "MISMATCH" if r["label"] == "FAILURE" and key != "qwen7b_direct" else "SUCCESS",
                "parse_ok": True,
                "total_latency_ms": 500.0,
            } for r in ev_labels]
            _write_jsonl(d / "predictions.jsonl", preds)

    out = tmp_path / "out"
    args = type("A", (), {
        "oracle_rollouts": or_dir, "policy_monitor": pm_dir, "vlm_dataset": vlm_ds, "vlm_rollouts": vlm_roll,
        "oracle_events": oe_dir, "foundation_pose": fp_dir, "vlm_events": vlm_ev, "events_data": ev_dir,
        "out": out, "min_vlm_calibration": 4,
    })()
    unified.cmd_build(args)

    csv_path = out / "results" / "unified.csv"
    assert csv_path.is_file()
    table_a.render(csv_path, out / "results")
    table_b.render(csv_path, out / "results")
    table_policy.render(csv_path, out / "results")
    fig_table_a.render(csv_path, out / "results")
    fig_table_b_drops.render(csv_path, out / "results")
    fig_policy_vlm_cal.render(csv_path, out / "results")

    ta_text = (out / "results" / "table_a.tex").read_text()
    assert "Policy, SmolVLA plan" in ta_text and "Qwen2.5-VL-7B Direct" in ta_text and "I-FailSense" in ta_text and "\\ci{" in ta_text
    assert (out / "results" / "table_a_calibrated_vlms.tex").is_file()
    tp_text = (out / "results" / "table_policy.tex").read_text()
    assert "Normal $\\to$ delay" in tp_text and "\\ci{" in tp_text
    tb_text = (out / "results" / "table_b.tex").read_text()
    assert "FoundationPose" in tb_text and "mid-transport drops" in tb_text and "\\ci{" in tb_text
    for fn in ("fig_table_a.pdf", "fig_table_a.png", "fig_table_b_drops.pdf", "fig_table_b_drops.png",
               "fig_policy_vlm_cal.pdf", "fig_policy_vlm_cal.png"):
        assert (out / "results" / fn).stat().st_size > 1000

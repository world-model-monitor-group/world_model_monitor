"""Tests for episode-grouped 2-fold VLM conformal calibration (vlm_calibrate.py)."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vlm_calibrate


def _write_csv(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_conformal_order_statistic_and_strict_tie_rule():
    # 40 episodes per fold (39 successes with scores 0..38, 1 failure with score 37.5).
    # ceil(0.95 * 40) = 38 -> threshold is 37. Strictly > 37 alarms on score 38 (1 FA/fold) and 37.5 (1 TP/fold).
    attempts, scores = {}, {}
    for fold in (0, 1):
        for i in range(40):
            eid = f"ep_{fold}_{i}"
            is_fail = i == 39
            attempts[eid] = {
                "event_id": eid, "episode_id": eid, "policy": "smolvla",
                "label": "FAILURE" if is_fail else "SUCCESS", "fold": str(fold), "calibration_eligible": not is_fail,
            }
            for k in (5, 10, 20):
                scores[(eid, k)] = (37.5 if is_fail else float(i), k / 20.0 + 0.5)
    thresholds, decisions = vlm_calibrate.cross_fit(attempts, scores, "qwen7b_ab", minimum=8)
    assert len(thresholds) == 6
    assert all(t["threshold"] == 37.0 for t in thresholds)
    by_k = {r["cutoff_steps"]: r for r in vlm_calibrate.summaries(decisions) if r["policy"] == "smolvla"}
    for k in (5, 10, 20):
        assert by_k[k]["n_false_alarms"] == 2
        assert by_k[k]["n_failure_alarms"] == 2


def test_ifailsense_discrete_ties_do_not_alarm():
    ep_of, labels, raw = {}, {}, {5: [], 10: [], 20: []}
    for i in range(20):
        ep = f"ep_{i:02d}"
        eid = f"{ep}__j010"
        lab = "SUCCESS" if i < 16 else "FAILURE"
        ep_of[eid] = {"episode": ep, "policy": "smolvla", "setting": "Normal"}
        labels[eid] = {"event_id": eid, "label": lab, "source": "natural"}
        for k in (5, 10, 20):
            raw[k].append({
                "event_id": eid, "cutoff_steps": k, "parse_ok": True,
                "failure_score": 0.5, "total_latency_ms": 200.0,
            })
    cal = vlm_calibrate.calibrate_predictions(raw, ep_of, labels, min_calibration=4)
    assert set(cal) == {5, 10, 20}
    for k in (5, 10, 20):
        recs, lat_s, _ = cal[k]
        assert lat_s == pytest.approx(0.2)
        assert all(not r["alarm"] for r in recs)


def test_cli_roundtrip(tmp_path):
    manifest = tmp_path / "attempts.csv"
    preds = tmp_path / "preds.csv"
    out = tmp_path / "out"
    m_rows, p_rows = [], []
    for fold in (0, 1):
        for i in range(10):
            eid = f"smol_{fold}_{i}"
            lab = "SUCCESS" if i < 8 else "FAILURE"
            m_rows.append({
                "event_id": eid, "episode_id": eid, "policy": "smolvla",
                "fold": fold, "label": lab, "calibration_eligible": lab == "SUCCESS",
            })
            for k in (5, 10, 20):
                p_rows.append({
                    "event_id": eid, "cutoff_steps": k, "gt_label": lab, "parse_ok": True,
                    "failure_score": 10.0 if lab == "FAILURE" else float(i), "total_latency_ms": 300.0,
                })
    _write_csv(manifest, m_rows)
    _write_csv(preds, p_rows)
    res = subprocess.run(
        [sys.executable, str(ROOT / "vlm_calibrate.py"), "--manifest", str(manifest),
         "--predictions", str(preds), "--model", "qwen7b_ab", "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (out / "summary.csv").is_file()
    assert (out / "thresholds.csv").is_file()
    assert (out / "decisions.csv").is_file()


def test_rejects_episode_spanning_two_folds(tmp_path):
    manifest = tmp_path / "bad.csv"
    _write_csv(manifest, [
        {"event_id": "e1", "episode_id": "ep0", "policy": "smolvla", "fold": 0, "label": "SUCCESS"},
        {"event_id": "e2", "episode_id": "ep0", "policy": "smolvla", "fold": 1, "label": "FAILURE"},
    ])
    with pytest.raises(ValueError, match="Episode spans"):
        vlm_calibrate.attempts_from(manifest)

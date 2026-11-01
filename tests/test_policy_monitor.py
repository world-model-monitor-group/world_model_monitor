"""policy_monitor.py on synthetic libero_baseline state logs: terms, calibration, metrics and tables.

Needs numpy and pandas (results.write_tables); the simulator stack is not needed (gen_events is stubbed to its
label rule, copied verbatim).
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
WINDOW, FINAL_FRAMES, LIFT_MIN, DISP_TOL = 20, range(16, 21), 0.02, 0.015


def _grasp_label(frames, ref_pos):  # gen_events.grasp_label, verbatim
    fin = [frames[k] for k in FINAL_FRAMES]
    two_finger = all(f["contact_finger1"] and f["contact_finger2"] for f in fin)
    any_contact_final = any(f["contact_any"] for f in fin)
    tpos_end = np.asarray(frames[WINDOW]["target_pos"])
    eef0 = np.asarray(frames[0]["eef_pos"])
    eef_end = np.asarray(frames[WINDOW]["eef_pos"])
    lift = float(tpos_end[2] - ref_pos[2])
    disp_err = float(np.linalg.norm((tpos_end - ref_pos) - (eef_end - eef0)))
    if two_finger and lift >= LIFT_MIN and disp_err <= DISP_TOL:
        label = "SUCCESS"
    elif not any_contact_final:
        label = "FAILURE"
    else:
        label = "AMBIGUOUS"
    return label, two_finger, any_contact_final, lift, disp_err


@pytest.fixture(scope="module")
def pm():
    sys.modules["gen_events"] = types.SimpleNamespace(grasp_label=_grasp_label, POS_SCALE=0.05)
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("policy_monitor", ROOT / "policy_monitor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _episode(rng, policy, success, T=60, j=10, chunk_size=50):
    """One state log: the gripper closes at action row j; a success lifts the object with the eef, a failure does not
    and (SmolVLA) revises its plan / (OpenVLA) gets uncertain after the close."""
    n = T + 1
    action = np.zeros((T, 7), np.float32)
    action[:, :3] = rng.normal(0, 0.05, (T, 3))
    action[j:, 2] += 0.6  # lift after the close
    action[:, 6] = -1.0
    action[j:, 6] = 1.0
    eef = np.zeros((n, 3))
    eef[1:] = np.cumsum(0.05 * 0.6 * action[:, :3], axis=0)  # the controller realizes 60 % of the command per step
    obj = np.tile([0.1, 0.2, 0.05], (n, 1)).astype(float)
    contact = np.zeros(n, bool)
    if success:
        obj[j:] += eef[j:] - eef[j]  # moves with the gripper from the close on
        contact[j + 2:] = True
    chunk = np.zeros((T, chunk_size, 7), np.float32)
    for t in range(T):
        for i in range(chunk_size):
            chunk[t, i] = action[min(t + i, T - 1)] + rng.normal(0, 0.01, 7)
        chunk[t, 0] = action[t]
    if not success and chunk_size > 1:
        action[j + 3:, :3] += rng.normal(0, 0.4, (T - j - 3, 3))  # the policy changes its mind once it looks again
    entropy = np.full((T, 7), np.nan, np.float32)
    if chunk_size == 1:
        entropy[:] = 0.5
        if not success:
            entropy[j + 2:] = 2.0
    grip = np.tile([0.04, -0.04], (n, 1))
    return {"t": np.arange(n), "target": np.asarray("obj"), "obj_pos": obj, "obj_quat": np.zeros((n, 4)), "eef_pos": eef,
            "gripper_qpos": grip, "contact_finger1": contact, "contact_finger2": contact, "contact_any": contact,
            "success": np.r_[np.zeros(n - 1, bool), success], "action": action, "src_agent": np.arange(T),
            "src_wrist": np.arange(T), "decision": np.arange(T), "chunk": chunk, "entropy": entropy,
            "action_std": np.full((T, 7), np.nan, np.float32)}


@pytest.fixture(scope="module")
def libero_run(tmp_path_factory):
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("libero") / "outputs" / "libero_baseline" / "20260101-000000-libero_baseline-x"
    (root / "states").mkdir(parents=True)
    rows = []
    for policy, chunk_size in (("smolvla", 50), ("openvla", 1)):
        for setting in ("Normal", "B1.delay1_agent"):
            for task in range(24):
                success = task % 3 != 0 if setting == "Normal" else task % 3 == 0
                d = _episode(rng, policy, success, chunk_size=chunk_size)
                name = f"{policy}__{setting}__t{task:02d}__r00"
                np.savez_compressed(root / "states" / f"{name}.npz", **d)
                rows.append({"policy": policy, "setting": setting, "task": task, "trial": 0, "success": success,
                             "steps": 60, "policy_s": 6.0 if policy == "openvla" else 1.2})
    (root / "episodes_all0.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (root / "run.json").write_text(json.dumps({"run_id": root.name, "tag": "x", "status": "complete",
                                               "config": {"chunk_log": True}}))
    return root


def test_terms_separate_outcomes(pm, libero_run):
    import oracle_rollouts

    paths = sorted((libero_run / "states").glob("smolvla__Normal*.npz"))
    eps = [oracle_rollouts.episode(p) for p in paths]
    events, labels, ambiguous, _, _ = oracle_rollouts.label_attempts(eps)
    assert not ambiguous and {lab["label"] for lab in labels.values()} == {"SUCCESS", "FAILURE"}
    obs = {}
    for p, ep in zip(paths, eps):
        obs.update(pm.windows_of(p, ep))
    assert pm.supported(next(iter(obs.values()))) == ["plan", "step", "motion"]
    plan = {lab: [pm.raw_terms(obs[i], 5, 1.0)["plan"] for i in labels if labels[i]["label"] == lab]
            for lab in ("SUCCESS", "FAILURE")}
    assert max(plan["SUCCESS"]) < min(plan["FAILURE"])
    # gain fitted on successes recovers the controller's 60 % tracking
    succ = [i for i in labels if labels[i]["label"] == "SUCCESS"]
    assert abs(pm.fit_gain(obs, succ, 20) - 0.6) < 0.05


def test_unit_report_and_tables(pm, libero_run, tmp_path):
    import results

    out = tmp_path / "pm"
    run = results.Run.start(pm.NAME, "x", out_root=out / "outputs", datasets=[{"name": libero_run.name, "path": str(libero_run)}],
                            config={"libero_run": str(libero_run), "libero_run_id": libero_run.name})
    for part in ("cross_fitted", "normal", "episodes"):
        pm.unit(run.dir, part)
    cross = json.loads((run.dir / "units" / "cross_fitted.json").read_text())
    subjects = {(m["group"], m["subject"]) for m in cross["metrics"]}
    assert ("policy=smolvla", "policy.plan") in subjects and ("policy=smolvla", "policy.entropy") not in subjects
    assert ("policy=openvla", "policy.entropy") in subjects and ("policy=openvla", "policy.plan") not in subjects
    pick = lambda group, subject, metric, k: next(
        m["value"] for m in cross["metrics"] if m["group"] == group and m["subject"] == subject
        and m["metric"] == metric and m["cutoff_steps"] == k)
    assert pick("policy=smolvla", "policy.plan", "auroc", 5) > 0.95
    assert pick("policy=openvla", "policy.entropy", "auroc", 5) > 0.95
    assert pick("policy=smolvla", "policy.combined", "false_alarm_rate", 5) <= 0.2
    # the policy's own latency is charged to plan/step/entropy, not to the proprioceptive motion term
    assert pick("policy=openvla", "policy.entropy", "decision_ready_s", 5) > pick("policy=openvla", "policy.motion",
                                                                                   "decision_ready_s", 5) + 0.09
    normal = json.loads((run.dir / "units" / "normal.json").read_text())
    assert all(m["group"] != "cell=smolvla/Normal" for m in normal["metrics"] if m["subject_type"] == "monitor")
    assert any(m["group"] == "cell=smolvla/B1.delay1_agent" for m in normal["metrics"])
    pm.report(run.dir)
    rows = list(__import__("csv").DictReader(open(run.dir / "event_scores.csv")))
    assert set(rows[0]) == set(results.UNIT_COLUMNS["event_scores"])
    assert {r["monitor"] for r in rows} >= {"policy.plan", "policy.entropy", "policy.motion", "policy.combined"}
    written = {p.name for p in (out / "results").glob("policy_monitor*")}
    assert written >= {"policy_monitor.csv", "policy_monitor_numbers.tex", "policy_monitor_detection.tex",
                       "policy_monitor_by_setting.tex", "policy_monitor_coverage.tex", "policy_monitor_any_alarm.tex"}

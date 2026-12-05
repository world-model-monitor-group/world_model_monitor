"""policy/ on a synthetic baseline run and a synthetic shared dataset: signals, the episode-grouped split, the
prediction files, and (when the team's review package is present) its own scorer reading those files.

Needs numpy; the simulator stack is not needed.
"""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCORER = ROOT / "third_party" / "LIBERO-contact-team-review" / "analysis" / "evaluate_lift_contact.py"
CLOSE, LIFT, T, CUTOFFS = 10, 16, 60, (0, 5, 10, 20)


def _episode(rng, policy, success):
    """Close at CLOSE, lift command from LIFT. A failure: SmolVLA draws a new plan at every decision once it has
    looked again, OpenVLA's token entropy spikes for three steps, and the fingers close on nothing."""
    chunk_size = 50 if policy == "smolvla" else 1
    n = T + 1
    plan = np.zeros((T + chunk_size, 7))
    plan[:, :3] = rng.normal(0, 0.05, (T + chunk_size, 3))
    plan[LIFT:, 2] += 0.6
    plan[:, 6] = -1.0
    plan[CLOSE:, 6] = 1.0
    chunk = np.stack([plan[t:t + chunk_size] + rng.normal(0, 0.01, (chunk_size, 7)) for t in range(T)])
    if not success and chunk_size > 1:
        for t in range(CLOSE + 3, T):
            chunk[t, :, :3] += rng.normal(0, 0.4, 3)
    chunk[:, :, 6] = plan[:T, None, 6]
    action = chunk[:, 0].copy()
    eef = np.zeros((n, 3))
    eef[1:] = np.cumsum(0.05 * 0.6 * action[:, :3], axis=0)
    entropy = np.full((T, 7), np.nan)
    if chunk_size == 1:
        entropy[:] = 0.5 + rng.normal(0, 0.02, (T, 7))
        if not success:
            entropy[CLOSE + 2:CLOSE + 5] = 2.5
    width = np.full(n, 0.08)
    width[CLOSE:] = 0.03 if success else 0.0
    width[CLOSE:] += rng.normal(0, 0.001, n - CLOSE)
    return {"action": action.astype(np.float32), "chunk": chunk.astype(np.float32), "entropy": entropy.astype(np.float32),
            "eef_pos": eef, "gripper_qpos": np.stack([width / 2, -width / 2], axis=1),
            # present in real logs and never read by the monitor: poisoned so a read would show
            "obj_pos": np.full((n, 3), np.nan), "contact_finger1": np.full(n, np.nan), "success": np.full(n, np.nan)}


def _write_dataset(root, attempts):
    """The files the scorer and policy.shared read, in the review package's schema."""
    queries, labels = [], []
    for name, label in attempts:
        policy, setting, _, _ = name.split("__")
        event = f"{name}__j{CLOSE:03d}"
        labels.append({"event_id": event, "episode": name, "policy": policy, "setting": setting, "close_step": CLOSE,
                       "lift_step": LIFT, "label": label})
        for k in CUTOFFS:
            queries.append({"event_id": event, "episode": name, "close_step": CLOSE, "lift_step": LIFT,
                            "observation_step": LIFT + k, "cutoff_steps": k,
                            "frame_steps": [CLOSE, (CLOSE + LIFT) // 2, LIFT, LIFT + k]})
    root.mkdir(parents=True)
    (root / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries))
    (root / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    (root / "dataset_info.json").write_text(json.dumps({"protocol": "target_contact_by_lift_v1", "control_hz": 20}))
    (root / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}\n" for n in ("dataset_info.json", "labels.jsonl",
                                                                                   "queries.jsonl")))


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    rng = np.random.default_rng(0)
    base = tmp_path_factory.mktemp("shared")
    run = base / "run"
    (run / "states").mkdir(parents=True)
    rows, attempts = [], []
    for policy in ("smolvla", "openvla"):
        for setting in ("Normal", "B1.delay0.5s_agent"):
            for task in range(10):
                for trial in range(3):
                    success = (task + trial) % 2 == (setting == "Normal")
                    name = f"{policy}__{setting}__t{task:02d}__r{trial:02d}"
                    np.savez_compressed(run / "states" / f"{name}.npz", **_episode(rng, policy, success))
                    rows.append({"policy": policy, "setting": setting, "task": task, "trial": trial, "steps": T,
                                 "policy_s": 6.0 if policy == "openvla" else 1.2})
                    attempts.append((name, "SUCCESS" if success else "FAILURE"))
    (run / "episodes_all0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _write_dataset(base / "dataset", attempts)
    return base / "dataset", run


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_signals_separate_outcomes_and_never_look_ahead():
    from policy import signals

    rng = np.random.default_rng(1)
    obs = LIFT + 20
    for policy, term in (("smolvla", "overlap"), ("smolvla", "plan"), ("openvla", "entropy_peak")):
        good = [signals.raw(signals.window(_episode(rng, policy, True), CLOSE, obs), 0.6)[term] for _ in range(8)]
        bad = [signals.raw(signals.window(_episode(rng, policy, False), CLOSE, obs), 0.6)[term] for _ in range(8)]
        assert max(good) < min(bad), term
    # a three-step entropy spike survives peak pooling better than the whole-window mean
    w = signals.window(_episode(rng, "openvla", False), CLOSE, obs)
    assert signals.raw(w, 0.6)["entropy_peak"] > 2 * signals.raw(w, 0.6)["entropy"]
    assert set(signals.raw(w, 0.6)) == {"entropy", "motion", "entropy_peak"}
    # rows after the observation step cannot change a score
    for policy in ("smolvla", "openvla"):
        d = _episode(rng, policy, False)
        before = signals.raw(signals.window(d, CLOSE, LIFT + 5), 0.6), signals.opening(signals.window(d, CLOSE, LIFT + 5))
        for key in signals.INPUT_KEYS:
            cut = LIFT + 5 + 1
            d[key][cut:] = 1e6
        after = signals.raw(signals.window(d, CLOSE, LIFT + 5), 0.6), signals.opening(signals.window(d, CLOSE, LIFT + 5))
        assert before == after


def test_split_keeps_calibration_groups_apart(shared, tmp_path):
    from policy import calibrate, shared as sh

    dataset, run = shared
    sh.export(dataset, run, tmp_path / "cross")
    record = json.loads((tmp_path / "cross" / "calibration.json").read_text())
    folds = record["calibration"]["folds"]
    assert len(folds) == 30 and sorted(set(folds.values())) == list(range(calibrate.FOLDS))
    assert len(record["calibration"]["fits"]) == 2 * len(CUTOFFS) * calibrate.FOLDS
    for fit in record["calibration"]["fits"].values():
        assert fit["fitted"] and fit["scored_groups"]
        assert not set(fit["calibration_groups"]) & set(fit["scored_groups"])
    assert record["inputs_read"] == ["action", "chunk", "entropy", "eef_pos", "gripper_qpos"]


def test_prediction_files(shared, tmp_path):
    from policy import shared as sh

    dataset, run = shared
    out = tmp_path / "cross"
    sh.export(dataset, run, out)
    queries = [json.loads(line) for line in (dataset / "queries.jsonl").read_text().splitlines()]
    labels = {r["event_id"]: r["label"] for r in map(json.loads, (dataset / "labels.jsonl").read_text().splitlines())}
    digest = hashlib.sha256((dataset / "SHA256SUMS").read_bytes()).hexdigest()
    names = {p.stem for p in out.glob("*.csv")} - {"scores"}
    assert names == {"policy.plan", "policy.step", "policy.entropy", "policy.motion", "policy.combined",
                     "policy.overlap", "policy.entropy_peak", "proprio.gripper"}
    for name in names:
        rows = _rows(out / f"{name}.csv")
        assert list(rows[0]) == list(sh.COLUMNS)
        assert [(r["event_id"], int(r["cutoff_steps"]), int(r["observation_step"])) for r in rows] == \
               [(q["event_id"], q["cutoff_steps"], q["observation_step"]) for q in queries]
        assert {r["dataset_sha256"] for r in rows} == {digest} and {r["monitor"] for r in rows} == {name}

    def accuracy(name, policy, k):
        rows = [r for r in _rows(out / f"{name}.csv") if r["event_id"].startswith(policy) and int(r["cutoff_steps"]) == k]
        assert all(r["classification"] in ("CONTACT", "NO_CONTACT") for r in rows)
        return sum((r["classification"] == "CONTACT") == (labels[r["event_id"]] == "SUCCESS") for r in rows) / len(rows)

    assert accuracy("policy.overlap", "smolvla", 20) > 0.85 and accuracy("policy.combined", "smolvla", 20) > 0.85
    assert accuracy("policy.entropy_peak", "openvla", 20) > 0.85 and accuracy("proprio.gripper", "openvla", 0) > 0.85
    # a term the policy does not provide is UNAVAILABLE with no latency; combined covers both policies
    plan = _rows(out / "policy.plan.csv")
    assert all((r["classification"] == "UNAVAILABLE") == r["event_id"].startswith("openvla") for r in plan)
    assert all((r["total_latency_ms"] == "") == (r["classification"] == "UNAVAILABLE") for r in plan)
    # the policy's own step time is charged to terms that read its output, not to the proprioceptive ones
    first = lambda name: float(next(r["total_latency_ms"] for r in _rows(out / f"{name}.csv")
                                    if r["event_id"].startswith("openvla")))
    assert first("policy.entropy") > first("policy.motion") + 90 and first("proprio.gripper") < 50

    sh.export(dataset, run, tmp_path / "normal", mode="normal")
    rows = _rows(tmp_path / "normal" / "policy.combined.normal_cal.csv")
    assert all((r["classification"] == "UNAVAILABLE") == ("__Normal__" in r["event_id"]) for r in rows)


def test_too_few_successes_is_unavailable():
    from policy import calibrate, signals

    rng = np.random.default_rng(2)
    windows, labels = {}, {}
    for task in range(6):
        i = f"smolvla__Normal__t{task:02d}__r00__j{CLOSE:03d}"
        windows[(i, 0)] = signals.window(_episode(rng, "smolvla", task < 5), CLOSE, LIFT)
        labels[i] = "SUCCESS" if task < 5 else "FAILURE"
    records, info = calibrate.run(windows, labels)
    assert records and all(r["alarm"] is None and r["reason"] for r in records)
    assert not any(fit["fitted"] for fit in info["fits"].values())


@pytest.mark.skipif(not SCORER.is_file(), reason="the team's review package is not in this checkout")
def test_team_scorer_accepts_the_files(shared, tmp_path):
    from policy import shared as sh

    dataset, run = shared
    out = tmp_path / "pred"
    sh.export(dataset, run, out)
    files = sorted(p for p in out.glob("*.csv") if p.stem != "scores")
    scores = tmp_path / "scores"
    done = subprocess.run([sys.executable, str(SCORER), "score", "--dataset", str(dataset), "--team-predictions",
                           *map(str, files), "--out-dir", str(scores)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    table = [r for r in _rows(scores / "comparison.csv") if r["cohort"] == "same_four_cutoffs" and r["cutoff_steps"] == "20"]
    pick = lambda monitor, policy: next(r for r in table if r["monitor"] == monitor and r["policy"] == policy
                                        and r["setting"] == "ALL")
    pooled = pick("policy.combined", "ALL")
    assert int(pooled["n_eligible"]) == 120 and float(pooled["accuracy"]) > 0.8 and pooled["accuracy_lo95"]
    assert float(pick("policy.overlap", "smolvla")["failure_recall"]) > 0.8
    assert pick("policy.plan", "ALL")["accuracy"] == ""  # SmolVLA-only: pooled rate withheld, per-policy reported
    assert float(pick("policy.plan", "smolvla")["accuracy"]) > 0.8

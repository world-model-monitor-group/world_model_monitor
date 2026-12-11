"""Oracle monitor (oracle.py) on the VLAs' own grasp attempts, from libero_baseline's per-step states.

A transfer (distribution-shift) test: the monitor's thresholds are calibrated on the scripted events and applied
unchanged to rollouts of other policies.

Attempt: the executed gripper command switches from open (<= 0) to close (> 0) and stays closed for
MIN_CLOSE_STEPS steps, starting at least MIN_GAP steps after the previous attempt's start, so the 20-step windows
(state rows j..j+20, row j = the state when the close is issued) do not overlap. Each attempt is labelled by contact
alone (contact_label): SUCCESS when both finger pads touch the episode's target (obj_of_interest[0]) at row j+20,
1 s after the close, else FAILURE. The label reads no pose, so it does not depend on what the monitor measures. A
grasp on another object is a FAILURE for the target, and attempts whose gripper is more than OFF_TARGET_M from the
target at the close are broken out as off-target. Windows cut by the episode end are counted, not scored.

Scoring, with oracle.py's monitor unchanged:
- primary (held-out): conformal thresholds fitted once on the GRASP natural SUCCESS events of data/events;
- secondary (not held out): 2-fold cross-fitting within the attempts (oracle.score_steps).
Metrics as oracle.py (false-alarm rate = alarms on rollout SUCCESS attempts); intervals bootstrap EPISODES. Episode level: how
many failed episodes contain a scored attempt (coverage) and how many the monitor alarmed on. A trivial
frame-repeat check (alarm when the frame a camera fed the policy repeats the previous one) shows what the camera feed alone
reveals, with no monitor.

    uv run --no-sync --project third_party/ray-env python oracle_rollouts.py [--libero RUN] [--data data/events] [--out DIR]

Runs go to <out>/outputs/oracle_rollouts/<run_id>/, tables and CSV to <out>/results/.
Subcommands: (default) driver; `unit <run_dir> <part>` (part: primary, secondary, episodes); `report <run_dir>`.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from oracle import (CONTROL_HZ, CUTOFFS, DATA, HEADLINE_CUTOFF, LABELS, TERMS, WINDOW, auroc, event_types, fit, launch,
                    load, natural_success, observed, open_run, score_steps, scored, scores, tables, term_inputs)
from libero_baseline import CONDITION_ORDER, POLICIES
from results import REPO, Run, dataset_ref, wilson_ci

LIBERO_ROOT = REPO / "outputs" / "libero_baseline"  # --libero default: the newest complete run here
MIN_CLOSE_STEPS = 3  # an attempt's close command holds for at least this many steps
MIN_GAP = WINDOW  # steps between attempt starts: non-overlapping windows
OFF_TARGET_M = 0.05  # gripper farther than this from the target at the close: off-target attempt
MIN_SUCCESS_SECONDARY = 8  # fewer SUCCESS attempts than this: no cross-fitted rows
BOOTSTRAP = 1000  # episode bootstrap draws
PRIMARY, SECONDARY = "thresholds=data/events", "thresholds=cross-fitted"
RATES = ["auroc", "failure_recall", "false_alarm_rate", "accuracy", "failure_precision", "f1"]
CAMERAS = {"agent": "src_agent", "wrist": "src_wrist"}  # frame-repeat check, per camera
CELL_ORDER = [f"cell={p}/{'Normal' if c == 'normal' else c}" for p in POLICIES for c in CONDITION_ORDER]  # table rows
FRAME_NOTE = ("The frame-repeat check catches freeze, and catches delay only through the repeated first frame at the "
              "episode start (B1 feeds frame $\\max(0, i - \\mathrm{delay})$); the monitor targets failures such "
              "checks cannot see (slip, drop, missed grasps).")
LABELS.update({PRIMARY: "Transfer", SECONDARY: "Rollout-calibrated",
               "approach=off_target": "off target", "approach=on_target": "on target",
               "episode_recall": "Episode recall", "coverage": "Coverage", "false_alarm_episode_rate": "False-alarm episode rate",
               "episode_alarm_rate": "Episode alarm rate", "first_alarm_step_median": "First alarm (step)",
               "frame_identical.agent": "Frame-repeat check (agentview)",
               "frame_identical.wrist": "Frame-repeat check (wrist)"})

TABLES = [
    {"name": "detection", "query": f"group == 'all' and subject_type == 'monitor' and metric in {RATES + ['decision_ready_s']}",
     "index": ["condition", "subject", "cutoff_steps"], "columns": ["metric"],
     "caption": "Transfer test: the oracle monitor on the VLAs' grasp attempts (FAILURE positive; false alarms on "
                "SUCCESS attempts; 95\\% episode-bootstrap intervals in the CSV)."},
    {"name": "any_alarm", "query": "group == 'all' and metric in ['any_alarm_far_k5', 'any_alarm_far']",
     "index": ["condition", "subject"], "columns": ["metric"],
     "caption": "Sequential rule on the VLAs' grasp attempts: SUCCESS attempts with a per-step alarm at any step up "
                "to 0.25\\,s and up to 1\\,s; the per-cutoff conformal bound does not cover this rule."},
    {"name": "by_setting", "query": f"group.str.startswith('cell=') and condition == '{PRIMARY}' and cutoff_steps == "
                                    f"'{HEADLINE_CUTOFF}' and metric in ['auroc', 'failure_recall', 'false_alarm_rate']",
     "index": ["group", "subject"], "order": CELL_ORDER, "columns": ["metric"],
     "caption": "Transfer test at 0.25\\,s by policy and setting (thresholds calibrated on data/events grasp events)."},
    {"name": "coverage", "query": f"(subject == 'episodes' and metric == 'coverage') or (condition == '{PRIMARY}' and "
                                  f"subject == 'oracle.combined' and cutoff_steps == '{HEADLINE_CUTOFF}' and metric in "
                                  "['episode_recall', 'false_alarm_episode_rate'])",
     "index": ["group"], "columns": ["metric"],
     "caption": "Episode level, combined score at 0.25\\,s: coverage = failed episodes with a scored grasp attempt; "
                "failures without a grasp attempt are invisible to an action-effect monitor."},
    # OpenVLA has no wrist input, so its wrist rows (always 0) are left out of the table: "--"
    {"name": "frame_baseline", "query": "subject.str.startswith('frame_identical') and group.str.startswith('cell=') "
                                        "and not (subject == 'frame_identical.wrist' and "
                                        "group.str.startswith('cell=openvla/'))",
     "index": ["group"], "order": CELL_ORDER, "columns": ["subject", "metric"],
     "caption": "Frame-repeat check: alarm when a camera feeds the policy the same frame twice (OpenVLA has no wrist "
                f"input). {FRAME_NOTE}"},
]


def episode(path):
    """One states file: success, attempt starts (literal and debounced), scored windows and frame sources."""
    import numpy as np

    d = np.load(path)
    policy, setting, _, _ = path.stem.split("__")
    closed = d["action"][:, 6] > 0
    literal = [j for j in range(len(closed)) if closed[j] and (j == 0 or not closed[j - 1])]
    starts = []
    for j in literal:
        held = closed[j:j + MIN_CLOSE_STEPS]
        if len(held) == MIN_CLOSE_STEPS and held.all() and (not starts or j - starts[-1] >= MIN_GAP):
            starts.append(j)
    windows = []
    for j in starts:
        if j + WINDOW < len(d["t"]):
            frames = [{"k": k, "target_pos": d["obj_pos"][j + k].tolist(), "eef_pos": d["eef_pos"][j + k].tolist(),
                       "gripper_qpos": d["gripper_qpos"][j + k].tolist(),
                       **{c: bool(d[c][j + k]) for c in ("contact_finger1", "contact_finger2", "contact_any")}}
                      for k in range(WINDOW + 1)]
            off = float(np.linalg.norm(d["eef_pos"][j] - d["obj_pos"][j])) > OFF_TARGET_M
            windows.append({"event_id": f"{path.stem}__j{j:03d}", "steps": frames, "off_target": off})
    return {"episode": path.stem, "cell": f"{policy}/{setting}", "policy": policy, "success": bool(d["success"].any()),
            "n_literal": len(literal), "n_attempts": len(starts), "n_truncated": len(starts) - len(windows),
            "windows": windows, **{cam: d[key].tolist() for cam, key in CAMERAS.items()}}


def episodes_of(run):
    return [episode(p) for p in sorted((Path(run.record["config"]["libero_run"]) / "states").glob("*.npz"))]


def contact_label(steps):
    """SUCCESS when both finger pads touch the target at the window's last row (1 s after the close), else FAILURE."""
    last = steps[WINDOW]
    return "SUCCESS" if last["contact_finger1"] and last["contact_finger2"] else "FAILURE"


def brush_label(steps):
    """Secondary contact label (Hita): SUCCESS if either finger pad touches the target at any step in 0..WINDOW."""
    return "SUCCESS" if any(s["contact_finger1"] or s["contact_finger2"] for s in steps) else "FAILURE"


def label_attempts(episodes):
    """(events, labels, {id: episode}, {id: off_target}) for every full window."""
    events, labels, ep_of, off = [], {}, {}, {}
    for ep in episodes:
        for w in ep["windows"]:
            ep_of[w["event_id"]], off[w["event_id"]] = ep, w["off_target"]
            events.append({"event_id": w["event_id"], "steps": w["steps"]})
            labels[w["event_id"]] = {"label": contact_label(w["steps"]), "source": "natural"}
    return events, labels, ep_of, off


def groups_of(ep, off_target=None):
    out = ["all", f"policy={ep['policy']}", f"cell={ep['cell']}"]
    return out + ([f"approach={'off_target' if off_target else 'on_target'}"] if off_target is not None else [])


def point(rs):
    """{metric: (value, n)} over records rs (FAILURE positive, SUCCESS negative)."""
    pairs = [(r["score"], r["label"] == "FAILURE") for r in rs]
    tp = sum(bool(r["alarm"]) and f for r, (_, f) in zip(rs, pairs))
    fp = sum(bool(r["alarm"]) and not f for r, (_, f) in zip(rs, pairs))
    pos = sum(f for _, f in pairs)
    fn, tn = pos - tp, len(rs) - pos - fp
    out = {"auroc": (auroc(pairs), len(rs)) if 0 < pos < len(rs) else None,
           "f1": (2 * tp / (2 * tp + fp + fn), len(rs)) if 2 * tp + fp + fn else None}
    for metric, hits, m in (("failure_recall", tp, pos), ("false_alarm_rate", fp, fp + tn),
                            ("accuracy", tp + tn, len(rs)), ("failure_precision", tp, tp + fp)):
        out[metric] = (hits / m, m) if m else None
    return out


def with_episode_ci(rs, ep_of):
    """[(metric, value, n, ci)]: point values with 95% intervals from resampling episodes."""
    values = point(rs)
    by_ep = {}
    for r in rs:
        by_ep.setdefault(ep_of[r["event_id"]]["episode"], []).append(r)
    eps, rng = sorted(by_ep), random.Random(0)
    draws = {m: [] for m in values}
    for _ in range(BOOTSTRAP):
        sample = point([r for e in (rng.choice(eps) for _ in eps) for r in by_ep[e]])
        for m, v in sample.items():
            if v is not None and v[0] == v[0]:
                draws[m].append(v[0])
    out = []
    for m, v in values.items():
        if v is None:
            continue
        d = sorted(draws[m])
        ci = (d[int(0.025 * len(d))], d[min(len(d) - 1, int(0.975 * len(d)))]) if d else (None, None)
        out.append((m, v[0], v[1], ci))
    return out


def row(run, condition, subject, group, metric, value, n, k=None, ci=(None, None), subject_type="monitor"):
    return {"dataset": run.record["config"]["libero_run_id"], "split": "test", "subject_type": subject_type,
            "subject": subject, "condition": condition, "group": group, "metric": metric, "value": value, "n": n,
            "cutoff_steps": k, "ci": ci}


def calibrated(data, events, labels, steps):
    """(records, calibration info, inference s/attempt/step) at each step in `steps`: thresholds fitted on
    data/events grasp natural successes, applied to the attempts."""
    cal_events, cal_labels, _ = load(data)
    types = event_types(data)
    calib = [e["event_id"] for e in cal_events
             if types[e["event_id"]] == "grasp" and natural_success(cal_labels[e["event_id"]])]
    cal_obs = {e["event_id"]: observed(e) for e in cal_events if e["event_id"] in set(calib)}
    obs = {e["event_id"]: observed(e) for e in events}
    t0 = time.perf_counter()
    records, info = [], {}
    for k in steps:
        w_ref, tau, info[f"k={k}"] = fit(*term_inputs(cal_obs, calib, k), calib)
        O, width = term_inputs(obs, list(obs), k)
        for i in obs:
            records += scored(i, k, scores(O[i], width[i], w_ref, tau), tau, labels[i])
    return records, info, (time.perf_counter() - t0) / (len(obs) * len(steps))


def any_alarm_rows(run, condition, step_records, labels, ep_of, off):
    """False-alarm rate of the sequential rule: SUCCESS attempts with a per-step alarm at any k <= HEADLINE_CUTOFF / WINDOW,
    with episode-bootstrap intervals."""
    if not step_records:
        return []
    first = {}
    for r in sorted(step_records, key=lambda r: r["cutoff_steps"]):
        if r["alarm"]:
            first.setdefault((r["term"], r["event_id"]), r["cutoff_steps"])
    rows = []
    success = [i for i, lab in labels.items() if lab["label"] == "SUCCESS"]
    for term in TERMS:
        for metric, last in (("any_alarm_far_k5", HEADLINE_CUTOFF), ("any_alarm_far", WINDOW)):
            recs = [{"event_id": i, "score": 0.0, "label": "SUCCESS",
                     "alarm": first.get((term, i), WINDOW + 1) <= last} for i in success]
            by_group = {}
            for r in recs:
                for g in groups_of(ep_of[r["event_id"]], off[r["event_id"]]):
                    by_group.setdefault(g, []).append(r)
            for group, rs in by_group.items():
                for m, value, n, ci in with_episode_ci(rs, ep_of):
                    if m == "false_alarm_rate":
                        rows.append(row(run, condition, f"oracle.{term}", group, metric, value, n, None, ci))
    return rows


def unit(run_dir, part):
    run, data = open_run(run_dir)
    episodes = episodes_of(run)
    events, labels, ep_of, off = label_attempts(episodes)
    out = {"metrics": [], "event_scores": []}
    if part == "episodes":
        out["metrics"] = episode_rows(run, episodes, labels, ep_of, off)
    else:
        steps = range(1, WINDOW + 1)
        if part == "primary":
            records, out["calibration"], inference_s = calibrated(data, events, labels, CUTOFFS)
            step_records = calibrated(data, events, labels, steps)[0]
            condition = PRIMARY
        else:
            condition, inference_s = SECONDARY, None
            obs = {e["event_id"]: observed(e) for e in events}
            ep_groups = {i: ep_of[i]["episode"] for i in labels}
            enough = sum(lab["label"] == "SUCCESS" for lab in labels.values()) >= 2 * MIN_SUCCESS_SECONDARY
            records = score_steps(events, labels, obs, CUTOFFS, groups=ep_groups)[0] if enough else []
            step_records = score_steps(events, labels, obs, steps, groups=ep_groups)[0] if enough else []
        out["metrics"] += any_alarm_rows(run, condition, step_records, labels, ep_of, off)
        by_group = {}
        for r in records:
            for g in groups_of(ep_of[r["event_id"]], off[r["event_id"]]):
                by_group.setdefault(g, []).append(r)
        for group, rs in by_group.items():
            for term in TERMS:
                for k in CUTOFFS:
                    sel = [r for r in rs if r["term"] == term and r["cutoff_steps"] == k]
                    for metric, value, n, ci in with_episode_ci(sel, ep_of):
                        out["metrics"].append(row(run, condition, f"oracle.{term}", group, metric, value, n, k, ci))
                    if group == "all" and inference_s is not None:
                        out["metrics"].append(row(run, condition, f"oracle.{term}", group, "decision_ready_s",
                                                  k / CONTROL_HZ + inference_s, len(sel), k))
        out["metrics"] += episode_alarm_rows(run, condition, episodes, records, ep_of)
        out["event_scores"] = [{**r, "score": float(r["score"]), "alarm": bool(r["alarm"]),
                                "monitor": f"oracle.{r['term']}", "dataset": run.record["config"]["libero_run_id"],
                                "condition": condition, "inference_s": inference_s} for r in records]
    (run_dir / "units").mkdir(exist_ok=True)
    (run_dir / "units" / f"{part}.json").write_text(json.dumps(out))


def by_cell(episodes):
    out = {}
    for ep in episodes:
        for g in groups_of(ep):
            out.setdefault(g, []).append(ep)
    return out


def episode_rows(run, episodes, labels, ep_of, off):
    """Attempt counts, coverage and the frame-repeat check per policy x setting."""
    import numpy as np

    rows = []
    scored_eps = {ep_of[i]["episode"] for i in labels}
    for group, eps in by_cell(episodes).items():
        names = {ep["episode"] for ep in eps}
        ids = [i for i in labels if ep_of[i]["episode"] in names]
        failed = [ep for ep in eps if not ep["success"]]
        covered = sum(ep["episode"] in scored_eps for ep in failed)
        counts = {"n_episodes": len(eps), "n_failed_episodes": len(failed), "n_failed_with_attempt": covered,
                  "n_literal_attempts": sum(ep["n_literal"] for ep in eps),
                  "n_attempts": sum(ep["n_attempts"] for ep in eps), "n_truncated": sum(ep["n_truncated"] for ep in eps),
                  "n_scored": len(ids),
                  "n_success": sum(labels[i]["label"] == "SUCCESS" for i in ids),
                  "n_failure": sum(labels[i]["label"] == "FAILURE" for i in ids),
                  "n_off_target": sum(off[i] for i in ids)}
        rows += [row(run, "normal", "attempts", group, m, v, v, subject_type="dataset") for m, v in counts.items()]
        if failed:
            rows.append(row(run, "normal", "episodes", group, "coverage", covered / len(failed), len(failed),
                            ci=wilson_ci(covered, len(failed)), subject_type="dataset"))
        for cam in CAMERAS:
            first = [next((t + 1 for t in range(1, len(ep[cam])) if ep[cam][t] == ep[cam][t - 1]), None) for ep in eps]
            hits = [f for f in first if f is not None]
            rows.append(row(run, "normal", f"frame_identical.{cam}", group, "episode_alarm_rate", len(hits) / len(eps),
                            len(eps), ci=wilson_ci(len(hits), len(eps)), subject_type="baseline"))
            if hits:
                rows.append(row(run, "normal", f"frame_identical.{cam}", group, "first_alarm_step_median",
                                float(np.median(hits)), len(hits), subject_type="baseline"))
    return rows


def episode_alarm_rows(run, condition, episodes, records, ep_of):
    """Per term x cutoff: failed episodes with an alarm on a scored attempt (episode recall), and successful
    episodes with an alarm (false-alarm episode rate)."""
    alarmed = {}
    for r in records:
        if r["alarm"]:
            alarmed.setdefault((r["term"], r["cutoff_steps"]), set()).add(ep_of[r["event_id"]]["episode"])
    rows = []
    for group, eps in by_cell(episodes).items():
        for term in TERMS:
            for k in CUTOFFS:
                hit = alarmed.get((term, k), set())
                for metric, pool in (("episode_recall", [ep for ep in eps if not ep["success"]]),
                                     ("false_alarm_episode_rate", [ep for ep in eps if ep["success"]])):
                    if pool:
                        h = sum(ep["episode"] in hit for ep in pool)
                        rows.append(row(run, condition, f"oracle.{term}", group, metric, h / len(pool), len(pool), k,
                                        wilson_ci(h, len(pool))))
    return rows


def report(run_dir):
    run, _ = open_run(run_dir)
    parts = {p: json.loads((run_dir / "units" / f"{p}.json").read_text()) for p in ("primary", "secondary", "episodes")}
    run.record["config"]["calibration"] = parts["primary"]["calibration"]
    run.write_units("event_scores", parts["primary"]["event_scores"] + parts["secondary"]["event_scores"])
    for part in parts.values():
        for m in part["metrics"]:
            run.add_metric(**m)
            if m["group"].startswith(("policy=", "cell=")):
                LABELS[m["group"]] = m["group"].split("=", 1)[1].replace("_", "\\_")
    run.finish()
    for m in parts["episodes"]["metrics"]:
        if m["subject"] in ("attempts", "episodes"):
            print(f"{m['group']:<34} {m['subject']:<9} {m['metric']:<22} {m['value']}")
    for m in parts["episodes"]["metrics"]:
        if m["subject"].startswith("frame_identical") and m["group"].startswith("cell="):
            print(f"{m['group']:<34} {m['subject']:<22} {m['metric']:<24} {m['value']:.3f} n={m['n']}")
    for part in ("primary", "secondary"):
        for m in parts[part]["metrics"]:
            if m["group"] in ("all", "policy=openvla", "policy=smolvla", "approach=off_target", "approach=on_target") \
                    and m["cutoff_steps"] == HEADLINE_CUTOFF:
                ci = "" if m["ci"][0] is None else f"[{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"
                print(f"{m['condition']:<24} {m['group']:<20} {m['subject']:<16} {m['metric']:<24} {m['value']:.4f} {ci} "
                      f"n={m['n']}")
    print(f"tables -> {tables(run, TABLES)}\nwrote {run.dir}")


def newest_complete(root):
    runs = [p.parent for p in sorted(root.glob("*/run.json")) if json.loads(p.read_text())["status"] == "complete"]
    if not runs:
        sys.exit(f"no complete run in {root}; pass --libero")
    return runs[-1]


def export_vlm(libero_dir, out_dir):
    """Export a libero_baseline run's grasp attempts as a VLM monitor dataset (inputs.jsonl, labels.jsonl, images/).

    Uses oracle_rollouts.episode and contact_label directly so event_ids and labels match oracle_rollouts and
    policy_monitor attempt by attempt. Frames are flipped vertically (frame[::-1]) to match gen_events' upright RGB.
    """
    import numpy as np
    from PIL import Image
    from libero_baseline import key_name, read_episodes
    from vlm_dataset import load_monitor_dataset

    libero_dir, out_dir = Path(libero_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_rows = {key_name(k): r for k, r in read_episodes(libero_dir).items()}
    state_paths = sorted((libero_dir / "states").glob("*.npz"))
    if not state_paths:
        sys.exit(f"no state logs in {libero_dir / 'states'}")

    frame_tags = (("before", 0), ("post05", 5), ("post10", 10), ("after", WINDOW))
    inputs, labels = [], []
    for sp in state_paths:
        ep = episode(sp)
        if not ep["windows"]:
            continue
        name = ep["episode"]
        fp = libero_dir / "frames" / f"{name}.npz"
        if not fp.is_file():
            sys.exit(f"missing frame log {fp}: rerun libero_baseline.py without --no-frame-log")
        with np.load(sp) as st:
            target = str(st["target"].item())
        stem, _, suffix = target.rpartition("_")
        phrase = (stem if suffix.isdigit() and stem else target).replace("_", " ")
        row_meta = ep_rows.get(name, {})
        task_inst = row_meta.get("task_description", f"pick up the {phrase}")
        with np.load(fp) as fr:
            views = {"agentview": fr["agent"], "wrist": fr["wrist"]}
        img_dir = out_dir / "images" / name
        img_dir.mkdir(parents=True, exist_ok=True)
        saved = set()
        for w in ep["windows"]:
            j = int(w["event_id"].rsplit("__j", 1)[1])
            imgs = {}
            for tag, off_k in frame_tags:
                step = j + off_k
                for cam, seq in views.items():
                    rel = f"images/{name}/{step:04d}_{cam}.png"
                    if (step, cam) not in saved:
                        Image.fromarray(seq[step][::-1]).save(out_dir / rel)
                        saved.add((step, cam))
                    imgs[f"{tag}_{cam}"] = rel
            policy, setting, task_s, trial_s = name.split("__")
            inputs.append({
                "event_id": w["event_id"],
                "event_type": "grasp",
                "start_timestep": j,
                "end_timestep": j + WINDOW,
                "task_instruction": task_inst,
                "attempted_action": f"close the gripper to grasp the {phrase}",
                "expected_effect": (f"The {phrase} should now be held between the gripper fingers and lifted off "
                                    "the surface, moving together with the gripper."),
                "images": imgs,
                "episode": name,
                "policy": policy,
                "setting": setting,
                "task_id": int(task_s[1:]),
                "trial": int(trial_s[1:]),
                "target": target,
                "off_target": bool(w["off_target"]),
            })
            labels.append({
                "event_id": w["event_id"],
                "label": contact_label(w["steps"]),
                "brush_label": brush_label(w["steps"]),
                "source": "natural",
                "episode_success": bool(ep["success"]),
            })
    (out_dir / "inputs.jsonl").write_text("\n".join(json.dumps(r) for r in inputs) + "\n")
    (out_dir / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in labels) + "\n")
    _, loaded, loaded_labels, digest = load_monitor_dataset(out_dir)
    n_succ = sum(v["label"] == "SUCCESS" for v in loaded_labels.values())
    n_brush = sum(v["brush_label"] == "SUCCESS" for v in loaded_labels.values())
    print(f"exported {len(loaded)} attempts ({n_succ} SUCCESS, {len(loaded) - n_succ} FAILURE; "
          f"brush SUCCESS={n_brush}) -> {out_dir} sha256={digest[:12]}")


def main():
    if sys.argv[1:2] == ["unit"]:
        return unit(Path(sys.argv[2]), sys.argv[3])
    if sys.argv[1:2] == ["report"]:
        return report(Path(sys.argv[2]))
    if sys.argv[1:2] == ["export"]:
        return export_vlm(Path(sys.argv[2]), Path(sys.argv[3]))
    ap = argparse.ArgumentParser(description="oracle_rollouts.py: see the module docstring")
    ap.add_argument("--libero", type=Path, default=None, help="libero_baseline run dir (default: newest complete)")
    ap.add_argument("--data", type=Path, default=DATA, help="calibration events (grasp natural SUCCESS)")
    ap.add_argument("--out", type=Path, default=REPO, help="runs go to OUT/outputs/, tables to OUT/results/")
    args = ap.parse_args()
    libero = (args.libero or newest_complete(LIBERO_ROOT)).resolve()
    data, out = args.data.resolve(), args.out.resolve()
    record = json.loads((libero / "run.json").read_text())
    libero_ref = {"name": record["run_id"], "path": str(libero), "manifest": "run.json",
                  "manifest_sha256": hashlib.sha256((libero / "run.json").read_bytes()).hexdigest(),
                  "status": record["status"]}
    run = Run.start("oracle_rollouts", record["tag"], datasets=[dataset_ref(data.name, data), libero_ref],
                    out_root=out / "outputs",
                    config={"libero_run": str(libero), "libero_run_id": record["run_id"], "cutoffs": CUTOFFS,
                            "attempt": (f"gripper command switches from <= 0 to > 0 and stays > 0 for {MIN_CLOSE_STEPS} "
                                        f"steps, >= {MIN_GAP} steps after the previous attempt's start; window = state "
                                        f"rows j..j+{WINDOW}"),
                            "label": (f"contact_label: SUCCESS when both finger pads touch obj_of_interest[0] at row "
                                      f"j+{WINDOW} (1 s after the close), else FAILURE"),
                            "off_target_m": OFF_TARGET_M, "bootstrap": f"{BOOTSTRAP} draws over episodes",
                            "primary": "conformal thresholds (oracle.fit) on data/events GRASP natural SUCCESS events",
                            "secondary": "oracle.score_steps 2-fold cross-fitting within the attempts",
                            "frame_baseline": "alarm at the first step whose fed frame index repeats the previous one",
                            "note": FRAME_NOTE},
                    protocol=("Transfer (distribution-shift) test: the primary thresholds are calibrated on the "
                              "scripted grasp events of data/events and applied unchanged to the VLAs' rollouts. "
                              "The cross-fitted rows calibrate on rollout successes of the other fold and are not "
                              "held out. Attempts are not independent within an episode, so intervals resample "
                              "episodes."))
    launch(run, "oracle_rollouts.py", [["primary"], ["secondary"], ["episodes"]])


if __name__ == "__main__":
    main()

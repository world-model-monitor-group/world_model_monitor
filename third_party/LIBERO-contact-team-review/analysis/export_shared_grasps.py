"""Export a reproducible, lift-anchored finger-contact benchmark from the group's LIBERO logs."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image


CUTOFFS = (0, 5, 10, 20)
DEFAULT_LIFT_Z = 0.1
LABEL_RULE = ("SUCCESS if either finger pad touches the named target in any state from the close "
              "command through the state immediately before executing the lift command (both inclusive).")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attempt_ledger(name, action, min_close_steps, min_gap, lift_z):
    """Action row j executes from state j to j+1. Only actions define eligibility."""
    if not math.isfinite(lift_z) or lift_z <= 0:
        raise ValueError("lift_z must be a positive finite normalized action threshold")
    if action.ndim != 2 or action.shape[1] != 7 or not np.isfinite(action).all():
        raise ValueError(f"{name}: expected finite T x 7 actions")
    closed = action[:, 6] > 0
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]]) if len(closed) else ()
    previous = None
    for index, close in enumerate(map(int, starts)):
        next_close = int(starts[index+1]) if index+1 < len(starts) else len(action)
        open_rows = np.flatnonzero(~closed[close:])
        end = close + int(open_rows[0]) if open_rows.size else len(action)
        ups = np.flatnonzero(action[close:end, 2] >= lift_z)
        candidate = close + int(ups[0]) if ups.size else None
        decision = {"observation_end_step": next_close, "observation_end_reason":
                    "next_close" if next_close < len(action) else "episode_end", "first_up_command_step": candidate,
                    "event_id": f"{name}__j{close:03d}", "episode": name, "close_step": close,
                    "phase_end_step": end, "phase_end_reason": "reopen" if end < len(action) else "episode_end",
                    "lift_step": None, "close_action_z": float(action[close, 2]),
                    "upward_at_close": bool(action[close, 2] >= lift_z), "available_cutoffs": []}
        if end - close < min_close_steps:
            status = "short_close"
        elif previous is not None and close - previous < min_gap:
            status = "close_within_min_gap"
        else:
            previous = close
            if candidate is None:
                status = "no_lift_before_" + decision["phase_end_reason"]
            elif candidate < close + min_close_steps - 1:
                # Overlapping phases do not establish a distinct close-then-lift transition.
                status = "lift_before_close_confirmed"
            else:
                decision.update(lift_step=candidate, lift_action_z=float(action[candidate, 2]),
                                available_cutoffs=[k for k in CUTOFFS if candidate + k <= next_close])
                status = "anchored"
        yield {**decision, "status": status}


def save_frames(output, episode, views, indices):
    folder = output / "images" / episode
    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    for step in sorted(indices):
        entry = {"step": step}
        for camera, sequence in views.items():
            path = folder / f"{step:04d}_{camera}.png"
            Image.fromarray(sequence[step][::-1]).save(path)
            entry[camera] = path.relative_to(output).as_posix()
        frames[step] = entry
    return frames


def validate_monitor_channels(states, name, policy, count):
    """Preserve the raw pose and policy inputs teammates need for this episode."""
    steps = count - 1
    dimensions = {"obj_pos": (count, 3), "obj_quat": (count, 4), "eef_pos": (count, 3),
                  "gripper_qpos": (count, 2), "success": (count,), "contact_any": (count,),
                  "decision": (steps,), "src_agent": (steps,), "src_wrist": (steps,),
                  "entropy": (steps, 7), "action_std": (steps, 7)}
    for key, shape in dimensions.items():
        if key not in states.files:
            raise ValueError(f"{name}: raw monitor input {key} missing")
        values = states[key]
        if values.shape != shape:
            raise ValueError(f"{name}: raw monitor input {key} must have shape {shape}")
        if policy == "smolvla" and key in ("entropy", "action_std"):
            if not np.isinf(values).any():
                continue  # SmolVLA supplies no token uncertainty; upstream stores NaNs.
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: invalid values in {key}")
    if "chunk" not in states.files:
        raise ValueError(f"{name}: policy chunk unavailable; rerun baseline with chunk logging")
    chunk = states["chunk"]
    if (chunk.ndim != 3 or chunk.shape[0] != steps or chunk.shape[1] < 1 or chunk.shape[2] != 7
            or not np.isfinite(chunk).all()):
        raise ValueError(f"{name}: invalid policy chunk dimensions or values")


def export(repo, run, output, lift_z=DEFAULT_LIFT_Z):
    if not (repo / "libero_baseline.py").is_file():
        raise ValueError(f"{repo}: expected the group repository root")
    sys.path.insert(0, str(repo.resolve()))
    from libero_baseline import CONTROL_HZ, key_name, read_episodes
    from oracle_rollouts import MIN_CLOSE_STEPS, MIN_GAP

    if CONTROL_HZ != 20:
        raise ValueError("This protocol expects 20 Hz.")
    record = json.loads((run / "run.json").read_text())
    if record.get("status") != "complete":
        raise ValueError("Finish the baseline run before freezing an export.")
    records = {key_name(k): row for k, row in read_episodes(run).items()}
    if not records:
        raise ValueError(f"No valid episodes in {run}/episodes*.jsonl")
    for folder in ("states", "frames"):
        names = {p.stem for p in (run / folder).glob("*.npz")}
        if names != set(records):
            raise ValueError(f"{folder} differs from valid episode IDs: missing {sorted(records.keys()-names)[:5]}, "
                             f"extra {sorted(names-records.keys())[:5]}")

    attempts, labels, queries, episodes = [], [], [], []
    for name, row in sorted(records.items()):
        state_path = Path("states") / (name + ".npz")
        frame_path = Path("frames") / (name + ".npz")
        n_states = row["steps"] + 1
        with np.load(run / state_path) as states:
            validate_monitor_channels(states, name, row["policy"], n_states)
            target = str(states["target"].item())
            t, action = states["t"], states["action"]
            left, right = states["contact_finger1"], states["contact_finger2"]
            if (not np.array_equal(t, np.arange(n_states)) or action.shape != (n_states - 1, 7)
                    or any(pad.shape != (n_states,) or pad.dtype != np.bool_ for pad in (left, right))):
                raise ValueError(f"{name}: state, action or contact records disagree with the episode schema")
        with np.load(run / frame_path) as raw:
            views = {"agentview": raw["agent"], "wrist": raw["wrist"]}
        for camera, frames in views.items():
            if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[0] != n_states or frames.shape[-1] != 3:
                raise ValueError(f"{name}: {camera} has invalid RGB frame shape or dtype")
        if hashlib.sha1(views["agentview"][:21].tobytes()).hexdigest()[:12] != row["frames20_sha1"]:
            raise ValueError(f"{name}: saved frames disagree with the group's agent-camera digest")

        target_name, _, suffix = target.rpartition("_")
        target_text = (target_name if suffix.isdigit() and target_name else target).replace("_", " ")
        details = {"episode": name, "policy": row["policy"], "setting": row["setting"], "task_id": row["task"],
                   "trial": row["trial"], "target": target, "state_file": str(state_path), "frame_file": str(frame_path)}
        ledger = list(attempt_ledger(name, action, MIN_CLOSE_STEPS, MIN_GAP, lift_z))
        ep_queries = []
        for a in ledger:
            close, lift = a["close_step"], a["lift_step"]
            attempts.append({**details, **a, "close_s": close / CONTROL_HZ,
                             "lift_s": None if lift is None else lift / CONTROL_HZ,
                             "missing_cutoffs": [k for k in CUTOFFS if k not in a["available_cutoffs"]]})
            if lift is None:
                continue
            touches = np.flatnonzero(left[close:lift+1] | right[close:lift+1])
            contact = close + int(touches[0]) if touches.size else None
            labels.append({**details, "event_id": a["event_id"], "close_step": close, "lift_step": lift,
                           "label": "SUCCESS" if contact is not None else "FAILURE",
                           "contact_at_close": bool(left[close] or right[close]), "first_contact_step": contact,
                           "first_contact_s": None if contact is None else contact / CONTROL_HZ})
            for k in a["available_cutoffs"]:
                at = lift + k
                ep_queries.append({"event_id": a["event_id"], "episode": name, "close_step": close,
                                   "lift_step": lift, "observation_step": at, "cutoff_steps": k,
                                   "observation_s": at / CONTROL_HZ, "cutoff_s": k / CONTROL_HZ,
                                   "frame_steps": [close, (close + lift)//2, lift, at], "target": target,
                                   "task_instruction": row["task_description"],
                                   "attempted_action": f"close the gripper fingers around the {target_text}",
                                   "expected_effect": f"At least one finger pad touched the {target_text} "
                                                      "during closing, by the start of the lift command."})
        if ep_queries:
            selected = {s for q in ep_queries for s in q["frame_steps"]}
            index = save_frames(output, name, views, selected)
            for q in ep_queries:
                queries.append({**q, "frames": [index[s] for s in q["frame_steps"]]})
        episodes.append({**details, "n_states": n_states, "literal_closes": len(ledger),
                         "status_counts": dict(Counter(a["status"] for a in ledger))})
        del views, frames

    write_rows(output / "attempts.jsonl", attempts)
    write_rows(output / "labels.jsonl", labels)
    write_rows(output / "queries.jsonl", queries)
    write_rows(output / "episodes.jsonl", episodes)
    raw_paths = [run / "run.json", *sorted(run.glob("episodes*.jsonl"))]
    for ep in episodes:
        raw_paths.extend([run / ep["state_file"], run / ep["frame_file"]])
    write_rows(output / "raw_files.jsonl", ({"path": p.relative_to(run).as_posix(), "sha256": sha256(p),
                                            "size_bytes": p.stat().st_size} for p in raw_paths))
    successes = sum(row["label"] == "SUCCESS" for row in labels)
    info = {"protocol": "target_contact_by_lift_v1", "baseline_run": run.name,
            "baseline_commit": record.get("git_commit"), "label_rule": LABEL_RULE,
            "control_hz": CONTROL_HZ, "observation_steps": list(CUTOFFS),
            "close_rule": "action[:,6] > 0 rising edge (positive at row 0 counts); keep stable close runs, "
                          "suppress starts too near a previously accepted start, as in oracle_rollouts.episode",
            "min_close_steps": MIN_CLOSE_STEPS, "min_close_start_gap_steps": MIN_GAP,
            "lift_rule": "First executed action's normalized world-z translation at least lift_z_threshold while "
                         "still commanded closed. Exclude attempts where this first upward command precedes confirmation "
                         "of min_close_steps. A proxy for "
                         "lift intent, independent of object motion and observed contact.",
            "lift_z_threshold": lift_z, "indexing": "action[j] executes from state/frame j to j+1. "
                    "lift_step is the pre-execution state row of that action. Contact at close_step counts.",
            "cutoff_rule": "Score if lift_step+k is at or before the next literal close command's pre-execution state or "
                           "the last state. Late cutoffs may have fewer eligible attempts.",
            "camera_feed": "live agentview and wrist at identical state indices, vertically flipped to upright",
            "frame_selection": "close, floor((close+lift)/2), lift, lift+cutoff; repeated slots are intentional. "
                               "Every raw frame of the closing phase remains available in frames/*.npz in the run.",
            "raw_file_root": "Original baseline run directory; paths in raw_files.jsonl and episodes.jsonl are relative.",
            "n_episodes": len(records), "n_literal_closes": len(attempts), "n_scored": len(labels),
            "n_success": successes, "n_failure": len(labels)-successes, "n_queries": len(queries),
            "attempt_status_counts": dict(Counter(a["status"] for a in attempts)),
            "n_eligible_by_cutoff": {str(k): sum(q["cutoff_steps"] == k for q in queries) for k in CUTOFFS}}
    (output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    files = sorted(p for p in output.rglob("*") if p.is_file())
    with (output / "SHA256SUMS").open("w") as stream:
        for p in files:
            stream.write(f"{sha256(p)}  {p.relative_to(output).as_posix()}\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Root of the group's world_model_monitor checkout")
    parser.add_argument("--run", type=Path, required=True, help="Completed group baseline run with states/ and frames/")
    parser.add_argument("--out", type=Path, required=True, help="New shared benchmark directory")
    parser.add_argument("--lift-z-threshold", type=float, default=DEFAULT_LIFT_Z,
                        help="Minimum upward normalized translation command to anchor an attempt (default 0.1)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-grasps-", dir=args.out.parent) as temp:
        package = Path(temp) / "dataset"
        package.mkdir()
        info = export(args.repo, args.run, package, args.lift_z_threshold)
        package.rename(args.out)
    print(f"{args.out}: {info['n_scored']} lift-anchored attempts ({info['n_success']} contact, "
          f"{info['n_failure']} no contact); {info['n_queries']} eligible queries.")


if __name__ == "__main__":
    main()

"""Regression tests for contact labels, causal camera indexing and the team's attempt IDs."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import numpy as np
from PIL import Image

from export_shared_grasps import attempt_ledger, export, sha256


class SharedContactTests(unittest.TestCase):
    def test_close_retries_and_lift_detection_use_only_actions(self):
        actions = np.zeros((66, 7))
        for start, stop in [(0, 2), (4, 9), (11, 18), (30, 41), (52, 61), (65, 66)]:
            actions[start:stop, 6] = 1
        actions[0, 2] = 0.5  # short close
        actions[30, 2] = 0.5  # unconfirmed simultaneous rise
        actions[6, 2] = 0.09  # sub-deadband jitter
        actions[7, 2] = 0.15  # accepted lift
        rows = list(attempt_ledger("ep", actions, 3, 20, 0.1))
        self.assertEqual([r["status"] for r in rows],
                         ["short_close", "anchored", "close_within_min_gap", "lift_before_close_confirmed",
                          "no_lift_before_reopen", "short_close"])
        self.assertEqual(rows[1]["lift_step"], 7)
        self.assertEqual(rows[1]["available_cutoffs"], [0])
        self.assertTrue(rows[3]["upward_at_close"])

    def test_export_of_brief_contact_late_contact_reopen_and_episode_end(self):
        name = "smolvla__Normal__t00__r00"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, out = root / "run", root / "benchmark"
            (run / "frames").mkdir(parents=True)
            (run / "states").mkdir()
            out.mkdir()
            (root / "libero_baseline.py").touch()
            t = np.arange(76)
            actions = np.zeros((75, 7))
            actions[:39, 6], actions[42:55, 6], actions[65:, 6] = 1, 1, 1
            actions[[22, 48, 71], 2] = 0.2
            left, right = np.zeros(len(t), bool), np.zeros(len(t), bool)
            right[21] = True   # late, brief one-pad contact, after the old 1-second deadline
            left[49] = True    # after lift for second attempt; must not count
            left[65] = True    # contact already present when closing starts
            state_path = run / "states" / (name + ".npz")
            np.savez(state_path, t=t, target="ketchup_1", action=actions,
                     contact_finger1=left, contact_finger2=right, contact_any=np.ones(len(t), bool),
                     success=np.zeros(len(t), bool), eef_pos=np.zeros((len(t),3)), obj_pos=np.zeros((len(t),3)),
                     obj_quat=np.zeros((len(t),4)), gripper_qpos=np.zeros((len(t),2)),
                     decision=t[:-1], src_agent=t[:-1], src_wrist=t[:-1], chunk=np.zeros((len(actions),50,7)),
                     entropy=np.full((len(actions),7),np.nan), action_std=np.full((len(actions),7),np.nan))
            images = np.zeros((len(t), 3, 4, 3), np.uint8)
            images[:, -1, :, :] = t[:, None, None]
            np.savez(run / "frames" / (name + ".npz"), agent=images, wrist=images)
            ep = {"policy": "smolvla", "setting": "Normal", "task": 0, "trial": 0, "steps": len(actions),
                  "task_description": "put ketchup in basket", "frames20_sha1": hashlib.sha1(images[:21]).hexdigest()[:12]}
            (run / "run.json").write_text(json.dumps({"status": "complete", "git_commit": "fixture"}))
            (run / "episodes_smolvla0.jsonl").write_text(json.dumps(ep)+"\n")
            modules = {"libero_baseline": SimpleNamespace(CONTROL_HZ=20, key_name=lambda k: k,
                                                          read_episodes=lambda path: {name: ep}),
                       "oracle_rollouts": SimpleNamespace(MIN_CLOSE_STEPS=3, MIN_GAP=20)}
            with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
                info = export(root, run, out)
            def read(file):
                return [json.loads(line) for line in (out / file).read_text().splitlines()]
            labels, queries = read("labels.jsonl"), read("queries.jsonl")
            self.assertEqual(info["n_scored"], 3)
            self.assertEqual([r["label"] for r in labels], ["SUCCESS", "FAILURE", "SUCCESS"])
            self.assertEqual([r["first_contact_step"] for r in labels], [21, None, 65])
            self.assertTrue(labels[2]["contact_at_close"])
            self.assertEqual(info["n_eligible_by_cutoff"], {"0": 3, "5": 2, "10": 2, "20": 1})
            for row in queries:
                self.assertNotIn("label", row)
                self.assertNotIn("first_contact_step", row)
                self.assertEqual(row["frame_steps"][-1], row["lift_step"] + row["cutoff_steps"])
                self.assertEqual(row["frame_steps"], [f["step"] for f in row["frames"]])
                self.assertEqual(row["frame_steps"], sorted(row["frame_steps"]))
                for frame in row["frames"]:
                    with Image.open(out / frame["agentview"]) as im:
                        self.assertEqual(im.getpixel((0, 0))[0], frame["step"])
            for raw in read("raw_files.jsonl"):
                self.assertEqual(raw["sha256"], sha256(run / raw["path"]))
            for line in (out / "SHA256SUMS").read_text().splitlines():
                digest, path = line.split("  ", 1)
                self.assertEqual(digest, sha256(out / path))
            # Missing policy-state logging cannot yield a shared dataset.
            with np.load(state_path) as original:
                arrays = {k: original[k] for k in original.files if k != "chunk"}
            np.savez(state_path, **arrays)
            with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
                with self.assertRaisesRegex(ValueError, "policy chunk unavailable"):
                    export(root, run, out)


if __name__ == "__main__":
    unittest.main()

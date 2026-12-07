"""Exercise the rollout calibration command with labeled toy episodes."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("calibrate_vlm.py")
CUTOFFS = (5, 10, 20)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.attempts = []
        self.predictions = []
        for policy in ("smolvla", "openvla"):
            for fold in (0, 1):
                episode = f"{policy}-episode-{fold}"
                for label in ("SUCCESS", "FAILURE"):
                    event = f"{episode}-{label}"
                    self.attempts.append(dict(event_id=event, episode_id=episode,
                                              policy=policy, fold=fold, label=label,
                                              calibration_eligible=label == "SUCCESS"))
                    if policy == "openvla":
                        # Every failure ties the largest calibration success.
                        base_score = 0.65
                    elif label == "FAILURE":
                        base_score = 0.5
                    else:
                        base_score = 0.9 if fold == 0 else 0.2
                    for cutoff in CUTOFFS:
                        # Disjoint ranges expose any accidental pooling of cutoffs.
                        self.predictions.append(dict(event_id=event, cutoff_steps=cutoff,
                                                     failure_score=base_score + cutoff))

    @staticmethod
    def write_csv(path, rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def invoke(self, *, allow_subset=True, jsonl=False, model="qwen-ab"):
        manifest = self.root / "manifest.csv"
        self.write_csv(manifest, self.attempts)
        path = self.root / ("qwen_ab.jsonl" if jsonl else "qwen_ab.csv")
        if jsonl:
            with path.open("w") as stream:
                for row in self.predictions:
                    row = row.copy()
                    row["observation_steps"] = row.pop("cutoff_steps")
                    stream.write(json.dumps(row) + "\n")
        else:
            self.write_csv(path, self.predictions)
        self.out = self.root / "result"
        args = [sys.executable, str(SCRIPT), "--manifest", str(manifest),
                "--predictions", str(path), "--out", str(self.out),
                "--model", model, "--min-calibration", "1"]
        if allow_subset:
            args.append("--allow-subset")
        return subprocess.run(args, capture_output=True, text=True)

    def pooled(self):
        with (self.out / "summary.csv").open(newline="") as stream:
            return {int(row["cutoff_steps"]): row for row in csv.DictReader(stream)
                    if row["policy"] == "ALL"}

    def test_calibrates_with_other_fold_successes_for_same_policy_and_cutoff(self):
        result = self.invoke(jsonl=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = self.pooled()
        self.assertEqual(set(summary), set(CUTOFFS))
        for row in summary.values():
            self.assertEqual(int(row["n_eligible"]), 8)
            # SmolVLA fold 0 exceeds the fold-1 threshold on both attempts.
            # Fold 1 stays below the fold-0 threshold. OpenVLA never exceeds its own.
            self.assertEqual(int(row["n_failure_alarms"]), 1)
            self.assertEqual(int(row["n_false_alarms"]), 1)
            self.assertEqual(int(row["n_unavailable"]), 0)
        with (self.out / "decisions.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 8 * len(CUTOFFS))

    def test_missing_prediction_retains_denominator(self):
        self.predictions = [row for row in self.predictions if not
                            (row["event_id"] == "smolvla-episode-0-FAILURE"
                             and row["cutoff_steps"] == 5)]
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = self.pooled()
        self.assertEqual(int(summary[5]["n_eligible"]), 8)
        self.assertEqual(int(summary[5]["n_unavailable"]), 1)
        # One missing failure prediction makes failure recall incomplete,
        # but the independent success denominator is fully observed.
        for key in ("failure_recall", "failure_recall_lo95", "failure_recall_hi95"):
            self.assertEqual(summary[5][key], "")
        self.assertNotEqual(summary[5]["false_alarm_rate"], "")
        self.assertNotEqual(summary[5]["false_alarm_rate_lo95"], "")
        self.assertNotEqual(summary[5]["false_alarm_rate_hi95"], "")
        self.assertEqual(int(summary[10]["n_unavailable"]), 0)

    def test_uses_finite_sample_order_statistic(self):
        self.attempts.clear()
        self.predictions.clear()
        for fold in (0, 1):
            for index in range(40):
                event = f"smol-{fold}-{index}"
                failure = index == 39
                self.attempts.append(dict(event_id=event, episode_id=event, fold=fold,
                                          policy="smolvla", label="FAILURE" if failure else "SUCCESS"))
                for cutoff in CUTOFFS:
                    self.predictions.append(dict(event_id=event, cutoff_steps=cutoff,
                                                 failure_score=37.5 if failure else index))
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        # 39 successes scored 0 through 38: rank ceil(.95 * 40) = 38,
        # so the threshold is 37. The largest success in each fold alarms.
        for row in self.pooled().values():
            self.assertEqual(int(row["n_false_alarms"]), 2)
            self.assertEqual(int(row["n_failure_alarms"]), 2)

    def test_requires_full_release_by_default(self):
        result = self.invoke(allow_subset=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Table 3", result.stderr)

    def test_no_calibration_success_withholds_held_out_decisions(self):
        self.predictions = [row for row in self.predictions if not
                            (row["event_id"] == "smolvla-episode-1-SUCCESS"
                             and row["cutoff_steps"] == 10)]
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        # The absent prediction is unavailable itself. The two held-out
        # SmolVLA attempts at this cutoff have no calibration success left.
        self.assertEqual(int(self.pooled()[10]["n_unavailable"]), 3)

    def test_rejects_unknown_attempt(self):
        self.predictions.append(dict(event_id="foreign", cutoff_steps=5, failure_score=0.9))
        self.assertNotEqual(self.invoke().returncode, 0)

    def test_rejects_episode_in_both_folds(self):
        self.attempts[0]["fold"] = 1
        self.assertNotEqual(self.invoke().returncode, 0)

    def test_reserved_successes_are_evaluated_but_do_not_set_thresholds(self):
        reserved = dict(self.attempts[0], event_id="reserved", calibration_eligible=False)
        self.attempts.append(reserved)
        self.predictions.extend(dict(event_id="reserved", cutoff_steps=k, failure_score=k+100)
                                for k in CUTOFFS)
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "thresholds.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["policy"] == "smolvla" and row["held_out_fold"] == "1":
                    self.assertEqual(int(row["n_calibration"]), 1)
                    self.assertAlmostEqual(float(row["threshold"]), int(row["cutoff_steps"]) + 0.9)
        for row in self.pooled().values():
            self.assertEqual(int(row["n_eligible"]), 9)
            self.assertEqual(int(row["n_false_alarms"]), 2)

    def test_ifailsense_fraction_ties_do_not_alarm(self):
        for row in self.predictions:
            row["failure_score"] = 0.75 if row["event_id"].endswith("FAILURE") else 0.5
        for row in self.predictions:
            if row["event_id"].startswith("openvla"):
                row["failure_score"] = 0.75
        result = self.invoke(model="ifailsense")
        self.assertEqual(result.returncode, 0, result.stderr)
        for row in self.pooled().values():
            self.assertEqual(int(row["n_false_alarms"]), 0)
            self.assertEqual(int(row["n_failure_alarms"]), 2)

    def test_rejects_ifailsense_score_outside_vote_fraction_domain(self):
        for row in self.predictions:
            row["failure_score"] = 0.5
        self.predictions[-1]["failure_score"] = 1.1
        result = self.invoke(model="ifailsense")
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()

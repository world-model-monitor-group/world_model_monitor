"""Regression tests for lift-time pairing, contact adjudication, attrition and timing."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import evaluate_lift_contact as ev


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class MatchingChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        queries, labels = [], []
        for idx, (label, cutoffs) in enumerate([("SUCCESS", ev.CUTOFFS), ("FAILURE", (0, 5, 10))]):
            info = dict(episode=f"e{idx}", event_id=f"i{idx}", close_step=3, lift_step=9)
            labels.append(dict(info, policy="p", setting="Normal", label=label))
            for k in cutoffs:
                queries.append(dict(info, cutoff_steps=k, observation_step=9+k, frame_steps=[3, 6, 9, 9+k]))
        (self.data / "dataset_info.json").write_text(json.dumps(
            dict(control_hz=20, protocol="target_contact_by_lift_v1")))
        jsonl(self.data / "queries.jsonl", queries)
        jsonl(self.data / "labels.jsonl", labels)
        (self.data / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(self.data.glob("*.json*"))))
        self.q, self.digest, listed = ev.load_queries(self.data)
        self.labels = ev.load_labels(self.data, self.q, listed)
        self.vlm = self.root / "qwen"
        self.vlm.mkdir()
        (self.vlm / "run_config.json").write_text(json.dumps({"model":"qwen","dataset_sha256":self.digest}))
        self.rows = []
        for (i,k), q in self.q.items():
            # Contact at i0 (initially a false alarm), no contact at i1 (initially abstains).
            pred = (("MISMATCH" if k == 0 else "SUCCESS") if i == "i0" else
                    ("UNCERTAIN" if k == 0 else "MISMATCH"))
            self.rows.append(dict(event_id=i, cutoff_steps=k, frame_steps=q["frame_steps"],
                                  observation_step=q["observation_step"], classification=pred,
                                  parse_ok=True, total_latency_ms=400))
        jsonl(self.vlm / "predictions.jsonl", self.rows)
        self.args = SimpleNamespace(vlm_runs=[self.vlm],team_predictions=[],allow_partial=False)

    def test_metrics_and_timing(self):
        preds = ev.load_predictions(self.args,self.q,self.digest)
        rows = list(ev.summarize(self.q, self.labels, preds, self.digest, 10))
        grouped = {(r["cohort"],r["cutoff_steps"]): r for r in rows if r["policy"]=="ALL"}
        a = grouped["eligible_at_cutoff",0]
        self.assertEqual((a["accuracy"],a["false_alarm_rate"],a["failure_recall"],a["n_abstain"]), (0,1,0,1))
        self.assertEqual(grouped["eligible_at_cutoff",5]["accuracy"],1)
        self.assertEqual(grouped["eligible_at_cutoff",20]["n_eligible"],1)
        self.assertEqual(grouped["same_four_cutoffs",0]["n_eligible"],1)
        self.assertEqual(grouped["eligible_at_cutoff",5]["n_failures_alarmed_by_1s"],1)
        first = list(ev.first_correct(self.q,self.labels,preds,self.digest))
        self.assertTrue(all(r["first_correct_cutoff_steps"] == 5 for r in first))
        self.assertTrue(all(r["first_correct_independent_s"] == 0.65 for r in first))
        self.assertTrue(all(r["first_correct_fifo_s"] == 0.8 for r in first))

    def test_refuse_mixed_or_unpaired_rows(self):
        for rows, message in ((self.rows + self.rows[:1], "duplicate"), (self.rows[1:], "missing"),
                              ([dict(self.rows[0],frame_steps=[3, 6, 9, 10])] + self.rows[1:], "camera frames")):
            jsonl(self.vlm / "predictions.jsonl", rows)
            with self.assertRaisesRegex(ValueError, message):
                ev.load_predictions(self.args,self.q,self.digest)
        with self.assertRaisesRegex(ValueError,"incompatible dataset"):
            ev.load_predictions(self.args,self.q,"wrong")
        self.args.allow_partial = True
        jsonl(self.vlm / "predictions.jsonl",self.rows[1:])
        preds = ev.load_predictions(self.args,self.q,self.digest)
        rows = list(ev.summarize(self.q,self.labels,preds,self.digest,10))
        self.assertTrue(any(r["n_missing"] and r["accuracy"] is None for r in rows))

    def test_shared_template_is_blind_and_matches_vlm(self):
        path = self.root / "pose.csv"
        ev.template(SimpleNamespace(dataset=self.data,monitor="pose",out=path))
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all("label" not in row for row in rows))
        for row,pred in zip(rows,self.rows):
            row.update(classification=ev.CANONICAL[pred["classification"]],total_latency_ms=400)
        ev.write_csv(path,rows)
        self.args.team_predictions = [path]
        preds = ev.load_predictions(self.args,self.q,self.digest)
        self.assertEqual(preds["pose"],preds["qwen"])

    def test_verifier_checks_raw_data_after_transfer(self):
        raw = self.root / "source"
        raw.mkdir()
        payload = b"synchronized camera frames"
        path = raw / "frames.npz"
        path.write_bytes(payload)
        jsonl(self.data / "raw_files.jsonl", [dict(path=path.name, size_bytes=len(payload),
                                                  sha256=hashlib.sha256(payload).hexdigest())])
        jsonl(self.data / "attempts.jsonl", [])
        (self.data / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(self.data.glob("*.json*"))))
        args = SimpleNamespace(dataset=self.data,run=raw)
        ev.verify(args)
        path.write_bytes(payload[::-1])
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            ev.verify(args)


if __name__ == "__main__":
    unittest.main()

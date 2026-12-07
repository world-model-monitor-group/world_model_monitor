"""Build a portable 0.50 s Guardian scoring bundle from the pinned release downloads."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

from guardian_margin import answer_prefix
from prepare_release_manifest import build_manifest

HERE = Path(__file__).resolve().parent
ARCHIVES = {
    "rollouts_5trials_vlm_dataset.tar": "9e6493e12abd8b67a3463498ebe1bd916ddfb40194f95b440423d0e955fdd70d",
    "monitor_predictions.tar.gz": "7660821f1c64ac5b7e0777a660740d4de6d73b91b81e1bf5fda30e3ed052dc52",
    "world_model_monitor-1.0-data.zip": "2fdaa7826bbc8966302599df4cd5b180a97819936ec33aca47a0c485ed1e8904",
}
MODELS = {"guardian-vanilla": "5246b6576f936b0802bbb0ece3e3363e15494518",
          "guardian-thinking": "ebad73bb2171d98be883bed614bde01f9386a8a9"}


def add(bundle, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    bundle.addfile(member, io.BytesIO(data))


def lines(records):
    return "".join(json.dumps(row) + "\n" for row in records).encode()


def prepare(downloads, target):
    for name, expected in ARCHIVES.items():
        digest = hashlib.sha256()
        with (downloads / name).open("rb") as src:
            for block in iter(lambda: src.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Release checksum mismatch: {name}")
    manifest = build_manifest(downloads / "monitor_predictions.tar.gz")
    by_id = {r["event_id"]: r for r in manifest}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    with tarfile.open(tmp, "w") as bundle:
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
        add(bundle, "attempts.csv", text.getvalue().encode())
        with tarfile.open(downloads / "rollouts_5trials_vlm_dataset.tar") as frames:
            root = "rollouts_5trials/vlm_dataset/"
            inputs = [json.loads(line) for line in frames.extractfile(root + "inputs.jsonl")]
            if len(inputs) != len(manifest) or {r["event_id"] for r in inputs} != set(by_id):
                raise ValueError("Mismatched event IDs")
            paths = set()
            events = []
            for r in inputs:
                event = {k: r[k] for k in ("event_id", "policy", "setting", "task_instruction", "attempted_action")}
                event["images"] = {key: r["images"][key] for key in
                                   ("before_agentview", "before_wrist", "post10_agentview", "post10_wrist")}
                paths.update(event["images"].values())
                events.append(event)
            add(bundle, "inputs.jsonl", lines(events))
            for path in sorted(paths):
                data = frames.extractfile(root + path).read()
                if not data.startswith(bytes.fromhex("89504e470d0a1a0a")):
                    raise ValueError(f"Invalid PNG: {path}")
                add(bundle, path, data)
        with tarfile.open(downloads / "monitor_predictions.tar.gz") as predictions:
            for model, revision in MODELS.items():
                base = "monitor_predictions/vlm_rollouts_5trials/" + model.replace("-", "_") + "_t10/"
                conf = json.load(predictions.extractfile(base + "run_config.json"))
                if (conf["model_revision"], conf["cutoff_steps"], conf["frames"], conf["cameras"]) != (
                        revision, 10, ["before", "post10"], ["agentview", "wrist"]):
                    raise ValueError(f"Wrong release configuration: {model}")
                records = []
                for line in predictions.extractfile(base + "predictions.jsonl"):
                    r = json.loads(line)
                    if r["gt_label"] != by_id[r["event_id"]]["label"]:
                        raise ValueError("Mismatched ground truth")
                    records.append(dict(event_id=r["event_id"], prefix=answer_prefix(r["raw_output"]),
                                        classification=r["classification"], total_latency_ms=r["total_latency_ms"]))
                if len(records) != len(by_id) or {r["event_id"] for r in records} != set(by_id):
                    raise ValueError("Mismatched original predictions")
                add(bundle, model + ".jsonl", lines(records))
                add(bundle, model + "-release-config.json", json.dumps(conf, indent=2).encode())
        with zipfile.ZipFile(downloads / "world_model_monitor-1.0-data.zip") as z:
            for name in ("vlm_core.py", "vlm_inputs.py", "vlm_specialists.py"):
                add(bundle, name, z.read("world_model_monitor-1.0-data/" + name))
            add(bundle, "setup_contact_models.py", z.read(
                "world_model_monitor-1.0-data/third_party/LIBERO-contact-team-review/analysis/setup_contact_models.py"))
        for name in ("calibrate_vlm.py", "guardian_margin.py", "guardian_half_second.sbatch"):
            add(bundle, name, (HERE / name).read_bytes())
    tmp.replace(target)
    print(f"Verified {len(manifest)} attempts, {len(paths)} PNGs and both sets of Guardian answers. Saved {target}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    prepare(args.downloads, args.out)

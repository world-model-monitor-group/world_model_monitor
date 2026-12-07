"""Prepare the frozen SmolVLA run directory from the three v1.0-data downloads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

from prepare_guardian_half_second import ARCHIVES
from prepare_release_manifest import build_manifest

HERE = Path(__file__).resolve().parent
FRAME_ROOT = "rollouts_5trials/vlm_dataset/"
CONFIG_ROOT = "monitor_predictions/vlm_rollouts_5trials/"
MODELS = ("guardian_thinking", "guardian_vanilla", "qwen7b_ab", "ifailsense")


def prepare(downloads, target):
    if target.exists():
        raise FileExistsError(f"Run directory already exists: {target}")
    for filename, expected in ARCHIVES.items():
        digest = hashlib.sha256()
        with (downloads / filename).open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected v1.0-data archive checksum: {filename}")

    predictions = downloads / "monitor_predictions.tar.gz"
    attempts = [r for r in build_manifest(predictions) if r["policy"] == "smolvla"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        work = Path(stage) / "run"
        data = work / "smolvla_dataset"
        data.mkdir(parents=True)
        with (work / "attempts.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(attempts[0]))
            writer.writeheader()
            writer.writerows(attempts)
        attempt_ids = {r["event_id"] for r in attempts}
        with tarfile.open(downloads / "rollouts_5trials_vlm_dataset.tar") as frames:
            paths = set()
            for filename in ("inputs.jsonl", "labels.jsonl"):
                selected = set()
                with (data / filename).open("wb") as output:
                    for line in frames.extractfile(FRAME_ROOT + filename):
                        row = json.loads(line)
                        event = row["event_id"]
                        if event not in attempt_ids:
                            continue
                        if event in selected:
                            raise ValueError(f"Duplicate {event} in {filename}")
                        selected.add(event)
                        output.write(line)
                        if filename == "inputs.jsonl":
                            paths.update(row["images"].values())
                if selected != attempt_ids:
                    raise ValueError(f"Incomplete event coverage in {filename}")
            for path in sorted(paths):
                dest = data / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(frames.extractfile(FRAME_ROOT + path).read())
        configs = work / "configs"
        configs.mkdir()
        with tarfile.open(predictions) as archive:
            for model in MODELS:
                for steps in (5, 10, 20):
                    key = f"{model}_t{steps:02d}"
                    (configs / f"{key}.json").write_bytes(
                        archive.extractfile(CONFIG_ROOT + key + "/run_config.json").read())
        with zipfile.ZipFile(downloads / "world_model_monitor-1.0-data.zip") as code:
            for relative in ("vlm_core.py", "vlm_dataset.py", "vlm_inputs.py", "vlm_specialists.py",
                             "third_party/LIBERO-contact-team-review/analysis/setup_contact_models.py"):
                (work / Path(relative).name).write_bytes(code.read("world_model_monitor-1.0-data/" + relative))
        for filename in ("a100_rollout_vlms.py", "calibrate_vlm.py", "guardian_margin.py"):
            shutil.copyfile(HERE / filename, work / filename)
        shutil.copyfile(HERE / "run_smolvla.sh", work / "run.sh")
        shutil.copyfile(HERE / "smolvla_requirements.txt", work / "requirements.txt")
        work.rename(target)
    print(f"Prepared {len(attempts)} SmolVLA attempts and {len(paths)} frames in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.downloads, args.out)

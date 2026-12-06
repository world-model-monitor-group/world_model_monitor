#!/usr/bin/env bash
# Stream the immutable team inputs as a gzip tar archive. Keep stdout binary-only.
set -euo pipefail
if (( $# > 2 )) || [[ ${2:-dataset} != dataset && ${2:-dataset} != results ]]; then
  echo "Usage: $0 [absolute-contact-root [dataset|results]]" >&2
  exit 2
fi
root=${1:-${CONTACT_ROOT:-${NEXUS_WORK:-/fs/nexus-scratch/$USER/CMSC848N}/contact_at_lift}}
mode=${2:-dataset}
if [[ ! -s "$root/results.path" || ! -s "$root/dataset.path" || ! -s "$root/baseline_run.txt" ]]; then
  echo "The shared dataset is not ready. Wait for the export job to finish." >&2
  exit 1
fi
if [[ $mode == results ]]; then
  # Hold the submit lock so no new job can start writing predictions during transfer.
  exec 8<"$root/.submit.lock"
  flock -s 8
  score=$(awk '$1=="env" {id=""} $1=="score" {id=$2} END {print id}' "$root/jobs.tsv")
  [[ $score =~ ^[0-9]+$ ]] || { echo "No score job recorded for the latest submission." >&2; exit 1; }
  accounting=$(sacct -X -n -P -j "$score" -o JobIDRaw,State,ExitCode)
  state=$(awk -F'|' -v id="$score" '$1==id {print $2 ":" $3}' <<< "$accounting")
  case "$state" in
    COMPLETED:0:0|FAILED:2:0) ;;
    *) echo "Results are not ready. Score job $score reports ${state:-no accounting state}." >&2; exit 1 ;;
  esac
  exec 7<"$root/locks/score.lock"
  flock -s 7
fi
# An export retry can rewrite the index and handoff. Model workers use separate locks.
exec 9<"$root/locks/export.lock"
flock -s 9
run=$(cat "$root/baseline_run.txt")
members=$(mktemp)
trap 'rm -f -- "$members"' EXIT
python3 - "$root" "$run" "$mode" > "$members" <<'PY'
import csv
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
run = Path(sys.argv[2]).resolve()
dataset = Path((root / "dataset.path").read_text().strip()).resolve()
results = Path((root / "results.path").read_text().strip()).resolve()
if dataset.parent != run or results.parent != run:
    sys.exit("Export pointers do not refer to the same raw run.")

index = json.loads((results / "dataset_index.json").read_text())
if (index["baseline_run"], index["dataset"], index["results"]) != (run.name, dataset.name, results.name):
    sys.exit("The dataset index does not describe the current export.")
checks = (dataset / "SHA256SUMS").read_bytes()
if hashlib.sha256(checks).hexdigest() != index["dataset_sha256"]:
    sys.exit("The dataset checksum list differs from its frozen index.")

def add(path):
    # Tar names are relative to the run's parent so manifest paths work after extraction.
    if path.resolve() != path or run not in path.parents or not path.is_file():
        sys.exit(f"Missing or invalid archive member: {path}")
    name = path.relative_to(run.parent).as_posix()
    sys.stdout.buffer.write(name.encode("utf-8") + b"\0")

if sys.argv[3] == "results":
    add(results / "dataset_index.json")
    add(results / "model_status.csv")
    with (results / "model_status.csv").open(newline="") as stream:
        statuses = list(csv.DictReader(stream))
    models = {"qwen7b", "guardian-vanilla", "guardian-thinking", "ifailsense"}
    if len(statuses) != len(models) or {row["model"] for row in statuses} != models:
        sys.exit("Incomplete model status table.")
    if any(int(row["n_validated"]) for row in statuses):
        add(results / "comparison.csv")
        add(results / "first_correct.csv")
    for row in statuses:
        folder = results / "predictions" / row["model"]
        for path in (folder / "run_config.json", folder / "predictions.jsonl",
                     results / ("vlm_environment-" + row["model"] + ".txt")):
            if path.is_file():
                add(path)
    sys.exit(0)

add(dataset / "SHA256SUMS")
for line in checks.decode().splitlines():
    digest, name = line.split("  ", 1)
    path = dataset / name
    if dataset not in path.parents:
        sys.exit(f"Unexpected dataset path: {name}")
    add(path)
    if name == "raw_files.jsonl" and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        sys.exit("The raw file manifest differs from its frozen checksum.")
with (dataset / "raw_files.jsonl").open() as raw_manifest:
    for line in raw_manifest:
        record = json.loads(line)
        path = run / record["path"]
        add(path)
        if path.stat().st_size != record["size_bytes"]:
            sys.exit(f"Raw file size differs from its manifest: {path}")

tools = run / index["scripts"]
for name in ("export_shared_grasps.py", "evaluate_lift_contact.py", "setup_contact_models.py",
             "run_contact_vlms.py", "TEAM_HANDOFF.md"):
    add(tools / name)
for name in ("dataset_index.json", "tools.path", "TEAM_HANDOFF.md", "pose_template.csv", "policy_template.csv"):
    add(results / name)
PY
tar -cf - -C "$(dirname "$run")" --no-recursion --null -T "$members" | gzip -1

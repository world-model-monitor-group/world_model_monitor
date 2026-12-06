#!/usr/bin/env bash
# One GPU allocation, one process per policy. Publish a pointer after all 40 episodes are present.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "Use the contact pipeline launcher to collect on a Slurm GPU." >&2
    exit 2
fi
worker_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Slurm places the executed script in its spool and starts it in the frozen source directory.
if [[ -f "$PWD/nexus/contact_baseline_env.sh" ]]; then worker_dir="$PWD/nexus"; fi
source "$worker_dir/contact_baseline_env.sh"
exec 9>"$CONTACT_ROOT/baseline-collect.lock"
flock 9
cd "$CONTACT_REPO"

# The group's baseline skips finished keys when called with --run-dir. Its report can exit
# successfully with partial coverage, so verify the data itself before releasing export jobs.
"$CONTACT_REPO/.venv/bin/python" - <<'PY'
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

from libero_baseline import key_name, read_episodes

out = Path(os.environ["CONTACT_ROOT"]).resolve()
tag = "contact_shared"
policies = ["smolvla", "openvla"]
settings = ["Normal", "B1.delay0.5s_agent"]
tasks = list(range(10))
expected = set(product(policies, settings, tasks, [0]))
expected_config = {"suite": "libero_object", "policies": policies, "setting_groups": settings, "tasks": tasks,
                   "seed": 7, "trials": 1, "chunk_log": True, "frame_log": True}
run_parent = out / "outputs/libero_baseline"

def matching_run():
    runs = [p.parent for p in sorted(run_parent.glob(f"*-{tag}/run.json"))]
    if len(runs) > 1:
        raise SystemExit(f"Multiple {tag} runs in {run_parent}; use a separate CONTACT_ROOT per study.")
    return runs[0] if runs else None

def checked_record(run):
    record = json.loads((run / "run.json").read_text())
    if record.get("git_commit") != os.environ["CONTACT_COMMIT"]:
        raise SystemExit(f"Run uses a different group commit: {run}")
    for key, value in expected_config.items():
        if record["config"].get(key) != value:
            raise SystemExit(f"Run differs from the reviewed protocol in {key}: {run}")
    return record

run = matching_run()
if run is None or checked_record(run)["status"] != "complete":
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise SystemExit("Both policies need a CUDA GPU with Ampere or newer compute capability.")
    # The two locked environments must both see the allocation, including the pinned flash-attention wheel.
    subprocess.run([str(Path.cwd() / "third_party/openvla-env/.venv/bin/python"), "-c",
                    "import torch, flash_attn; assert torch.cuda.is_available(), 'OpenVLA CUDA unavailable'"],
                   check=True)
    args = [sys.executable, "-u", "libero_baseline.py", "--out", str(out), "--tag", tag,
            "--policies", *policies, "--settings", *settings, "--tasks", *map(str, tasks),
            "--trials", "1", "--smolvla-batch", "1", "--openvla-batch", "1", "--budget-s", "86400"]
    if run is not None:
        args.extend(["--run-dir", str(run)])
    subprocess.run(args, check=True)
    run = matching_run()
if run is None or checked_record(run)["status"] != "complete":
    raise SystemExit("Baseline is partial. Resubmit with the same CONTACT_ROOT to finish the remaining episodes.")
found = set(read_episodes(run))
if found != expected:
    raise SystemExit(f"Episode set mismatch. Missing {sorted(expected - found)}, extra {sorted(found - expected)}.")
for folder in ("states", "frames"):
    files = {p.stem for p in (run / folder).glob("*.npz") if p.stat().st_size}
    if files != {key_name(key) for key in expected}:
        raise SystemExit(f"Missing, empty or unexpected raw episode files in {run / folder}.")
pointer = out / "baseline_run.txt"
tmp = pointer.with_suffix(".tmp")
tmp.write_text(f"{run}\n")
tmp.replace(pointer)
print(f"Verified {len(found)} episodes with states and frames in {run}", flush=True)
PY

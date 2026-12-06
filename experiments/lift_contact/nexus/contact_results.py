"""Freeze the shared contact run and report coverage across independently scheduled VLMs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[1]
FILES = ("export_shared_grasps.py", "run_contact_vlms.py", "setup_contact_models.py",
         "evaluate_lift_contact.py", "LIFT_CONTACT_HANDOFF.md")
MODELS = ("qwen7b", "guardian-vanilla", "guardian-thinking", "ifailsense")


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        stream.write(text)
    os.replace(stream.name, path)


def export(root, repo, run):
    sha = hashlib.sha256()
    for name in FILES:
        sha.update(name.encode() + b"\x00" + (SOURCE / name).read_bytes())
    scripts = run / "lift_contact_tools" / sha.hexdigest()[:12]
    scripts.parent.mkdir(exist_ok=True)
    if not scripts.exists():
        with tempfile.TemporaryDirectory(dir=scripts.parent) as temp:
            staged = Path(temp) / "scripts"
            staged.mkdir()
            for name in FILES:
                shutil.copyfile(SOURCE / name, staged / ("TEAM_HANDOFF.md" if name.endswith(".md") else name))
            staged.rename(scripts)
    for name in FILES:
        dest = scripts / ("TEAM_HANDOFF.md" if name.endswith(".md") else name)
        if dest.read_bytes() != (SOURCE / name).read_bytes():
            raise ValueError(f"Frozen analysis script differs: {dest}")
    export_script = scripts / "export_shared_grasps.py"
    revision = hashlib.sha256(export_script.read_bytes()).hexdigest()[:10]
    dataset = run / ("lift_contact_" + revision)
    if not dataset.exists():
        subprocess.run([sys.executable, export_script, "--repo", repo, "--run", run, "--out", dataset], check=True)
    verifier = [sys.executable, scripts / "evaluate_lift_contact.py"]
    subprocess.run([*verifier, "verify", "--dataset", dataset, "--run", run], check=True)
    info = json.loads((dataset / "dataset_info.json").read_text())
    print(f"{info['n_episodes']} episodes; {info['n_scored']} anchored attempts "
          f"({info['n_success']} contact, {info['n_failure']} no contact); "
          f"eligible by cutoff: {info['n_eligible_by_cutoff']}", flush=True)
    if not info["n_scored"]:
        raise ValueError(f"No eligible contact queries. Inspect {dataset / 'attempts.jsonl'}")
    digest = hashlib.sha256((dataset / "SHA256SUMS").read_bytes()).hexdigest()
    results = run / ("contact_results_" + digest[:10] + "_" + scripts.name)
    results.mkdir(exist_ok=True)
    for monitor in ("pose", "policy"):
        path = results / f"{monitor}_template.csv"
        if not path.exists():
            subprocess.run([*verifier, "template", "--dataset", dataset, "--monitor", monitor, "--out", path], check=True)
    index = {k: info[k] for k in ("baseline_commit", "camera_feed", "label_rule", "lift_rule", "control_hz")}
    index.update(baseline_run=run.name, dataset=dataset.name, dataset_sha256=digest,
                 raw_frames="frames", raw_states_and_policy_outputs="states", results=results.name,
                 scripts=scripts.relative_to(run).as_posix(), cutoffs_after_lift_steps=info["observation_steps"],
                 lift_threshold=info["lift_z_threshold"])
    with (dataset / "episodes.jsonl").open() as stream:
        episodes = [json.loads(line) for line in stream]
    for field in ("policy", "setting"):
        index[{"policy": "policies", "setting": "settings"}[field]] = sorted({ep[field] for ep in episodes})
    atomic_text(results / "dataset_index.json", json.dumps(index, indent=2) + "\n")
    atomic_text(results / "tools.path", index["scripts"] + "\n")
    shutil.copyfile(scripts / "TEAM_HANDOFF.md", results / "TEAM_HANDOFF.md")
    atomic_text(root / "dataset.path", str(dataset) + "\n")
    atomic_text(root / "results.path", str(results) + "\n")
    print(f"Dataset: {dataset}\nResults: {results}\nShare the full raw run: {run}")


def score(dataset, results, scripts, team):
    sys.path.insert(0, str(scripts))
    import evaluate_lift_contact as evaluation
    queries, digest, listed = evaluation.load_queries(dataset)
    labels = evaluation.load_labels(dataset, queries, listed)
    runs, statuses = [], []
    for model in MODELS:
        folder = results / "predictions" / model
        count, detail = 0, ""
        status = "missing"
        if (folder / "predictions.jsonl").is_file():
            try:
                options = SimpleNamespace(vlm_runs=[folder], team_predictions=[], allow_partial=True)
                loaded = evaluation.load_predictions(options, queries, digest)
                if set(loaded) != {model}:
                    raise ValueError("Model identity differs from the folder name")
                count = len(loaded[model])
                status = "complete" if count == len(queries) else "incomplete"
                if count:
                    runs.append(folder)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                status, detail = "invalid", str(exc)
        statuses.append(dict(model=model, status=status, n_validated=count, n_expected=len(queries), detail=detail))
        print(f"{model}: {status} ({count}/{len(queries)}) {detail}", flush=True)
    evaluation.write_csv(results / "model_status.csv", statuses)
    if runs or team:
        options = SimpleNamespace(vlm_runs=runs, team_predictions=team, allow_partial=True)
        preds = evaluation.load_predictions(options, queries, digest)
        evaluation.write_csv(results / "comparison.csv", evaluation.summarize(queries, labels, preds, digest, 2000))
        evaluation.write_csv(results / "first_correct.csv", evaluation.first_correct(queries, labels, preds, digest))
        print(f"Scored {len(preds)} monitors on {len(labels)} attempts in {results}", flush=True)
    if any(row["status"] != "complete" for row in statuses):
        print(f"Some VLMs are unfinished. See {results / 'model_status.csv'}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[2:]]
    if sys.argv[1] == "export":
        export(*paths)
    elif sys.argv[1] == "score":
        sys.exit(score(*paths[:3], paths[3:]))
    else:
        raise SystemExit("Expected export or score.")

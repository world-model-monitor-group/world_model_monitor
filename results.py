"""Write experiment outputs in the layout of docs/RESULTS_FORMAT.md, and the report's tables.

Standard library only at import, so any environment (lerobot, FoundationPose) can import it;
write_tables needs pandas.

    run = Run.start("oracle", "events", config={...}, datasets=[dataset_ref("events", path)])
    run.write_units("event_scores", rows)
    run.add_metric(dataset="events", split="dev", subject_type="monitor", subject="oracle.object",
                   metric="auroc", value=0.82, n=100, cutoff_steps=5)
    run.finish()
    write_tables([run.dir], TABLES, "oracle")  # results/oracle_<table>.tex, results/oracle_numbers.tex
"""

import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parent

METRIC_COLUMNS = ["experiment", "dataset", "split", "subject_type", "subject", "condition", "group",
                  "cutoff_steps", "metric", "value", "ci_low", "ci_high", "n", "notes"]
UNIT_COLUMNS = {
    "episodes": ["policy", "suite", "task_id", "trial", "condition", "category", "success", "steps",
                 "max_steps", "replan_steps", "wall_s", "seed"],
    "event_scores": ["monitor", "dataset", "event_id", "condition", "cutoff_steps", "score",
                     "threshold", "alarm", "label", "source", "inference_s"],
    "pose_errors": ["estimator", "dataset", "event_id", "camera", "resolution", "step", "pos_err_cm",
                    "rot_err_deg", "adds_cm", "tracked", "ms"],
}


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _cell(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


LOCAL_ENV = "WMM_LOCAL"  # =1: the drivers run their jobs one after another here instead of on the Ray cluster


def local_mode():
    """True when WMM_LOCAL=1: a single machine without the shared Ray cluster (a Colab GPU, a workstation)."""
    return os.environ.get(LOCAL_ENV, "") == "1"


def run_local(jobs, log_dir):
    """cluster.run_all without Ray: run each job {name: argv for the repo's python} in this interpreter's
    environment, one at a time, output in <log_dir>/<name>.log. Returns [(name, returncode)] in order."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for name, argv in jobs.items():
        log = log_dir / f"{name}.log"
        t0 = datetime.now()
        if argv and Path(argv[0]).name.startswith("python") and Path(argv[0]).is_absolute():
            cmd = [argv[0], "-u", *argv[1:]]
        else:
            cmd = [sys.executable, "-u", *argv]
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"[local] {name}: rc={rc} in {(datetime.now() - t0).total_seconds():.0f} s, log {log}", flush=True)
        done.append((name, rc))
    return done


def dataset_ref(name, path):
    """Identify a dataset by the hash of its SHA256SUMS (or labels.jsonl if there is none)."""
    path = Path(path)
    manifest = path / "SHA256SUMS" if (path / "SHA256SUMS").exists() else path / "labels.jsonl"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else ""
    return {"name": name, "path": str(path), "manifest": manifest.name, "manifest_sha256": digest}


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return None, None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(statistic, items, n_boot=1000, seed=0):
    """Percentile bootstrap over items (resampled with replacement); statistic(list) -> float."""
    rng = random.Random(seed)
    values = sorted(statistic([rng.choice(items) for _ in items]) for _ in range(n_boot))
    return values[int(0.025 * n_boot)], values[int(0.975 * n_boot) - 1]


class Run:
    def __init__(self, experiment, tag, out_dir, record):
        self.experiment, self.tag, self.dir, self.record = experiment, tag, out_dir, record
        self.metrics = []

    @classmethod
    def start(cls, experiment, tag, *, config, datasets, protocol="", hardware=None, out_root=None):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{experiment}-{tag}"
        out_dir = Path(out_root or REPO / "outputs") / experiment / run_id
        out_dir.mkdir(parents=True, exist_ok=False)
        record = {
            "run_id": run_id, "experiment": experiment, "tag": tag,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "script": sys.argv[0], "argv": sys.argv[1:], "hardware": hardware or "cpu",
            "datasets": datasets, "config": config, "protocol": protocol, "status": "partial",
        }
        (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        return cls(experiment, tag, out_dir, record)

    def write_units(self, kind, rows):
        columns = UNIT_COLUMNS[kind]
        with open(self.dir / f"{kind}.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({c: _cell(row.get(c)) for c in columns})

    def add_metric(self, *, dataset, split, subject_type, subject, metric, value, n,
                   condition="normal", group="all", cutoff_steps=None, ci=(None, None), notes=""):
        self.metrics.append({
            "experiment": self.experiment, "dataset": dataset, "split": split,
            "subject_type": subject_type, "subject": subject, "condition": condition, "group": group,
            "cutoff_steps": cutoff_steps, "metric": metric, "value": value,
            "ci_low": ci[0], "ci_high": ci[1], "n": n, "notes": notes,
        })

    def finish(self, status="complete"):
        with open(self.dir / "metrics.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=METRIC_COLUMNS)
            writer.writeheader()
            for row in self.metrics:
                writer.writerow({c: _cell(row[c]) for c in METRIC_COLUMNS})
        self.record["status"] = status
        (self.dir / "run.json").write_text(json.dumps(self.record, indent=2) + "\n")
        return self.dir


# ---- report tables: each result script calls write_tables with its own TABLES

LABELS = {"dataset": "Dataset", "subject": "Method", "condition": "Condition", "group": "Group",
          "cutoff_steps": "Cutoff (steps)", "metric": "", "auroc": "AUROC", "failure_recall": "Failure recall",
          "false_alarm_rate": "False-alarm rate", "success_rate": "Success (\\%)", "drop": "Drop (pp)",
          "oracle.combined": "Oracle, combined", "oracle.object": "Oracle, object term",
          "oracle.robot": "Oracle, robot term", "degraded.combined": "Combined", "degraded.object": "Object term"}
METRIC_ORDER = ["auroc", "failure_recall", "false_alarm_rate", "success_rate", "drop"]
DEGRADATION = re.compile(r"noise_cm=([\d.]+),drop_p=([\d.]+),lag=(\d+)")


def _tex(text):
    return re.sub(r"([_%&#$])", r"\\\1", str(text))


def _label(value):
    value = str(value)
    if value in LABELS:
        return LABELS[value]
    if value.startswith("source="):  # source=injected:shift_object -> shift_object
        return _tex(value.removeprefix("source=").removeprefix("injected:"))
    if m := DEGRADATION.fullmatch(value):
        noise, drop, lag = m.groups()
        parts = [f"$\\sigma$={float(noise):g}\\,cm"]
        parts += [f"drop {float(drop):g}"] if float(drop) else []
        parts += [f"lag {lag}"] if int(lag) else []
        return ", ".join(parts)
    return _tex(value)


def _sort_key(series, order=()):
    import pandas as pd

    if order and series.isin(order).all():
        return series.map(list(order).index)
    if series.name == "metric":
        return series.map(lambda v: METRIC_ORDER.index(v) if v in METRIC_ORDER else len(METRIC_ORDER))
    if series.name == "condition" and series.map(lambda v: bool(DEGRADATION.fullmatch(str(v)))).all():
        return series.map(lambda v: tuple(float(x) for x in DEGRADATION.fullmatch(v).groups()))
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric if numeric.notna().all() else series.astype(str)


def _table_cell(row, percent, ci):
    import pandas as pd

    scale, digits = (100, 1) if percent else (1, 3)
    out = f"{row['value'] * scale:.{digits}f}"
    if ci and pd.notna(row["ci_low"]):
        out += f" \\scriptsize[{row['ci_low'] * scale:.{digits}f}, {row['ci_high'] * scale:.{digits}f}]"
    return out


def _render(spec, df, prefix):
    df = df.assign(cell=df.apply(_table_cell, axis=1, percent=spec.get("percent", False), ci=spec.get("ci", False)))
    key = partial(_sort_key, order=spec.get("order", ()))
    table = (df.pivot_table(index=spec["index"], columns=spec["columns"], values="cell", aggfunc="first")
               .sort_index(key=key).sort_index(axis=1, key=key).fillna("--"))
    table.index = table.index.set_names([_label(n) for n in table.index.names])
    table = table.rename(index=_label, columns=_label)
    table.columns = table.columns.set_names([None] * table.columns.nlevels)
    latex = table.to_latex(escape=False, caption=spec["caption"], label=f"tab:{prefix}_{spec['name']}", position="t",
                           multicolumn_format="c")
    latex = re.sub(r"(\\cline\{[\d-]+\}\s*)+(?=\\bottomrule)", "", latex)  # booktabs rules between groups
    latex = re.sub(r"\\cline\{([\d-]+)\}", r"\\cmidrule(l){\1}", latex)
    latex = latex.replace("\\begin{table}[t]\n", "\\begin{table}[t]\n\\small\n", 1)
    return f"% generated from runs: {', '.join(sorted(df['run_id'].unique()))}\n{latex}"


def _macros(df):
    """\\res{<dataset>:<subject>:<metric>[:<cutoff>][:<condition>][:<group>]}; normal / all are left out."""
    import pandas as pd

    lines = ["\\providecommand{\\res}[1]{\\csname res:#1\\endcsname}"]
    for row in df.itertuples():
        parts = [row.dataset, row.subject, row.metric]
        parts += [str(row.cutoff_steps)] if pd.notna(row.cutoff_steps) else []
        parts += [row.condition] if row.condition != "normal" else []
        parts += [row.group] if row.group != "all" else []
        value = f"{row.value * 100:.1f}" if row.metric in ("success_rate", "success_at_280", "drop") else f"{row.value:.3f}"
        lines.append(f"\\expandafter\\def\\csname res:{':'.join(parts)}\\endcsname{{{value}}}  % {row.run_id}")
    return "\n".join(lines) + "\n"


def write_tables(run_dirs, tables, prefix, results_dir=None):
    """Write results/<prefix>.csv (every metric row, with run_id), results/<prefix>_<table>.tex for each
    spec, and results/<prefix>_numbers.tex.

    tables: [{"name", "query" (pandas, on metrics.csv rows), "index", "columns", "caption",
              "percent" (x100, 1 dp), "ci" (show [low, high]), "order" (optional: row/column values in order)}].
    Deletes results/<prefix>_*.tex files that these tables no longer produce.
    """
    import pandas as pd

    out = Path(results_dir or REPO / "results")
    out.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(Path(d) / "metrics.csv", dtype={"cutoff_steps": "string"})
              .assign(run_id=Path(d).name) for d in run_dirs]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / f"{prefix}.csv", index=False)
    written = {f"{prefix}_numbers.tex"}
    for spec in tables:
        rows = df.query(spec["query"], engine="python")
        if not rows.empty:
            written.add(f"{prefix}_{spec['name']}.tex")
            (out / f"{prefix}_{spec['name']}.tex").write_text(_render(spec, rows, prefix))
    (out / f"{prefix}_numbers.tex").write_text(_macros(df))
    # a .tex belongs to the longest deliverable name it starts with (oracle_degraded_*, not oracle_*)
    owners = sorted((p.stem for p in out.glob("*.csv")), key=len, reverse=True)
    for f in out.glob(f"{prefix}_*.tex"):
        if next(o for o in owners if f.name.startswith(f"{o}_")) == prefix and f.name not in written:
            f.unlink()
    return out

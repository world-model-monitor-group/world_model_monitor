"""Degraded oracle: the oracle monitor (oracle.py) with only the object position corrupted.

Corruptions (oracle.degrade): iid Gaussian noise per axis on every frame (frame 0 included), dropout with
hold-last-value (frame 0 always observed), and a lag of L steps, alone or with 1 cm noise. Each setting is one Ray
CPU job over seeds 0..SEEDS-1; seed s draws the same normal variates in every setting (common random numbers), so
settings differ only by the corruption. AUROC (FAILURE vs natural SUCCESS) is the mean over seeds; its interval
resamples both the seed and the events (BOOTSTRAP draws). Reported over all events and per event type, with one
monitor (pooled thresholds, refitted per seed as in oracle.py).

    uv run --no-sync --project third_party/ray-env python oracle_degraded.py [--data data/events] [--out DIR]

Runs go to <out>/outputs/oracle_degraded/<run_id>/, tables and CSV to <out>/results/.
Subcommands: (default) driver; `unit <run_dir> <i>` runs setting i; `report <run_dir>` writes the run.
"""

import json
import random
import sys
from pathlib import Path

from oracle import (CONTROL_HZ, CUTOFFS, auroc, cli, degrade, event_types, launch, load, observed, open_run,
                    score_events, start, summarise, tables)

SEEDS = 20  # corruption seeds per setting (common random numbers across settings)
BOOTSTRAP = 1000  # event x seed bootstrap draws for the AUROC interval
NOISE_CM = (0.5, 1.0, 2.0, 3.0, 5.0)  # Gaussian noise sigma per axis, cm
DROP_P = (0.25, 0.5)  # dropout probability per frame, with 1 cm noise
LAG = (2, 5)  # lag in steps, alone and with 1 cm noise
TERMS = ("object", "combined")  # terms the object pose feeds
SETTINGS = ([{"noise_cm": n, "drop_p": 0.0, "lag": 0} for n in NOISE_CM]
            + [{"noise_cm": 1.0, "drop_p": p, "lag": 0} for p in DROP_P]
            + [{"noise_cm": 0.0, "drop_p": 0.0, "lag": lag} for lag in LAG]
            + [{"noise_cm": 1.0, "drop_p": 0.0, "lag": lag} for lag in LAG])

TABLES = [
    {"name": "auroc", "query": "group == 'all' and condition != 'normal' and metric == 'auroc'",
     "index": ["condition"], "columns": ["subject", "cutoff_steps"],
     "caption": f"Monitor AUROC with degraded object position, mean over {SEEDS} seeds. $\\sigma$ per axis; "
                "displacement error $\\approx$ 2.26$\\sigma$."},
    {"name": "auroc_by_event_type", "query": "group.str.startswith('event_type=') and metric == 'auroc'",
     "index": ["group", "condition"], "columns": ["subject", "cutoff_steps"],
     "caption": "Monitor AUROC under pose degradation, by event type (mean over seeds)."},
]


def condition(cfg):
    return f"noise_cm={cfg['noise_cm']},drop_p={cfg['drop_p']},lag={cfg['lag']}"


def unit(run_dir, i):
    import numpy as np

    _, data = open_run(run_dir)
    cfg = SETTINGS[i]
    events, labels, _ = load(data)
    types = event_types(data)
    clean = {e["event_id"]: observed(e) for e in events}
    groups = {"all": set(clean)} | {f"event_type={t}": {e for e in clean if types[e] == t}
                                    for t in sorted({types[e] for e in clean})}
    pairs = {g: {f"{term}@{k}": [] for term in TERMS for k in CUTOFFS} for g in groups}  # per seed
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        deg = {eid: (degrade(o, rng, cfg["noise_cm"] / 100, cfg["drop_p"], cfg["lag"]), e, w)
               for eid, (o, e, w) in clean.items()}
        recs = score_events(events, labels, deg)
        for g, ids in groups.items():
            rs = [r for r in recs if r["event_id"] in ids]
            for term in TERMS:
                for k in CUTOFFS:
                    pairs[g][f"{term}@{k}"].append(summarise(rs, term, k)[0]["auroc"][2])
    out = {}
    for g, cells in pairs.items():
        for key, per_seed in cells.items():
            values = [auroc(p) for p in per_seed]
            boot = random.Random(i)
            draws = sorted(auroc([boot.choice(p) for _ in p]) for p in
                           (per_seed[boot.randrange(SEEDS)] for _ in range(BOOTSTRAP)))
            out.setdefault(g, {})[key] = {"values": values, "n": len(per_seed[0]),
                                          "ci": (draws[int(0.025 * BOOTSTRAP)], draws[int(0.975 * BOOTSTRAP) - 1])}
    (run_dir / "units").mkdir(exist_ok=True)
    (run_dir / "units" / f"setting_{i}.json").write_text(json.dumps(out))


def summary(metrics):
    """What the object term tolerates, from this run's numbers (LaTeX)."""
    def auc(group, noise, k, lag=0):
        cond = condition({"noise_cm": noise, "drop_p": 0.0, "lag": lag})
        return next(m["value"] for m in metrics if m["subject"] == "degraded.object" and m["group"] == group
                    and m["condition"] == cond and m["cutoff_steps"] == k)

    def s(k):
        return f"{k / CONTROL_HZ:g}\\,s"

    t, g = "event_type=transport", "event_type=grasp"
    k1, k2, k3 = CUTOFFS
    return (f"Object-term AUROC at {s(k2)}: {auc(t, 1.0, k2):.3f} / {auc(t, 2.0, k2):.3f} at $\\sigma$ = 1 / 2\\,cm "
            f"per-axis iid noise on transport faults, {auc(g, 0.5, k2):.3f} / {auc(g, 1.0, k2):.3f} at $\\sigma$ = "
            f"0.5 / 1\\,cm on grasp faults; at {s(k3)}, {auc(t, 3.0, k3):.3f} (transport) and {auc(g, 3.0, k3):.3f} "
            f"(grasp) at $\\sigma$ = 3\\,cm; at {s(k1)}, {auc(t, 1.0, k1):.3f} (transport) and {auc(g, 1.0, k1):.3f} "
            f"(grasp) at $\\sigma$ = 1\\,cm. $\\sigma$ is per axis on absolute position, frame 0 included, so the "
            f"displacement the monitor uses has mean error about 2.26$\\sigma$. A {LAG[1]}-step lag gives "
            f"{auc('all', 0.0, k2, LAG[1]):.3f} at {s(k2)} (noise $\\sigma$ = 3 / 5\\,cm: {auc('all', 3.0, k2):.3f} / "
            f"{auc('all', 5.0, k2):.3f}); a {LAG[0]}-step lag gives {auc('all', 0.0, k2, LAG[0]):.3f}; at {s(k3)} "
            f"they give {auc('all', 0.0, k3, LAG[1]):.3f} and {auc('all', 0.0, k3, LAG[0]):.3f}. Intervals combine "
            "event bootstrap and seeds.")


def report(run_dir):
    import numpy as np

    run, data = open_run(run_dir)
    print(f"{data.name}: AUROC mean±sd over {SEEDS} seeds, [event x seed bootstrap 95% interval]")
    for i, cfg in enumerate(SETTINGS):
        result = json.loads((run_dir / "units" / f"setting_{i}.json").read_text())
        for group, cells in result.items():
            line = []
            for key, c in cells.items():
                term, k = key.split("@")
                mean, sd = float(np.mean(c["values"])), float(np.std(c["values"]))
                run.add_metric(dataset=data.name, split="dev", subject_type="monitor", subject=f"degraded.{term}",
                               condition=condition(cfg), group=group, metric="auroc", value=mean, n=c["n"],
                               cutoff_steps=int(k), ci=tuple(c["ci"]),
                               notes=f"mean over {SEEDS} seeds; sd={sd:.3f}; ci = event x seed bootstrap")
                line.append(f"{key}={mean:.3f}±{sd:.3f}[{c['ci'][0]:.3f},{c['ci'][1]:.3f}]")
            print(f"{condition(cfg):<30} {group:<20} " + "  ".join(line))
    text = summary(run.metrics)
    extra = " " + text.replace("$\\sigma$", "sigma").replace("\\,", " ").replace("$", "")
    if not run.record["protocol"].endswith(extra):  # a re-report must not append it twice
        run.record["protocol"] += extra
    run.finish()
    print(text)
    print(f"tables -> {tables(run, TABLES)}\nwrote {run.dir}")


def main():
    if sys.argv[1:2] == ["unit"]:
        return unit(Path(sys.argv[2]), int(sys.argv[3]))
    if sys.argv[1:2] == ["report"]:
        return report(Path(sys.argv[2]))
    data, out = cli("oracle_degraded.py")
    run = start("oracle_degraded", data, out,
                config={"cutoffs": CUTOFFS, "settings": SETTINGS, "seeds": SEEDS, "bootstrap": BOOTSTRAP,
                        "terms": TERMS, "threshold": "as oracle.py (conformal, natural successes of the other fold), "
                                                     "refitted per seed on the degraded scores",
                        "seeds_note": "common random numbers: seed s gives the same standard-normal draws in every "
                                      "setting, scaled by sigma",
                        "noise_note": "noise is added to frame 0 as well, so the object term's displacement error "
                                      "has mean ~2.26 sigma (norm of the difference of two 3-D N(0, sigma^2) draws)"},
                protocol=("Development set; only the object position is degraded, the robot term stays exact; "
                          "thresholds are refitted per seed. AUROC compares FAILURE with natural successes."))
    launch(run, "oracle_degraded.py", [[str(i)] for i in range(len(SETTINGS))])


if __name__ == "__main__":
    main()

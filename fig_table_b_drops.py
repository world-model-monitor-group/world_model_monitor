"""Render Figure 2 (Recall on 36 Injected Mid-Transport Drops, with 0.50 s FAR annotated) from results/unified.csv.

Reads ONLY unified.csv (no raw logs, no GPUs). Writes <out>/fig_table_b_drops.pdf and <out>/fig_table_b_drops.png.

    uv run --no-sync python fig_table_b_drops.py [--csv results/unified.csv] [--out results]
"""

import argparse
import csv
from pathlib import Path

MONITORS = (
    ("oracle.combined", "Oracle pose\n(combined)"),
    ("foundationpose.combined", "FoundationPose\n(256 px)"),
    ("oracle.robot", "Finger opening\n(cheap)"),
    ("guardian_thinking", "Guardian\nThinking"),
    ("guardian_vanilla", "Guardian\nVanilla"),
    ("qwen7b_direct", "Qwen2.5-VL\n(direct)"),
    ("qwen7b_ab", "Qwen2.5-VL\n(A/B score)"),
    ("ifailsense", "I-FailSense"),
)
CUTOFFS = ((5, "0.25 s", "#56B4E9"), (10, "0.50 s", "#0072B2"), (20, "1.00 s", "#009E73"))


def render(csv_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with open(csv_path, newline="") as fh:
        all_b = [r for r in csv.DictReader(fh) if r["table"] == "table_b"]
    idx = {(r["subject"], r["group"], int(r["cutoff_steps"]), r["metric"]): r for r in all_b}
    present = [(s, lbl) for s, lbl in MONITORS if any((s, "injected:drop", k, "failure_recall") in idx for k, _, _ in CUTOFFS)]
    if not present:
        raise SystemExit(f"no table_b injected:drop rows in {csv_path}")

    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.8, "axes.labelsize": 8.8,
        "legend.fontsize": 8.0, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(10.2, 4.0), constrained_layout=True)
    x = np.arange(len(present))
    width = 0.25

    for offset_i, (k, tag, color) in enumerate(CUTOFFS):
        vals, lo_err, hi_err = [], [], []
        for subj, _ in present:
            r = idx.get((subj, "injected:drop", k, "failure_recall"))
            if r:
                v = 100.0 * float(r["value"])
                lo = 100.0 * float(r["ci_low"]) if r["ci_low"] else v
                hi = 100.0 * float(r["ci_high"]) if r["ci_high"] else v
            else:
                v = lo = hi = 0.0
            vals.append(v)
            lo_err.append(max(0.0, v - lo))
            hi_err.append(max(0.0, hi - v))
        ax.bar(x + (offset_i - 1) * width, vals, width, label=tag, color=color, alpha=0.9,
               yerr=[lo_err, hi_err], capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#333333"})

    # Annotate 0.50 s false-alarm rate directly under each monitor label so high-FAR VLMs are unmistakable
    xticklabels = []
    for subj, lbl in present:
        far_r = idx.get((subj, "all", 10, "false_alarm_rate"))
        lat_r = idx.get((subj, "all", 5, "decision_ready_s"))
        far_s = f"FAR {100.0 * float(far_r['value']):.1f}%" if far_r else "FAR --"
        extra = f", {float(lat_r['value']):.1f} s" if (lat_r and float(lat_r["value"]) >= 2.0) else ""
        xticklabels.append(f"{lbl}\n({far_s}{extra})")

    # Visual divider between pose/proprioception (first 3) and zero-shot VLMs
    n_phys = sum(1 for s, _ in present if s.startswith(("oracle.", "foundationpose.")))
    if 0 < n_phys < len(present):
        ax.axvline(n_phys - 0.5, color="#888888", ls=":", lw=1.0, alpha=0.8)
        ax.text(n_phys - 0.62, 105.5, "Pose & proprioception", ha="right", va="top", fontsize=7.6, color="#333333", fontweight="bold")
        ax.text(n_phys - 0.38, 105.5, "Zero-shot VLMs (all-event FAR shown below)", ha="left", va="top", fontsize=7.6, color="#555555", fontweight="bold")

    ax.axhline(80, color="#2CA02C", ls="--", lw=1.0, alpha=0.8, label="80% recall target")
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels, fontsize=7.8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Failure Recall on 36 Injected Drops (%)")
    ax.set_title("Recall on 36 Injected Mid-Transport Drops (95% Wilson CIs; 0.50 s FAR Annotated)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.27))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_table_b_drops.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(out / "fig_table_b_drops.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote fig_table_b_drops.pdf and fig_table_b_drops.png -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=Path("results/unified.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    render(args.csv, args.out)


if __name__ == "__main__":
    main()

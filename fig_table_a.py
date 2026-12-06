"""Render Figure 1 (Recall vs. FAR and Balanced Accuracy vs. Decision-Ready Time) from results/unified.csv.

Sized natively for an ICML two-column figure (~6.9 in wide) so axis ticks, legend, and callouts render at
legible >=7-8 pt print size without downscaling. Reads ONLY unified.csv (no raw logs, no GPUs).

    uv run --no-sync python fig_table_a.py [--csv results/unified.csv] [--out results]
"""

import argparse
import csv
from pathlib import Path

# (subject, condition, group, label, color, marker, hollow)
MONITORS = (
    ("oracle.combined", "cross-fitted", "all", "Oracle pose, comb. (2-fold CV)", "#0072B2", "o", False),
    ("oracle.robot", "cross-fitted", "all", "Finger opening (2-fold CV)", "#009E73", "^", False),
    ("policy.native", "cross-fitted", "all", "Policy, native (2-fold CV)", "#E69F00", "D", False),
    ("oracle.combined", "transfer", "all", "Oracle pose, comb. (transfer)", "#0072B2", "o", True),
    ("oracle.object", "transfer", "all", "Oracle pose, obj. (transfer)", "#56B4E9", "s", True),
    ("oracle.robot", "transfer", "all", "Finger opening (transfer)", "#009E73", "^", True),
    ("guardian_thinking", "zero-shot", "all", "Guardian Thinking", "#D55E00", "P", False),
    ("guardian_vanilla", "zero-shot", "all", "Guardian Vanilla", "#CC79A7", "X", False),
    ("qwen7b_direct", "zero-shot", "all", "Qwen2.5-VL (direct)", "#7F7F7F", "v", False),
    ("qwen7b_ab", "zero-shot", "all", "Qwen2.5-VL (A/B)", "#222222", "h", False),
    ("ifailsense", "zero-shot", "all", "I-FailSense", "#8C564B", "*", False),
)
CUTOFFS = (5, 10, 20)


def _load(csv_path):
    with open(csv_path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["table"] == "table_a_primary"]
    return {(r["subject"], r["condition"], r["group"], int(r["cutoff_steps"]), r["metric"]): r for r in rows}


def render(csv_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator

    idx = _load(csv_path)
    plt.rcParams.update({
        "font.size": 7.8, "axes.titlesize": 8.4, "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 6.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95), constrained_layout=True)

    # Panel 1: Failure Recall vs False-Alarm Rate (0.25 -> 0.50 -> 1.00 s; monotonic marker sizes)
    ax1.add_patch(Rectangle((0, 80), 10, 20, facecolor="#2CA02C", alpha=0.14, zorder=0))
    ax1.axhline(80, color="#2CA02C", ls="--", lw=0.8, alpha=0.7, zorder=1)
    ax1.axvline(10, color="#2CA02C", ls="--", lw=0.8, alpha=0.7, zorder=1)
    ax1.text(12.5, 97.5, "Target", color="#1E7B1E", fontsize=6.9, va="top", fontweight="bold")
    ax1.annotate("", xy=(8.0, 94.0), xytext=(12.2, 95.0),
                 arrowprops=dict(arrowstyle="->", color="#1E7B1E", lw=0.75))

    # Panel 2: Balanced Accuracy vs Decision-Ready Time (neutral charcoal deadline so green Finger pops)
    ax2.axvline(1.0, color="#333333", ls="--", lw=0.95, alpha=0.75, zorder=1)
    ax2.axhline(50.0, color="#777777", ls=":", lw=0.9, alpha=0.8, zorder=1)
    ax2.text(1.09, 95.2, "1.0 s deadline", color="#222222", fontsize=6.9, va="top", fontweight="bold")
    ax2.text(0.20, 47.0, "Random chance (50%)", color="#555555", fontsize=6.7, va="bottom", style="italic")

    legend_handles = [Patch(facecolor="#2CA02C", alpha=0.18, edgecolor="#2CA02C", lw=0.6,
                            label="Target (≥80% Rec, ≤10% FAR)")]

    for subj, cond, grp, label, color, marker, hollow in MONITORS:
        xs_far, ys_rec, xs_lat, ys_bacc = [], [], [], []
        rec_k10, far_k10, rec_err, far_err = None, None, None, None
        for k in CUTOFFS:
            r_rec = idx.get((subj, cond, grp, k, "failure_recall"))
            r_far = idx.get((subj, cond, grp, k, "false_alarm_rate"))
            r_lat = idx.get((subj, cond, grp, k, "decision_ready_s"))
            if not (r_rec and r_far and r_lat):
                continue
            rv = 100.0 * float(r_rec["value"])
            fv = 100.0 * float(r_far["value"])
            lv = float(r_lat["value"])
            bv = 0.5 * (rv + (100.0 - fv))
            xs_far.append(fv)
            ys_rec.append(rv)
            xs_lat.append(lv)
            ys_bacc.append(bv)
            if k == 10:
                rec_k10, far_k10 = rv, fv
                if r_rec["ci_low"] and r_rec["ci_high"]:
                    rec_err = [[rv - 100.0 * float(r_rec["ci_low"])], [100.0 * float(r_rec["ci_high"]) - rv]]
                if r_far["ci_low"] and r_far["ci_high"]:
                    far_err = [[fv - 100.0 * float(r_far["ci_low"])], [100.0 * float(r_far["ci_high"]) - fv]]
        if not ys_rec:
            continue

        ls = "--" if hollow else "-"
        lw = 0.9 if hollow else 1.25
        alpha_line = 0.45 if hollow else 0.72
        fc = "white" if hollow else color
        ec = color
        elw = 1.05 if hollow else 0.5
        # Monotonic marker sizes: small=0.25 s, medium=0.50 s, large=1.00 s
        sizes = [18, 34, 52][:len(ys_rec)]
        z = 4 if not hollow else 2

        ax1.plot(xs_far, ys_rec, color=color, ls=ls, lw=lw, alpha=alpha_line, zorder=z)
        ax1.scatter(xs_far, ys_rec, facecolors=fc, edgecolors=ec, linewidths=elw,
                    marker=marker, s=sizes, alpha=0.92, zorder=z + 1)
        if rec_k10 is not None and (rec_err or far_err):
            ax1.errorbar([far_k10], [rec_k10], yerr=rec_err, xerr=far_err, fmt="none",
                         ecolor=color, elinewidth=0.75, capsize=1.8, alpha=0.40 if hollow else 0.62, zorder=z)

        ax2.plot(xs_lat, ys_bacc, color=color, ls=ls, lw=lw, alpha=alpha_line, zorder=z)
        ax2.scatter(xs_lat, ys_bacc, facecolors=fc, edgecolors=ec, linewidths=elw,
                    marker=marker, s=sizes, alpha=0.92, zorder=z + 1)

        legend_handles.append(
            Line2D([0], [0], color=color, ls=ls, lw=lw, marker=marker, markersize=5.2,
                   markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=elw, label=label)
        )

    # Crisp non-overlapping callouts with clean arrowheads stopping outside markers
    ax1.annotate("1.00 s", xy=(2.6, 85.3), xytext=(11.8, 85.3),
                 fontsize=6.7, color="#005587", va="center", fontweight="bold", zorder=7,
                 arrowprops=dict(arrowstyle="->", color="#005587", lw=0.75, shrinkB=4.5))
    ax2.annotate("Oracle 2-fold CV\n(0.50 s: 83.7%)", xy=(0.50, 83.7), xytext=(0.20, 89.2),
                 fontsize=6.6, color="#005587", fontweight="bold", zorder=7,
                 arrowprops=dict(arrowstyle="->", color="#005587", lw=0.75, shrinkB=4.5))
    ax2.annotate("Guardian Thinking\n(~5 s, too slow)", xy=(4.76, 66.3), xytext=(2.15, 76.5),
                 fontsize=6.6, color="#A84300", zorder=7,
                 arrowprops=dict(arrowstyle="->", color="#A84300", lw=0.75, shrinkB=4.5))

    ax1.set_xlim(-2, 102)
    ax1.set_ylim(-3, 104)
    ax1.set_xlabel("False-Alarm Rate (%)")
    ax1.set_ylabel("Failure Recall (%)")
    ax1.set_title("Recall vs. False-Alarm Rate (CIs at 0.50 s)")
    ax1.grid(alpha=0.22)

    ax2.set_xscale("log")
    ax2.set_xlim(0.19, 10.5)
    ax2.set_ylim(46, 97)
    ax2.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0, 5.0, 10.0]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["0.25", "0.5", "1", "2", "5", "10"]))
    ax2.xaxis.set_minor_locator(FixedLocator([]))
    ax2.set_xlabel("Decision-Ready Time (s, log scale)")
    ax2.set_ylabel("Balanced Accuracy (%)")
    ax2.set_title("Speed–Reliability Tradeoff")
    ax2.grid(alpha=0.22)

    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.24), columnspacing=1.0, handletextpad=0.45, handlelength=1.8)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_table_a.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(out / "fig_table_a.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote fig_table_a.pdf and fig_table_a.png -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=Path("results/unified.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    render(args.csv, args.out)


if __name__ == "__main__":
    main()

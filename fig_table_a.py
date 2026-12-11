"""Render Figure 3 (Recall vs. FAR and Speed-Reliability Tradeoff) directly from results/unified.csv.

Reads only unified.csv (no raw logs, no GPUs). Writes <out>/fig_table_a.pdf and .png.

    uv run --no-sync python fig_table_a.py [--csv results/unified.csv] [--out results]
"""

import argparse
import csv
from pathlib import Path

MONITORS = (
    ("oracle.combined", "cross-fitted", "all", "Oracle pose, comb. (2-fold CV)", "#0072B2", "o", False),
    ("oracle.object", "cross-fitted", "all", "Oracle pose, obj. (2-fold CV)", "#56B4E9", "s", False),
    ("oracle.robot", "cross-fitted", "all", "Finger opening (2-fold CV)", "#009E73", "^", False),
    ("policy.plan", "cross-fitted", "all", "Policy, SmolVLA plan (2-fold CV)", "#E69F00", "D", False),
    ("oracle.combined", "transfer", "all", "Oracle pose, comb. (transfer)", "#0072B2", "o", True),
    ("oracle.object", "transfer", "all", "Oracle pose, obj. (transfer)", "#56B4E9", "s", True),
    ("oracle.robot", "transfer", "all", "Finger opening (transfer)", "#009E73", "^", True),
    ("guardian_thinking", "zero-shot", "all", "Guardian Thinking", "#D55E00", "P", False),
    ("guardian_vanilla", "zero-shot", "all", "Guardian Vanilla", "#CC79A7", "X", False),
    ("qwen7b_direct", "zero-shot", "all", "Qwen2.5-VL-7B Direct", "#7F7F7F", "v", False),
    ("qwen7b_ab", "zero-shot", "all", "Qwen2.5-VL-7B A/B", "#222222", "h", False),
    ("ifailsense", "zero-shot", "all", "I-FailSense", "#8C564B", "*", False),
)
CUTOFFS = (5, 10, 20)
RED = "#C00000"


def _load(csv_path):
    with open(csv_path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["table"] == "table_a_primary"]
    return {(r["subject"], r["condition"], r["group"], int(r["cutoff_steps"]), r["metric"]): r for r in rows}


def _logx_oval(xc_log, yc, rx_log, ry, n=96):
    import numpy as np

    theta = np.linspace(0, 2 * np.pi, n)
    xs = 10.0 ** (xc_log + rx_log * np.cos(theta))
    ys = yc + ry * np.sin(theta)
    return np.column_stack([xs, ys])


def render(csv_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator
    import numpy as np

    idx = _load(csv_path)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.4, "axes.titlesize": 7.9, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.75), constrained_layout=True)

    # Panel 1: Low-FAR green band
    ax1.add_patch(Rectangle((0, 0), 10, 106, facecolor="#2CA02C", alpha=0.11, zorder=0))
    ax1.axvline(10, color="#2CA02C", ls="--", lw=0.85, alpha=0.75, zorder=1)
    ax1.annotate(
        "≤10% FAR", xy=(10.2, 18.0), xytext=(18.5, 18.0),
        color="#1E7B1E", fontsize=6.1, va="center", ha="left", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1E7B1E", lw=0.8),
    )

    # Panel 2: 1.0 s deadline and 50% random chance
    ax2.axvline(1.0, color="#333333", ls="--", lw=0.95, alpha=0.75, zorder=1)
    ax2.axhline(50.0, color="#777777", ls=":", lw=0.9, alpha=0.8, zorder=1)
    ax2.text(1.10, 95.8, "1.0 s deadline", color="#222222", fontsize=6.2, va="top", fontweight="bold")
    ax2.text(0.20, 45.0, "Random chance (50%)", color="#555555", fontsize=5.8, va="bottom", style="italic")

    legend_handles = [
        Patch(facecolor="#2CA02C", alpha=0.16, edgecolor="#2CA02C", lw=0.6, label="Low-FAR regime (≤10% FAR)")
    ]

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
                    rec_err = [[max(0.0, rv - 100.0 * float(r_rec["ci_low"]))], [max(0.0, 100.0 * float(r_rec["ci_high"]) - rv)]]
                if r_far["ci_low"] and r_far["ci_high"]:
                    far_err = [[max(0.0, fv - 100.0 * float(r_far["ci_low"]))], [max(0.0, 100.0 * float(r_far["ci_high"]) - fv)]]
        if not ys_rec:
            continue

        ls = "--" if hollow else "-"
        lw = 1.0 if hollow else 1.3
        alpha_line = 0.48 if hollow else 0.78
        fc = "white" if hollow else color
        ec = color
        elw = 1.0 if hollow else 0.55
        sizes = [14, 28, 46][:len(ys_rec)]
        z = 4 if not hollow else 2

        ax1.plot(xs_far, ys_rec, color=color, ls=ls, lw=lw, alpha=alpha_line, zorder=z)
        ax1.scatter(xs_far, ys_rec, facecolors=fc, edgecolors=ec, linewidths=elw, marker=marker, s=sizes, alpha=0.93, zorder=z + 1)
        if rec_k10 is not None and (rec_err or far_err):
            ax1.errorbar([far_k10], [rec_k10], yerr=rec_err, xerr=far_err, fmt="none",
                         ecolor=color, elinewidth=0.75, capsize=1.8, alpha=0.38 if hollow else 0.62, zorder=z)

        ax2.plot(xs_lat, ys_bacc, color=color, ls=ls, lw=lw, alpha=alpha_line, zorder=z)
        ax2.scatter(xs_lat, ys_bacc, facecolors=fc, edgecolors=ec, linewidths=elw, marker=marker, s=sizes, alpha=0.93, zorder=z + 1)

        legend_handles.append(
            Line2D([0], [0], color=color, ls=ls, lw=lw, marker=marker, markersize=4.6,
                   markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=elw, label=label)
        )

    # Dynamic data-driven callouts when the real SmolVLA series are present
    r_f50 = idx.get(("oracle.robot", "cross-fitted", "all", 10, "failure_recall"))
    f_f50 = idx.get(("oracle.robot", "cross-fitted", "all", 10, "false_alarm_rate"))
    r_c50 = idx.get(("oracle.combined", "cross-fitted", "all", 10, "failure_recall"))
    f_c50 = idx.get(("oracle.combined", "cross-fitted", "all", 10, "false_alarm_rate"))
    r_o100 = idx.get(("oracle.object", "cross-fitted", "all", 20, "failure_recall"))
    f_o100 = idx.get(("oracle.object", "cross-fitted", "all", 20, "false_alarm_rate"))
    r_gt50 = idx.get(("guardian_thinking", "zero-shot", "all", 10, "failure_recall"))
    f_gt50 = idx.get(("guardian_thinking", "zero-shot", "all", 10, "false_alarm_rate"))
    l_gt50 = idx.get(("guardian_thinking", "zero-shot", "all", 10, "decision_ready_s"))
    r_tr50 = idx.get(("oracle.combined", "transfer", "all", 10, "false_alarm_rate"))

    if r_f50 and r_c50 and f_f50 and f_c50:
        rf, ff = 100.0 * float(r_f50["value"]), 100.0 * float(f_f50["value"])
        rc, fc_ = 100.0 * float(r_c50["value"]), 100.0 * float(f_c50["value"])
        top50 = max(rf, rc)
        miss50 = int(100 - round(top50))
        if top50 < 90.0:
            ax1.add_patch(Ellipse(
                (0.5 * (ff + fc_), 0.5 * (rf + rc)), width=6.2, height=15.5,
                facecolor=(0.75, 0.0, 0.0, 0.07), edgecolor=RED, lw=1.1, ls="--", zorder=8,
            ))
            ax1.annotate(
                f"0.50 s leaders:\n{rf:.1f}% & {rc:.1f}%\n(still miss ≥{miss50}%)",
                xy=(max(ff, fc_) + 3.2, 0.5 * (rf + rc) - 1.5), xytext=(17.5, 39.0),
                fontsize=5.65, color=RED, ha="left", va="center", fontweight="bold", linespacing=1.15, zorder=9,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=RED, lw=1.0),
            )
            bf = 0.5 * (rf + (100.0 - ff))
            bc = 0.5 * (rc + (100.0 - fc_))
            lead_lbl = f"Finger opening\n(0.50 s: {bf:.1f}%)" if bf >= bc else f"Oracle comb.\n(0.50 s: {bc:.1f}%)"
            lead_y = max(bf, bc)
            lead_col = "#007A57" if bf >= bc else "#005587"
            ax2.annotate(
                lead_lbl, xy=(0.50, lead_y), xytext=(0.205, 89.5),
                fontsize=5.8, color=lead_col, fontweight="bold", zorder=7,
                arrowprops=dict(arrowstyle="->", color=lead_col, lw=0.85, shrinkB=4.0),
            )

    if r_tr50 and float(r_tr50["value"]) > 0.15:
        ax1.add_patch(FancyArrowPatch(
            (21.0, 84.8), (7.5, 74.5),
            connectionstyle="arc3,rad=0.16",
            arrowstyle="-|>,head_length=3.6,head_width=2.3",
            color=RED, lw=1.05, zorder=9,
        ))
        ax1.text(16.0, 86.8, "Calibration\nfixes FAR", color=RED, fontsize=5.25,
                 fontweight="bold", ha="center", va="bottom", linespacing=1.08, zorder=9,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    if r_o100 and f_o100 and float(r_o100["value"]) > 0.7:
        ro, fo = 100.0 * float(r_o100["value"]), 100.0 * float(f_o100["value"])
        ax1.annotate(
            f"1.00 s obj.: {ro:.1f}%", xy=(fo, ro), xytext=(1.0, 101.2),
            fontsize=5.65, color="#006B9E", ha="left", va="center", fontweight="bold", zorder=7,
            arrowprops=dict(arrowstyle="->", color="#006B9E", lw=0.85, shrinkB=4.0),
        )

    if r_gt50 and f_gt50 and l_gt50 and float(l_gt50["value"]) > 2.5:
        bgt = 0.5 * (100.0 * float(r_gt50["value"]) + (100.0 - 100.0 * float(f_gt50["value"])))
        lgt = float(l_gt50["value"])
        ax2.annotate(
            "Guardian Thinking\n(4.5–5.4 s, too slow)", xy=(lgt, bgt), xytext=(1.82, 76.5),
            fontsize=5.75, color="#A84300", fontweight="bold", zorder=7,
            arrowprops=dict(arrowstyle="->", color="#A84300", lw=0.85, shrinkB=4.0),
        )
        xc_log = 0.5 * (np.log10(0.37) + np.log10(3.95))
        rx_log = 0.5 * (np.log10(3.95) - np.log10(0.37))
        ax2.add_patch(Polygon(
            _logx_oval(xc_log, 53.8, rx_log, 5.5), closed=True,
            facecolor=(0.75, 0.0, 0.0, 0.06), edgecolor=RED, lw=1.1, ls="--", zorder=8,
        ))
        ax2.text(1.22, 61.2, "Policy & other VLMs near chance (48–59%)",
                 color=RED, fontsize=5.55, fontweight="bold", ha="center", va="bottom", zorder=9,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))

    # Explicit marker-size cutoff key
    ax1.add_patch(FancyBboxPatch(
        (39.0, 3.0), 60.5, 13.5,
        boxstyle="round,pad=0.3,rounding_size=1.8",
        facecolor="white", edgecolor="#CBD5DF", lw=0.65, alpha=0.95, zorder=8,
    ))
    ax1.text(41.5, 9.75, "Cutoff:", fontsize=5.35, fontweight="bold", color="#333333", va="center", ha="left", zorder=9)
    for mx, ms, ml in ((56.5, 14, "0.25 s"), (71.5, 28, "0.50 s"), (87.0, 46, "1.00 s")):
        ax1.scatter([mx], [9.75], s=[ms], color="#444444", marker="o", zorder=9)
        ax1.text(mx + 2.5, 9.75, ml, fontsize=5.15, color="#333333", va="center", ha="left", zorder=9)

    ax1.set_xlim(-2.5, 102)
    ax1.set_ylim(-3, 106)
    ax1.set_xlabel("False-Alarm Rate (%)")
    ax1.set_ylabel("Failure Recall (%)")
    ax1.set_title("Recall vs. False-Alarm Rate (95% CIs at 0.50 s)", pad=5, fontsize=7.5, fontweight="bold")
    ax1.grid(alpha=0.22)

    ax2.set_xscale("log")
    ax2.set_xlim(0.19, 10.5)
    ax2.set_ylim(43.8, 98.5)
    ax2.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0, 5.0, 10.0]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["0.25", "0.5", "1", "2", "5", "10"]))
    ax2.xaxis.set_minor_locator(FixedLocator([]))
    ax2.set_xlabel("Decision-Ready Time (s, log scale)")
    ax2.set_ylabel("Balanced Accuracy (%)")
    ax2.set_title("Speed–Reliability Tradeoff", pad=5, fontsize=7.5, fontweight="bold")
    ax2.grid(alpha=0.22)

    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.25), columnspacing=0.85, handletextpad=0.38, handlelength=1.6, fontsize=5.65)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_table_a.pdf", bbox_inches="tight", facecolor="white", pad_inches=0.04)
    fig.savefig(out / "fig_table_a.png", dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.04)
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

"""Render Figure 2 (Recall on 36 Scripted Mid-Transport Drops) directly from results/unified.csv.

Reads only unified.csv (no raw logs, no GPUs). Writes <out>/fig_table_b_drops.pdf and .png.

    uv run --no-sync python fig_table_b_drops.py [--csv results/unified.csv] [--out results]
"""

import argparse
import csv
from pathlib import Path

MONITORS = (
    ("oracle.combined", "Oracle pose\ncombined", "green"),
    ("foundationpose.combined", "FoundationPose\ncombined RGB-D", "green"),
    ("oracle.robot", "Finger\nopening", "green"),
    ("guardian_thinking", "Guardian\nThinking", "red"),
    ("guardian_vanilla", "Guardian\nVanilla", "red"),
    ("qwen7b_direct", "Qwen2.5-VL-7B\nDirect", "gray"),
    ("qwen7b_ab", "Qwen2.5-VL-7B\nA/B", "red"),
    ("ifailsense", "I-FailSense", "red"),
)
CUTOFFS = ((5, "0.25 s", "#56B4E9"), (10, "0.50 s", "#0072B2"), (20, "1.00 s", "#009E73"))
PILL_STYLES = {
    "green": ("#157A46", "#EBF7F0"),
    "red": ("#B31B1B", "#FCEEEE"),
    "gray": ("#555555", "#F0F2F5"),
}
RED = "#C00000"


def render(csv_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.pyplot as plt
    import numpy as np

    with open(csv_path, newline="") as fh:
        all_b = [r for r in csv.DictReader(fh) if r["table"] == "table_b"]
    idx = {(r["subject"], r["group"], int(r["cutoff_steps"]), r["metric"]): r for r in all_b}
    present = [(s, lbl, st) for s, lbl, st in MONITORS if any((s, "injected:drop", k, "failure_recall") in idx for k, _, _ in CUTOFFS)]
    if not present:
        raise SystemExit(f"no table_b injected:drop rows in {csv_path}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.4, "axes.titlesize": 7.9, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.4, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.85, 2.55))
    x = np.arange(len(present))
    w = 0.25

    for i, (k, tag, color) in enumerate(CUTOFFS):
        vals, lo_err, hi_err = [], [], []
        for subj, _, _ in present:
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
        ax.bar(
            x + (i - 1) * w, vals, w, label=tag, color=color, alpha=0.92,
            yerr=[lo_err, hi_err], capsize=1.9, error_kw={"elinewidth": 0.72, "ecolor": "#333333"},
        )

    n_phys = sum(1 for s, _, _ in present if s.startswith(("oracle.", "foundationpose.")))
    if 0 < n_phys < len(present):
        ax.axvline(n_phys - 0.5, color="#888888", ls=":", lw=0.95, alpha=0.85)
        ax.text(n_phys - 0.62, 108.0, "Pose & proprioception", ha="right", va="top", fontsize=6.8, fontweight="bold", color="#156082")
        ax.text(n_phys - 0.36, 108.0, "Zero-shot VLMs (0.50 s all-event FAR & slow ready time below)", ha="left", va="top", fontsize=6.6, fontweight="bold", color="#555555")

    subj_pos = {s: i for i, (s, _, _) in enumerate(present)}
    # Callouts when standard full monitor set is present
    if "oracle.robot" in subj_pos:
        ri = subj_pos["oracle.robot"]
        r50 = idx.get(("oracle.robot", "injected:drop", 10, "failure_recall"))
        if r50 and float(r50["value"]) < 0.6:
            ax.add_patch(FancyBboxPatch(
                (ri - 0.42, 0.8), 0.56, 59.5,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=(0.75, 0.0, 0.0, 0.05), edgecolor=RED, lw=0.95, ls="--", zorder=5,
            ))
            ax.annotate(
                f"Blind spot:\n{int(round(float(r50['value']) * int(r50['n'])))}/{r50['n']} at 0.50 s",
                xy=(ri - 0.08, 61.5), xytext=(ri - 0.16, 76.5),
                ha="center", va="center", fontsize=5.25, fontweight="bold", color=RED,
                bbox=dict(boxstyle="round,pad=0.19", facecolor="white", edgecolor=RED, lw=0.85),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=RED, lw=1.0),
                zorder=7,
            )

    if "qwen7b_direct" in subj_pos and "qwen7b_ab" in subj_pos:
        qi, ai = subj_pos["qwen7b_direct"], subj_pos["qwen7b_ab"]
        r_ab_far = idx.get(("qwen7b_ab", "all", 10, "false_alarm_rate"))
        if r_ab_far and float(r_ab_far["value"]) > 0.5:
            ax.add_patch(FancyBboxPatch(
                (qi - 0.42, 0.8), 0.84, 12.2,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=(0.75, 0.0, 0.0, 0.05), edgecolor=RED, lw=0.95, ls="--", zorder=5,
            ))
            ax.annotate(
                "", xy=(ai - 0.42, 92.5), xytext=(qi, 13.5),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=RED, lw=1.25, connectionstyle="arc3,rad=-0.24"),
                zorder=6,
            )
            ax.text(
                qi, 56.5, f"A/B flip:\n0% to {100 * float(r_ab_far['value']):.1f}% FAR",
                ha="center", va="center", fontsize=4.95, fontweight="bold", color=RED,
                bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor=RED, lw=0.85),
                zorder=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=6.0)
    ax.tick_params(axis="x", pad=2.5)
    for xi, (subj, _, style) in enumerate(present):
        far_r = idx.get((subj, "all", 10, "false_alarm_rate"))
        lat_r = idx.get((subj, "all", 10, "decision_ready_s"))
        far_v = 100.0 * float(far_r["value"]) if far_r else None
        lat_v = float(lat_r["value"]) if lat_r else None
        if far_v is None:
            pill_txt = "FAR --"
            eff_style = "gray"
        else:
            eff_style = "gray" if style == "gray" else ("green" if far_v <= 10.0 else "red")
            if lat_v is not None and lat_v >= 2.0:
                pill_txt = f"FAR {far_v:.1f}%\n({lat_v:.1f} s)"
            else:
                pill_txt = f"FAR {far_v:.1f}%"
        col, bg = PILL_STYLES[eff_style]
        ax.text(
            xi, -0.225, pill_txt,
            transform=ax.get_xaxis_transform(),
            ha="center", va="top",
            fontsize=5.2, fontweight="bold", color=col, linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor=col, lw=0.7),
            clip_on=False,
        )

    ax.set_xlim(-0.58, len(present) - 0.42)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Drop Recall (%)")
    ax.set_title("Recall on 36 Scripted Mid-Transport Drops (95% Wilson CIs)", pad=6, fontsize=7.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45), columnspacing=1.8)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_table_b_drops.pdf", bbox_inches="tight", facecolor="white", pad_inches=0.05)
    fig.savefig(out / "fig_table_b_drops.png", dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.05)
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

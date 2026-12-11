"""Render Figure 4 (SmolVLA Policy Signals and 2-Fold Calibrated VLMs) directly from results/unified.csv.

Reads only unified.csv (no raw logs, no GPUs). Writes <out>/fig_policy_vlm_cal.pdf and .png.

    uv run --no-sync python fig_policy_vlm_cal.py [--csv results/unified.csv] [--out results]
"""

import argparse
import csv
from pathlib import Path

CUTOFFS = ((5, "0.25 s", "#56B4E9"), (10, "0.50 s", "#0072B2"), (20, "1.00 s", "#009E73"))
POLICY_SPECS = (
    ("policy.plan", "cross-fitted", "plan\n(chunk drift)"),
    ("policy.step", "cross-fitted", "step\n(1-step drift)"),
    ("policy.combined", "cross-fitted", "combined\n(plan+step)"),
)
CAL_SPECS = (
    ("oracle.combined", "cross-fitted", "Oracle pose\ncombined", "far"),
    ("oracle.object", "cross-fitted", "Oracle pose\nobject", "far"),
    ("oracle.robot", "cross-fitted", "Finger\nopening", "far"),
    ("guardian_vanilla", "calibrated", "Guardian\nVanilla", "lat"),
    ("guardian_thinking", "calibrated", "Guardian\nThinking", "lat"),
    ("qwen7b_ab", "calibrated", "Qwen2.5-VL-7B\nA/B", "lat"),
    ("ifailsense", "calibrated", "I-FailSense\n(vote ties)", "lat"),
)
PILL_STYLES = {
    "green": ("#157A46", "#EBF7F0"),
    "red": ("#B31B1B", "#FCEEEE"),
    "gray": ("#555555", "#F0F2F5"),
}
RED = "#C00000"


def _load(csv_path):
    with open(csv_path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["table"] == "table_a_primary" and r["group"] == "all"]
    return {(r["subject"], r["condition"], int(r["cutoff_steps"]), r["metric"]): r for r in rows}


def _series(idx, subj, cond):
    vals, lo, hi = [], [], []
    for k, _, _ in CUTOFFS:
        r = idx.get((subj, cond, k, "failure_recall"))
        if r:
            v = 100.0 * float(r["value"])
            l_ci = 100.0 * float(r["ci_low"]) if r["ci_low"] else v
            h_ci = 100.0 * float(r["ci_high"]) if r["ci_high"] else v
        else:
            v = l_ci = h_ci = 0.0
        vals.append(v)
        lo.append(max(0.0, v - l_ci))
        hi.append(max(0.0, h_ci - v))
    return vals, lo, hi


def _pill_for(idx, subj, cond, kind):
    if kind == "far":
        fars = [100.0 * float(idx[(subj, cond, k, "false_alarm_rate")]["value"])
                for k, _, _ in CUTOFFS if (subj, cond, k, "false_alarm_rate") in idx]
        if not fars:
            return "FAR --", "gray"
        lo, hi = min(fars), max(fars)
        txt = f"FAR {lo:.1f}%" if abs(hi - lo) < 0.05 else f"FAR {lo:.1f}–{hi:.1f}%"
        return txt, "green" if hi <= 10.0 else "red"
    lats = [float(idx[(subj, cond, k, "decision_ready_s")]["value"])
            for k, _, _ in CUTOFFS if (subj, cond, k, "decision_ready_s") in idx]
    if not lats:
        return "--", "gray"
    lo, hi = min(lats), max(lats)
    return f"{lo:.1f}–{hi:.1f} s", ("red" if lo >= 2.0 else "gray")


def render(csv_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.pyplot as plt
    import numpy as np

    idx = _load(csv_path)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.4, "axes.titlesize": 7.4, "axes.labelsize": 7.2,
        "xtick.labelsize": 5.5, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    pol_present = [(s, c, lbl) for s, c, lbl in POLICY_SPECS if (s, c, 5, "failure_recall") in idx]
    cal_present = [(s, c, lbl, knd) for s, c, lbl, knd in CAL_SPECS if (s, c, 5, "failure_recall") in idx]
    if not pol_present or not cal_present:
        raise SystemExit(f"missing policy or calibrated VLM rows in {csv_path}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.85, 2.50),
        gridspec_kw={"width_ratios": [1.0, 2.08], "wspace": 0.13},
    )

    # Left panel: SmolVLA policy signals
    x1 = np.arange(len(pol_present))
    w1 = 0.24
    pol_series = [_series(idx, s, c) for s, c, _ in pol_present]
    for i, (_, tag, color) in enumerate(CUTOFFS):
        vals = [s[0][i] for s in pol_series]
        lo = [s[1][i] for s in pol_series]
        hi = [s[2][i] for s in pol_series]
        bars = ax1.bar(
            x1 + (i - 1) * w1, vals, w1, label=tag, color=color, alpha=0.92,
            yerr=[lo, hi], capsize=1.7, error_kw={"elinewidth": 0.68, "ecolor": "#333333"},
        )
        if i == 2:
            for idx_b, (b, v, h) in enumerate(zip(bars, vals, hi)):
                x_lbl = b.get_x() + b.get_width() * (0.30 if idx_b == len(bars) - 1 else 0.50)
                ax1.text(x_lbl, v + h + 2.0, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.45, fontweight="bold", color="#006B4E")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, _, lbl in pol_present], fontsize=5.1)
    ax1.tick_params(axis="x", pad=2.5)
    for xi, (subj, cond, _) in enumerate(pol_present):
        ptxt, pstyle = _pill_for(idx, subj, cond, "far")
        col, bg = PILL_STYLES[pstyle]
        ax1.text(
            xi, -0.22, ptxt, transform=ax1.get_xaxis_transform(), ha="center", va="top",
            fontsize=4.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.13", facecolor=bg, edgecolor=col, lw=0.62), clip_on=False,
        )
    ax1.set_xlim(-0.56, len(pol_present) - 0.42)
    ax1.set_ylim(0, 110)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Failure Recall at ≤10% FAR (%)", fontsize=6.9)
    ax1.set_title("SmolVLA Policy Signals (95% CIs)", pad=5, fontsize=7.0, fontweight="bold", color="#222222")
    ax1.grid(axis="y", alpha=0.22)

    ax1.text(
        0.50, 0.785,
        "SmolVLA policy limits\n"
        "• Low recall in normal & delayed episodes\n"
        "• Delay drops plan AUROC: 0.84 to 0.71\n"
        "• Forward pass adds 0.48 s/step\n"
        "• Normal→delay FAR: 20–30%",
        transform=ax1.transAxes, ha="center", va="center",
        fontsize=4.85, color="#333333", linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F6F8", edgecolor="#C9D6DF", lw=0.65),
    )
    ax1.add_patch(FancyBboxPatch(
        (-0.46, 0.8), len(pol_present) - 0.04, 44.0,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=(0.75, 0.0, 0.0, 0.045), edgecolor=RED, lw=0.95, ls="--", zorder=5,
    ))
    ax1.text(0.5 * (len(pol_present) - 1), 47.2, "SmolVLA policy signals capped <28%", color=RED,
             fontsize=5.05, fontweight="bold", ha="center", va="bottom", zorder=6)

    # Right panel: 2-fold calibrated VLMs vs baselines
    x2 = np.arange(len(cal_present))
    w2 = 0.25
    cal_series = [_series(idx, s, c) for s, c, _, _ in cal_present]
    n_phys = sum(1 for _, c, _, _ in cal_present if c == "cross-fitted")

    for i, (_, tag, color) in enumerate(CUTOFFS):
        vals = [s[0][i] for s in cal_series]
        lo = [s[1][i] for s in cal_series]
        hi = [s[2][i] for s in cal_series]
        bars = ax2.bar(
            x2 + (i - 1) * w2, vals, w2, label=tag, color=color, alpha=0.92,
            yerr=[lo, hi], capsize=1.5, error_kw={"elinewidth": 0.62, "ecolor": "#333333"},
        )
        for j, (b, v, h) in enumerate(zip(bars, vals, hi)):
            subj = cal_present[j][0]
            top_y = v + h
            if subj == "oracle.combined" and i == 2:
                ax2.text(b.get_x() + b.get_width() / 2, top_y + 1.8, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#006B4E")
            elif subj == "oracle.object" and i == 2:
                ax2.text(b.get_x() + b.get_width() / 2, top_y + 1.8, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#006B4E")
            elif subj == "oracle.robot" and i == 1:
                ax2.text(b.get_x() + b.get_width() * 0.15, top_y + 5.6, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#005587")
            elif subj == "guardian_vanilla" and i == 0:
                ax2.text(b.get_x() + b.get_width() * 1.25, top_y + 1.8, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#444444")
            elif subj in ("guardian_thinking", "qwen7b_ab") and i == 2:
                ax2.text(b.get_x() + b.get_width() / 2, top_y + 1.8, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#444444")
            elif subj == "ifailsense" and i == 1:
                ax2.text(b.get_x() + b.get_width() / 2, 2.5, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=RED)

    if 0 < n_phys < len(cal_present):
        ax2.axvline(n_phys - 0.5, color="#888888", ls=":", lw=0.9, alpha=0.85)
        ax2.text(0.5 * (n_phys - 1), 107.0, "Pose & proprioception", ha="center", va="top", fontsize=5.55, fontweight="bold", color="#156082")
        vlm_mid = n_phys + 0.5 * (len(cal_present) - n_phys - 1)
        ax2.text(vlm_mid, 107.0, "Calibrated VLMs (all ≤10% FAR)", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#555555")
        ax2.add_patch(FancyBboxPatch(
            (n_phys - 0.44, 0.8), (len(cal_present) - n_phys) - 0.10, 44.0,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=(0.75, 0.0, 0.0, 0.045), edgecolor=RED, lw=0.95, ls="--", zorder=5,
        ))
        vlm_max = max(max(s[0]) for s in cal_series[n_phys:])
        ax2.text(vlm_mid, 47.2, f"{len(cal_present) - n_phys} calibrated VLMs capped at 0–{vlm_max:.1f}%",
                 color=RED, fontsize=5.05, fontweight="bold", ha="center", va="bottom", zorder=6)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, _, lbl, _ in cal_present], fontsize=4.65)
    ax2.tick_params(axis="x", pad=2.5)
    for xi, (subj, cond, _, knd) in enumerate(cal_present):
        ptxt, pstyle = _pill_for(idx, subj, cond, knd)
        if knd == "far":
            ptxt = ptxt.replace("FAR ", "FAR\n")
        col, bg = PILL_STYLES[pstyle]
        ax2.text(
            xi, -0.22, ptxt, transform=ax2.get_xaxis_transform(), ha="center", va="top",
            fontsize=4.2, fontweight="bold", color=col, linespacing=1.12,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=bg, edgecolor=col, lw=0.62), clip_on=False,
        )
    ax2.set_xlim(-0.56, len(cal_present) - 0.44)
    ax2.set_ylim(0, 110)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_yticklabels([])
    ax2.set_title("2-Fold Calibrated VLMs vs. Baselines (95% CIs)", pad=5, fontsize=7.0, fontweight="bold", color="#222222")
    ax2.grid(axis="y", alpha=0.22)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.27), columnspacing=1.8, fontsize=6.5)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_policy_vlm_cal.pdf", bbox_inches="tight", facecolor="white", pad_inches=0.04)
    fig.savefig(out / "fig_policy_vlm_cal.png", dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.04)
    plt.close(fig)
    print(f"wrote fig_policy_vlm_cal.pdf and fig_policy_vlm_cal.png -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=Path("results/unified.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    render(args.csv, args.out)


if __name__ == "__main__":
    main()

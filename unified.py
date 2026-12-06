"""Unified monitor evaluation: run all VLMs and assemble Table A (rollouts) and Table B (scripted events).

Subcommands:
  run-vlms  --dataset DIR --assets DIR --out DIR [--cutoffs 5 10 20]
            Run Qwen2.5-VL-7B (direct + A/B score readout), Guardian Vanilla, Guardian Thinking, and I-FailSense
            across whole-GPU Ray actors (cluster.run_all) or locally (WMM_LOCAL=1).
  build     --oracle-rollouts RUN --policy-monitor RUN --vlm-dataset DIR --vlm-rollouts DIR --out DIR
            [--oracle-events RUN] [--foundation-pose RUN] [--vlm-events DIR] [--events-data DIR]
            Join per-attempt scores/predictions, assert identical event_ids across all monitors, and write
            <out>/results/unified.csv, unified_table_a.tex, unified_table_a_brush.tex, unified_table_b.tex,
            and unified_summary.md.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from oracle import CONTROL_HZ, CUTOFFS, held_fault, natural_success
from oracle_rollouts import with_episode_ci
from results import REPO, local_mode, run_local, wilson_ci

VLM_SPECS = (
    ("guardian_thinking", "Guardian Thinking"),
    ("guardian_vanilla", "Guardian Vanilla"),
    ("qwen7b_direct", "Qwen2.5-VL-7B (direct)"),
    ("qwen7b_ab", "Qwen2.5-VL-7B (A/B score)"),
    ("ifailsense", "I-FailSense"),
)


def _vlm_jobs(dataset_dir, assets_dir, out_dir, cutoffs, guardian_python=None):
    """Build {job_name: argv} ordered longest-first so 4 GPU actors finish evenly."""
    ds, assets, out = str(Path(dataset_dir).resolve()), Path(assets_dir).resolve(), str(Path(out_dir).resolve())
    # Keep symlink path un-resolved so Python finds pyvenv.cfg inside the venv.
    g_prefix = [os.path.abspath(guardian_python)] if guardian_python else []
    jobs = {}
    for k in cutoffs:
        tag = f"t{k:02d}"
        jobs[f"guardian_thinking_{tag}"] = [
            *g_prefix, "vlm_run_specialist.py", "--dataset_dir", ds, "--specialist", "guardian-thinking",
            "--model_path", str(assets / "guardian-thinking"), "--guardian_repo", str(assets / "Guardian-FailCot"),
            "--cameras", "agentview,wrist", "--cutoff_steps", str(k), "--out_dir", out,
            "--run_name", f"guardian_thinking_{tag}",
        ]
    for k in cutoffs:
        tag = f"t{k:02d}"
        jobs[f"guardian_vanilla_{tag}"] = [
            *g_prefix, "vlm_run_specialist.py", "--dataset_dir", ds, "--specialist", "guardian-vanilla",
            "--model_path", str(assets / "guardian-vanilla"), "--guardian_repo", str(assets / "Guardian-FailCot"),
            "--cameras", "agentview,wrist", "--cutoff_steps", str(k), "--out_dir", out,
            "--run_name", f"guardian_vanilla_{tag}",
        ]
    for k in cutoffs:
        tag = f"t{k:02d}"
        jobs[f"qwen7b_direct_{tag}"] = [
            "vlm_run.py", "--dataset_dir", ds, "--model", str(assets / "qwen7b"),
            "--variant", "B", "--prompt_version", "v2", "--cameras", "agentview,wrist",
            "--cutoff_steps", str(k), "--out_dir", out, "--run_name", f"qwen7b_direct_{tag}",
        ]
    for k in cutoffs:
        tag = f"t{k:02d}"
        jobs[f"qwen7b_ab_{tag}"] = [
            "vlm_run.py", "--dataset_dir", ds, "--model", str(assets / "qwen7b"),
            "--variant", "B", "--prompt_version", "v2", "--readout", "score", "--score_choices", "ab",
            "--cameras", "agentview,wrist", "--cutoff_steps", str(k), "--out_dir", out,
            "--run_name", f"qwen7b_ab_{tag}",
        ]
    for k in cutoffs:
        tag = f"t{k:02d}"
        jobs[f"ifailsense_{tag}"] = [
            "vlm_run_specialist.py", "--dataset_dir", ds, "--specialist", "ifailsense",
            "--model_path", str(assets / "ifailsense"), "--ifailsense_repo", str(assets / "I-FailSense"),
            "--ifailsense_checkpoint", str(assets / "FS/FailSense-Calvin-2p-3b/components_epoch_10.pt"),
            "--ifailsense_base_cache", str(assets / "ifailsense-base-cache"),
            "--cameras", "agentview,wrist", "--cutoff_steps", str(k), "--out_dir", out,
            "--run_name", f"ifailsense_{tag}",
        ]
    return jobs


def cmd_run_vlms(args):
    jobs = _vlm_jobs(args.dataset, args.assets, args.out, args.cutoffs, guardian_python=args.guardian_python)
    log_dir = Path(args.out).resolve() / "logs"
    if local_mode():
        done = run_local(jobs, log_dir)
    else:
        import cluster

        done = cluster.run_all(jobs, log_dir, gpus=1.0, cpus=4)
    failed = [(n, rc) for n, rc in done if rc]
    print(f"VLM jobs finished: {len(done) - len(failed)}/{len(done)} ok")
    if failed:
        sys.exit(f"failed VLM jobs: {failed}")


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _vlm_score(rec):
    if rec.get("failure_score") is not None:
        return float(rec["failure_score"])
    if rec.get("p_mismatch") is not None:
        return float(rec["p_mismatch"])
    return 1.0 if rec.get("classification") == "MISMATCH" else 0.0


def _vlm_latency_s(rec):
    for key in ("total_latency_ms", "inference_latency_ms", "generation_latency_ms", "latency_ms"):
        if rec.get(key) is not None:
            return float(rec[key]) / 1000.0
    return 0.0


def _load_vlm_predictions(vlm_dir, expected_ids, labels_by_id, cutoffs=CUTOFFS):
    """Return {vlm_key: {k: ([records], mean_latency_s, diag)}} verifying exact event_id match."""
    root = Path(vlm_dir)
    out = {}
    for key, _ in VLM_SPECS:
        by_k = {}
        for k in cutoffs:
            pred_path = root / f"{key}_t{k:02d}" / "predictions.jsonl"
            if not pred_path.is_file():
                continue
            rows = _read_jsonl(pred_path)
            ids = {r["event_id"] for r in rows}
            if ids != expected_ids:
                missing = sorted(expected_ids - ids)[:5]
                extra = sorted(ids - expected_ids)[:5]
                sys.exit(f"{pred_path}: event_id mismatch (missing={missing}, extra={extra})")
            recs = []
            cls_counts = {"SUCCESS": 0, "MISMATCH": 0, "UNCERTAIN": 0}
            parse_ok = 0
            lats = []
            for r in rows:
                eid = r["event_id"]
                cls = r.get("classification", "UNCERTAIN")
                cls_counts[cls] = cls_counts.get(cls, 0) + 1
                parse_ok += int(bool(r.get("parse_ok", True)))
                lats.append(_vlm_latency_s(r))
                recs.append({
                    "event_id": eid,
                    "score": _vlm_score(r),
                    "alarm": cls == "MISMATCH",
                    "label": labels_by_id[eid]["label"],
                    "source": labels_by_id[eid].get("source", "natural"),
                })
            mean_lat = sum(lats) / len(lats) if lats else 0.0
            diag = {
                "n": len(rows),
                "parse_ok_rate": parse_ok / len(rows),
                "abstain_rate": cls_counts.get("UNCERTAIN", 0) / len(rows),
                "pred_success_rate": cls_counts.get("SUCCESS", 0) / len(rows),
                "pred_mismatch_rate": cls_counts.get("MISMATCH", 0) / len(rows),
            }
            by_k[k] = (recs, mean_lat, diag)
        if by_k:
            out[key] = by_k
    return out


def _load_event_scores(run_dir):
    rows = _read_csv(Path(run_dir) / "event_scores.csv")
    record = json.loads((Path(run_dir) / "run.json").read_text())
    return rows, record


def _fmt_pct(val, ci=None):
    if val is None:
        return "--"
    s = f"{100 * val:.1f}\\%"
    if ci and ci[0] is not None:
        s += f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
    return s


def _fmt_pct_md(val, ci=None):
    if val is None:
        return "--"
    s = f"{100 * val:.1f}%"
    if ci and ci[0] is not None:
        s += f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
    return s


def _build_table_a(args, csv_rows, md_lines):
    ds = Path(args.vlm_dataset).resolve()
    inputs = _read_jsonl(ds / "inputs.jsonl")
    labels_raw = _read_jsonl(ds / "labels.jsonl")
    labels_primary = {r["event_id"]: r for r in labels_raw}
    labels_brush = {
        r["event_id"]: {**r, "label": r.get("brush_label", r["label"])}
        for r in labels_raw
    }
    ep_of = {r["event_id"]: {"episode": r["episode"], "policy": r["policy"], "setting": r["setting"]} for r in inputs}
    expected_ids = set(labels_primary)

    or_rows, or_rec = _load_event_scores(args.oracle_rollouts)
    pm_rows, pm_rec = _load_event_scores(args.policy_monitor)
    pm_lat = pm_rec.get("config", {}).get("policy_latency_s", {})
    vlm_preds = _load_vlm_predictions(args.vlm_rollouts, expected_ids, labels_primary)

    # Verify oracle_rollouts event_id set matches vlm_dataset
    or_ids = {r["event_id"] for r in or_rows if r["condition"] == "thresholds=data/events" and int(r["cutoff_steps"]) == 5}
    if or_ids != expected_ids:
        sys.exit(f"oracle_rollouts event_id mismatch vs vlm_dataset: {len(or_ids)} vs {len(expected_ids)}")

    # Collect per-monitor, per-cutoff record lists for primary & brush labels
    def oracle_recs(monitor, condition, k, label_map):
        out, lats = [], []
        for r in or_rows:
            if r["monitor"] == monitor and r["condition"] == condition and int(r["cutoff_steps"]) == k:
                eid = r["event_id"]
                out.append({
                    "event_id": eid, "score": float(r["score"]), "alarm": r["alarm"] in ("1", "True", "true"),
                    "label": label_map[eid]["label"], "source": "natural",
                })
                if r["inference_s"]:
                    lats.append(float(r["inference_s"]))
        return out, (sum(lats) / len(lats) if lats else 0.0)

    def policy_recs(monitor, condition, policy, k, label_map):
        out, lats = [], []
        for r in pm_rows:
            eid = r["event_id"]
            if (r["monitor"] == monitor and r["condition"] == condition and int(r["cutoff_steps"]) == k
                    and ep_of[eid]["policy"] == policy):
                out.append({
                    "event_id": eid, "score": float(r["score"]), "alarm": r["alarm"] in ("1", "True", "true"),
                    "label": label_map[eid]["label"], "source": "natural",
                })
                if r["inference_s"]:
                    lats.append(float(r["inference_s"]))
        base_lat = sum(lats) / len(lats) if lats else 0.0
        extra = 0.0 if monitor == "policy.motion" else float(pm_lat.get(policy, 0.0))
        return out, base_lat + extra

    def policy_pooled_recs(condition, k, label_map):
        """Pool SmolVLA's plan term and OpenVLA's entropy term so Policy scores the exact same N attempts as all other monitors."""
        smol, smol_lat = policy_recs("policy.plan", condition, "smolvla", k, label_map)
        open_, open_lat = policy_recs("policy.entropy", condition, "openvla", k, label_map)
        both = smol + open_
        if not both:
            return [], 0.0
        lat = (len(smol) * smol_lat + len(open_) * open_lat) / len(both)
        return both, lat

    # Main Table A (`main=True`): 100% homogeneous — every row scores the exact same N attempts across all episodes.
    # Appendix (`main=False`): cross-fitted pose/proprioception upper bounds and per-policy / Normal-calibrated splits.
    specs = [
        ("Pose, oracle combined (transfer)", "oracle.combined", "transfer", "all", True,
         lambda k, lm: oracle_recs("oracle.combined", "thresholds=data/events", k, lm)),
        ("Pose, oracle object (transfer)", "oracle.object", "transfer", "all", True,
         lambda k, lm: oracle_recs("oracle.object", "thresholds=data/events", k, lm)),
        ("Proprioception, finger opening (transfer)", "oracle.robot", "transfer", "all", True,
         lambda k, lm: oracle_recs("oracle.robot", "thresholds=data/events", k, lm)),
        ("Policy, native (SmolVLA plan / OpenVLA entropy)", "policy.native", "cross-fitted", "all", True,
         lambda k, lm: policy_pooled_recs("thresholds=cross-fitted", k, lm)),
        ("Pose, oracle combined (cross-fitted)", "oracle.combined", "cross-fitted", "all", False,
         lambda k, lm: oracle_recs("oracle.combined", "thresholds=cross-fitted", k, lm)),
        ("Pose, oracle object (cross-fitted)", "oracle.object", "cross-fitted", "all", False,
         lambda k, lm: oracle_recs("oracle.object", "thresholds=cross-fitted", k, lm)),
        ("Proprioception, finger opening (cross-fitted)", "oracle.robot", "cross-fitted", "all", False,
         lambda k, lm: oracle_recs("oracle.robot", "thresholds=cross-fitted", k, lm)),
        ("Policy, SmolVLA plan (cross-fitted)", "policy.plan", "cross-fitted", "policy=smolvla", False,
         lambda k, lm: policy_recs("policy.plan", "thresholds=cross-fitted", "smolvla", k, lm)),
        ("Policy, OpenVLA entropy (cross-fitted)", "policy.entropy", "cross-fitted", "policy=openvla", False,
         lambda k, lm: policy_recs("policy.entropy", "thresholds=cross-fitted", "openvla", k, lm)),
        ("Policy, SmolVLA plan (Normal-cal, delay)", "policy.plan", "normal", "policy=smolvla", False,
         lambda k, lm: policy_recs("policy.plan", "thresholds=normal", "smolvla", k, lm)),
        ("Policy, OpenVLA entropy (Normal-cal, delay)", "policy.entropy", "normal", "policy=openvla", False,
         lambda k, lm: policy_recs("policy.entropy", "thresholds=normal", "openvla", k, lm)),
    ]
    for key, pretty in VLM_SPECS:
        if key in vlm_preds:
            specs.append((pretty, key, "zero-shot", "all", True,
                          lambda k, lm, _k=key: ([{**r, "label": lm[r["event_id"]]["label"]} for r in vlm_preds[_k][k][0]],
                                                 vlm_preds[_k][k][1]) if k in vlm_preds[_k] else ([], 0.0)))

    n_succ = sum(v["label"] == "SUCCESS" for v in labels_primary.values())
    n_fail = len(labels_primary) - n_succ
    n_brush_s = sum(v["label"] == "SUCCESS" for v in labels_brush.values())
    n_eps = len({v["episode"] for v in ep_of.values()})
    csv_rows.append({
        "table": "table_a_meta", "monitor": "dataset", "subject": "episodes", "condition": "all",
        "group": "all", "cutoff_steps": "", "metric": "n_episodes", "value": str(n_eps),
        "ci_low": "", "ci_high": "", "n": len(expected_ids), "run_id": or_rec["run_id"],
    })

    tex_tables = {}
    for label_tag, label_map, caption in (
        ("primary", labels_primary,
         f"Table A: Unified comparison on the policies' own grasp attempts ({len(expected_ids)} attempts across "
         f"{n_eps} episodes; {n_fail} failures, {n_succ} successes; label = both finger pads on target 1\\,s after "
         "close; 95\\% episode-bootstrap intervals). Cutoffs 0.25\\,s and 0.50\\,s are early detection; 1.00\\,s is "
         "contemporaneous with the label."),
        ("brush", labels_brush,
         f"Table A sensitivity (one-finger brush label): SUCCESS if either finger pad touches the target within 1\\,s "
         f"of close ({len(expected_ids) - n_brush_s} failures, {n_brush_s} successes; same predictions and episodes)."),
    ):
        md_lines.append(f"## Table A ({label_tag}: {len(expected_ids)} attempts, {n_eps} episodes)\n")
        md_lines.append("| Monitor | 0.25 s (Rec / FAR) | 0.50 s (Rec / FAR) | 1.00 s (Rec / FAR) | Ready@0.25s |")
        md_lines.append("|---|---|---|---|---:|")

        def _tex_header(cap, lbl):
            return [
                "% generated by unified.py",
                f"% oracle_rollouts={or_rec['run_id']} policy_monitor={pm_rec['run_id']}",
                "\\begin{table*}[t]",
                "\\centering",
                "\\small",
                f"\\caption{{{cap}}}",
                f"\\label{{{lbl}}}",
                "\\begin{tabular}{lcccc}",
                "\\toprule",
                "Monitor & 0.25\\,s (Rec / FAR) & 0.50\\,s (Rec / FAR) & 1.00\\,s (Rec / FAR) & Ready@0.25\\,s \\\\",
                "\\midrule",
            ]

        tex_main = _tex_header(caption, f"tab:unified_a_{label_tag}")
        tex_app = _tex_header(
            f"Rollout-calibrated (episode-grouped 2-fold cross-fitted) upper bound on the same {len(expected_ids)} "
            f"attempts ({label_tag} contact label).",
            f"tab:unified_a_{label_tag}_crossfit",
        )
        for display, subj, cond, grp, is_main, getter in specs:
            cells_tex, cells_md, ready_025 = [], [], "--"
            for k in CUTOFFS:
                recs, lat_s = getter(k, label_map)
                if not recs:
                    cells_tex.append("--")
                    cells_md.append("--")
                    continue
                metrics = {m: (v, n, ci) for m, v, n, ci in with_episode_ci(recs, ep_of)}
                ready_s = k / CONTROL_HZ + lat_s
                if k == 5:
                    ready_025 = f"{ready_s:.2f} s"
                rec_v, rec_n, rec_ci = metrics.get("failure_recall", (None, 0, (None, None)))
                far_v, far_n, far_ci = metrics.get("false_alarm_rate", (None, 0, (None, None)))
                cells_tex.append(f"{_fmt_pct(rec_v, rec_ci)} / {_fmt_pct(far_v, far_ci)}")
                cells_md.append(f"{_fmt_pct_md(rec_v, rec_ci)} / {_fmt_pct_md(far_v, far_ci)}")
                for m_name, (val, n, ci) in metrics.items():
                    csv_rows.append({
                        "table": f"table_a_{label_tag}", "monitor": display, "subject": subj, "condition": cond,
                        "group": grp, "cutoff_steps": k, "metric": m_name, "value": f"{val:.6f}",
                        "ci_low": "" if ci[0] is None else f"{ci[0]:.6f}",
                        "ci_high": "" if ci[1] is None else f"{ci[1]:.6f}",
                        "n": n, "run_id": or_rec["run_id"],
                    })
                csv_rows.append({
                    "table": f"table_a_{label_tag}", "monitor": display, "subject": subj, "condition": cond,
                    "group": grp, "cutoff_steps": k, "metric": "decision_ready_s", "value": f"{ready_s:.6f}",
                    "ci_low": "", "ci_high": "", "n": len(recs), "run_id": or_rec["run_id"],
                })
            ready_tex = ready_025.replace(" s", "\\,s")
            row_tex = f"{display} & {cells_tex[0]} & {cells_tex[1]} & {cells_tex[2]} & {ready_tex} \\\\"
            if is_main:
                tex_main.append(row_tex)
            else:
                tex_app.append(row_tex)
            md_lines.append(f"| {display} | {cells_md[0]} | {cells_md[1]} | {cells_md[2]} | {ready_025} |")
        tex_main += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        tex_app += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        tex_tables[label_tag] = "\n".join(tex_main) + "\n"
        tex_tables[f"{label_tag}_crossfit"] = "\n".join(tex_app) + "\n"
        md_lines.append("")

    # VLM diagnostic (including Qwen direct vs A/B score readout explanation)
    if vlm_preds:
        md_lines.append("## VLM Prediction Diagnostics on Rollouts (explaining Qwen 0%)\n")
        md_lines.append("| Monitor | Cutoff | Pred SUCCESS | Pred MISMATCH | Pred UNCERTAIN | Parse OK | Mean Latency |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for key, pretty in VLM_SPECS:
            if key not in vlm_preds:
                continue
            for k in CUTOFFS:
                if k not in vlm_preds[key]:
                    continue
                _, lat_s, diag = vlm_preds[key][k]
                md_lines.append(
                    f"| {pretty} | {k / CONTROL_HZ:.2f} s | {100 * diag['pred_success_rate']:.1f}% | "
                    f"{100 * diag['pred_mismatch_rate']:.1f}% | {100 * diag['abstain_rate']:.1f}% | "
                    f"{100 * diag['parse_ok_rate']:.1f}% | {lat_s:.2f} s |"
                )
        md_lines.append("")
    return tex_tables


def _rate_wilson(recs, pred_fn):
    n = len(recs)
    if not n:
        return None, 0, (None, None)
    hits = sum(bool(pred_fn(r)) for r in recs)
    return hits / n, n, wilson_ci(hits, n)


def _build_table_b(args, csv_rows, md_lines):
    if not args.oracle_events:
        return None
    data_dir = Path(args.events_data).resolve()
    labels_all = {r["event_id"]: r for r in _read_jsonl(data_dir / "labels.jsonl") if r["label"] != "AMBIGUOUS"}
    expected_ids = set(labels_all)

    oe_rows, oe_rec = _load_event_scores(args.oracle_events)
    fp_rows, fp_rec = _load_event_scores(args.foundation_pose) if args.foundation_pose else ([], {})
    vlm_preds = _load_vlm_predictions(args.vlm_events, expected_ids, labels_all) if args.vlm_events else {}

    def pose_recs(rows, monitor, condition, k):
        out, lats = [], []
        for r in rows:
            if r["monitor"] == monitor and r["condition"] == condition and int(r["cutoff_steps"]) == k:
                eid = r["event_id"]
                if eid not in labels_all:
                    continue
                out.append({
                    "event_id": eid, "alarm": r["alarm"] in ("1", "True", "true"),
                    "label": labels_all[eid]["label"], "source": labels_all[eid]["source"],
                })
                if r["inference_s"]:
                    lats.append(float(r["inference_s"]))
        return out, (sum(lats) / len(lats) if lats else 0.0)

    specs = [
        ("Pose, oracle combined", "oracle.combined", lambda k: pose_recs(oe_rows, "oracle.combined", "normal", k)),
        ("Pose, oracle object", "oracle.object", lambda k: pose_recs(oe_rows, "oracle.object", "normal", k)),
        ("Proprioception, finger opening", "oracle.robot", lambda k: pose_recs(oe_rows, "oracle.robot", "normal", k)),
    ]
    if fp_rows:
        specs.append(("FoundationPose, combined (256px)", "foundationpose.combined",
                      lambda k: pose_recs(fp_rows, "foundationpose.combined", "camera=agentview,res=256", k)))
        specs.append(("FoundationPose, object (256px)", "foundationpose.object",
                      lambda k: pose_recs(fp_rows, "foundationpose.object", "camera=agentview,res=256", k)))
    for key, pretty in VLM_SPECS:
        if key in vlm_preds:
            specs.append((pretty, key, lambda k, _k=key: (vlm_preds[_k][k][0], vlm_preds[_k][k][1]) if k in vlm_preds[_k] else ([], 0.0)))

    n_fail = sum(v["label"] == "FAILURE" for v in labels_all.values())
    n_succ = sum(natural_success(v) for v in labels_all.values())
    n_drops = sum(v["label"] == "FAILURE" and v["source"] == "injected:drop" for v in labels_all.values())

    md_lines.append(f"## Table B: Scripted Events ({n_fail + n_succ} scored: {n_fail} failures, {n_succ} natural successes; {n_drops} injected drops)\n")
    md_lines.append("| Monitor | All 0.25 s (Rec / FAR) | All 0.50 s (Rec / FAR) | All 1.00 s (Rec / FAR) | Drops 0.25 s | Drops 0.50 s | Drops 1.00 s | Ready@0.25s |")
    md_lines.append("|---|---|---|---|---|---|---|---:|")
    tex = [
        "% generated by unified.py",
        f"% oracle_events={oe_rec['run_id']}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Table B: Scripted events ({n_fail} failures, {n_succ} natural successes, 42 held faults separate; "
        f"plus recall on the {n_drops} injected transport drops; 95\\% Wilson intervals).}}",
        "\\label{tab:unified_b}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Monitor & All 0.25\\,s & All 0.50\\,s & All 1.00\\,s & Drops 0.25\\,s & Drops 0.50\\,s & Drops 1.00\\,s & Ready@0.25\\,s \\\\",
        "\\midrule",
    ]
    for display, subj, getter in specs:
        all_tex, all_md, drop_tex, drop_md, ready_025 = [], [], [], [], "--"
        for k in CUTOFFS:
            recs, lat_s = getter(k)
            if not recs:
                all_tex.append("--"); all_md.append("--"); drop_tex.append("--"); drop_md.append("--")
                continue
            scored = [r for r in recs if not held_fault(r)]
            fails = [r for r in scored if r["label"] == "FAILURE"]
            succs = [r for r in scored if natural_success(r)]
            drops = [r for r in fails if r["source"] == "injected:drop"]
            rec_v, rec_n, rec_ci = _rate_wilson(fails, lambda r: r["alarm"])
            far_v, far_n, far_ci = _rate_wilson(succs, lambda r: r["alarm"])
            dr_v, dr_n, dr_ci = _rate_wilson(drops, lambda r: r["alarm"])
            ready_s = k / CONTROL_HZ + lat_s
            if k == 5:
                ready_025 = f"{ready_s:.2f} s"
            all_tex.append(f"{_fmt_pct(rec_v)} / {_fmt_pct(far_v)}")
            all_md.append(f"{_fmt_pct_md(rec_v, rec_ci)} / {_fmt_pct_md(far_v, far_ci)}")
            drop_tex.append(_fmt_pct(dr_v, dr_ci))
            drop_md.append(_fmt_pct_md(dr_v, dr_ci))
            for grp, m_name, val, n, ci in (
                ("all", "failure_recall", rec_v, rec_n, rec_ci),
                ("all", "false_alarm_rate", far_v, far_n, far_ci),
                ("injected:drop", "failure_recall", dr_v, dr_n, dr_ci),
            ):
                if val is not None:
                    csv_rows.append({
                        "table": "table_b", "monitor": display, "subject": subj, "condition": "scripted",
                        "group": grp, "cutoff_steps": k, "metric": m_name, "value": f"{val:.6f}",
                        "ci_low": f"{ci[0]:.6f}", "ci_high": f"{ci[1]:.6f}", "n": n, "run_id": oe_rec["run_id"],
                    })
            csv_rows.append({
                "table": "table_b", "monitor": display, "subject": subj, "condition": "scripted",
                "group": "all", "cutoff_steps": k, "metric": "decision_ready_s", "value": f"{ready_s:.6f}",
                "ci_low": "", "ci_high": "", "n": len(scored), "run_id": oe_rec["run_id"],
            })
        ready_tex = ready_025.replace(" s", "\\,s")
        tex.append(f"{display} & {all_tex[0]} & {all_tex[1]} & {all_tex[2]} & {drop_tex[0]} & {drop_tex[1]} & {drop_tex[2]} & {ready_tex} \\\\")
        md_lines.append(f"| {display} | {all_md[0]} | {all_md[1]} | {all_md[2]} | {drop_md[0]} | {drop_md[1]} | {drop_md[2]} | {ready_025} |")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    md_lines.append("")
    return "\n".join(tex) + "\n"


def cmd_build(args):
    out_results = Path(args.out).resolve() / "results"
    out_results.mkdir(parents=True, exist_ok=True)
    csv_rows, md_lines = [], ["# Unified Monitor Results (Table A & Table B)\n"]
    tex_a = _build_table_a(args, csv_rows, md_lines)
    tex_b = _build_table_b(args, csv_rows, md_lines)

    cols = ["table", "monitor", "subject", "condition", "group", "cutoff_steps", "metric", "value", "ci_low", "ci_high", "n", "run_id"]
    with open(out_results / "unified.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)
    (out_results / "unified_table_a.tex").write_text(tex_a["primary"])
    (out_results / "unified_table_a_appendix.tex").write_text(tex_a["primary_crossfit"])
    (out_results / "unified_table_a_brush.tex").write_text(tex_a["brush"])
    if tex_b:
        (out_results / "unified_table_b.tex").write_text(tex_b)
    (out_results / "unified_summary.md").write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))
    print(f"wrote unified outputs -> {out_results}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    rv = sub.add_parser("run-vlms", help="run all 4 VLMs (5 configs x cutoffs) on a dataset via Ray GPU actors")
    rv.add_argument("--dataset", type=Path, required=True)
    rv.add_argument("--assets", type=Path, required=True)
    rv.add_argument("--out", type=Path, required=True)
    rv.add_argument("--cutoffs", type=int, nargs="+", default=list(CUTOFFS))
    rv.add_argument("--guardian-python", type=Path, default=None,
                    help="optional python executable for Guardian (transformers 4.x venv)")

    bd = sub.add_parser("build", help="join all monitors and emit Table A, Table B, CSV, and markdown summary")
    bd.add_argument("--oracle-rollouts", type=Path, required=True)
    bd.add_argument("--policy-monitor", type=Path, required=True)
    bd.add_argument("--vlm-dataset", type=Path, required=True)
    bd.add_argument("--vlm-rollouts", type=Path, required=True)
    bd.add_argument("--out", type=Path, required=True)
    bd.add_argument("--oracle-events", type=Path, default=None)
    bd.add_argument("--foundation-pose", type=Path, default=None)
    bd.add_argument("--vlm-events", type=Path, default=None)
    bd.add_argument("--events-data", type=Path, default=REPO / "data" / "events")

    args = ap.parse_args()
    if args.cmd == "run-vlms":
        return cmd_run_vlms(args)
    return cmd_build(args)


if __name__ == "__main__":
    main()

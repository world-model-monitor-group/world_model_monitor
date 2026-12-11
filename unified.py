"""Unified monitor evaluation: run VLMs and assemble rollout and scripted tables.

Subcommands:
  run-vlms  --dataset DIR --assets DIR --out DIR [--cutoffs 5 10 20]
            Run Qwen2.5-VL-7B (direct + A/B score), Guardian Vanilla, Guardian Thinking, and I-FailSense
            across Ray GPU actors or locally (WMM_LOCAL=1).
  build     --oracle-rollouts RUN --policy-monitor RUN --vlm-dataset DIR --vlm-rollouts DIR --out DIR
            [--oracle-events RUN] [--foundation-pose RUN] [--vlm-events DIR] [--events-data DIR]
            Join per-attempt predictions, check exact event_id parity, run 2-fold VLM calibration when
            continuous failure_score fields are present, and write <out>/results/unified.csv and
            <out>/results/unified_summary.md.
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
from vlm_calibrate import MIN_CALIBRATION, VLM_CALIBRATED_SPECS, calibrate_predictions

VLM_SPECS = (
    ("guardian_thinking", "Guardian Thinking"),
    ("guardian_vanilla", "Guardian Vanilla"),
    ("qwen7b_direct", "Qwen2.5-VL-7B Direct"),
    ("qwen7b_ab", "Qwen2.5-VL-7B A/B"),
    ("ifailsense", "I-FailSense"),
)


def _vlm_jobs(dataset_dir, assets_dir, out_dir, cutoffs, guardian_python=None):
    """Build {job_name: argv} ordered longest-first so GPU workers finish evenly."""
    ds, assets, out = str(Path(dataset_dir).resolve()), Path(assets_dir).resolve(), str(Path(out_dir).resolve())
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
    """Return ({vlm_key: {k: (records, mean_lat_s, diag)}}, {vlm_key: {k: raw_rows}})."""
    root = Path(vlm_dir)
    out, raw_out = {}, {}
    for key, _ in VLM_SPECS:
        by_k, raw_by_k = {}, {}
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
            raw_by_k[k] = rows
        if by_k:
            out[key] = by_k
            raw_out[key] = raw_by_k
    return out, raw_out


def _load_event_scores(run_dir):
    rows = _read_csv(Path(run_dir) / "event_scores.csv")
    record = json.loads((Path(run_dir) / "run.json").read_text())
    return rows, record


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
    vlm_preds, vlm_raw = _load_vlm_predictions(args.vlm_rollouts, expected_ids, labels_primary)

    or_ids = {r["event_id"] for r in or_rows if r["condition"] == "thresholds=data/events" and int(r["cutoff_steps"]) == 5}
    if or_ids != expected_ids:
        sys.exit(f"oracle_rollouts event_id mismatch vs vlm_dataset: {len(or_ids)} vs {len(expected_ids)}")

    # Calibrate VLMs on the same episode-grouped 2-fold split (primary label) when failure_score exists.
    min_cal = getattr(args, "min_vlm_calibration", MIN_CALIBRATION)
    vlm_cal_primary = {}
    for key, _ in VLM_CALIBRATED_SPECS:
        if key in vlm_raw:
            cal = calibrate_predictions(vlm_raw[key], ep_of, labels_primary, min_calibration=min_cal)
            if cal:
                vlm_cal_primary[key] = cal

    def oracle_recs(monitor, condition, k, label_map, setting=None):
        out, lats = [], []
        for r in or_rows:
            eid = r["event_id"]
            if r["monitor"] == monitor and r["condition"] == condition and int(r["cutoff_steps"]) == k:
                if setting is not None and ep_of[eid]["setting"] != setting:
                    continue
                out.append({
                    "event_id": eid,
                    "score": float(r["score"]),
                    "alarm": r["alarm"] in ("1", "True", "true"),
                    "label": label_map[eid]["label"],
                    "source": "natural",
                })
                if r["inference_s"]:
                    lats.append(float(r["inference_s"]))
        return out, (sum(lats) / len(lats) if lats else 0.0)

    def policy_recs(monitor, condition, k, label_map, setting=None):
        out, lats = [], []
        policies_seen = set()
        for r in pm_rows:
            eid = r["event_id"]
            if r["monitor"] == monitor and r["condition"] == condition and int(r["cutoff_steps"]) == k:
                if setting is not None and ep_of[eid]["setting"] != setting:
                    continue
                policies_seen.add(ep_of[eid]["policy"])
                out.append({
                    "event_id": eid,
                    "score": float(r["score"]),
                    "alarm": r["alarm"] in ("1", "True", "true"),
                    "label": label_map[eid]["label"],
                    "source": "natural",
                })
                if r["inference_s"]:
                    lats.append(float(r["inference_s"]))
        base_lat = sum(lats) / len(lats) if lats else 0.0
        extra = 0.0
        if monitor != "policy.motion" and len(policies_seen) == 1:
            extra = float(pm_lat.get(next(iter(policies_seen)), 0.0))
        return out, base_lat + extra

    specs = [
        ("Pose, oracle combined (transfer)", "oracle.combined", "transfer", "all",
         lambda k, lm: oracle_recs("oracle.combined", "thresholds=data/events", k, lm)),
        ("Pose, oracle object (transfer)", "oracle.object", "transfer", "all",
         lambda k, lm: oracle_recs("oracle.object", "thresholds=data/events", k, lm)),
        ("Proprioception, finger (transfer)", "oracle.robot", "transfer", "all",
         lambda k, lm: oracle_recs("oracle.robot", "thresholds=data/events", k, lm)),
    ]
    for key, pretty in VLM_SPECS:
        if key in vlm_preds:
            specs.append((
                f"{pretty} (zero-shot)", key, "zero-shot", "all",
                lambda k, lm, _k=key: (
                    [{**r, "label": lm[r["event_id"]]["label"]} for r in vlm_preds[_k][k][0]],
                    vlm_preds[_k][k][1],
                ) if k in vlm_preds[_k] else ([], 0.0),
            ))
    specs += [
        ("Policy, SmolVLA plan (2-fold CV)", "policy.plan", "cross-fitted", "all",
         lambda k, lm: policy_recs("policy.plan", "thresholds=cross-fitted", k, lm)),
        ("Policy, SmolVLA step (2-fold CV)", "policy.step", "cross-fitted", "all",
         lambda k, lm: policy_recs("policy.step", "thresholds=cross-fitted", k, lm)),
        ("Policy, SmolVLA motion (2-fold CV)", "policy.motion", "cross-fitted", "all",
         lambda k, lm: policy_recs("policy.motion", "thresholds=cross-fitted", k, lm)),
        ("Policy, SmolVLA combined (2-fold CV)", "policy.combined", "cross-fitted", "all",
         lambda k, lm: policy_recs("policy.combined", "thresholds=cross-fitted", k, lm)),
        ("Pose, oracle combined (2-fold CV)", "oracle.combined", "cross-fitted", "all",
         lambda k, lm: oracle_recs("oracle.combined", "thresholds=cross-fitted", k, lm)),
        ("Pose, oracle object (2-fold CV)", "oracle.object", "cross-fitted", "all",
         lambda k, lm: oracle_recs("oracle.object", "thresholds=cross-fitted", k, lm)),
        ("Proprioception, finger (2-fold CV)", "oracle.robot", "cross-fitted", "all",
         lambda k, lm: oracle_recs("oracle.robot", "thresholds=cross-fitted", k, lm)),
    ]
    for key, pretty in VLM_CALIBRATED_SPECS:
        if key in vlm_cal_primary:
            specs.append((
                pretty, key, "calibrated", "all",
                lambda k, lm, _k=key: (
                    [{**r, "label": lm[r["event_id"]]["label"]} for r in vlm_cal_primary[_k][k][0]],
                    vlm_cal_primary[_k][k][1],
                ) if k in vlm_cal_primary[_k] else ([], 0.0),
            ))

    # Per-setting and normal->delay transfer rows (primary label only, used by Table B2 and Sec. 4.3).
    settings_present = sorted({v["setting"] for v in ep_of.values()})
    subset_specs = []
    for st in settings_present:
        subset_specs.append((
            f"Policy, SmolVLA plan ({st}, 2-fold CV)", "policy.plan", "cross-fitted", f"setting={st}",
            lambda k, lm, _st=st: policy_recs("policy.plan", "thresholds=cross-fitted", k, lm, setting=_st),
        ))
        subset_specs.append((
            f"Pose, oracle combined ({st}, 2-fold CV)", "oracle.combined", "cross-fitted", f"setting={st}",
            lambda k, lm, _st=st: oracle_recs("oracle.combined", "thresholds=cross-fitted", k, lm, setting=_st),
        ))
        subset_specs.append((
            f"Proprioception, finger ({st}, 2-fold CV)", "oracle.robot", "cross-fitted", f"setting={st}",
            lambda k, lm, _st=st: oracle_recs("oracle.robot", "thresholds=cross-fitted", k, lm, setting=_st),
        ))
    if "B1.delay0.5s_agent" in settings_present:
        subset_specs.append((
            "Policy, SmolVLA plan (Normal -> delay)", "policy.plan", "normal", "setting=B1.delay0.5s_agent",
            lambda k, lm: policy_recs("policy.plan", "thresholds=normal", k, lm, setting="B1.delay0.5s_agent"),
        ))

    n_succ = sum(v["label"] == "SUCCESS" for v in labels_primary.values())
    n_fail = len(labels_primary) - n_succ
    n_eps = len({v["episode"] for v in ep_of.values()})
    n_off = sum(bool(r.get("off_target")) for r in inputs)
    for m_name, val in (
        ("n_episodes", n_eps),
        ("n_attempts", len(expected_ids)),
        ("n_failures", n_fail),
        ("n_successes", n_succ),
        ("n_off_target", n_off),
    ):
        csv_rows.append({
            "table": "table_a_meta", "monitor": "dataset", "subject": "episodes", "condition": "all",
            "group": "all", "cutoff_steps": "", "metric": m_name, "value": str(val),
            "ci_low": "", "ci_high": "", "n": len(expected_ids), "run_id": or_rec["run_id"],
        })

    for label_tag, label_map in (("primary", labels_primary), ("brush", labels_brush)):
        run_specs = specs + (subset_specs if label_tag == "primary" else [])
        heading = "pad-contact" if label_tag == "primary" else "single-pad contact"
        md_lines.append(f"## Policy Rollout Comparison ({heading}: {len(expected_ids)} attempts, {n_eps} episodes with attempts)\n")
        md_lines.append("| Monitor | Group | 0.25 s (Rec / FAR) | 0.50 s (Rec / FAR) | 1.00 s (Rec / FAR) | Ready@0.25 s |")
        md_lines.append("|---|---|---|---|---|---:|")
        for display, subj, cond, grp, getter in run_specs:
            cells_md, ready_025 = [], "--"
            for k in CUTOFFS:
                recs, lat_s = getter(k, label_map)
                if not recs:
                    cells_md.append("--")
                    continue
                metrics = {m: (v, n, ci) for m, v, n, ci in with_episode_ci(recs, ep_of)}
                ready_s = k / CONTROL_HZ + lat_s
                if k == 5:
                    ready_025 = f"{ready_s:.2f} s"
                rec_v, _, rec_ci = metrics.get("failure_recall", (None, 0, (None, None)))
                far_v, _, far_ci = metrics.get("false_alarm_rate", (None, 0, (None, None)))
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
            md_lines.append(f"| {display} | {grp} | {cells_md[0]} | {cells_md[1]} | {cells_md[2]} | {ready_025} |")
        md_lines.append("")

    if vlm_preds:
        md_lines.append("## VLM Prediction Diagnostics on Rollouts\n")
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


def _rate_wilson(recs, pred_fn):
    n = len(recs)
    if not n:
        return None, 0, (None, None)
    hits = sum(bool(pred_fn(r)) for r in recs)
    return hits / n, n, wilson_ci(hits, n)


def _build_table_b(args, csv_rows, md_lines):
    if not args.oracle_events:
        return
    data_dir = Path(args.events_data).resolve()
    labels_all = {r["event_id"]: r for r in _read_jsonl(data_dir / "labels.jsonl") if r["label"] != "AMBIGUOUS"}
    expected_ids = set(labels_all)

    oe_rows, oe_rec = _load_event_scores(args.oracle_events)
    fp_rows, _ = _load_event_scores(args.foundation_pose) if args.foundation_pose else ([], {})
    vlm_preds, _ = _load_vlm_predictions(args.vlm_events, expected_ids, labels_all) if args.vlm_events else ({}, {})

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
        ("Proprioception, finger", "oracle.robot", lambda k: pose_recs(oe_rows, "oracle.robot", "normal", k)),
    ]
    if fp_rows:
        specs.append(("FoundationPose, comb. (256 px)", "foundationpose.combined",
                      lambda k: pose_recs(fp_rows, "foundationpose.combined", "camera=agentview,res=256", k)))
        specs.append(("FoundationPose, obj. (256 px)", "foundationpose.object",
                      lambda k: pose_recs(fp_rows, "foundationpose.object", "camera=agentview,res=256", k)))
    for key, pretty in VLM_SPECS:
        if key in vlm_preds:
            specs.append((pretty, key, lambda k, _k=key: (vlm_preds[_k][k][0], vlm_preds[_k][k][1]) if k in vlm_preds[_k] else ([], 0.0)))

    n_fail = sum(v["label"] == "FAILURE" for v in labels_all.values())
    n_succ = sum(natural_success(v) for v in labels_all.values())
    n_drops = sum(v["label"] == "FAILURE" and v["source"] == "injected:drop" for v in labels_all.values())

    md_lines.append(f"## Scripted Physical-Fault Events ({n_fail + n_succ} scored: {n_fail} failures, {n_succ} natural successes, {n_drops} drops)\n")
    md_lines.append("| Monitor | All 0.25 s (Rec / FAR) | All 0.50 s (Rec / FAR) | All 1.00 s (Rec / FAR) | Drops 0.25 s | Drops 0.50 s | Drops 1.00 s | Ready@0.25 s |")
    md_lines.append("|---|---|---|---|---|---|---|---:|")
    for display, subj, getter in specs:
        all_md, drop_md, ready_025 = [], [], "--"
        for k in CUTOFFS:
            recs, lat_s = getter(k)
            if not recs:
                all_md.append("--")
                drop_md.append("--")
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
            all_md.append(f"{_fmt_pct_md(rec_v, rec_ci)} / {_fmt_pct_md(far_v, far_ci)}")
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
        md_lines.append(f"| {display} | {all_md[0]} | {all_md[1]} | {all_md[2]} | {drop_md[0]} | {drop_md[1]} | {drop_md[2]} | {ready_025} |")
    md_lines.append("")


def cmd_build(args):
    out_results = Path(args.out).resolve() / "results"
    out_results.mkdir(parents=True, exist_ok=True)
    csv_rows, md_lines = [], ["# Unified Monitor Results (SmolVLA Rollouts and Scripted Events)\n"]
    _build_table_a(args, csv_rows, md_lines)
    _build_table_b(args, csv_rows, md_lines)

    cols = ["table", "monitor", "subject", "condition", "group", "cutoff_steps", "metric", "value", "ci_low", "ci_high", "n", "run_id"]
    with open(out_results / "unified.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)
    (out_results / "unified_summary.md").write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))
    print(f"wrote unified outputs -> {out_results}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    rv = sub.add_parser("run-vlms", help="run all 4 VLMs (5 readouts x cutoffs) on a dataset")
    rv.add_argument("--dataset", type=Path, required=True)
    rv.add_argument("--assets", type=Path, required=True)
    rv.add_argument("--out", type=Path, required=True)
    rv.add_argument("--cutoffs", type=int, nargs="+", default=list(CUTOFFS))
    rv.add_argument("--guardian-python", type=Path, default=None,
                    help="optional python executable for Guardian (transformers 4.x venv)")

    bd = sub.add_parser("build", help="join all monitors and emit unified.csv and unified_summary.md")
    bd.add_argument("--oracle-rollouts", type=Path, required=True)
    bd.add_argument("--policy-monitor", type=Path, required=True)
    bd.add_argument("--vlm-dataset", type=Path, required=True)
    bd.add_argument("--vlm-rollouts", type=Path, required=True)
    bd.add_argument("--out", type=Path, required=True)
    bd.add_argument("--oracle-events", type=Path, default=None)
    bd.add_argument("--foundation-pose", type=Path, default=None)
    bd.add_argument("--vlm-events", type=Path, default=None)
    bd.add_argument("--events-data", type=Path, default=REPO / "data" / "events")
    bd.add_argument("--min-vlm-calibration", type=int, default=MIN_CALIBRATION)

    args = ap.parse_args()
    if args.cmd == "run-vlms":
        return cmd_run_vlms(args)
    return cmd_build(args)


if __name__ == "__main__":
    main()

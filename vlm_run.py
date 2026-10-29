"""
vlm_run.py  (Milestones 3 + 6)

Runs VLMMonitor over a frozen dataset and logs one prediction per event.  It reads model inputs from
inputs.jsonl and joins labels.jsonl only after inference; combined dataset.jsonl is a legacy fallback.
Ground truth is copied into the log for convenience but is never shown to the model.
Resumable: event_ids already present in the output file are skipped.

    python vlm_run.py --dataset_dir $WORK/events_v1 --variant A --out_dir $WORK/monitor_runs
    python vlm_run.py --dataset_dir $WORK/events_v1 --variant B --out_dir $WORK/monitor_runs
Output: <out_dir>/<run_name>/predictions.jsonl and run_config.json
        run_name defaults to <model-short>_<variant>_<cameras>                     (prompt v1, old baseline)
                          <model-short>_pv2_<variant>_<cameras>[_temporal|_t05]  (prompt v2)
                          <model-short>_pv2_<variant>_<cameras>_facts_t20        (structured facts)
                          (+ _float16 when --dtype float16)
"""

import argparse
import json
import os
import platform

from vlm_inputs import CROP_MODES, crop_recipe
from vlm_dataset import load_monitor_dataset
from vlm_core import (DEFAULT_FRAMES, LABELS, MONITOR_MODES, PROMPT_VERSIONS, READOUTS,
                         RUNTIME_TEXT_OPTIONS, SCORE_AB_PREFIX, SCORE_AB_TEXT, SCORE_CHOICES, SCORE_PREFIX,
                         TEMPORAL_FRAMES, VLMMonitor, build_prompt, frames_for_cutoff, resolve_runtime_text,
                         system_prompt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--variant", choices=["A", "B"], required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--cameras", default="agentview", help="comma list: agentview | agentview,wrist")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--run_name", default=None)
    p.add_argument("--limit", type=int, default=0, help=">0: only first N events (debugging)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--prompt_version", default="v2", choices=PROMPT_VERSIONS)
    p.add_argument("--monitor_mode", default="direct", choices=MONITOR_MODES,
                   help="direct asks for a verdict; facts extracts visible facts and applies a fixed rule")
    p.add_argument("--readout", default="generate", choices=READOUTS,
                   help="generate JSON text, or score fixed answer choices without generation")
    p.add_argument("--score_choices", default="labels", choices=SCORE_CHOICES,
                   help="labels scores SUCCESS/MISMATCH/UNCERTAIN; ab fairly scores one-token A/B choices")
    p.add_argument("--temporal", action="store_true",
                   help="give the monitor before, +5, +10 and +post_steps(20) frames instead of before/after (v2 only)")
    p.add_argument("--cutoff_steps", type=int, default=0,
                   help=">0: early check using only before and the frame at this many control steps (use 5, 10, 20)")
    p.add_argument("--runtime_text", default="auto", choices=RUNTIME_TEXT_OPTIONS,
                   help="auto preserves old behavior (on for any cutoff); on/off explicitly controls runtime wording")
    p.add_argument("--image_upscale", type=int, default=1,
                   help="integer PIL bicubic upscale applied before the model processor (1 preserves old behavior)")
    p.add_argument("--crop_mode", default="none", choices=CROP_MODES,
                   help="outcome-blind input crop; fixed_manipulation crops agentview and keeps wrist whole")
    p.add_argument("--exploratory", action="store_true",
                   help="mark a post-hoc/exploratory run in run_config.json")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"],
                   help="float16 only for GPUs without bfloat16 support (e.g. V100); reported as a separate run")
    args = p.parse_args()

    cameras = tuple(args.cameras.split(","))
    if not cameras or any(c not in ("agentview", "wrist") for c in cameras):
        p.error("--cameras must be agentview, wrist, or agentview,wrist")
    if args.temporal and args.prompt_version == "v1":
        p.error("--temporal requires --prompt_version v2")
    if args.cutoff_steps and args.temporal:
        p.error("--cutoff_steps and --temporal are mutually exclusive")
    if args.cutoff_steps and args.prompt_version == "v1":
        p.error("--cutoff_steps requires --prompt_version v2")
    if args.monitor_mode == "facts" and args.prompt_version != "v2":
        p.error("--monitor_mode facts requires --prompt_version v2")
    if args.readout == "score" and args.monitor_mode != "direct":
        p.error("--readout score requires --monitor_mode direct")
    if args.score_choices == "ab" and args.readout != "score":
        p.error("--score_choices ab requires --readout score")
    if args.score_choices == "ab" and args.prompt_version != "v2":
        p.error("--score_choices ab requires --prompt_version v2")
    if args.runtime_text == "on" and args.prompt_version != "v2":
        p.error("--runtime_text on requires --prompt_version v2")
    if args.image_upscale < 1:
        p.error("--image_upscale must be a positive integer")
    runtime_check = resolve_runtime_text(args.runtime_text, args.cutoff_steps, args.monitor_mode)
    ver_tag = "" if args.prompt_version == "v1" else f"p{args.prompt_version}_"
    mode_tag = "" if args.monitor_mode == "direct" else f"_{args.monitor_mode}"
    readout_tag = "" if args.readout == "generate" else f"_{args.readout}"
    choices_tag = "_ab" if args.score_choices == "ab" else ""
    frame_tag = (f"_t{args.cutoff_steps:02d}" if args.cutoff_steps else
                 ("_temporal" if args.temporal else ""))
    runtime_tag = "" if args.runtime_text == "auto" else f"_rt-{args.runtime_text}"
    upscale_tag = "" if args.image_upscale == 1 else f"_x{args.image_upscale}"
    crop_tag = "" if args.crop_mode == "none" else "_crop"
    run_name = args.run_name or (f"{args.model.split('/')[-1]}_{ver_tag}{args.variant}_{'+'.join(cameras)}"
                                 + mode_tag + readout_tag + frame_tag + runtime_tag + upscale_tag
                                 + choices_tag + crop_tag
                                 + ("" if args.dtype == "bfloat16" else f"_{args.dtype}"))
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    ds_path, events, labels, dataset_sha256 = load_monitor_dataset(args.dataset_dir, args.limit)

    def event_frames(event):
        if args.cutoff_steps:
            return frames_for_cutoff(event, args.cutoff_steps)
        return TEMPORAL_FRAMES if args.temporal else DEFAULT_FRAMES

    # Validate all requested images before loading a multi-GB model.
    frames = event_frames(events[0])
    for ev in events:
        current_frames = event_frames(ev)
        for cam in cameras:
            for frame in current_frames:
                key = f"{frame}_{cam}"
                if key not in ev["images"] or not os.path.isfile(os.path.join(args.dataset_dir, ev["images"][key])):
                    raise SystemExit(f"{ev['event_id']}: missing requested image {key}")

    cfg = {"dataset": os.path.abspath(ds_path),
           "dataset_sha256": dataset_sha256,
           "variant": args.variant, "prompt_version": args.prompt_version,
           "monitor_mode": args.monitor_mode, "cutoff_steps": args.cutoff_steps or None,
           "runtime_text": args.runtime_text, "runtime_check": runtime_check,
           "frames": list(frames),
           "model": args.model, "cameras": list(cameras),
           "max_new_tokens": args.max_new_tokens, "dtype": args.dtype,
           "readout": args.readout, "score_choices": args.score_choices,
           "image_upscale": args.image_upscale,
           "crop_mode": args.crop_mode, "crop_recipe": crop_recipe(args.crop_mode, cameras),
           "decoding": "greedy" if args.readout == "generate" else "teacher_forced_label_sequence_score",
           "score_prefix": ((SCORE_AB_PREFIX if args.score_choices == "ab" else SCORE_PREFIX)
                            if args.readout == "score" else None),
           "score_labels": (list(SCORE_AB_TEXT.values()) if args.score_choices == "ab" else list(LABELS))
                           if args.readout == "score" else None,
           "score_choice_map": ({choice: label for label, choice in SCORE_AB_TEXT.items()}
                                if args.readout == "score" and args.score_choices == "ab" else None),
           "ground_truth_exposed_to_model": False,
           "exploratory": args.exploratory,
           "system_prompt": system_prompt(args.prompt_version, args.monitor_mode),
           "example_prompt": build_prompt(events[0], args.variant, args.prompt_version, args.monitor_mode,
                                          args.cutoff_steps or (events[0]["end_timestep"] -
                                                                events[0]["start_timestep"]),
                                          runtime_check=runtime_check, score_choices=args.score_choices),
           "limit": args.limit}
    cfg_path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(cfg_path):
        # resuming: every setting that affects predictions must match, or experiments would be mixed
        # runs made before these options existed were bfloat16 / prompt v1 / before+after
        old = {"dtype": "bfloat16", "prompt_version": "v1", "monitor_mode": "direct",
               "cutoff_steps": None, "runtime_check": False, "frames": list(DEFAULT_FRAMES),
               "runtime_text": "auto", "readout": "generate", "image_upscale": 1,
               "crop_mode": "none", "crop_recipe": crop_recipe("none", cameras),
               "score_choices": "labels", "decoding": "greedy", "score_prefix": None,
               "score_labels": None, "score_choice_map": None, "exploratory": False,
               **json.load(open(cfg_path))}
        diff = {k: (old.get(k), v) for k, v in cfg.items() if k not in ("dataset", "limit") and old.get(k) != v}
        if diff:
            raise SystemExit(f"{run_dir} was produced with different settings {diff}; use a new --run_name.")
    json.dump({**cfg, "host": platform.node()}, open(cfg_path, "w"), indent=2)

    pred_path = os.path.join(run_dir, "predictions.jsonl")
    done = set()
    if os.path.exists(pred_path):
        done = {json.loads(l)["event_id"] for l in open(pred_path)}
    todo = [e for e in events if e["event_id"] not in done]
    print(f"{run_name}: {len(events)} events, {len(done)} already done, {len(todo)} to run")
    if not todo:
        return

    monitor = VLMMonitor(args.model, dtype=args.dtype, max_new_tokens=args.max_new_tokens)
    with open(pred_path, "a") as f:
        for i, ev in enumerate(todo):
            frames = event_frames(ev)
            out = monitor.classify(ev, variant=args.variant, cameras=cameras, image_root=args.dataset_dir,
                                   frames=frames, prompt_version=args.prompt_version,
                                   monitor_mode=args.monitor_mode, runtime_check=runtime_check,
                                   runtime_text=args.runtime_text, image_upscale=args.image_upscale,
                                   readout=args.readout, score_choices=args.score_choices,
                                   crop_mode=args.crop_mode)
            truth = labels[ev["event_id"]]
            rec = {"event_id": ev["event_id"], "event_type": ev["event_type"],
                   "source": truth.get("source", ""), "gt_label": truth["label"], **out}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(todo)}] {ev['event_id']} gt={truth['label']} pred={out['classification']} "
                  f"conf={out['confidence']:.2f} parse_ok={out['parse_ok']} "
                  f"gen={out['generation_latency_ms']:.0f}ms total={out['total_latency_ms']:.0f}ms")


if __name__ == "__main__":
    main()

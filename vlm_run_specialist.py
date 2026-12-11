"""Run a public failure-detection VLM on the frozen LIBERO event dataset.

Supported specialists:
  guardian-vanilla   fast Guardian execution verifier
  guardian-thinking  Guardian execution verifier with a reasoning trace
  ifailsense          I-FailSense Calvin-2p classifier/voting model

Each cutoff is a separate offline query.  No frame after the requested cutoff is read.
"""

import argparse
import json
import os
import platform
import sys

from vlm_dataset import load_monitor_dataset
from vlm_inputs import CROP_MODES, crop_recipe
from vlm_specialists import (AHA_FRAMES, GUARDIAN_MODELS, GuardianMonitor,
                                 IFailSenseMonitor, guardian_prompt, ifailsense_prompt)
from vlm_core import frames_for_cutoff


MODEL_REVISIONS = {
    "guardian-vanilla": "5246b6576f936b0802bbb0ece3e3363e15494518",
    "guardian-thinking": "ebad73bb2171d98be883bed614bde01f9386a8a9",
    "ifailsense": "94d02cc3b8e54ed88d2ae4575f27f1722bf21db7",
}
CODE_REVISIONS = {
    "guardian-vanilla": "Guardian-FailCot@a3d3fa36480f5be9fe085cc4ab7f679e82fa4033",
    "guardian-thinking": "Guardian-FailCot@a3d3fa36480f5be9fe085cc4ab7f679e82fa4033",
    "ifailsense": "I-FailSense@0c71f564cece59816733a8d9ac58ee62b264bf8c",
}


def _read_events(dataset_dir, limit):
    return load_monitor_dataset(dataset_dir, limit)


def _required_frames(specialist, event, cutoff_steps):
    if specialist == "ifailsense":
        # Also verifies that the requested cutoff is inside this event's labelled window.
        frames_for_cutoff(event, cutoff_steps)
        count = {5: 2, 10: 3, 20: 4}[cutoff_steps]
        return AHA_FRAMES[:count]
    return frames_for_cutoff(event, cutoff_steps)


def _validate_images(specialist, events, dataset_dir, cutoff_steps, cameras):
    for event in events:
        for camera in cameras:
            for frame in _required_frames(specialist, event, cutoff_steps):
                key = f"{frame}_{camera}"
                path = os.path.join(dataset_dir, event.get("images", {}).get(key, ""))
                if key not in event.get("images", {}) or not os.path.isfile(path):
                    raise SystemExit(f"{event['event_id']}: missing requested image {key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--specialist", required=True,
                        choices=("guardian-vanilla", "guardian-thinking", "ifailsense"))
    parser.add_argument("--cutoff_steps", required=True, type=int, choices=(5, 10, 20))
    parser.add_argument("--cameras", default="agentview,wrist")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--run_name")
    parser.add_argument("--model_path",
                        help="local model/adapter path; defaults to the public Hugging Face model ID")
    parser.add_argument("--guardian_repo", help="pinned Guardian-FailCot checkout (added to sys.path for LoRA remote code)")
    parser.add_argument("--ifailsense_repo", help="pinned I-FailSense checkout (required for I-FailSense)")
    parser.add_argument("--ifailsense_checkpoint", help="2-PoV FS-block .pt file (required for I-FailSense)")
    parser.add_argument("--ifailsense_base_cache", help="isolated HF cache dir for pinned PaliGemma2 base model")
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="Guardian only; 1024 is the paper repository default")
    parser.add_argument("--crop_mode", default="none", choices=CROP_MODES,
                        help="outcome-blind fixed input crop (Guardian only)")
    parser.add_argument("--exploratory", action="store_true",
                        help="mark a post-hoc experiment in run_config.json")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cameras = tuple(part.strip() for part in args.cameras.split(",") if part.strip())
    if not cameras or any(camera not in ("agentview", "wrist") for camera in cameras):
        parser.error("--cameras must contain agentview and/or wrist")
    if args.specialist == "ifailsense" and cameras != ("agentview", "wrist"):
        parser.error("I-FailSense Calvin-2p requires --cameras agentview,wrist in that order")
    if args.specialist == "ifailsense" and not (args.ifailsense_repo and args.ifailsense_checkpoint):
        parser.error("I-FailSense requires --ifailsense_repo and --ifailsense_checkpoint")
    if args.specialist == "ifailsense" and args.crop_mode != "none":
        parser.error("I-FailSense uses its paper-native grid and does not support --crop_mode")

    dataset_path, events, labels, dataset_sha256 = _read_events(args.dataset_dir, args.limit)
    _validate_images(args.specialist, events, args.dataset_dir, args.cutoff_steps, cameras)

    canonical_model = (GUARDIAN_MODELS[args.specialist] if args.specialist in GUARDIAN_MODELS
                       else "ACIDE/FailSense-Calvin-2p-3b")
    model_path = args.model_path or canonical_model
    short_name = args.specialist.replace("-", "_")
    run_name = args.run_name or f"{short_name}_aw_t{args.cutoff_steps:02d}"
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    thinking = args.specialist == "guardian-thinking"
    example_prompt = (guardian_prompt(events[0], thinking) if args.specialist.startswith("guardian")
                      else ifailsense_prompt(events[0]))
    if args.specialist.startswith("guardian"):
        input_recipe = "guardian_two_image_execution; each timestamp is a horizontal camera composite"
        if args.crop_mode != "none":
            input_recipe += f"; crop_mode={args.crop_mode}"
    else:
        input_recipe = "aha_calvin_2p_825x495_grid; future cells blank at early cutoffs"
    config = {
        "dataset": os.path.abspath(dataset_path),
        "dataset_sha256": dataset_sha256,
        "specialist": args.specialist,
        "model": canonical_model,
        "model_path": os.path.abspath(model_path) if os.path.exists(model_path) else model_path,
        "model_revision": MODEL_REVISIONS[args.specialist],
        "reference_code_revision": CODE_REVISIONS[args.specialist],
        "variant": "paper_native",
        "prompt_version": f"{args.specialist}_official",
        "monitor_mode": "direct",
        "runtime_check": False,
        "runtime_text": "paper_native",
        "cutoff_steps": args.cutoff_steps,
        "frames": list(_required_frames(args.specialist, events[0], args.cutoff_steps)),
        "cameras": list(cameras),
        "dtype": "bfloat16" if args.specialist.startswith("guardian") else "float32",
        "readout": "generate" if args.specialist.startswith("guardian") else "classifier_and_vlm_vote",
        "score_choices": None,
        "image_upscale": 1,
        "crop_mode": args.crop_mode,
        "crop_recipe": crop_recipe(args.crop_mode, cameras),
        "input_recipe": input_recipe,
        "decoding": "greedy" if args.specialist.startswith("guardian") else "paper_voting_rule",
        "max_new_tokens": args.max_new_tokens if args.specialist.startswith("guardian") else None,
        "example_prompt": example_prompt,
        "ground_truth_exposed_to_model": False,
        "exploratory": args.exploratory,
        "limit": args.limit,
    }
    if args.specialist == "ifailsense":
        config.update(
            ifailsense_repo=os.path.abspath(args.ifailsense_repo),
            ifailsense_checkpoint=os.path.abspath(args.ifailsense_checkpoint),
            base_model="google/paligemma2-3b-mix-224",
            base_model_revision="8e40ab4cc5df93dfb7fd2fff754bcdff8b62ee78",
            training_domain="CALVIN AHA 2-PoV; LIBERO is out-of-domain transfer",
        )

    config_path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(config_path):
        with open(config_path) as stream:
            old = {"crop_mode": "none", "crop_recipe": crop_recipe("none", cameras),
                   "exploratory": False, **json.load(stream)}
        differences = {key: (old.get(key), value) for key, value in config.items()
                       if key not in ("dataset", "limit") and old.get(key) != value}
        if differences:
            raise SystemExit(f"{run_dir} has different settings {differences}; use a new --run_name")
    with open(config_path, "w") as stream:
        json.dump({**config, "host": platform.node()}, stream, indent=2)

    prediction_path = os.path.join(run_dir, "predictions.jsonl")
    completed = set()
    if os.path.exists(prediction_path):
        with open(prediction_path) as stream:
            completed = {json.loads(line)["event_id"] for line in stream if line.strip()}
    todo = [event for event in events if event["event_id"] not in completed]
    print(f"{run_name}: {len(events)} events, {len(completed)} already done, {len(todo)} to run")
    if not todo:
        return

    if args.specialist.startswith("guardian"):
        if args.guardian_repo:
            sys.path.insert(0, os.path.abspath(args.guardian_repo))
        monitor = GuardianMonitor(model_path, thinking=thinking, max_new_tokens=args.max_new_tokens)
    else:
        if args.ifailsense_base_cache:
            os.environ["HF_HUB_CACHE"] = os.path.abspath(args.ifailsense_base_cache)
            os.environ["HF_HUB_OFFLINE"] = "1"
        monitor = IFailSenseMonitor(model_path, args.ifailsense_checkpoint, args.ifailsense_repo)

    with open(prediction_path, "a") as stream:
        for index, event in enumerate(todo, 1):
            output = monitor.classify(event, args.dataset_dir, args.cutoff_steps, cameras,
                                      crop_mode=args.crop_mode)
            truth = labels[event["event_id"]]
            record = {
                "event_id": event["event_id"],
                "event_type": event["event_type"],
                "source": truth.get("source", ""),
                "gt_label": truth["label"],
                **output,
            }
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(f"[{index}/{len(todo)}] {event['event_id']} gt={truth['label']} "
                  f"pred={output['classification']} parse_ok={output['parse_ok']} "
                  f"inference={output['inference_latency_ms']:.0f}ms "
                  f"total={output['total_latency_ms']:.0f}ms", flush=True)


if __name__ == "__main__":
    main()


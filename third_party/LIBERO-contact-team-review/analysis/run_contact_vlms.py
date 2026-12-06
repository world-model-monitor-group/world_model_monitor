"""Run one frozen VLM against all eligible contact queries. Inference reads queries and RGB images."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter
import uuid

from PIL import Image

from setup_contact_models import IFS_CHECKPOINT, SPECS


CAMERAS = ("agentview", "wrist")
PHASES = ("close command", "midway between close and lift", "first lift command", "latest observation")
CUTOFFS = (0, 5, 10, 20)
QUESTION = ("Using the camera evidence, decide whether either finger pad of the gripper touched the "
            "{target} at any time from the close command through the first lift command. "
            "Brief contact counts, including contact with an object that stays on the table. "
            "Later images can help interpret the earlier attempt. Contact first made after lift starts is too late.")
GUARDIAN_LAYOUT = ("There are two images. In each image, the left column is the main camera and the right "
                   "column is the wrist camera. Image 1 rows (top to bottom): close command, middle of closing. "
                   "Image 2 rows: first lift command, latest observable frame. ")
IFS_LAYOUT = ("Rows are main and wrist cameras. Columns 1 to 4 are close, middle of closing, first lift command, "
              "and latest observation. ")
GUARDIAN_BUDGET = 1024


def subject(q):
    target = q["target"]
    stem, _, suffix = target.rpartition("_")
    return (stem if suffix.isdigit() and stem else target).replace("_", " ")


def read_queries(root):
    queries = {}
    for line in (root / "queries.jsonl").read_text().splitlines():
        q = json.loads(line)
        key = (q["event_id"], q["cutoff_steps"])
        j, lift, current = (q[name] for name in ("close_step", "lift_step", "observation_step"))
        expected = [j, (j + lift) // 2, lift, current]
        if (key in queries or key[1] not in CUTOFFS or j < 0 or lift < j or current != lift + key[1]
                or expected != q["frame_steps"] or expected != [f["step"] for f in q["frames"]]):
            raise ValueError(f"Invalid or duplicate contact query: {key}")
        for frame in q["frames"]:
            for cam in CAMERAS:
                path = root / frame[cam]
                if not path.is_file() or not path.resolve().is_relative_to(root):
                    raise ValueError(f"Missing or external query image: {path}")
        queries[key] = q
    if not queries:
        raise ValueError("No eligible contact queries were exported")
    return queries


def guardian_image(root, frames):
    """Two time rows, two simultaneous camera columns, original RGB resolution per tile."""
    with ExitStack() as stack:
        tiles = []
        for f in frames:
            for cam in CAMERAS:
                with Image.open(root / f[cam]) as im:
                    tiles.append(stack.enter_context(im.convert("RGB")))
        w, h = tiles[0].size
        if any(im.size != (w, h) for im in tiles):
            raise ValueError("Expected equal main and wrist camera dimensions")
        sheet = Image.new("RGB", (2*w, 2*h))
        for i, im in enumerate(tiles):
            sheet.paste(im, (i % 2 * w, i // 2 * h))
        return sheet


def classify(monitor, name, root, q):
    """Build only the sampled frames explicitly listed in this outcome-blind query."""
    target = subject(q)
    with ExitStack() as opened:
        start = perf_counter()
        if name == "qwen7b":
            content, images = [], []
            for tag, frame in zip(PHASES, q["frames"]):
                for cam in CAMERAS:
                    with Image.open(root / frame[cam]) as im:
                        images.append(opened.enter_context(im.convert("RGB")))
                    content.extend([{"type": "text", "text": f"{tag}, step {frame['step']}, {cam} camera:"},
                                    {"type": "image"}])
            text = (f"Task context: {q['task_instruction']}. " + QUESTION.format(target=target)
                    + ' Choose A for touched, B for no contact. Respond as {"choice": "A"} or {"choice": "B"}.')
            content.append({"type": "text", "text": text})
            prompt = text
            chat = monitor.processor.apply_chat_template([{"role": "user", "content": content}],
                                                        add_generation_prompt=True)
            result, _, inference_ms = monitor._score_readout(chat, images, start, score_choices="ab")
        elif name.startswith("guardian"):
            import vlm_specialists as specs
            event = {"task_instruction": q["task_instruction"],
                     "attempted_action": f"make contact with the {target} with either finger pad during closing"}
            guide = GUARDIAN_LAYOUT + QUESTION.format(target=target) + " "
            native = specs.guardian_prompt(event, thinking=monitor.thinking)
            # Use the checkpoint's native tagged answer instructions and image tokens.
            image_prefix = "First pair of time rows: <image>\nSecond pair of time rows: <image>\n"
            prompt = image_prefix + guide + native.removeprefix(specs.GUARDIAN_IMAGE_PROMPT)
            first = opened.enter_context(guardian_image(root, q["frames"][:2]))
            second = opened.enter_context(guardian_image(root, q["frames"][2:]))
            pixels, tile_counts = monitor._prepare_images([first, second])
            monitor.torch.cuda.synchronize()
            infer_t0 = perf_counter()
            with monitor.torch.inference_mode():
                raw = monitor.model.chat(tokenizer=monitor.tokenizer, pixel_values=pixels, question=prompt,
                                         generation_config={"num_beams": 1, "max_new_tokens": GUARDIAN_BUDGET,
                                                            "do_sample": False},
                                         num_patches_list=tile_counts, verbose=False)
            monitor.torch.cuda.synchronize()
            inference_ms = (perf_counter() - infer_t0) * 1000
            result = specs.parse_guardian_output(raw)
            result["raw_output"] = raw
            if not monitor.thinking and not result["parse_ok"] and len(raw) > 1000:
                raise RuntimeError("Guardian Vanilla produced long unparseable output. Check the pinned LoRA model code.")
        else:
            import vlm_specialists as specs
            # Use the upstream four-column grid. Its '20' selects all four supplied frames;
            # the real query cutoff remains q['cutoff_steps'] in the reported row.
            event = {"attempted_action": IFS_LAYOUT + f"touch the {target} with either gripper finger pad during "
                     "closing, at or before column 3; a brief touch counts",
                     "images": {f"{tag}_{cam}": frame[cam] for tag, frame in zip(specs.AHA_FRAMES, q["frames"])
                                for cam in CAMERAS}}
            prompt = specs.ifailsense_prompt(event)
            native = monitor.classify(event, str(root), cutoff_steps=20, cameras=CAMERAS)
            keys = ("classification", "confidence", "confidence_source", "parse_ok", "p_success", "p_mismatch",
                    "failure_score", "raw_output")
            result = {k: native[k] for k in keys}
            inference_ms = native["inference_latency_ms"]
        total = (perf_counter() - start) * 1000
    return dict(result, prompt=prompt, inference_latency_ms=round(inference_ms, 3), total_latency_ms=round(total, 3),
                decision_ready_s=round(q["cutoff_steps"] / 20 + total / 1000, 6))


def load_model(name, assets):
    if name == "qwen7b":
        from vlm_core import VLMMonitor
        return VLMMonitor(str(assets / name), device="cuda")
    if name.startswith("guardian"):
        # Guardian's remote modeling file uses absolute imports into its pinned training tree.
        sys.path.insert(0, str(assets / "Guardian-FailCot"))
        from vlm_specialists import GuardianMonitor
        return GuardianMonitor(str(assets / name), thinking=name == "guardian-thinking",
                               max_new_tokens=GUARDIAN_BUDGET)
    # The released model loads its base by ID. Offline mode and an isolated pinned cache
    # make its default lookup resolve to the exact PaliGemma snapshot selected at setup.
    os.environ.update(HF_HUB_CACHE=str(assets / "ifailsense-base-cache"), HF_HUB_OFFLINE="1")
    from vlm_specialists import IFailSenseMonitor
    return IFailSenseMonitor(str(assets / name), str(assets / IFS_CHECKPOINT), str(assets / "I-FailSense"))


def recover_records(path, queries):
    """Recover completed rows after a Colab reset, discarding only a torn final append."""
    seen = set()
    if not path.exists():
        return seen
    with path.open("rb+") as f:
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                break
            try:
                r = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                if raw.endswith(b"\n"):
                    raise
                f.seek(pos)
                f.truncate()
                break
            key = (r["event_id"], r["cutoff_steps"])
            if key not in queries or key in seen or queries[key]["frame_steps"] != r["frame_steps"]:
                raise ValueError(f"Previous prediction does not match this dataset: {key}")
            if not raw.endswith(b"\n"):
                f.write(b"\n")
            seen.add(key)
    return seen


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    repo, root, assets = (p.resolve() for p in (args.repo, args.dataset, args.assets))
    sys.path.insert(0, str(repo))
    queries = read_queries(root)
    mapped = json.loads((assets / f"{args.model}.json").read_text())
    if (mapped["model_id"], mapped["revision"]) != SPECS[args.model]:
        raise ValueError("Installed model differs from the pinned revision. Run setup_contact_models.py.")
    from importlib.metadata import version
    config = {"model": args.model, **mapped, "dataset_sha256": sha(root / "SHA256SUMS"),
              "queries_sha256": sha(root / "queries.jsonl"), "cutoff_steps": list(CUTOFFS),
              "runner_sha256": sha(Path(__file__)),
              "adapters_sha256": {f:sha(repo / f) for f in ("vlm_core.py", "vlm_specialists.py", "vlm_inputs.py")},
              "runtime_versions": {p:version(p) for p in ("torch", "torchvision", "transformers", "pillow")},
              "sampling": "close, midpoint of closing, lift anchor, observation; two synchronized live views each",
              "classes": {"SUCCESS": "either finger touched by lift", "MISMATCH": "no finger touched by lift",
                          "UNCERTAIN": "specialist output could not be parsed"},
              "question": QUESTION, "threshold": "A/B argmax" if args.model == "qwen7b" else
                  ("native vote >= 0.5 means SUCCESS" if args.model == "ifailsense" else "native tagged boolean"),
              "temperature": None, "max_new_tokens": GUARDIAN_BUDGET if args.model.startswith("guardian") else None,
              "decoding": "deterministic", "batch_size": 1, "label_access": False}
    result_dir = args.out / args.model
    result_dir.mkdir(exist_ok=True, parents=True)
    cfg = result_dir / "run_config.json"
    log = result_dir / "predictions.jsonl"
    if cfg.exists():
        if json.loads(cfg.read_text()) != config:
            raise ValueError(f"Configuration changed in {result_dir}; select a new output folder.")
    elif log.exists():
        raise ValueError(f"Predictions have no provenance file in {result_dir}")
    else:
        with tempfile.NamedTemporaryFile("w", dir=result_dir, delete=False) as f:
            json.dump(config, f, indent=2, sort_keys=True)
        os.replace(f.name, cfg)
    seen = recover_records(log, queries)
    todo = [q for key, q in queries.items() if key not in seen]
    print(f"{args.model}: {len(seen)} completed, {len(todo)} pending.", flush=True)
    if not todo:
        return
    monitor = load_model(args.model, assets)
    import torch
    gpu = torch.cuda.get_device_name()
    session = uuid.uuid4().hex
    with log.open("a") as f:
        for i, q in enumerate(todo, 1):
            prediction = classify(monitor, args.model, root, q)
            fields = ("event_id", "episode", "cutoff_steps", "close_step", "lift_step", "observation_step", "frame_steps")
            record = {**{k:q[k] for k in fields}, **prediction, "model": args.model, "gpu":gpu,
                      "inference_session":session, "system":platform.platform(),
                      "timestamp_utc":datetime.now(timezone.utc).isoformat()}
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            if i == 1 or i % 20 == 0 or i == len(todo):
                print(f"{args.model}: {len(seen) + i}/{len(queries)} queries saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "dataset", "assets", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--model", choices=SPECS, required=True)
    run(parser.parse_args())

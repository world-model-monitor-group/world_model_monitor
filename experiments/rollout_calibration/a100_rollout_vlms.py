"""Fresh A100 predictions on all SmolVLA attempts in the frozen v1.0-data rollouts."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import socket
import time

from calibrate_vlm import attempts_from, cross_fit, summaries
from guardian_margin import answer_prefix, save_csv, score_one
from vlm_core import VLMMonitor, frames_for_cutoff
from vlm_dataset import load_monitor_dataset
from vlm_specialists import GuardianMonitor, IFailSenseMonitor

DATA = Path("smolvla_dataset")
MODELS = ("guardian_vanilla", "guardian_thinking", "qwen7b_ab", "ifailsense")
CUTOFFS = (10, 5, 20)
DATASET_SHA = "d765235c7b88c0373bd4e8530cfe5530e07be5c46a34d2f85d031e401be293ab"
SMOLVLA_SHA = "7c0ec6b8425c924ef93d9013b6202469edbb0607a8f92f2c9491a4735d107896"


def load_model(name, config):
    assets = Path(os.environ["WMM_MODEL_ASSETS"])
    if name.startswith("qwen"):
        return VLMMonitor(str(assets / "qwen7b"), dtype=config["dtype"], max_new_tokens=config["max_new_tokens"])
    if name.startswith("guardian"):
        return GuardianMonitor(str(assets / name.replace("_","-")), thinking=name=="guardian_thinking",
                               max_new_tokens=config["max_new_tokens"])
    return IFailSenseMonitor(str(assets / "ifailsense"), str(assets / "FS/FailSense-Calvin-2p-3b/components_epoch_10.pt"),
                             str(assets / "I-FailSense"))


def predict(monitor, event, config, name):
    step = config["cutoff_steps"]
    frames = frames_for_cutoff(event, step)
    cameras = tuple(config["cameras"])
    start = time.perf_counter()
    if name.startswith("qwen"):
        output = monitor.classify(event, variant=config["variant"], cameras=cameras, image_root=str(DATA),
                                  frames=frames, prompt_version=config["prompt_version"], monitor_mode=config["monitor_mode"],
                                  runtime_check=config["runtime_check"], runtime_text=config["runtime_text"],
                                  image_upscale=config["image_upscale"], readout=config["readout"],
                                  score_choices=config["score_choices"], crop_mode=config["crop_mode"])
    else:
        output = monitor.classify(event, str(DATA), step, cameras, crop_mode=config["crop_mode"])
    score = output.get("failure_score") if output.get("parse_ok") else None
    elapsed = output["total_latency_ms"] if score is not None else None
    if name.startswith("guardian"):
        try:
            prefix = answer_prefix(output["raw_output"])
        except ValueError:
            score, elapsed = None, None
        else:
            score = score_one(monitor, event, DATA, prefix, current_frame=frames[1])
            elapsed = 1000 * (time.perf_counter() - start)
    if score is not None and not math.isfinite(score):
        raise ValueError("Non-finite failure score")
    return dict(output, threshold_score=score, threshold_latency_ms=elapsed)


def report(records, attempts, dest, name, step):
    zero = []
    scores = {}
    settings = {}
    if len(records) != len(attempts) or {r["event_id"] for r in records} != set(attempts):
        raise ValueError("Incomplete event coverage")
    for r in records:
        event = r["event_id"]
        if r["cutoff_steps"] != step or r["experiment"] != name or r["gt_label"] != attempts[event]["label"]:
            raise ValueError(f"Mixed inputs in {dest}: {event}")
        settings[event] = r["setting"]
        zero.append(dict(attempts[event], model=name, cutoff_steps=step,
                         alarm=int(r["classification"] == "MISMATCH"), decision_ready_s=step/20 + r["total_latency_ms"]/1000))
        ms = r["threshold_latency_ms"]
        scores[event, step] = (r["threshold_score"], None if ms is None else step/20 + ms/1000)
    groups = [("Zero-shot", zero)]
    if name != "qwen7b_direct":
        thresholds, decisions = cross_fit(attempts, scores, name, 8, (step,))
        save_csv(dest / "thresholds.csv", thresholds)
        save_csv(dest / "calibrated_decisions.csv", decisions)
        groups.append(("Threshold calibrated", decisions))
    result = []
    for setup, decisions in groups:
        for setting in ("ALL", "Normal", "B1.delay0.5s_agent"):
            subset = [d for d in decisions if setting == "ALL" or settings[d["event_id"]] == setting]
            result.extend(dict(setup=setup, camera_condition=setting, **row)
                          for row in summaries(subset) if row["policy"] == "smolvla")
    save_csv(dest / "comparison.csv", result)


def combine_reports():
    root = Path("results")
    paths = [root / f"{model}_t{k:02d}" / "comparison.csv" for model in MODELS for k in CUTOFFS]
    with Path("combine.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all(path.is_file() for path in paths):
            rows = []
            for path in paths:
                with path.open(newline="") as stream:
                    rows.extend(csv.DictReader(stream))
            save_csv(root / "comparison.csv", rows)
            print("Complete comparison: results/comparison.csv", flush=True)


def run(index):
    import torch
    import transformers
    name = MODELS[index % len(MODELS)]
    step = CUTOFFS[index // len(MODELS)]
    key = f"{name}_t{step:02d}"
    config = json.loads((Path("configs") / (key + ".json")).read_text())
    _, events, labels, digest = load_monitor_dataset(DATA)
    attempts = attempts_from(Path("attempts.csv"), True)
    if digest != SMOLVLA_SHA or DATASET_SHA != config["dataset_sha256"] or set(labels) != set(attempts):
        raise ValueError("Release images, configuration and calibration manifest differ")
    if len(attempts) != 310 or any(e["policy"] != "smolvla" for e in events):
        raise ValueError("Expected the 310 released SmolVLA attempts")
    if config["cutoff_steps"] != step or any(labels[e]["label"] != r["label"] for e, r in attempts.items()):
        raise ValueError("Release cutoff or contact labels differ")
    gpu = torch.cuda.get_device_name()
    if not re.search(r"\bA100\b", gpu):
        raise RuntimeError(f"Assigned GPU is {gpu}; this run requires A100.")
    dest = Path("results") / key
    cache = dest / "attempts"
    cache.mkdir(parents=True, exist_ok=True)
    config = dict(config, dataset=str(DATA), dataset_sha256=digest, source_dataset_sha256=DATASET_SHA,
                  policy="smolvla", host=socket.gethostname(), hardware=gpu, torch=str(torch.__version__),
                  cuda=torch.version.cuda, transformers=transformers.__version__, model_path=None,
                  setup_source="v1.0-data settings and pinned model checkpoints")
    (dest / f"run-{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps(config, indent=2))
    todo = [e for e in events if not (cache / (e["event_id"] + ".json")).is_file()]
    print(f"{key} on {gpu}: {len(todo)} of {len(events)} attempts remaining.", flush=True)
    if todo:
        monitor = load_model(name, config)
        start = time.perf_counter()
        for i, event in enumerate(todo, 1):
            output = predict(monitor, event, config, name)
            event_id = event["event_id"]
            row = dict(output, event_id=event_id, setting=event["setting"], gt_label=labels[event_id]["label"],
                       hardware=gpu, cutoff_steps=step, experiment=name)
            final = cache / (event_id + ".json")
            tmp = final.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False))
            tmp.replace(final)
            if i == 8 or i % 50 == 0:
                minutes = (time.perf_counter() - start) * (len(todo) - i) / i / 60
                print(f"{key}: {len(events)-len(todo)+i} saved; about {minutes:.1f} min left for this job", flush=True)
    rows = [json.loads((cache / (e["event_id"] + ".json")).read_text()) for e in events]
    temp = dest / "predictions.tmp"
    temp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    temp.replace(dest / "predictions.jsonl")
    report(rows, attempts, dest, name, step)
    combine_reports()
    print(f"Finished: {dest / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(len(MODELS)*len(CUTOFFS)))
    run(p.parse_args().index)

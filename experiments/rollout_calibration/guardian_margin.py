"""Score Guardian's two possible answers using the original prompt, images and answer prefix."""
import argparse
import csv
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from calibrate_vlm import attempts_from, cross_fit, read_scores, summaries

READOUT = "released_prefix_false_minus_true"


def answer_prefix(text):
    # Keep the model's own reasoning (Thinking only). Discard its verdict and everything after it.
    tags = list(re.finditer(r"<answer>", text))
    if len(tags) != 1:
        raise ValueError("Expected exactly one opening answer tag in the release response")
    end = tags[0].end()
    if not re.match(r" (True|False)\b", text[end:]):
        raise ValueError("Unknown release Boolean format")
    return text[:end]


def margin(torch, language_model, tokenizer, prompt_embeddings, attention_mask, prefix):
    alternatives = [tokenizer.encode(prefix + word, add_special_tokens=False)
                    for word in (" False", " True")]
    common = 0
    for left, right in zip(*alternatives):
        if left != right:
            break
        common += 1
    suffixes = [ids[common:] for ids in alternatives]
    if not all(suffixes):
        raise ValueError("Tokenizer cannot distinguish the two Boolean endings")
    embed = language_model.get_input_embeddings()
    def forward(extra_ids):
        extra = torch.tensor([extra_ids], device=prompt_embeddings.device, dtype=torch.long)
        combined = torch.cat((prompt_embeddings, embed(extra)), dim=1)
        mask = torch.cat((attention_mask, attention_mask.new_ones(extra.shape)), dim=1)
        return language_model(inputs_embeds=combined, attention_mask=mask,
                              use_cache=False, return_dict=True).logits[0]

    if all(len(s) == 1 for s in suffixes):
        logits = forward(alternatives[0][:common])[-1].float()
        return (logits[suffixes[0][0]] - logits[suffixes[1][0]]).item()

    values = []
    for ids, suffix in zip(alternatives, suffixes):
        logits = forward(ids[:-1])[-len(suffix):].float().log_softmax(-1)
        values.append(logits[range(len(suffix)), suffix].sum().item())
    return values[0] - values[1]


def score_one(monitor, event, image_root, prefix, current_frame="post10"):
    from vlm_specialists import guardian_prompt, make_camera_composite
    # The release's own chat code builds the complete multimodal prompt. Replace only generation.
    language = monitor.model.language_model
    result = []
    class Scored(Exception):
        pass
    def score_generate(*, inputs_embeds, attention_mask, **kwargs):
        result.append(margin(monitor.torch, language, monitor.tokenizer, inputs_embeds,
                             attention_mask, prefix))
        raise Scored

    with ExitStack() as stack:
        images = [stack.enter_context(make_camera_composite(event, image_root, frame, ("agentview", "wrist")))
                  for frame in ("before", current_frame)]
        pixels, counts = monitor._prepare_images(images)
        with monitor.torch.inference_mode(), patch.object(language, "generate", score_generate):
            try:
                monitor.model.chat(tokenizer=monitor.tokenizer, question=guardian_prompt(event, monitor.thinking),
                                   pixel_values=pixels, num_patches_list=counts,
                                   generation_config=dict(num_beams=1, max_new_tokens=1024, do_sample=False),
                                   verbose=False)
            except Scored:
                pass
    if len(result) != 1 or not math.isfinite(result[0]):
        raise RuntimeError("Guardian did not produce a finite margin")
    return result[0]


def indexed(path):
    records = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["event_id"]
        if key in records:
            raise ValueError(f"Duplicate event {key} in {path}")
        records[key] = row
    return records


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(data, dest, model, events, native):
    attempts = attempts_from(data / "attempts.csv", False)
    scores = read_scores([dest / "predictions.jsonl"], attempts, model)
    if set(scores) != {(event, 10) for event in attempts}:
        raise ValueError("Incomplete half-second scores")
    thresholds, decisions = cross_fit(attempts, scores, model, 8, (10,))
    save_csv(dest / "thresholds.csv", thresholds)
    save_csv(dest / "decisions.csv", decisions)
    results = []
    for setup in ("Released zero-shot", "Threshold calibrated"):
        for setting in ("ALL", "Normal", "B1.delay0.5s_agent"):
            rows = []
            for d in decisions:
                event = d["event_id"]
                if setting != "ALL" and events[event]["setting"] != setting:
                    continue
                if setup == "Released zero-shot":
                    d = dict(d, alarm=int(native[event]["classification"] == "MISMATCH"),
                             decision_ready_s=.5 + native[event]["total_latency_ms"] / 1000)
                rows.append(d)
            results.extend(dict(setup=setup, camera_condition=setting, **r) for r in summaries(rows))
    save_csv(dest / "camera_comparison.csv", results)


def run(args):
    import torch
    from vlm_specialists import GuardianMonitor
    gpu = torch.cuda.get_device_name()
    if not re.search(r"\bL4\b", gpu):
        raise RuntimeError(f"This comparison requires an NVIDIA L4. Detected {gpu}.")
    data, dest, model = args.data, args.out, args.model
    events = indexed(data / "inputs.jsonl")
    native = indexed(data / (model + ".jsonl"))
    attempts = attempts_from(data / "attempts.csv", False)
    if set(events) != set(native) or set(events) != set(attempts):
        raise ValueError("Release attempts and reference answers differ")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "hardware.json").write_text(json.dumps(dict(gpu=gpu, torch=str(torch.__version__),
                                                        cuda=torch.version.cuda, cutoff_s=0.5), indent=2))
    cache = dest / "scores"
    cache.mkdir(exist_ok=True)
    monitor = GuardianMonitor(str(args.weights.resolve()), thinking=model == "guardian-thinking")
    print(f"{model} on {torch.cuda.get_device_name()}", flush=True)
    def score(event):
        path = cache / (event + ".json")
        if path.exists():
            return json.loads(path.read_text())
        value = score_one(monitor, events[event], data, native[event]["prefix"])
        row = dict(event_id=event, cutoff_steps=10, specialist=model, readout=READOUT, failure_score=value)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(path)
        return row

    # Exercise both policies, camera settings, and released decisions where available.
    pilot = {}
    for event, row in events.items():
        classification = native[event]["classification"]
        if classification != "UNCERTAIN":
            pilot.setdefault((row["policy"], row["setting"], classification), event)
    checks = [score(event) for event in pilot.values()]
    agree = sum((r["failure_score"] > 0) == (native[r["event_id"]]["classification"] == "MISMATCH")
                for r in checks)
    values = [r["failure_score"] for r in checks]
    print(f"Pilot: {len(checks)} scores, range [{min(values):.3f}, {max(values):.3f}], "
          f"{agree}/{len(checks)} signs match the original verdict", flush=True)
    if len(set(values)) == 1 or agree == 0:
        raise RuntimeError("Inspect pilot before continuing: constant scores or no native agreement")
    rows = []
    for event in sorted(events):
        rows.append(score(event))
        if len(rows) % 50 == 0:
            print(f"{len(rows)}/{len(events)} scores", flush=True)
    tmp = dest / "predictions.tmp"
    tmp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    tmp.replace(dest / "predictions.jsonl")
    report(data, dest, model, events, native)
    print(f"Finished {len(rows)} attempts: {dest / 'camera_comparison.csv'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["guardian-vanilla", "guardian-thinking"], required=True)
    for key in ["weights", "data", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())

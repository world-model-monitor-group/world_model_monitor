"""
vlm_core.py  (Milestone 3)

Zero-shot, memory-free VLM monitor. It never controls the robot: it only receives one action event
(images + text) and answers whether the attempted action produced its intended effect.
No retrieval, no past failures, no fine-tuning.

Prompt versions:
  v1 (first baseline, kept unchanged so its results stay reproducible)
    A: task + before/after images
    B: A + attempted action + explicit expected effect
  v2 (current default)
    A: task + attempted action + images
    B: A + explicit expected effect                                  (the only A/B difference)
    Both: judge only the single sub-action (not overall task completion); SUCCESS and MISMATCH need
    equally clear visual evidence; UNCERTAIN when the target is small, hidden or ambiguous.

Frames: "before" (t_e), "post05", "post10" (t_e+5/10 steps), "after" (t_e+post_steps, 20 by default).
    default: before, after        temporal (v2 only): before, post05, post10, after
    cutoff: before plus exactly one post-action frame, used to ask at 5/10/20 steps separately

Monitor modes:
    direct: the original SUCCESS/MISMATCH/UNCERTAIN question
    facts : Qwen reports only visible facts; deterministic code converts those facts into a verdict

Output (always this schema; malformed model output -> UNCERTAIN with parse_ok=False):
    {"classification": "SUCCESS"|"MISMATCH"|"UNCERTAIN", "confidence": float in [0,1],
     "observed_effect": str, "reason": str,
     + bookkeeping: "parse_ok", "raw_output", generation/preprocess/total latency, "model",
       "monitor_mode", "prompt_variant", "prompt_version", "cameras", "frames"}
"""

import json
import math
import re
import time

from PIL import Image

from vlm_inputs import apply_evidence_crop

LABELS = ("SUCCESS", "MISMATCH", "UNCERTAIN")
MONITOR_MODES = ("direct", "facts")
READOUTS = ("generate", "score")
SCORE_CHOICES = ("labels", "ab")
RUNTIME_TEXT_OPTIONS = ("auto", "on", "off")
SCORE_PREFIX = '{"classification": "'
SCORE_AB_PREFIX = '{"choice": "'
SCORE_AB_TEXT = {"SUCCESS": "A", "MISMATCH": "B"}
CONTROL_HZ = 20  # LIBERO control frequency (meta.json repro.control_freq_hz); used only for frame captions
DEFAULT_FRAMES = ("before", "after")
TEMPORAL_FRAMES = ("before", "post05", "post10", "after")

# ---------------- v1 (unchanged) ----------------
SYSTEM = ("You are a runtime monitor for a robot arm. You do not control the robot. You inspect "
          "camera images taken before and after one robot action and judge whether the action had its "
          "intended physical effect.")

QUESTION = "Did the attempted action produce its expected physical effect?"

SCHEMA = ('Answer with ONLY a JSON object, no other text:\n'
          '{"classification": "SUCCESS" or "MISMATCH" or "UNCERTAIN", '
          '"confidence": a number between 0 and 1, '
          '"observed_effect": "what actually changed between the before and after images", '
          '"reason": "one short sentence"}\n'
          'Use MISMATCH if the expected effect did not happen, SUCCESS if it clearly happened, and '
          'UNCERTAIN only if the images do not let you decide.')

# ---------------- v2 ----------------
SYSTEM_V2 = ("You are a runtime monitor for a robot arm. You do not control the robot. You inspect camera "
             "images of one short robot action and judge only whether that single action had its intended "
             "physical effect.")

SCOPE_V2 = ("Judge ONLY whether this single {etype} sub-action succeeded. Do NOT judge whether the overall "
            "task is complete: later steps of the task have not been attempted yet, so their absence is not "
            "evidence of failure.")

QUESTION_V2 = "Did the attempted action produce its intended physical effect?"

SCHEMA_V2 = ('Evidence rules:\n'
             '- SUCCESS only if the images clearly show that the action had its intended effect.\n'
             '- MISMATCH only if the images clearly show that the action did NOT have its intended effect.\n'
             '- SUCCESS and MISMATCH require equally clear visual evidence; neither is a default answer.\n'
             '- UNCERTAIN if the target object is small, hidden or occluded, if you cannot tell which object '
             'is the target, or if the visual evidence is otherwise ambiguous.\n\n'
             'Answer with ONLY a JSON object, no other text:\n'
             '{"classification": "SUCCESS" or "MISMATCH" or "UNCERTAIN", '
             '"confidence": a number between 0 and 1, '
             '"observed_effect": "what actually changed across the images", '
             '"reason": "one short sentence"}')

SCHEMA_AB = ('Binary decision rules:\n'
             '- A = SUCCESS: the images support that the grasp had its intended physical effect.\n'
             '- B = MISMATCH: the images support that the grasp did not have its intended physical effect.\n'
             '- Judge only the visible evidence. Do not assume the expected effect occurred merely because it '
             'is described above.\n'
             '- This scored experiment requires a binary choice. If the evidence is incomplete, choose the more '
             'likely of A or B from the images.\n\n'
             'Answer with ONLY one JSON object: {"choice": "A" or "B"}')

SYSTEM_FACTS = (
    "You are a visual evidence extractor for a robot runtime monitor. Report only facts that are directly "
    "visible in the supplied images. Do not decide whether the action succeeded, do not assume the expected "
    "outcome occurred, and do not describe what should have happened."
)

SCHEMA_FACTS = (
    'Answer with ONLY one flat JSON object. Each visual field must be "YES", "NO", or "UNCERTAIN":\n'
    '{"target_visible": "YES/NO/UNCERTAIN", '
    '"gripper_closed": "YES/NO/UNCERTAIN", '
    '"target_between_fingers": "YES/NO/UNCERTAIN", '
    '"target_on_surface": "YES/NO/UNCERTAIN", '
    '"gripper_moved_away_from_target": "YES/NO/UNCERTAIN", '
    '"target_moves_with_gripper": "YES/NO/UNCERTAIN", '
    '"reason": "one short sentence describing only visible evidence"}\n'
    'Use UNCERTAIN whenever the target is too small, hidden, occluded, or cannot be tracked reliably.'
)

FACT_FIELDS = (
    "target_visible",
    "gripper_closed",
    "target_between_fingers",
    "target_on_surface",
    "gripper_moved_away_from_target",
    "target_moves_with_gripper",
)

PROMPT_VERSIONS = ("v1", "v2")


def resolve_runtime_text(option, cutoff_steps, monitor_mode="direct"):
    """Resolve CLI policy while preserving the original behavior for auto."""
    if option not in RUNTIME_TEXT_OPTIONS:
        raise ValueError(f"unknown runtime_text option {option!r}")
    if monitor_mode not in MONITOR_MODES:
        raise ValueError(f"unknown monitor mode {monitor_mode!r}")
    if option == "on":
        return True
    if option == "off":
        return False
    # Before this option existed, direct mode added runtime wording for cutoff runs,
    # while the facts prompt always included its in-progress sentence.
    return True if monitor_mode == "facts" else bool(cutoff_steps)


def system_prompt(version="v2", monitor_mode="direct"):
    if monitor_mode == "facts":
        return SYSTEM_FACTS
    return {"v1": SYSTEM, "v2": SYSTEM_V2}[version]


def build_prompt(event, variant, version="v2", monitor_mode="direct", observation_steps=None,
                 runtime_check=False, score_choices="labels"):
    if variant not in ("A", "B"):
        raise ValueError(f"unknown prompt variant {variant}")
    if monitor_mode not in MONITOR_MODES:
        raise ValueError(f"unknown monitor mode {monitor_mode}")
    if score_choices not in SCORE_CHOICES:
        raise ValueError(f"unknown score choices {score_choices}")
    if score_choices == "ab" and (version != "v2" or monitor_mode != "direct"):
        raise ValueError("A/B score choices require prompt v2 direct mode")

    if monitor_mode == "facts":
        elapsed = (f" The latest image is {observation_steps} control steps "
                   f"({observation_steps / CONTROL_HZ:.2f} s) after the grasp command."
                   if observation_steps is not None else "")
        lines = [
            f"Task context: \"{event['task_instruction']}\".",
            f"Target action: {event['attempted_action']}.",
            elapsed.strip(),
            "Compare the target object and gripper across the images.",
            "Do not infer an object is held merely because the gripper is near it or because the action says to grasp it.",
            "",
            SCHEMA_FACTS,
        ]
        if runtime_check:
            lines.insert(4, "The motion may still be in progress.")
        return "\n".join(lines)

    lines = [f"Task the robot is performing: \"{event['task_instruction']}\"."]
    if version == "v1":
        if variant == "B":
            lines.append(f"Attempted action: {event['attempted_action']}.")
            lines.append(f"Expected effect: {event['expected_effect']}")
        lines += ["", QUESTION, "", SCHEMA]
    elif version == "v2":
        lines[0] = f"Task the robot is performing (context only): \"{event['task_instruction']}\"."
        lines.append(f"Attempted action: {event['attempted_action']}.")
        if variant == "B":
            lines.append(f"Expected effect: {event['expected_effect']}")             # [B only]
        lines += ["", SCOPE_V2.format(etype=event["event_type"])]
        if runtime_check:
            lines += [
                "",
                (f"This is a RUNTIME check {observation_steps} control steps "
                 f"({observation_steps / CONTROL_HZ:.2f} s) after the action started."),
                ("The motion may still be in progress. Do not call it a failure merely because the final lift "
                 "is not complete yet."),
                ("Use MISMATCH only if the images already show clear evidence that this grasp attempt has failed "
                 "and a new attempt would be needed."),
                ("Choose A or B using the visible evidence available at this time."
                 if score_choices == "ab" else
                 "Use SUCCESS only if the intended effect is already clearly visible; otherwise use UNCERTAIN."),
            ]
        lines += ["", QUESTION_V2, "", SCHEMA_AB if score_choices == "ab" else SCHEMA_V2]
    else:
        raise ValueError(f"unknown prompt version {version}")
    return "\n".join(lines)


def frame_steps(event, frame):
    if frame == "before":
        return 0
    if frame == "after":
        return event["end_timestep"] - event["start_timestep"]
    m = re.fullmatch(r"post(\d+)", frame)
    if m:
        return int(m.group(1))
    raise ValueError(f"unknown frame name {frame!r}")


def frames_for_cutoff(event, cutoff_steps):
    """Return the two frame names visible at a cutoff without exposing future frames."""
    duration = event["end_timestep"] - event["start_timestep"]
    if cutoff_steps <= 0 or cutoff_steps > duration:
        raise ValueError(f"cutoff {cutoff_steps} is outside event window 1..{duration}")
    latest = "after" if cutoff_steps == duration else f"post{cutoff_steps:02d}"
    if f"{latest}_agentview" not in event["images"]:
        raise ValueError(f"dataset event {event['event_id']} has no image for cutoff {cutoff_steps}: {latest}")
    return ("before", latest)


def frame_caption(event, frame, cam, version="v2"):
    if version == "v1":
        return f"{frame.upper()} the action ({cam} camera):"
    steps = frame_steps(event, frame)
    when = ("BEFORE the action (when the gripper command is issued)" if steps == 0 else
            f"{steps} control steps ({steps / CONTROL_HZ:.2f} s) after the action starts")
    return f"{when}, {cam} camera:"


def parse_output(text):
    """Extract the first JSON object; validate fields. Never raises."""
    out = {"classification": "UNCERTAIN", "confidence": 0.0, "observed_effect": "", "reason": "", "parse_ok": False}
    for m in re.finditer(r"\{.*?\}", text, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        label = str(obj.get("classification", "")).strip().upper()
        if label not in LABELS:
            continue
        try:
            conf = min(1.0, max(0.0, float(obj.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        out.update(classification=label, confidence=conf, observed_effect=str(obj.get("observed_effect", "")),
                   reason=str(obj.get("reason", "")), parse_ok=True)
        break
    return out


def _fact_value(value):
    if isinstance(value, bool):
        return "YES" if value else "NO"
    value = str(value).strip().upper()
    aliases = {"TRUE": "YES", "FALSE": "NO", "UNKNOWN": "UNCERTAIN", "UNSURE": "UNCERTAIN"}
    return aliases.get(value, value) if aliases.get(value, value) in ("YES", "NO", "UNCERTAIN") else None


def verdict_from_facts(facts):
    """Conservative, inspectable mapping from visible facts to an action-effect verdict."""
    visible = facts["target_visible"]
    closed = facts["gripper_closed"]
    between = facts["target_between_fingers"]
    on_surface = facts["target_on_surface"]
    moved_away = facts["gripper_moved_away_from_target"]
    moves_with = facts["target_moves_with_gripper"]

    if visible != "YES":
        return "UNCERTAIN", "target is not clearly visible"
    if between == "YES" and (moves_with == "YES" or on_surface == "NO"):
        return "SUCCESS", "target is visibly between the fingers and lifted or moving with the gripper"
    left_behind = moved_away == "YES" and on_surface == "YES" and between == "NO"
    open_empty = moved_away == "YES" and closed == "NO" and between != "YES"
    if left_behind or open_empty:
        return "MISMATCH", "gripper moved away without carrying the visible target"
    return "UNCERTAIN", "visible facts do not yet establish success or failure"


def parse_facts_output(text):
    """Parse flat visual facts and apply verdict_from_facts. Never raises."""
    out = {"classification": "UNCERTAIN", "confidence": 0.0, "observed_effect": "", "reason": "",
           "parse_ok": False, "visual_facts": {}, "rule_trace": "facts could not be parsed",
           "confidence_source": "deterministic_rule_not_probability"}
    for m in re.finditer(r"\{.*?\}", text, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        facts = {k: _fact_value(obj.get(k)) for k in FACT_FIELDS}
        if any(v is None for v in facts.values()):
            continue
        label, trace = verdict_from_facts(facts)
        reason = str(obj.get("reason", ""))
        out.update(classification=label, confidence=0.0 if label == "UNCERTAIN" else 1.0,
                   observed_effect=reason, reason=reason, parse_ok=True, visual_facts=facts, rule_trace=trace)
        break
    return out


def score_readout_result(label_logps, label_token_ids=None):
    """Convert teacher-forced label sequence log-probabilities into the normal prediction schema."""
    required = {"SUCCESS", "MISMATCH"}
    missing = required - set(label_logps)
    scored_labels = tuple(label for label in LABELS if label in label_logps)
    if missing or set(label_logps) - set(LABELS) or any(
            not math.isfinite(float(label_logps[label])) for label in scored_labels):
        raise ValueError(f"invalid label log-probabilities; missing={sorted(missing)}")
    top = max(scored_labels, key=lambda label: label_logps[label])
    peak = max(float(label_logps[label]) for label in scored_labels)
    weights = {label: math.exp(float(label_logps[label]) - peak) for label in scored_labels}
    denom = sum(weights.values())
    probs = {label: weights[label] / denom for label in scored_labels}
    compact = {
        "classification": top,
        "confidence": probs[top],
        "observed_effect": "",
        "reason": "argmax of teacher-forced classification-label sequence scores; no text was generated",
        "parse_ok": True,
        "p_success": probs["SUCCESS"],
        "p_mismatch": probs["MISMATCH"],
        "p_uncertain": probs.get("UNCERTAIN", 0.0),
        "logp_success": float(label_logps["SUCCESS"]),
        "logp_mismatch": float(label_logps["MISMATCH"]),
        "logp_uncertain": (float(label_logps["UNCERTAIN"])
                           if "UNCERTAIN" in label_logps else None),
        "failure_score": float(label_logps["MISMATCH"] - label_logps["SUCCESS"]),
        "confidence_source": f"softmax_over_{len(scored_labels)}_teacher_forced_choice_scores",
    }
    if label_token_ids is not None:
        compact["label_token_ids"] = label_token_ids
        if any(not label_token_ids.get(label) for label in scored_labels):
            raise ValueError("every scored label must contain at least one token")
        mean_logps = {label: float(label_logps[label]) / len(label_token_ids[label])
                      for label in scored_labels}
        compact.update(
            mean_logp_success=mean_logps["SUCCESS"],
            mean_logp_mismatch=mean_logps["MISMATCH"],
            mean_logp_uncertain=mean_logps.get("UNCERTAIN"),
            failure_score_mean_logp=mean_logps["MISMATCH"] - mean_logps["SUCCESS"],
        )
    compact["raw_output"] = json.dumps({k: compact[k] for k in (
        "classification", "p_success", "p_mismatch", "p_uncertain",
        "logp_success", "logp_mismatch", "logp_uncertain", "failure_score"
    )} | ({"failure_score_mean_logp": compact["failure_score_mean_logp"]}
          if "failure_score_mean_logp" in compact else {}))
    return compact


def build_messages(event, variant, cameras, image_root, frames=DEFAULT_FRAMES, prompt_version="v2",
                   monitor_mode="direct", runtime_check=False, image_upscale=1, score_choices="labels",
                   crop_mode="none"):
    """Chat messages + PIL images for one event (no model needed; used by classify and for testing)."""
    if prompt_version == "v1" and tuple(frames) != DEFAULT_FRAMES:
        raise ValueError("prompt v1 supports only before/after frames")
    if not isinstance(image_upscale, int) or image_upscale < 1:
        raise ValueError("image_upscale must be a positive integer")
    observation_steps = max(frame_steps(event, frame) for frame in frames)
    content, images = [], []
    for cam in cameras:
        for frame in frames:
            with Image.open(f"{image_root}/{event['images'][f'{frame}_{cam}']}") as source:
                converted = source.convert("RGB")
            image = apply_evidence_crop(converted, cam, crop_mode)
            converted.close()
            if image_upscale != 1:
                width, height = image.size
                resized = image.resize((width * image_upscale, height * image_upscale),
                                       resample=Image.Resampling.BICUBIC)
                image.close()
                image = resized
            images.append(image)
            content.append({"type": "text", "text": frame_caption(event, frame, cam, prompt_version)})
            content.append({"type": "image"})
    content.append({"type": "text", "text": build_prompt(event, variant, prompt_version, monitor_mode,
                                                            observation_steps, runtime_check, score_choices)})
    messages = [{"role": "system", "content": [{"type": "text", "text": system_prompt(prompt_version,
                                                                                             monitor_mode)}]},
                {"role": "user", "content": content}]
    return messages, images


class VLMMonitor:
    """HF transformers image-text-to-text backend (tested with Qwen2.5-VL-3B/7B-Instruct)."""

    def __init__(self, model_id="Qwen/Qwen2.5-VL-7B-Instruct", device=None, dtype="bfloat16",
                 max_new_tokens=256, attn_implementation="sdpa"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device, self.model_id, self.max_new_tokens = device, model_id, max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=getattr(torch, dtype), attn_implementation=attn_implementation,
        ).to(device).eval()

    def classify(self, event, variant="B", cameras=("agentview",), image_root=".", frames=DEFAULT_FRAMES,
                 prompt_version="v2", monitor_mode="direct", runtime_check=False, image_upscale=1,
                 readout="generate", runtime_text="auto", score_choices="labels", crop_mode="none"):
        """event: one dataset.jsonl record. cameras: which views the monitor gets (default agentview only,
        the same view OpenVLA uses; adding 'wrist' gives the monitor MORE sensing than the policy).
        frames: DEFAULT_FRAMES or TEMPORAL_FRAMES (all within the labelled window [t_e, t_e+post_steps])."""
        if readout not in READOUTS:
            raise ValueError(f"unknown readout {readout!r}")
        if readout == "score" and monitor_mode != "direct":
            raise ValueError("score readout supports direct monitor mode only")
        if score_choices not in SCORE_CHOICES:
            raise ValueError(f"unknown score choices {score_choices!r}")
        if score_choices == "ab" and readout != "score":
            raise ValueError("A/B score choices require score readout")
        total_t0 = time.perf_counter()
        messages, images = build_messages(event, variant, cameras, image_root, frames, prompt_version, monitor_mode,
                                          runtime_check, image_upscale, score_choices, crop_mode)
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        if readout == "generate":
            inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.device)
            for img in images:
                img.close()
            self._sync()
            generation_t0 = time.perf_counter()
            preprocess_latency_ms = (generation_t0 - total_t0) * 1000.0
            with self.torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            self._sync()
            inference_latency_ms = (time.perf_counter() - generation_t0) * 1000.0
            raw = self.processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            out = parse_facts_output(raw) if monitor_mode == "facts" else parse_output(raw)
            out["raw_output"] = raw
        else:
            out, preprocess_latency_ms, inference_latency_ms = self._score_readout(
                text, images, total_t0, score_choices)
            for img in images:
                img.close()
        total_latency_ms = (time.perf_counter() - total_t0) * 1000.0
        observation_steps = max(frame_steps(event, frame) for frame in frames)
        out.update(latency_ms=round(inference_latency_ms, 1),
                   generation_latency_ms=round(inference_latency_ms, 1),
                   inference_latency_ms=round(inference_latency_ms, 1),
                   preprocess_latency_ms=round(preprocess_latency_ms, 1),
                   total_latency_ms=round(total_latency_ms, 1), model=self.model_id,
                   monitor_mode=monitor_mode, observation_steps=observation_steps,
                   prompt_variant=variant, prompt_version=prompt_version, cameras=list(cameras),
                   frames=list(frames), readout=readout, image_upscale=image_upscale,
                   crop_mode=crop_mode,
                   runtime_text=runtime_text, runtime_check=runtime_check, score_choices=score_choices)
        return out

    def _score_readout(self, chat_text, images, total_t0, score_choices="labels"):
        """Score complete label token sequences after a fixed JSON assistant prefix, without generation."""
        if score_choices == "ab":
            prefix, candidates = SCORE_AB_PREFIX, SCORE_AB_TEXT
        else:
            prefix, candidates = SCORE_PREFIX, {label: label for label in LABELS}
        prefix_text = chat_text + prefix
        prefix_inputs = self.processor(text=[prefix_text], images=images, return_tensors="pt")
        prefix_ids = prefix_inputs["input_ids"][0]
        prefix_len = int(prefix_ids.shape[0])
        preprocess_latency_ms = (time.perf_counter() - total_t0) * 1000.0
        inference_latency_ms = 0.0
        label_logps, label_token_ids = {}, {}

        for label, candidate_text in candidates.items():
            prep_t0 = time.perf_counter()
            inputs = self.processor(text=[prefix_text + candidate_text], images=images, return_tensors="pt")
            full_ids_cpu = inputs["input_ids"][0]
            if full_ids_cpu.shape[0] <= prefix_len or not self.torch.equal(full_ids_cpu[:prefix_len], prefix_ids):
                raise RuntimeError(f"tokenization of score prefix is not stable before label {label}")
            candidate_ids_cpu = full_ids_cpu[prefix_len:]
            label_token_ids[label] = [int(v) for v in candidate_ids_cpu.tolist()]
            inputs = inputs.to(self.device)
            preprocess_latency_ms += (time.perf_counter() - prep_t0) * 1000.0

            self._sync()
            infer_t0 = time.perf_counter()
            with self.torch.inference_mode():
                logits = self.model(**inputs, use_cache=False).logits
                positions = logits[0, prefix_len - 1:prefix_len - 1 + len(label_token_ids[label]), :]
                token_logps = self.torch.log_softmax(positions.float(), dim=-1).gather(
                    1, inputs["input_ids"][0, prefix_len:].unsqueeze(1)
                ).squeeze(1)
                label_logps[label] = float(token_logps.sum().item())
            self._sync()
            inference_latency_ms += (time.perf_counter() - infer_t0) * 1000.0

        return score_readout_result(label_logps, label_token_ids), preprocess_latency_ms, inference_latency_ms

    def _sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elif self.device == "mps":
            self.torch.mps.synchronize()



"""Adapters for public VLMs fine-tuned specifically for robot failure detection.

The adapters deliberately keep each model's native inference prompt and input format.  They only
translate this project's event schema (LIBERO before/+5/+10/+20 images and action text) into that
format.  Ground-truth labels are never passed to either model.

Guardian-FailCot source (pinned by the Nexus installer):
  https://github.com/paulpacaud/Guardian-FailCot
I-FailSense source (pinned by the Nexus installer):
  https://github.com/clemgris/I-FailSense
"""

import json
import os
import re
import sys
import time

from PIL import Image, ImageDraw

from vlm_inputs import apply_evidence_crop
from vlm_core import frames_for_cutoff


GUARDIAN_MODELS = {
    "guardian-vanilla": "paulpacaud/guardian-vanilla",
    "guardian-thinking": "paulpacaud/guardian-thinking",
}

# Verbatim from examples/utils/prompts.py at Guardian-FailCot commit
# a3d3fa36480f5be9fe085cc4ab7f679e82fa4033.
GUARDIAN_IMAGE_PROMPT = (
    "Image at the start of the subtask: <image> \n\n "
    "Image at the end of the subtask: <image> \n"
)

GUARDIAN_CATEGORIES = (
    "['success', 'no gripper close: the gripper is correctly positioned to grasp the object, but it "
    "did not close its jaws', 'imprecise grasping/pushing: the gripper attempted to grasp/push the "
    "correct object by moving toward it and closing its jaws, but missed due to inaccurate positioning', "
    "'wrong object state or placement: the gripper tried to move, release, or change the state of the "
    "correct object, but the final placement or state is wrong', 'wrong object manipulated: the gripper "
    "manipulated the wrong object', 'no progress: neither the scene state nor the robot’s configuration "
    "changed in any meaningful way']"
)

GUARDIAN_EXECUTION_VANILLA = (
    "You are observing a manipulation task performed by a robot equipped with a gripper. The robot's "
    "high-level objective is to {TASK}. The task is divided into multiple subtasks. We are currently "
    "evaluating the success or failure of the subtask: {SUBTASK}. Analyze whether the robot successfully "
    "performed the subtask {SUBTASK}. Answer with a boolean between True or False enclosed within "
    "<answer> </answer> tags. Finally, categorize the success/failure category by enclosing it within "
    "<category> </category> tags among: " + GUARDIAN_CATEGORIES + ". E.g <answer> boolean </answer> "
    "<category> category </category>"
)

GUARDIAN_EXECUTION_THINKING = (
    "You are observing a manipulation task performed by a robot equipped with a gripper. The robot's "
    "high-level objective is to {TASK}. The task is divided into multiple subtasks. We are currently "
    "evaluating the success or failure of the subtask: {SUBTASK}. Analyze whether the robot successfully "
    "performed the subtask {SUBTASK}. First think step by step with a reasoning trace enclosed within "
    "<think> </think> tags, then answer with a boolean between True or False enclosed within <answer> "
    "</answer> tags. Finally, categorize the success/failure category by enclosing it within <category> "
    "</category> tags among: " + GUARDIAN_CATEGORIES + ". E.g <think> reasoning </think> <answer> boolean "
    "</answer> <category> category </category>"
)


def guardian_prompt(event, thinking=False):
    """Return Guardian's paper prompt with only TASK and SUBTASK substituted."""
    instruction = GUARDIAN_EXECUTION_THINKING if thinking else GUARDIAN_EXECUTION_VANILLA
    instruction = instruction.replace("{TASK}", event["task_instruction"])
    instruction = instruction.replace("{SUBTASK}", event["attempted_action"])
    return GUARDIAN_IMAGE_PROMPT + " " + instruction


def parse_guardian_output(text):
    """Translate Guardian's tagged boolean into this project's common result schema."""
    answer_match = re.search(r"<answer>\s*(true|false)\s*</answer>", text, flags=re.I | re.S)
    category_match = re.search(r"<category>(.*?)</category>", text, flags=re.I | re.S)
    think_match = re.search(r"<think>(.*?)</think>", text, flags=re.I | re.S)
    if not answer_match:
        return {
            "classification": "UNCERTAIN", "confidence": 0.0, "parse_ok": False,
            "observed_effect": "", "reason": "Guardian answer tag could not be parsed",
            "guardian_category": category_match.group(1).strip() if category_match else None,
            "reasoning_trace": think_match.group(1).strip() if think_match else None,
        }
    success = answer_match.group(1).lower() == "true"
    category = category_match.group(1).strip() if category_match else None
    return {
        "classification": "SUCCESS" if success else "MISMATCH",
        # Guardian produces no calibrated confidence; this is a hard decision marker only.
        "confidence": 1.0,
        "confidence_source": "hard_boolean_not_calibrated_probability",
        "parse_ok": True,
        "observed_effect": category or "",
        "reason": category or "Guardian returned a tagged boolean",
        "guardian_category": category,
        "reasoning_trace": think_match.group(1).strip() if think_match else None,
    }


def ifailsense_prompt(event):
    """Verbatim native I-FailSense prompt construction from src/model.py::process_input."""
    return "<image> evaluate en " + event["attempted_action"]


def _open_event_image(event, image_root, frame, camera, crop_mode="none"):
    path = os.path.join(image_root, event["images"][f"{frame}_{camera}"])
    with Image.open(path) as source:
        converted = source.convert("RGB")
    transformed = apply_evidence_crop(converted, camera, crop_mode)
    converted.close()
    return transformed


def make_camera_composite(event, image_root, frame, cameras, crop_mode="none"):
    """Combine simultaneous views into one image while keeping Guardian's two-image API.

    A single camera is returned unchanged.  Multiple cameras are placed left-to-right without labels;
    this is the smallest input adaptation needed because Guardian supports 1, 3, or 4 viewpoints but
    not LIBERO's 2-view layout.
    """
    images = [_open_event_image(event, image_root, frame, camera, crop_mode) for camera in cameras]
    if len(images) == 1:
        return images[0]
    height = max(image.height for image in images)
    resized = []
    for image in images:
        if image.height != height:
            width = round(image.width * height / image.height)
            converted = image.resize((width, height), Image.Resampling.BICUBIC)
            image.close()
            image = converted
        resized.append(image)
    canvas = Image.new("RGB", (sum(image.width for image in resized), height), "white")
    x = 0
    for image in resized:
        canvas.paste(image, (x, 0))
        x += image.width
        image.close()
    return canvas


AHA_GRID_SIZE = (825, 495)
AHA_CELL_SIZE = (200, 200)
AHA_COLUMN_X = (5, 210, 415, 620)
AHA_ROW_LABEL_Y = (13, 258)
AHA_ROW_IMAGE_Y = (45, 290)
AHA_FRAMES = ("before", "post05", "post10", "after")


def build_aha_grid(event, image_root, cutoff_steps, cameras=("agentview", "wrist")):
    """Build I-FailSense's AHA-Calvin-2p image layout without exposing future frames.

    The public training images are 825x495 contact sheets: viewpoints are rows and four ordered
    temporal observations are columns, numbered 1..4.  For an early cutoff, unavailable future cells
    stay white.  This makes +5/+10 honest early queries, although blank future cells are necessarily an
    out-of-distribution adaptation because the training sheets are complete trajectories.
    """
    if tuple(cameras) != ("agentview", "wrist"):
        raise ValueError("I-FailSense Calvin-2p requires cameras in order: agentview,wrist")
    visible_count = {5: 2, 10: 3, 20: 4}.get(cutoff_steps)
    if visible_count is None:
        raise ValueError("I-FailSense supports cutoff_steps 5, 10, or 20")

    canvas = Image.new("RGB", AHA_GRID_SIZE, "white")
    draw = ImageDraw.Draw(canvas)
    for row, camera in enumerate(cameras):
        for col in range(4):
            draw.text((AHA_COLUMN_X[col] + 96, AHA_ROW_LABEL_Y[row]), str(col + 1), fill="black")
            if col >= visible_count:
                continue
            frame = AHA_FRAMES[col]
            image = _open_event_image(event, image_root, frame, camera)
            resized = image.resize(AHA_CELL_SIZE, Image.Resampling.BICUBIC)
            image.close()
            canvas.paste(resized, (AHA_COLUMN_X[col], AHA_ROW_IMAGE_Y[row]))
            resized.close()
    return canvas


def _build_transform(input_size):
    # Verbatim preprocessing structure from Guardian's examples/utils/helpers.py.
    import torchvision.transforms as transforms
    from torchvision.transforms.functional import InterpolationMode

    return transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB") if image.mode != "RGB" else image),
        transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def _closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_diff, best = float("inf"), (1, 1)
    area = width * height
    for ratio in target_ratios:
        diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if diff < best_diff or (diff == best_diff and
                               area > 0.5 * image_size * image_size * ratio[0] * ratio[1]):
            best_diff, best = diff, ratio
    return best


def _dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    """Guardian/InternVL dynamic tiling, kept equivalent to the official helper."""
    width, height = image.size
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda value: value[0] * value[1])
    ratio = _closest_aspect_ratio(width / height, ratios, width, height, image_size)
    target_width, target_height = image_size * ratio[0], image_size * ratio[1]
    resized = image.resize((target_width, target_height))
    tiles = []
    for index in range(ratio[0] * ratio[1]):
        left = (index % ratio[0]) * image_size
        top = (index // ratio[0]) * image_size
        tiles.append(resized.crop((left, top, left + image_size, top + image_size)))
    resized.close()
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


class GuardianMonitor:
    """Official Guardian execution verifier adapted to this project's two-camera events."""

    def __init__(self, model_id, thinking=False, max_new_tokens=1024, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.thinking = thinking
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.model = AutoModel.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            # Official code uses FlashAttention. SDPA is used here because the shared Nexus
            # environment does not build flash-attn; this changes the kernel, not the prompt/weights.
            use_flash_attn=False, trust_remote_code=True, device_map={"": device},
        ).eval()
        expected_lora_rank = int(getattr(self.model.config, "use_llm_lora", 0) or 0)
        if expected_lora_rank:
            language_model = self.model.language_model
            peft_config = getattr(language_model, "peft_config", None)
            lora_names = [name for name, _ in language_model.named_parameters() if "lora_" in name]
            if not peft_config or not lora_names:
                raise RuntimeError(
                    "Guardian checkpoint declares use_llm_lora="
                    f"{expected_lora_rank}, but no PEFT/LoRA layers were constructed. "
                    "Rerun nexus/setup_specialist_env.sbatch to install Guardian's pinned "
                    "InternVL remote code; generic InternVL code produces corrupted text."
                )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
        self.input_size = 448
        self.use_thumbnail = bool(self.model.config.use_thumbnail)
        self.max_num = 6
        self.transform = _build_transform(self.input_size)

    def _prepare_images(self, images):
        tile_counts, all_tiles = [], []
        max_per_image = max(1, self.max_num // len(images))
        for image in images:
            tiles = _dynamic_preprocess(image, image_size=self.input_size,
                                        use_thumbnail=self.use_thumbnail, max_num=max_per_image)
            tile_counts.append(len(tiles))
            all_tiles.extend(tiles)
        tensors = [self.transform(tile) for tile in all_tiles]
        for tile in all_tiles:
            tile.close()
        return self.torch.stack(tensors).to(dtype=self.torch.bfloat16, device=self.device), tile_counts

    def classify(self, event, image_root, cutoff_steps, cameras=("agentview", "wrist"), crop_mode="none"):
        total_t0 = time.perf_counter()
        before_frame, current_frame = frames_for_cutoff(event, cutoff_steps)
        images = [make_camera_composite(event, image_root, before_frame, cameras, crop_mode),
                  make_camera_composite(event, image_root, current_frame, cameras, crop_mode)]
        prompt = guardian_prompt(event, self.thinking)
        pixel_values, tile_counts = self._prepare_images(images)
        for image in images:
            image.close()
        self.torch.cuda.synchronize()
        inference_t0 = time.perf_counter()
        with self.torch.inference_mode():
            raw = self.model.chat(
                tokenizer=self.tokenizer,
                pixel_values=pixel_values,
                question=prompt,
                generation_config={"num_beams": 1, "max_new_tokens": self.max_new_tokens,
                                   "do_sample": False},
                num_patches_list=tile_counts,
                verbose=False,
            )
        self.torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - inference_t0) * 1000.0
        total_ms = (time.perf_counter() - total_t0) * 1000.0
        out = parse_guardian_output(raw)
        if not self.thinking and not out["parse_ok"] and len(raw) > 1000:
            raise RuntimeError(
                "Guardian-Vanilla produced a long unparseable response. This usually means its "
                "unmerged LoRA weights were not loaded correctly; aborting instead of recording "
                "misleading parse failures."
            )
        out.update(
            raw_output=raw, model=self.model_id, monitor_family="guardian",
            prompt_variant="paper_execution_thinking" if self.thinking else "paper_execution_vanilla",
            prompt_version="guardian_official", monitor_mode="direct", readout="generate",
            cameras=list(cameras), frames=[before_frame, current_frame],
            crop_mode=crop_mode,
            observation_steps=cutoff_steps, generation_latency_ms=round(inference_ms, 1),
            inference_latency_ms=round(inference_ms, 1),
            preprocess_latency_ms=round(total_ms - inference_ms, 1), total_latency_ms=round(total_ms, 1),
            latency_ms=round(inference_ms, 1), input_adaptation=(
                (("none" if len(cameras) == 1 else "simultaneous camera views concatenated horizontally")
                 + ("; fixed manipulation-region crop" if crop_mode != "none" else ""))
            ),
        )
        return out


class IFailSenseMonitor:
    """Official I-FailSense Calvin-2p voting model with an AHA-format event image."""

    def __init__(self, model_id, checkpoint_path, repo_path, device="cuda"):
        import torch

        src_path = os.path.join(repo_path, "src")
        if not os.path.isfile(os.path.join(src_path, "model.py")):
            raise FileNotFoundError(f"I-FailSense source not found at {src_path}")
        sys.path.insert(0, src_path)
        try:
            from model import FailSense
        finally:
            sys.path.pop(0)
        self.torch = torch
        self.device = device
        self.model_id = model_id
        self.checkpoint_path = checkpoint_path
        self.model = FailSense(vlm_model_id=model_id, device=device)
        self.model.load_classifier(checkpoint_path)
        self.model.eval()

    def classify(self, event, image_root, cutoff_steps, cameras=("agentview", "wrist"), crop_mode="none"):
        if crop_mode != "none":
            raise ValueError("I-FailSense paper-native grid does not support evidence crops")
        total_t0 = time.perf_counter()
        grid = build_aha_grid(event, image_root, cutoff_steps, cameras)
        prompt = ifailsense_prompt(event)
        preprocess_ms = (time.perf_counter() - total_t0) * 1000.0
        self.torch.cuda.synchronize()
        inference_t0 = time.perf_counter()
        with self.torch.inference_mode():
            predictions, success_vote_scores = self.model.predict([grid], [prompt], voting=True)
        self.torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - inference_t0) * 1000.0
        grid.close()
        success = bool(float(predictions[0].item()) >= 0.5)
        success_score = float(success_vote_scores[0].item())
        failure_score = 1.0 - success_score
        raw = json.dumps({
            "success_prediction": int(success),
            "success_vote_fraction": success_score,
            "failure_vote_fraction": failure_score,
        })
        total_ms = (time.perf_counter() - total_t0) * 1000.0
        return {
            "classification": "SUCCESS" if success else "MISMATCH",
            "confidence": success_score if success else failure_score,
            "confidence_source": "paper_voting_fraction_not_calibrated_probability",
            "parse_ok": True,
            "observed_effect": "",
            "reason": "I-FailSense paper voting rule over three feature classifiers and the VLM token",
            "raw_output": raw,
            "p_success": success_score,
            "p_mismatch": failure_score,
            "failure_score": failure_score,
            "model": self.model_id,
            "monitor_family": "ifailsense",
            "prompt_variant": "paper_native_evaluate_en",
            "prompt_version": "ifailsense_official",
            "monitor_mode": "direct",
            "readout": "classifier_and_vlm_vote",
            "cameras": list(cameras),
            "frames": list(AHA_FRAMES[:{5: 2, 10: 3, 20: 4}[cutoff_steps]]),
            "observation_steps": cutoff_steps,
            "generation_latency_ms": round(inference_ms, 1),
            "inference_latency_ms": round(inference_ms, 1),
            "preprocess_latency_ms": round(preprocess_ms, 1),
            "total_latency_ms": round(total_ms, 1),
            "latency_ms": round(inference_ms, 1),
            "input_adaptation": "AHA-Calvin-2p 2x4 grid; unavailable future cells are blank",
        }



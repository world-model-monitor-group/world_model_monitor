"""Compute Guardian Boolean log-probability margins (False minus True after <answer>).

Used on GPU to attach continuous failure_score values to Guardian Vanilla and
Guardian Thinking predictions while keeping their prompts, images, and reasoning traces fixed.
"""

import math
import re
from contextlib import ExitStack
from unittest.mock import patch

READOUT = "released_prefix_false_minus_true"


def answer_prefix(text):
    """Keep any reasoning trace up through <answer>; drop the generated verdict."""
    tags = list(re.finditer(r"<answer>", text))
    if len(tags) != 1:
        raise ValueError("Expected exactly one opening <answer> tag in Guardian output")
    end = tags[0].end()
    if not re.match(r" (True|False)\b", text[end:]):
        raise ValueError("Unknown Guardian Boolean verdict format")
    return text[:end]


def margin(torch, language_model, tokenizer, prompt_embeddings, attention_mask, prefix):
    """Score log P(' False' | prefix) - log P(' True' | prefix) in one teacher-forced pass."""
    alternatives = [tokenizer.encode(prefix + word, add_special_tokens=False) for word in (" False", " True")]
    common = 0
    for left, right in zip(*alternatives):
        if left != right:
            break
        common += 1
    suffixes = [ids[common:] for ids in alternatives]
    if not all(suffixes):
        raise ValueError("Tokenizer cannot distinguish False and True endings")
    embed = language_model.get_input_embeddings()

    def forward(extra_ids):
        extra = torch.tensor([extra_ids], device=prompt_embeddings.device, dtype=torch.long)
        combined = torch.cat((prompt_embeddings, embed(extra)), dim=1)
        mask = torch.cat((attention_mask, attention_mask.new_ones(extra.shape)), dim=1)
        return language_model(inputs_embeds=combined, attention_mask=mask, use_cache=False, return_dict=True).logits[0]

    if all(len(s) == 1 for s in suffixes):
        logits = forward(alternatives[0][:common])[-1].float()
        return (logits[suffixes[0][0]] - logits[suffixes[1][0]]).item()

    values = []
    for ids, suffix in zip(alternatives, suffixes):
        logits = forward(ids[:-1])[-len(suffix):].float().log_softmax(-1)
        values.append(logits[range(len(suffix)), suffix].sum().item())
    return values[0] - values[1]


def score_one(monitor, event, image_root, prefix, current_frame="post10"):
    """Run one teacher-forced forward pass on a loaded Guardian specialist monitor."""
    from vlm_specialists import guardian_prompt, make_camera_composite

    language = monitor.model.language_model
    result = []

    class _Scored(Exception):
        pass

    def score_generate(*, inputs_embeds, attention_mask, **kwargs):
        result.append(margin(monitor.torch, language, monitor.tokenizer, inputs_embeds, attention_mask, prefix))
        raise _Scored

    with ExitStack() as stack:
        images = [
            stack.enter_context(make_camera_composite(event, image_root, frame, ("agentview", "wrist")))
            for frame in ("before", current_frame)
        ]
        pixels, counts = monitor._prepare_images(images)
        with monitor.torch.inference_mode(), patch.object(language, "generate", score_generate):
            try:
                monitor.model.chat(
                    tokenizer=monitor.tokenizer,
                    question=guardian_prompt(event, monitor.thinking),
                    pixel_values=pixels,
                    num_patches_list=counts,
                    generation_config=dict(num_beams=1, max_new_tokens=1024, do_sample=False),
                    verbose=False,
                )
            except _Scored:
                pass
    if len(result) != 1 or not math.isfinite(result[0]):
        raise RuntimeError("Guardian did not return a finite margin")
    return result[0]

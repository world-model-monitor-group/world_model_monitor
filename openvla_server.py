"""OpenVLA action server, run with the separate env in third_party/openvla-env (Python 3.10,
torch 2.2.0, transformers 4.40.1, timm 0.9.10, tokenizers 0.19.1, tensorflow-cpu 2.15.0).

The simulator and the VPro transform stay in the main env (lerobot / mujoco 3.8); this process only
maps one perturbed agentview frame + instruction to one 7-D action. Protocol on stdin/stdout:
4-byte big-endian length + JSON header, then raw bytes (header["nbytes"]). No numpy pickles cross
the boundary (the two envs have different numpy majors).

Preprocessing and post-processing are copied from openvla/openvla experiments/robot (MIT):
  libero_utils.get_libero_image: img[::-1, ::-1]; resize_image: JPEG encode/decode, tf lanczos3
    antialias resize to 224;
  openvla_utils.get_vla_action: center_crop=True (crop_scale 0.9 area, tf.image.crop_and_resize),
    prompt "In: What action should the robot take to {task.lower()}?\nOut:", predict_action(
    unnorm_key, do_sample=False) in bfloat16;
  robot_utils.normalize_gripper_action(binarize=True) then invert_gripper_action.
OpenVLA uses only the third-person (agentview) camera and no proprio state.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

import numpy as np


def _log(*a):
    print("[openvla_server]", *a, file=sys.stderr, flush=True)


def read_msg(stream):
    head = stream.read(4)
    if len(head) < 4:
        return None, None
    (n,) = struct.unpack(">I", head)
    header = json.loads(stream.read(n))
    payload = stream.read(header.get("nbytes", 0)) if header.get("nbytes") else b""
    return header, payload


def write_msg(stream, header: dict, payload: bytes = b""):
    header = dict(header, nbytes=len(payload))
    raw = json.dumps(header).encode()
    stream.write(struct.pack(">I", len(raw)) + raw + payload)
    stream.flush()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--attn", default="auto", help="auto (flash_attention_2 on GPU, as in the OpenVLA reference; sdpa on CPU) | sdpa | eager")
    a = p.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import torch
    from PIL import Image
    from transformers import AutoModelForVision2Seq, AutoProcessor

    tf.config.set_visible_devices([], "GPU")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if a.attn == "auto":
        a.attn = "flash_attention_2" if device.type == "cuda" else "sdpa"
    # Reference: bfloat16 on GPU. CPU bf16 matmuls run single-threaded in torch 2.2, so the CPU
    # (plumbing-only) path uses float32; numbers from CPU runs are not reference-comparable.
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(a.checkpoint, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        a.checkpoint, attn_implementation=a.attn, torch_dtype=dtype,
        low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device)
    vla.eval()
    unnorm_key = a.suite
    if unnorm_key not in vla.norm_stats and f"{unnorm_key}_no_noops" in vla.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"
    assert unnorm_key in vla.norm_stats, (unnorm_key, list(vla.norm_stats))
    _log(f"loaded {a.checkpoint} attn={a.attn} dtype={dtype} unnorm_key={unnorm_key} device={device} in {time.time() - t0:.1f}s")

    def resize_image(img):
        img = tf.image.encode_jpeg(img)
        img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)
        img = tf.image.resize(img, (224, 224), method="lanczos3", antialias=True)
        return tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8).numpy()

    def center_crop(image: np.ndarray) -> Image.Image:
        x = tf.image.convert_image_dtype(tf.convert_to_tensor(image), tf.float32)[None]
        s = float(np.clip(np.sqrt(0.9), 0, 1))
        off = (1 - s) / 2
        boxes = tf.constant([[off, off, off + s, off + s]], tf.float32)
        x = tf.image.crop_and_resize(x, boxes, tf.range(1), (224, 224))[0]
        x = tf.image.convert_image_dtype(tf.clip_by_value(x, 0, 1), tf.uint8, saturate=True)
        return Image.fromarray(x.numpy()).convert("RGB")

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    write_msg(stdout, {"ok": True, "unnorm_key": unnorm_key, "attn": a.attn})
    while True:
        header, payload = read_msg(stdin)
        if header is None or header.get("cmd") == "quit":
            return 0
        raw = np.frombuffer(payload, np.uint8).reshape(header["shape"])  # lerobot pixels orientation
        img = np.ascontiguousarray(raw[::-1, ::-1])  # get_libero_image: rotate 180
        img = resize_image(img)
        image = center_crop(np.array(Image.fromarray(img).convert("RGB")))
        prompt = f"In: What action should the robot take to {header['task'].lower()}?\nOut:"
        inputs = processor(prompt, image).to(device, dtype=dtype)
        with torch.inference_mode():
            action = np.asarray(vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False), np.float64)
        action[..., -1] = np.sign(2 * action[..., -1] - 1)  # normalize_gripper_action(binarize=True)
        action[..., -1] = -action[..., -1]  # invert_gripper_action
        write_msg(stdout, {"action": action.tolist()})


if __name__ == "__main__":
    raise SystemExit(main())

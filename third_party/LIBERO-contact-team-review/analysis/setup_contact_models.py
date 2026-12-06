"""Fetch the pinned model and the model-specific runtime files for one Colab job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

SPECS = {
    "qwen7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
    "guardian-vanilla": ("paulpacaud/guardian-vanilla", "5246b6576f936b0802bbb0ece3e3363e15494518"),
    "guardian-thinking": ("paulpacaud/guardian-thinking", "ebad73bb2171d98be883bed614bde01f9386a8a9"),
    "ifailsense": ("ACIDE/FailSense-Calvin-2p-3b", "94d02cc3b8e54ed88d2ae4575f27f1722bf21db7"),
}
GUARDIAN_CODE = "a3d3fa36480f5be9fe085cc4ab7f679e82fa4033"
INTERNVL_CODE = "853e3a797a661694b1b8ece0cb72dc2b23e3dac9"
IFS_CODE = "0c71f564cece59816733a8d9ac58ee62b264bf8c"
IFS_BLOCK_SHA = "3b5240c999b675c9f78f01b8dac3f05003bbbd072ad8356fe3d78dbdbd2986f4"
IFS_BASE = "google/paligemma2-3b-mix-224"
IFS_BASE_REVISION = "8e40ab4cc5df93dfb7fd2fff754bcdff8b62ee78"
IFS_CHECKPOINT = "FS/FailSense-Calvin-2p-3b/components_epoch_10.pt"


def checkout(path, url, revision):
    if not (path / ".git").is_dir():
        subprocess.run(["git", "init", str(path)], check=True)
    if subprocess.run(["git", "-C", str(path), "cat-file", "-e", revision + "^{commit}"],
                      capture_output=True).returncode:
        subprocess.run(["git", "-C", str(path), "fetch", "--depth=1", url, revision], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)


def failsense_blocks(assets):
    archive = assets / "FS_blocks.zip"
    valid_archive = False
    if archive.exists():
        with archive.open("rb") as stream:
            valid_archive = hashlib.file_digest(stream, "sha256").hexdigest() == IFS_BLOCK_SHA
    if not valid_archive:
        url = "https://github.com/clemgris/I-FailSense/releases/download/models/FS_blocks.zip"
        with tempfile.TemporaryDirectory(dir=assets) as temp:
            downloaded = Path(temp) / archive.name
            subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(downloaded), url], check=True)
            with downloaded.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != IFS_BLOCK_SHA:
                    raise ValueError("I-FailSense feature-head archive hash differs from the pinned release.")
            downloaded.replace(archive)
    path = assets / IFS_CHECKPOINT
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z, z.open(IFS_CHECKPOINT) as src, path.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def setup(name, assets):
    from huggingface_hub import snapshot_download
    assets.mkdir(parents=True, exist_ok=True)
    repo_id, revision = SPECS[name]
    weights = assets / name
    metadata = {"model_id": repo_id, "revision": revision}
    if name == "ifailsense":
        # Upstream constructs this base by ID at default revision. Give its offline loader a
        # private cache whose default points to the pinned snapshot, independent of Hub main.
        cache = assets / "ifailsense-base-cache"
        base = Path(snapshot_download(IFS_BASE, revision=IFS_BASE_REVISION, cache_dir=cache,
                                      allow_patterns=["*.json", "*.model", "*.safetensors"],
                                      ignore_patterns=["*/*"]))
        ref = base.parents[1] / "refs" / "main"
        ref.parent.mkdir(exist_ok=True)
        ref.write_text(IFS_BASE_REVISION)
        snapshot_download(repo_id, revision=revision, local_dir=weights)
        checkout(assets / "I-FailSense", "https://github.com/clemgris/I-FailSense.git", IFS_CODE)
        failsense_blocks(assets)
        metadata.update(base_revision=IFS_BASE_REVISION, adapter_source=IFS_CODE, fs_blocks_sha256=IFS_BLOCK_SHA)
    elif name.startswith("guardian"):
        checkout(assets / "Guardian-FailCot", "https://github.com/paulpacaud/Guardian-FailCot.git", GUARDIAN_CODE)
        nshards = "00004" if name == "guardian-vanilla" else "00007"
        snapshot_download(repo_id, revision=revision, local_dir=weights, ignore_patterns=["*/*"],
                          allow_patterns=["*.json", "*.py", "*.model", "*.txt", "tokenizer*",
                                          f"model-*-of-{nshards}.safetensors"])
        code_files = ["configuration_internvl_chat.py", "configuration_intern_vit.py", "modeling_intern_vit.py",
                      "conversation.py", "preprocessor_config.json"]
        source = Path(snapshot_download("OpenGVLab/InternVL3-8B", revision=INTERNVL_CODE,
                                        allow_patterns=code_files))
        for filename in code_files:
            shutil.copyfile(source / filename, weights / filename)
        guardian = assets / "Guardian-FailCot" / "InternVL/internvl_chat/internvl/model/internvl_chat"
        shutil.copyfile(guardian / "modeling_internvl_chat.py", weights / "modeling_internvl_chat.py")
        if "wrap_llm_lora" not in (weights / "modeling_internvl_chat.py").read_text():
            raise RuntimeError("Guardian model code lacks the LoRA loader.")
        index = json.loads((weights / "model.safetensors.index.json").read_text())
        if not all((weights / shard).is_file() for shard in set(index["weight_map"].values())):
            raise RuntimeError("Guardian checkpoint is missing indexed inference shards.")
        metadata.update(adapter_source=GUARDIAN_CODE, internvl_helpers=INTERNVL_CODE)
    else:
        snapshot_download(repo_id, revision=revision, local_dir=weights, ignore_patterns=["*/*"],
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    with tempfile.NamedTemporaryFile(mode="w", dir=assets, delete=False) as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
    os.replace(stream.name, assets / f"{name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--model", choices=SPECS, required=True)
    args = parser.parse_args()
    setup(args.model, args.assets.resolve())

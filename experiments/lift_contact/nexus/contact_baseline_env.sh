#!/usr/bin/env bash
# Nexus equivalent of the pinned group's colab_setup.sh --openvla.
set -euo pipefail

export NEXUS_WORK="${NEXUS_WORK:-/fs/nexus-scratch/$USER/CMSC848N}"
export CONTACT_ROOT="${CONTACT_ROOT:-$NEXUS_WORK/contact_at_lift}"
export CONTACT_REPO="${CONTACT_REPO:-$CONTACT_ROOT/group_repo}"
export CONTACT_COMMIT=6b09820c449519bdfb8c7aeaa1d4f2167334534c
export HF_HOME="${HF_HOME:-$NEXUS_WORK/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$NEXUS_WORK/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$NEXUS_WORK/cache/uv-python}"
export TORCH_HOME="${TORCH_HOME:-$NEXUS_WORK/cache/torch}"
export LIBERO_CONFIG_PATH="$CONTACT_ROOT/libero_config"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
export WMM_LOCAL=1 MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false CMAKE_POLICY_VERSION_MINIMUM=3.5
if [[ -z ${HF_TOKEN_PATH:-} && ! -f "$HF_HOME/token" && -f "$HOME/.cache/huggingface/token" ]]; then
    export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi
if [[ $(uname -sm) != "Linux x86_64" || $CONTACT_ROOT != /* || $CONTACT_REPO != /* ]]; then
    echo "Run on x86-64 Linux with absolute CONTACT_ROOT and CONTACT_REPO paths." >&2
    exit 2
fi
mkdir -p "$CONTACT_ROOT" "$LIBERO_CONFIG_PATH" "$HF_HOME" "$UV_CACHE_DIR" "$TORCH_HOME"
exec 8>"$CONTACT_ROOT/baseline-setup.lock"
flock 8

# Publish the checkout only when the exact commit was fetched successfully.
if [[ ! -e $CONTACT_REPO ]]; then
    mkdir -p "$(dirname "$CONTACT_REPO")"
    checkout_tmp=$(mktemp -d "${CONTACT_REPO}.checkout.XXXXXX")
    (
        trap 'if [[ -d $checkout_tmp ]]; then rm -rf -- "$checkout_tmp"; fi' EXIT
        git init -q "$checkout_tmp"
        git -C "$checkout_tmp" remote add origin "${CONTACT_GROUP_URL:-https://github.com/world-model-monitor-group/world_model_monitor.git}"
        export GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes}"
        if ! git -C "$checkout_tmp" fetch --quiet --depth=1 origin "$CONTACT_COMMIT"; then
            if [[ -n ${CONTACT_GROUP_URL:-} ]]; then exit 1; fi
            git -C "$checkout_tmp" remote set-url origin git@github.com:world-model-monitor-group/world_model_monitor.git
            if ! git -C "$checkout_tmp" fetch --quiet --depth=1 origin "$CONTACT_COMMIT"; then
                echo "Group checkout failed. Set CONTACT_REPO to a pinned checkout or configure GitHub access on Nexus." >&2
                exit 1
            fi
        fi
        git -C "$checkout_tmp" checkout -q --detach "$CONTACT_COMMIT"
        mv -T "$checkout_tmp" "$CONTACT_REPO"
    )
fi
if [[ ! -e $CONTACT_REPO/.git || $(git -C "$CONTACT_REPO" rev-parse HEAD) != "$CONTACT_COMMIT" ]]; then
    echo "CONTACT_REPO must be a Git checkout of $CONTACT_COMMIT. Choose a fresh path or an existing pinned checkout." >&2
    exit 2
fi
if [[ -n $(git -C "$CONTACT_REPO" status --porcelain --untracked-files=no) ]]; then
    echo "The group checkout has tracked changes. Select a clean checkout through CONTACT_REPO." >&2
    exit 2
fi
GIT_TERMINAL_PROMPT=0 git -C "$CONTACT_REPO" submodule update --init --recursive
test -s "$CONTACT_REPO/third_party/LIBERO-VPro/runnable_settings/index.json"

if ! command -v uv >/dev/null; then
    if [[ ! -x "$CONTACT_ROOT/bootstrap/bin/uv" ]]; then
        python3 -m venv "$CONTACT_ROOT/bootstrap"
        "$CONTACT_ROOT/bootstrap/bin/python" -m pip install uv
    fi
    export PATH="$CONTACT_ROOT/bootstrap/bin:$PATH"
fi

# PyOpenGL loads OSMesa dynamically. Use a user-space copy when the OS has no Mesa runtime.
has_osmesa() {
    python3 -c 'from ctypes import CDLL; CDLL("libOSMesa.so.8")' >/dev/null 2>&1
}
if [[ -n ${CONTACT_MESA_LIBDIR:-} ]]; then
    export LD_LIBRARY_PATH="$CONTACT_MESA_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if ! has_osmesa; then
    mesa_prefix="$CONTACT_ROOT/native/mesa"
    if [[ ! -s "$mesa_prefix/lib/libOSMesa.so.8" ]]; then
        mkdir -p "$CONTACT_ROOT/native/bin"
        mamba="$CONTACT_ROOT/native/bin/micromamba"
        if [[ ! -x $mamba ]]; then
            archive=$(mktemp "$CONTACT_ROOT/native/micromamba.XXXXXX")
            curl --fail --location --retry 3 --silent --show-error \
                https://micro.mamba.pm/api/micromamba/linux-64/2.3.3 -o "$archive"
            tar -xjf "$archive" -C "$CONTACT_ROOT/native" bin/micromamba
            rm -- "$archive"
        fi
        MAMBA_ROOT_PREFIX="$CONTACT_ROOT/native/mamba" "$mamba" create -y -p "$mesa_prefix" \
            --override-channels -c conda-forge mesalib=25.0.5 glew cmake patchelf
    fi
    export LD_LIBRARY_PATH="$mesa_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CMAKE_PREFIX_PATH="$mesa_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    export PATH="$mesa_prefix/bin:$PATH"
    if ! has_osmesa; then
        echo "Cannot load libOSMesa.so.8. Point CONTACT_MESA_LIBDIR to the site's OSMesa library directory." >&2
        exit 2
    fi
fi

# The group starts its OpenVLA subprocess from this exact sibling .venv.
unset UV_PROJECT_ENVIRONMENT
uv sync --frozen --directory "$CONTACT_REPO" --python 3.12
uv sync --frozen --directory "$CONTACT_REPO/third_party/openvla-env" --python 3.10
baseline_python="$CONTACT_REPO/.venv/bin/python"
"$baseline_python" - <<'PY'
import json
import os
from pathlib import Path
import sysconfig
from huggingface_hub import snapshot_download

config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
root = Path(sysconfig.get_path("purelib")) / "libero/libero"
datasets = Path(os.environ["CONTACT_ROOT"]) / "data/libero_datasets"
datasets.mkdir(parents=True, exist_ok=True)
# Fetch the same public LIBERO scene assets once before the policy processes start together.
assets = Path(snapshot_download(repo_id="lerobot/libero-assets", repo_type="dataset",
                                revision="0b3ea86be5fe169d0fd036ae63d1070ec09e90f6",
                                local_dir=datasets.parent / "libero_assets"))
if not (root / "assets").exists():
    (root / "assets").symlink_to(assets, target_is_directory=True)
paths = {"benchmark_root": root, "bddl_files": root / "bddl_files", "init_states": root / "init_files",
         "assets": assets, "datasets": datasets}
# JSON is valid YAML, including for paths containing spaces.
config.with_suffix(".tmp").write_text(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
config.with_suffix(".tmp").replace(config)
from mujoco.osmesa import GLContext
context = GLContext(64, 64)
context.make_current()
context.free()
PY
flock -u 8
exec 8>&-
echo "LIBERO environment ready at $CONTACT_REPO ($CONTACT_COMMIT)."

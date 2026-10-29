#!/bin/bash
# One-time setup on a cluster node, with the repo's direnv environment loaded. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")"
: "${LIBERO_CONFIG_PATH:?load .envrc first (direnv allow)}"
: "${WMM_SCRATCH:?load .envrc first (direnv allow)}"

FP="/scratch/$USER/fp"  # FoundationPose clone, image and builds (outside the repo; see foundation_pose.py)
FP_COMMIT=a1b694b83e633c2cb6115b9063d940a687759392  # NVlabs/FoundationPose, unmodified
FP_IMAGE=docker://wenbowen123/foundationpose:latest  # NVlabs' prebuilt image (no registry digest)
FP_SIF_SHA256=3c705ded4862159358fb998ce7d4bb9103688d2ec0e297637f504d789118ffe3  # the image pulled 2026-10-28
FP_WEIGHTS="2023-10-28-18-33-37 2024-01-11-20-02-45"  # refiner, scorer
APPTAINER=/apps/common/software/apptainer/1.4.0/bin/apptainer
LIBERO_ASSETS="$HOME/.cache/libero/assets"

git submodule update --init
uv sync
uv sync --directory third_party/openvla-env
uv sync --directory third_party/ray-env

# LIBERO prompts with input() on first import unless this file exists; paths are absolute, so rerun after a Python bump.
root=$(ls -d "$PWD"/.venv/lib/python3.*/site-packages/libero/libero | head -1)
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $root
bddl_files: $root/bddl_files
init_states: $root/init_files
assets: $LIBERO_ASSETS
datasets: $WMM_SCRATCH/datasets
EOF

# FoundationPose
mkdir -p "$FP/torch_ext_compute80" "/scratch/$USER/tmp"
if [[ ! -d "$FP/FoundationPose/.git" ]]; then
  git clone https://github.com/NVlabs/FoundationPose.git "$FP/FoundationPose"
  git -C "$FP/FoundationPose" checkout --quiet "$FP_COMMIT"
fi
if [[ ! -f "$FP/foundationpose.sif" ]]; then
  APPTAINER_CACHEDIR="/scratch/$USER/apptainer_cache" APPTAINER_TMPDIR="/scratch/$USER/tmp" \
    "$APPTAINER" pull "$FP/foundationpose.sif" "$FP_IMAGE"
  echo "$FP_SIF_SHA256  $FP/foundationpose.sif" | sha256sum -c - \
    || echo "WARNING: $FP_IMAGE changed since the reported runs" >&2
fi
# the image does not ship mycpp; scratch purges by mtime, so rebuild it when missing
if ! ls "$FP"/mycpp_build/mycpp*.so >/dev/null 2>&1; then
  "$APPTAINER" exec --cleanenv --bind "/scratch/$USER" "$FP/foundationpose.sif" bash -c \
    "export PATH=/opt/conda/envs/my/bin:\$PATH; cmake -S $FP/FoundationPose/mycpp -B $FP/mycpp_build \
     -DPYTHON_EXECUTABLE=/opt/conda/envs/my/bin/python && make -C $FP/mycpp_build"
fi
for w in $FP_WEIGHTS; do
  # upstream readme: https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i
  [[ -f "$FP/FoundationPose/weights/$w/model_best.pth" ]] || echo "WARNING: put FoundationPose weights $w under $FP/FoundationPose/weights/" >&2
done

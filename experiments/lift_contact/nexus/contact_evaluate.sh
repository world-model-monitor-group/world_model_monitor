#!/usr/bin/env bash
# CPU environment/export/scoring jobs and one resumable GPU job per contact VLM.
set -euo pipefail
usage() { echo "Usage: $0 {env|export|model|score} /absolute/contact-root [model | filled-team.csv ...]" >&2; exit 2; }
(( $# >= 2 )) || usage
action=$1
root=$2
shift 2
case "$root" in /*) ;; *) usage ;; esac
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# Slurm runs a spool copy of this file with --chdir set to the frozen release.
if [[ -n ${SLURM_JOB_ID:-} && -f "$PWD/nexus/contact_results.py" ]]; then source_dir=$PWD; fi
repo=${CONTACT_REPO:-"$root/group_repo"}
baseline_python="$repo/.venv/bin/python"
venv="$root/venvs/contact-vlm"
python="$venv/bin/python"
helper="$source_dir/nexus/contact_results.py"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
work=${NEXUS_WORK:-/fs/nexus-scratch/$USER/CMSC848N}
export HF_HOME=${HF_HOME:-"$work/hf"}
if [[ -z "${HF_TOKEN_PATH:-}" && ! -f "$HF_HOME/token" && -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi

case "$action" in
  env|export) (( $# == 0 )) || usage ;;
  model)
    (( $# == 1 )) || usage
    case "$1" in qwen7b|guardian-vanilla|guardian-thinking|ifailsense) ;; *) usage ;; esac ;;
  score) ;;
  *) usage ;;
esac
mkdir -p "$root/locks"
lock=$action
if [[ $action == model ]]; then lock="model-$1"; fi
exec 9>"$root/locks/$lock.lock"
flock 9

if [[ $action == env ]]; then
  mkdir -p "$root/venvs" "$root/tools"
  export UV_CACHE_DIR=${UV_CACHE_DIR:-"$work/cache/uv"}
  export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-"$work/cache/uv-python"}
  uv_bin=$(command -v uv || true)
  if [[ -z $uv_bin ]]; then
    uv_bin="$root/tools/vlm-uv/bin/uv"
    if [[ ! -x $uv_bin ]]; then
      python3 -m venv "$root/tools/vlm-uv"
      "$root/tools/vlm-uv/bin/python" -m pip install uv
    fi
  fi
  if [[ ! -x $python ]]; then "$uv_bin" venv --python 3.11 "$venv"; fi
  "$uv_bin" pip install --python "$python" 'torch==2.5.1' 'torchvision==0.20.1' \
    'transformers==4.53.0' accelerate pillow 'numpy<2' 'peft==0.13.2' 'datasets==3.0.1' 'pyarrow==20.0.0' \
    'scikit-learn==1.5.2' 'timm==1.0.9' 'einops==0.8.0' 'sentencepiece==0.2.0'
  "$python" -c 'import torch, torchvision, transformers, peft, timm; assert torch.version.cuda, "Expected a CUDA-enabled torch build"'
  "$uv_bin" pip freeze --python "$python" > "$root/venvs/vlm_environment.tmp"
  mv "$root/venvs/vlm_environment.tmp" "$root/venvs/vlm_environment.txt"
  exit 0
fi

[[ -s "$root/baseline_run.txt" ]] || { echo "Missing completed baseline pointer: $root/baseline_run.txt" >&2; exit 1; }
IFS= read -r run < "$root/baseline_run.txt" || [[ -n $run ]]
case "$run" in /*) ;; *) echo "Expected an absolute baseline run path in baseline_run.txt" >&2; exit 1 ;; esac
if [[ $action == export ]]; then
  exec "$baseline_python" "$helper" export "$root" "$repo" "$run"
fi

for name in dataset results; do
  [[ -s "$root/$name.path" ]] || { echo "Missing $root/$name.path. Finish the export job first." >&2; exit 1; }
done
dataset=$(cat "$root/dataset.path")
results=$(cat "$root/results.path")
if [[ $(dirname "$dataset") != "$run" || $(dirname "$results") != "$run" ]]; then
  echo "Export paths and the raw baseline pointer disagree. Rerun the export job." >&2
  exit 1
fi
scripts=$(<"$results/tools.path")
if [[ $action == score ]]; then
  exec "$baseline_python" "$helper" score "$dataset" "$results" "$run/$scripts" "$@"
fi

model=$1
assets="$root/assets/$model"
[[ -f "$root/venvs/vlm_environment.txt" ]] || { echo "Finish the VLM environment job first." >&2; exit 1; }
cp "$root/venvs/vlm_environment.txt" "$results/vlm_environment-$model.txt"
if [[ $model == ifailsense ]]; then "$python" -c 'import datasets, pyarrow'; fi
if [[ ! -s "$assets/$model.json" ]]; then
  if ! "$python" "$run/$scripts/setup_contact_models.py" --assets "$assets" --model "$model"; then
    if [[ $model == ifailsense ]]; then
      echo "I-FailSense needs Hugging Face access to google/paligemma2-3b-mix-224. Check the setup error above." >&2
    fi
    exit 1
  fi
fi
# Measure image preparation from node-local storage, as in the reviewed Colab.
stage=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/wmm-contact-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -R "$dataset/." "$stage/"
(cd "$stage" && sha256sum --check --quiet SHA256SUMS)
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_OFFLINE=1
"$python" "$run/$scripts/run_contact_vlms.py" --repo "$repo" --dataset "$stage" \
  --model "$model" --assets "$assets" --out "$results/predictions"

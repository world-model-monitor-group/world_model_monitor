#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-guardian}
action=${2:-run}
case "$mode" in
  guardian) jobs=(0 1 4 5 8 9) ;;
  all) jobs=(0 1 4 5 8 9 2 6 10 3 7 11) ;;
  *) echo "Usage: bash run.sh {guardian|all} [prepare]" >&2; exit 2 ;;
esac
case "$action" in run|prepare) ;; *) exit 2 ;; esac
export WMM_MODEL_ASSETS=${WMM_MODEL_ASSETS:-"$PWD/weights"}
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$PWD/.uv-cache"}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-"$PWD/.uv-python"}
export TOKENIZERS_PARALLELISM=false
mkdir -p results "$WMM_MODEL_ASSETS"
exec 9>run.lock
flock -n 9 || { echo "Another runner is using this directory."; exit 1; }
if [[ "$action" == run ]]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv
fi
if [[ -n "${WMM_PYTHON:-}" ]]; then
  py="$WMM_PYTHON"
else
  if command -v uv >/dev/null; then uv_cmd=(uv)
  else
    if [[ ! -x .bootstrap/bin/uv ]]; then
      python3 -m venv .bootstrap
      .bootstrap/bin/python -m pip install uv
    fi
    uv_cmd=("$PWD/.bootstrap/bin/uv")
  fi
  if [[ ! -x .venv/bin/python ]]; then "${uv_cmd[@]}" venv --python 3.11 .venv; fi
  py="$PWD/.venv/bin/python"
  if [[ ! -f .venv/.smolvla-ready ]]; then
    "${uv_cmd[@]}" pip install --python "$py" -r requirements.txt
    "$py" -c "import torch, torchvision, transformers, peft, timm, datasets, pyarrow"
    touch .venv/.smolvla-ready
  fi
fi
if [[ "$action" == run ]]; then
  "$py" -c 'import re,torch; assert torch.cuda.is_available() and re.search(r"\bA100\b",torch.cuda.get_device_name()), "Start from an A100 compute allocation"'
fi
names=(guardian-vanilla guardian-thinking qwen7b ifailsense)
keys=(guardian_vanilla guardian_thinking qwen7b_ab ifailsense)
cuts=(10 5 20)
outputs=()
for job in "${jobs[@]}"; do
  index=$(( job % 4 ))
  model=${names[$index]}
  key=$(printf '%s_t%02d' "${keys[$index]}" "${cuts[job/4]}")
  outputs+=("results/$key")
  if [[ -s "results/$key/comparison.csv" && "$action" == run ]]; then continue; fi
  if [[ ! -s "$WMM_MODEL_ASSETS/$model.json" ]]; then
    "$py" setup_contact_models.py --assets "$WMM_MODEL_ASSETS" --model "$model"
  fi
  if [[ "$action" == prepare ]]; then continue; fi
  (
    export HF_HUB_OFFLINE=1
    export PYTHONPATH="$WMM_MODEL_ASSETS/Guardian-FailCot${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$model" == ifailsense ]]; then export HF_HUB_CACHE="$WMM_MODEL_ASSETS/ifailsense-base-cache"; fi
    "$py" -u a100_rollout_vlms.py "$job"
  )
done
if [[ "$action" == run ]]; then
  if [[ "$mode" == all ]]; then outputs+=("results/comparison.csv"); fi
  archive="SmolVLA_${mode}_results.tar.gz"
  tar -czf "$archive.tmp" "${outputs[@]}"
  mv "$archive.tmp" "$archive"
  echo "Send back $PWD/$archive"
fi

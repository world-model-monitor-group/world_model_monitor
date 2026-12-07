#!/bin/bash
#SBATCH --job-name=guardian05
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=guardian-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
models=(guardian-vanilla guardian-thinking)
model=${models[$SLURM_ARRAY_TASK_ID]}
work="/fs/nexus-scratch/$USER/CMSC848N"
weights="$work/specialist_monitors/models/$model"
repo="$work/specialist_monitors/external/Guardian-FailCot"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$work/hf" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "results/$model"
exec 9>"results/$model/run.lock"
flock -n 9 || { echo "Already running $model"; exit 1; }
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv | tee "results/$model/gpu.csv"
test "$(git -C "$repo" rev-parse HEAD)" = a3d3fa36480f5be9fe085cc4ab7f679e82fa4033
grep -q 'wrap_llm_lora' "$weights/modeling_internvl_chat.py"
"$work/venvs/vlm/bin/python" -u guardian_margin.py --data . --model "$model" --weights "$weights" --out "results/$model"

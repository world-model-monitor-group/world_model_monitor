#!/bin/bash
# Smoke-test LIBERO-plus (via lerobot's wrapper) on an ARC compute node.
#   sbatch scripts/smoke_libero_plus.sbatch
# Pass a perturbed task with:  sbatch --export=ALL,WMM_TASK_ID=1234 scripts/smoke_libero_plus.sbatch
#SBATCH --job-name=wmm_plus_smoke
#SBATCH --partition=normal_q
#SBATCH --account=adam_nguyen_2
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --propagate=NONE
#SBATCH --output=/scratch/%u/world_model_monitor/logs/plus_smoke_%j.out

cd "$HOME/Research/world_model_monitor" || exit 1
export WMM_LIBERO_VARIANT=plus
# Drop direnv state inherited from the submitting shell, or `direnv export` thinks .envrc is
# already loaded and exports nothing (verified: job 7849137 ran with an empty PYTHONPATH).
unset DIRENV_DIR DIRENV_FILE DIRENV_DIFF DIRENV_WATCHES
eval "$(direnv export bash)"
ulimit -v unlimited 2>/dev/null
echo "node: $(hostname)  ulimit -v soft=$(ulimit -Sv) hard=$(ulimit -Hv)  MUJOCO_GL=$MUJOCO_GL  MAGICK_HOME=$MAGICK_HOME"
echo "PYTHONPATH=$PYTHONPATH"
.venv/bin/python -u -X faulthandler scripts/smoke_libero_plus.py 2>&1 \
  | grep -vE "robosuite WARNING|UserWarning|warnings.warn|SyntaxWarning|robosuite_logs"
echo "smoke exit=${PIPESTATUS[0]}"

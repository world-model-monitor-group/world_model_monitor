#!/bin/bash
# Smoke-test lerobot's LIBERO wrapper on an ARC compute node.
#   sbatch scripts/smoke_lerobot_libero.sbatch
#SBATCH --job-name=wmm_lerobot_smoke
#SBATCH --partition=normal_q
#SBATCH --account=adam_nguyen_2
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --propagate=NONE
#SBATCH --output=/scratch/%u/world_model_monitor/logs/lerobot_smoke_%j.out

cd "$HOME/Research/world_model_monitor" || exit 1
# Drop direnv state inherited from the submitting shell, or `direnv export` thinks .envrc is
# already loaded and exports nothing (verified: job 7849137 ran with an empty PYTHONPATH).
unset DIRENV_DIR DIRENV_FILE DIRENV_DIFF DIRENV_WATCHES
eval "$(direnv export bash)"
ulimit -v unlimited 2>/dev/null
echo "node: $(hostname)  ulimit -v soft=$(ulimit -Sv) hard=$(ulimit -Hv)  MUJOCO_GL=$MUJOCO_GL"
.venv/bin/python -u -X faulthandler scripts/smoke_lerobot_libero.py 2>&1 \
  | grep -vE "robosuite WARNING|UserWarning|warnings.warn"
echo "smoke exit=${PIPESTATUS[0]}"

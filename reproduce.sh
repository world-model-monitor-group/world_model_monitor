#!/bin/bash
# Full GPU end-to-end reproduction: scripted events, 100 SmolVLA rollouts (5 trials/task),
# pose/proprioception/policy/VLM monitors, unified.csv, LaTeX tables, and PDF/PNG figures.
# Run on a Linux GPU node with .envrc loaded (or set WMM_LOCAL=1 for a single GPU).
set -euo pipefail
cd "$(dirname "$0")"
: "${LIBERO_CONFIG_PATH:?load .envrc first (direnv allow)}"

EVENTS=data/events  # step A output; preserved if already present
MAIN=(uv run --no-sync python)
if [[ "${WMM_LOCAL:-}" == "1" ]]; then
  DRIVER=("${MAIN[@]}")
else
  DRIVER=(uv run --no-sync --project third_party/ray-env python)
fi
VLM_ASSETS="${WMM_VLM_ASSETS:-/scratch/$USER/world_model_monitor/vlm_assets}"
GUARDIAN_PY="${WMM_GUARDIAN_PYTHON:-$VLM_ASSETS/guardian-env/bin/python}"
GUARDIAN_ARGS=()
[[ -x "$GUARDIAN_PY" ]] && GUARDIAN_ARGS=(--guardian-python "$GUARDIAN_PY")

if [[ -e "$EVENTS" ]]; then
  echo "== A gen_events.py: $EVENTS exists, kept (move it away to rebuild)"
else
  echo "== A gen_events.py"
  "${DRIVER[@]}" gen_events.py
fi

echo "== B libero_baseline.py (SmolVLA, 5 trials/task, Normal + 0.5 s delay = 100 episodes)"
"${DRIVER[@]}" libero_baseline.py --policies smolvla --settings Normal B1.delay0.5s_agent --trials 5

for step in C:oracle D:oracle_degraded E:foundation_pose F:oracle_rollouts G:policy_monitor; do
  echo "== ${step%%:*} ${step#*:}.py"
  "${DRIVER[@]}" "${step#*:}.py"
done

LIBERO_RUN=$(ls -1dt outputs/libero_baseline/* | head -n 1)
OR_RUN=$(ls -1dt outputs/oracle_rollouts/* | head -n 1)
PM_RUN=$(ls -1dt outputs/policy_monitor/* | head -n 1)
OE_RUN=$(ls -1dt outputs/oracle/* | head -n 1)
FP_RUN=$(ls -1dt outputs/foundation_pose/* | head -n 1)
VLM_DS="data/rollout_grasps"
VLM_ROLL="outputs/vlm_rollouts"
VLM_EVENTS="outputs/vlm_events"

echo "== H oracle_rollouts.py export (310 SmolVLA attempts with live RGB frames)"
rm -rf "$VLM_DS"
"${MAIN[@]}" oracle_rollouts.py export "$LIBERO_RUN" "$VLM_DS"

echo "== I unified.py run-vlms (rollouts + scripted events)"
"${DRIVER[@]}" unified.py run-vlms --dataset "$VLM_DS" --assets "$VLM_ASSETS" --out "$VLM_ROLL" "${GUARDIAN_ARGS[@]}"
"${DRIVER[@]}" unified.py run-vlms --dataset "$EVENTS" --assets "$VLM_ASSETS" --out "$VLM_EVENTS" "${GUARDIAN_ARGS[@]}"

echo "== J unified.py build -> results/unified.csv"
"${MAIN[@]}" unified.py build \
  --oracle-rollouts "$OR_RUN" \
  --policy-monitor "$PM_RUN" \
  --vlm-dataset "$VLM_DS" \
  --vlm-rollouts "$VLM_ROLL" \
  --oracle-events "$OE_RUN" \
  --foundation-pose "$FP_RUN" \
  --vlm-events "$VLM_EVENTS" \
  --events-data "$EVENTS" \
  --out .

echo "== K render LaTeX tables and figures from results/unified.csv"
"${MAIN[@]}" table_a.py --csv results/unified.csv --out results
"${MAIN[@]}" table_b.py --csv results/unified.csv --out results
"${MAIN[@]}" table_policy.py --csv results/unified.csv --out results
"${MAIN[@]}" fig_table_a.py --csv results/unified.csv --out results
"${MAIN[@]}" fig_table_b_drops.py --csv results/unified.csv --out results
"${MAIN[@]}" fig_policy_vlm_cal.py --csv results/unified.csv --out results

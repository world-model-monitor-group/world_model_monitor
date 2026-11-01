#!/bin/bash
# Steps A-G of README.md: data/events (only if absent), then every deliverable's results/.
# Run from a cluster node with the repo's direnv environment loaded. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
: "${LIBERO_CONFIG_PATH:?load .envrc first (direnv allow)}"

EVENTS=data/events  # step A output; never overwritten here
STEPS=(B:libero_baseline C:oracle D:oracle_degraded E:foundation_pose F:oracle_rollouts G:policy_monitor)  # step:script, in order
DRIVER=(uv run --no-sync --project third_party/ray-env python)

if [[ -e "$EVENTS" ]]; then
  echo "== A gen_events.py: $EVENTS exists, kept (move it away to rebuild it)"
else
  echo "== A gen_events.py"
  "${DRIVER[@]}" gen_events.py
fi
for step in "${STEPS[@]}"; do
  echo "== ${step%%:*} ${step#*:}.py"
  "${DRIVER[@]}" "${step#*:}.py"
done

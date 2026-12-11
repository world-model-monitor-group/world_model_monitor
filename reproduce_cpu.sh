#!/bin/bash
# Reproduce all paper tables, figures, and results/unified.csv on CPU from GitHub Release v1.0-data.
#
# Usage:
#   bash reproduce_cpu.sh                      # downloads v1.0-data to /tmp/wmm_v1_data
#   bash reproduce_cpu.sh /path/to/release_dir # uses already-downloaded v1.0-data archives
#
# Requires only Python 3.11+ with numpy, pandas, jinja2, and matplotlib (or uv).
set -euo pipefail
cd "$(dirname "$0")"

REPO_SLUG="world-model-monitor-group/world_model_monitor"
TAG="v1.0-data"
DATA_DIR="${1:-/tmp/wmm_v1_data}"
WORK_DIR="${WMM_CPU_WORK:-/tmp/wmm_cpu_repro}"

if command -v uv >/dev/null 2>&1; then
  PY=(uv run --no-project --with numpy --with pandas --with jinja2 --with matplotlib python3)
else
  PY=(python3)
fi

mkdir -p "$DATA_DIR"
NEED_FILES=(
  monitor_predictions.tar.gz
  smolvla_rollouts_states.tar.gz
  smolvla_rollouts_vlm_dataset.tar
  scripted_events_251.tar
)

missing=0
for f in "${NEED_FILES[@]}"; do
  [[ -f "$DATA_DIR/$f" ]] || missing=1
done

if [[ "$missing" -eq 1 ]]; then
  echo "== Downloading $TAG assets into $DATA_DIR"
  if command -v gh >/dev/null 2>&1; then
    gh release download "$TAG" --repo "$REPO_SLUG" --dir "$DATA_DIR" --clobber
  else
    for f in "${NEED_FILES[@]}" SHA256SUMS.txt; do
      curl -fL "https://github.com/$REPO_SLUG/releases/download/$TAG/$f" -o "$DATA_DIR/$f"
    done
  fi
fi

if [[ -f "$DATA_DIR/SHA256SUMS.txt" ]]; then
  echo "== Verifying SHA256SUMS.txt"
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$DATA_DIR" && sha256sum -c SHA256SUMS.txt)
  else
    (cd "$DATA_DIR" && shasum -a 256 -c SHA256SUMS.txt)
  fi
fi

rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR/cpu_out" "$WORK_DIR/vlm_ds"

echo "== Extracting release archives into $WORK_DIR"
tar -xzf "$DATA_DIR/smolvla_rollouts_states.tar.gz" -C "$WORK_DIR"
tar -xzf "$DATA_DIR/monitor_predictions.tar.gz" -C "$WORK_DIR"
tar -xf "$DATA_DIR/smolvla_rollouts_vlm_dataset.tar" -C "$WORK_DIR" \
  smolvla_rollouts_vlm_dataset/inputs.jsonl smolvla_rollouts_vlm_dataset/labels.jsonl
tar -xf "$DATA_DIR/scripted_events_251.tar" -C "$WORK_DIR" \
  scripted_events_251/inputs.jsonl scripted_events_251/labels.jsonl \
  scripted_events_251/poses.jsonl scripted_events_251/ambiguous.jsonl

echo "== Re-running oracle.py on 251 scripted events (CPU)"
WMM_LOCAL=1 "${PY[@]}" oracle.py \
  --data "$WORK_DIR/scripted_events_251" \
  --out "$WORK_DIR/cpu_out"

echo "== Re-running oracle_rollouts.py on 100 SmolVLA episodes (CPU)"
WMM_LOCAL=1 "${PY[@]}" oracle_rollouts.py \
  --libero "$WORK_DIR/smolvla_rollouts" \
  --data "$WORK_DIR/scripted_events_251" \
  --out "$WORK_DIR/cpu_out"

echo "== Re-running policy_monitor.py on 100 SmolVLA episodes (CPU)"
WMM_LOCAL=1 "${PY[@]}" policy_monitor.py \
  --libero "$WORK_DIR/smolvla_rollouts" \
  --out "$WORK_DIR/cpu_out"

OE_RUN=$(ls -1dt "$WORK_DIR"/cpu_out/outputs/oracle/* | head -n 1)
OR_RUN=$(ls -1dt "$WORK_DIR"/cpu_out/outputs/oracle_rollouts/* | head -n 1)
PM_RUN=$(ls -1dt "$WORK_DIR"/cpu_out/outputs/policy_monitor/* | head -n 1)

echo "== Building unified.csv (including 2-fold VLM calibration on CPU)"
"${PY[@]}" unified.py build \
  --oracle-rollouts "$OR_RUN" \
  --policy-monitor "$PM_RUN" \
  --vlm-dataset "$WORK_DIR/smolvla_rollouts_vlm_dataset" \
  --vlm-rollouts "$WORK_DIR/monitor_predictions/vlm_rollouts_smolvla" \
  --oracle-events "$OE_RUN" \
  --foundation-pose "$WORK_DIR/monitor_predictions/foundation_pose" \
  --vlm-events "$WORK_DIR/monitor_predictions/vlm_events_251" \
  --events-data "$WORK_DIR/scripted_events_251" \
  --out "$WORK_DIR/reproduced"

OUT_RES="$WORK_DIR/reproduced/results"
echo "== Rendering LaTeX tables and PDF/PNG figures"
"${PY[@]}" table_a.py --csv "$OUT_RES/unified.csv" --out "$OUT_RES"
"${PY[@]}" table_b.py --csv "$OUT_RES/unified.csv" --out "$OUT_RES"
"${PY[@]}" table_policy.py --csv "$OUT_RES/unified.csv" --out "$OUT_RES"
"${PY[@]}" fig_table_a.py --csv "$OUT_RES/unified.csv" --out "$OUT_RES"
"${PY[@]}" fig_table_b_drops.py --csv "$OUT_RES/unified.csv" --out "$OUT_RES"
"${PY[@]}" fig_policy_vlm_cal.py --csv "$OUT_RES/unified.csv" --out "$OUT_RES"

echo "== Checking numerical parity against committed results/unified.csv"
"${PY[@]}" - "$OUT_RES/unified.csv" "results/unified.csv" <<'EOF'
import csv, math, sys

def load(path):
    with open(path, newline="") as fh:
        return {
            (r["table"], r["subject"], r["condition"], r["group"], r["cutoff_steps"], r["metric"]): r
            for r in csv.DictReader(fh)
        }

new, ref = load(sys.argv[1]), load(sys.argv[2])
assert set(new) == set(ref), f"key mismatch: extra={set(new)-set(ref)} missing={set(ref)-set(new)}"
for key, rn in new.items():
    rr = ref[key]
    assert rn["n"] == rr["n"], f"{key}: n {rn['n']} != {rr['n']}"
    tol = 5e-3 if key[-1] == "decision_ready_s" else 1e-5
    for col in ("value", "ci_low", "ci_high"):
        if rn[col] == "" and rr[col] == "":
            continue
        assert math.isclose(float(rn[col]), float(rr[col]), abs_tol=tol), (
            f"{key} {col}: {rn[col]} != {rr[col]} (tol={tol})"
        )
print(f"PASS: verified {len(new)} rows in {sys.argv[1]} match {sys.argv[2]}")
EOF

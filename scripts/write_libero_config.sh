#!/bin/bash
# Write $LIBERO_CONFIG_PATH/config.yaml from the live venv.
#
# LIBERO calls input() on first import if this file is missing, and the paths are absolute,
# so they go stale whenever the venv's Python version changes (3.11 -> 3.12 did exactly that).
# Run after `uv sync` or any Python bump:   bash scripts/write_libero_config.sh
# Requires .envrc to be loaded (LIBERO_CONFIG_PATH, WMM_SCRATCH).
set -euo pipefail
cd "$(dirname "$0")/.."

: "${LIBERO_CONFIG_PATH:?load .envrc first (direnv allow)}"
: "${WMM_SCRATCH:?load .envrc first (direnv allow)}"

if [[ "${WMM_LIBERO_VARIANT:-standard}" == "plus" ]]; then
  # LIBERO-plus: the checkout itself is the package (via third_party/libero_plus_shim).
  root="$PWD/third_party/LIBERO-plus/libero/libero"
  [[ -d "$root/assets" ]] || echo "WARNING: $root/assets missing; unzip Sylvest/LIBERO-plus assets.zip there (6.4 GB)" >&2
else
  root=$(.venv/bin/python -c "import libero.libero as m, os; print(os.path.dirname(os.path.abspath(m.__file__)))" 2>/dev/null </dev/null || true)
  if [[ -z "$root" ]]; then
    # The import above prompts if the config is missing; fall back to locating the package on disk.
    root=$(ls -d .venv/lib/python3.*/site-packages/libero/libero | head -1)
    root="$PWD/$root"
  fi
fi

assets="$HOME/.cache/libero/assets"                       # hf-libero downloads its pack here
[[ "${WMM_LIBERO_VARIANT:-standard}" == "plus" ]] && assets="$root/assets"
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $root
bddl_files: $root/bddl_files
init_states: $root/init_files
assets: $assets
datasets: $WMM_SCRATCH/datasets
EOF
echo "wrote $LIBERO_CONFIG_PATH/config.yaml:"
cat "$LIBERO_CONFIG_PATH/config.yaml"

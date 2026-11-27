# Running without the cluster (Google Colab)

The Ray driver (`third_party/ray-env/cluster.py`) is bound to ARC: it submits to the shared cluster's address,
expects its Mesa module and its Python 3.11 environment. Every deliverable has a no-Ray path underneath it, and
`WMM_LOCAL=1` makes the drivers use it: `results.run_local` runs the same `{name: argv}` jobs one after another in
the current environment's Python, with the same logs in the same place. `oracle.launch` (steps C–G) and the
`libero_baseline.py` driver (step B: one process per policy, in sequence) both honour it. Nothing else changes, so a
run made this way has the same `run.json`, unit files and tables as a cluster run; it is not bit-identical to the
reported runs because the GPU differs.

`docs/colab.ipynb` is the notebook (open it in Colab from GitHub). The shell equivalent:

```bash
git clone --recurse-submodules -b <branch> https://github.com/adamtrnguyen/world_model_monitor.git
cd world_model_monitor
bash colab_setup.sh [--openvla]        # OSMesa, uv, the envs, .libero/config.yaml; writes colab_env.sh
source colab_env.sh                    # MUJOCO_GL=osmesa, LIBERO_CONFIG_PATH, WMM_LOCAL=1, ...
export HF_HOME=/content/hf OUT=/content/drive/MyDrive/wmm

uv run --no-sync python libero_baseline.py check $OUT/check --tasks 0 --settings Normal      # smoke test
uv run --no-sync python libero_baseline.py --out $OUT --settings Normal,B1.freeze_agent B1.delay1_agent
uv run --no-sync python policy_monitor.py  --libero $OUT/outputs/libero_baseline/<run_id> --out $OUT
uv run --no-sync python oracle_rollouts.py --libero $OUT/outputs/libero_baseline/<run_id> --out $OUT --data data/events
```

Tables land in `$OUT/results/`; copy the `policy_monitor*` and `oracle_rollouts*` files into the repo's `results/`.

## GPU

| GPU | Policies | Why |
|---|---|---|
| T4 (free tier, 15 GB, Turing) | SmolVLA | OpenVLA-7B peaks at 15.6 GB in bfloat16 and its pinned flash-attention wheel needs Ampere or newer |
| L4 (24 GB), A100 (40/80 GB) | both | |

SmolVLA alone gives the plan, step and motion terms; the entropy term needs OpenVLA.

## What differs from a cluster run

- One process per policy instead of eight plus four, so a 3-setting, 10-task, 1-trial run takes hours, not one.
  The smoke test prints per-episode timings; multiply by the episode count (`policies × settings × tasks × trials`).
- Rendering is the same CPU OSMesa path (`libosmesa6` from apt instead of ARC's Mesa module).
- `--run-dir <run>` resumes after a disconnect; finished episodes are skipped. Keep `--out` on Drive.
- The run also saves every step's camera frames to `frames/` for the VLM monitors. Check the size of the smoke
  test's `frames/` folder against your free Drive space before a long run; `--no-frame-log` turns it off.
- `setup.sh`'s FoundationPose part (apptainer image, CUDA extension) is not done, so step E does not run here.
- `colab_env.sh` and `.libero/` are generated per machine and gitignored.

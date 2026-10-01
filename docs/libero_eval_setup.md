# LIBERO evaluation setup

Target machine: **VT ARC (Tinkercliffs)**. The Mac is for editing only. MuJoCo and robosuite do
import on Apple Silicon, but the official LIBERO pins (Python 3.8, numpy 1.22.4,
transformers 4.21.1) do not build there, the Mac has no disk headroom for the multi-GB datasets,
and the official stack wants EGL headless rendering, which is Linux-only.

Evidence marks follow `~/.claude/CLAUDE.md` §2: **observed** = read in a tool result this session
(file or URL cited); **inferred** = follows from something observed; **recalled** = from memory,
not looked up.

## 1. What LIBERO is, in one paragraph

LIBERO (Liu et al., NeurIPS 2023 Datasets & Benchmarks, <https://arxiv.org/abs/2306.03310>) is a
lifelong imitation-learning benchmark of 130 tabletop manipulation tasks on a Franka Panda in
robosuite + MuJoCo. Tasks are grouped into four suites: `libero_spatial`, `libero_object`,
`libero_goal` (10 tasks each, one controlled distribution shift per suite) and `libero_100`,
split into `libero_90` (pretraining) and `libero_10` (downstream lifelong learning).
*observed*: README of the official repo, cloned at `third_party/LIBERO`.

## 2. Repositories in this project

| Path | What | Why it is here |
| --- | --- | --- |
| `third_party/LIBERO` | Official benchmark, `Lifelong-Robot-Learning/LIBERO` @ `8f1084e` (2025-03-15) | Reference source; fork target if we need to patch env/observables. |
| `third_party/LIBERO-PRO` | `Zxy-MLlab/LIBERO-PRO` @ `eafdb80` (2026-03-23) | Perturbed evaluation suites (object / position / language / task / environment shifts). Same runtime as LIBERO, adds BDDL + init files and `perturbation.py`. |
| PyPI `hf-libero` | HuggingFace's packaged fork of LIBERO (`huggingface/LIBERO`) | The runtime dependency. Fixes the packaging bug below and allows mujoco 3.x. |

Both submodules are *observed* (cloned on ARC this session; commit hashes from `git log -1`).

### Why not an editable install of `third_party/LIBERO`?

*observed*: `third_party/LIBERO/setup.py` uses `find_packages()` filtered to names starting with
`libero`, but the top-level `libero/` directory has no `__init__.py`, so `find_packages()`
returns nothing and the built wheel's `top_level.txt` is empty. A non-editable install (which is
what `uv add` from git produces) installs **zero modules**; `import libero` fails. The upstream
instructions only work because a legacy editable install puts the repo root on `sys.path`.
`hf-libero` ships a real package (`libero/` with `bddl_files`, `init_files`, `envs`, `benchmark`
inside site-packages), *observed* from its wheel contents on ARC.

*observed* from `https://raw.githubusercontent.com/huggingface/LIBERO/main/pyproject.toml`:
`hf_libero 0.1.4` pins `robosuite==1.4.0`, `bddl==1.0.1`, `robomimic==0.2.0`,
`mujoco>=3.0.0,<3.9.0`, `gymnasium>=0.29.0`, and depends on `hf-egl-probe` for headless GL.

### Version-compatibility facts measured this session

| Combination | Result | Evidence |
| --- | --- | --- |
| robosuite 1.5.2 + mujoco 3.14.0 | **broken**: `AssertionError` in `binding_utils.get_joint_qpos_addr` because `np.int32 in (mjtJoint.mjJNT_HINGE, ...)` is `False` under mujoco ≥ 3.13 enum bindings | *observed*, reproduced on Mac |
| robosuite 1.5.2 + mujoco 3.13.0 | broken, same check | *observed* |
| robosuite 1.5.2 + mujoco 3.3.7 | enum check passes | *observed* |
| robosuite 1.4.0 + mujoco 2.3.7 on macOS 15 | `import mujoco` fails: `cgl.py` dlopens `/System/Library/OpenGL.framework/OpenGL`, which no longer exists | *observed* |
| robosuite 1.4.0 (LIBERO's pin) | does **not** declare its `termcolor` dependency | *observed*, `ModuleNotFoundError` in a clean env |
| LIBERO `requirements.txt` on Python 3.10/3.11 arm64 | `transformers==4.21.1` → `tokenizers==0.12.1` has no wheel and its Rust build fails; `wandb==0.13.1` → `pathtools` needs the removed `imp` module on 3.12+ | *observed* |

Conclusion (*inferred*): use `hf-libero` on Linux with mujoco 3.x in the `<3.9` range it pins;
do not try to satisfy the upstream `requirements.txt` on a modern Python.

## 3. Install on ARC

```bash
ssh tc2                                   # jump via h3_tail is in ~/.ssh/config
cd ~/Research/world_model_monitor
git submodule update --init               # LIBERO + LIBERO-PRO sources (~1.1 GB)
direnv allow                              # .envrc: scratch caches, MUJOCO_GL=egl, LIBERO_CONFIG_PATH
uv sync                                   # Python 3.11 (.python-version), deps from pyproject
```

`.envrc` (*observed*, written this session) puts `UV_CACHE_DIR`, `HF_HOME`, `TORCH_HOME` and the
dataset root `$WMM_SCRATCH/datasets` under `/scratch/$USER`, sets `MUJOCO_GL=egl` and
`PYOPENGL_PLATFORM=egl`, and sets `LIBERO_CONFIG_PATH=$PWD/.libero` so LIBERO writes its path
config into the repo instead of `~/.libero`.

**Scratch purges by mtime.** Anything rsynced in with `-a` keeps its old mtime and can be swept the
same night. `touch` after transfer, or re-download. Treat `/scratch` as rebuild input.

### LIBERO's path config

*observed* in `libero/libero/__init__.py`: on first import LIBERO looks for
`$LIBERO_CONFIG_PATH/config.yaml` (default `~/.libero/config.yaml`). If absent it **calls
`input()`** asking whether to use a custom dataset path, which hangs a non-interactive job. Write
the file before the first import:

```yaml
# .libero/config.yaml   (keys are the ones get_libero_path() asserts on)
benchmark_root: <site-packages>/libero/libero
bddl_files:     <site-packages>/libero/libero/bddl_files
init_states:    <site-packages>/libero/libero/init_files
assets:         <site-packages>/libero/libero/assets
datasets:       /scratch/<user>/world_model_monitor/datasets
```

Point `bddl_files` / `init_states` at `third_party/LIBERO-PRO/libero/libero/{bddl_files,init_files}`
to evaluate on the perturbed suites instead (they are supersets of the originals: *observed*,
directory listing contains `libero_10`, `libero_goal_with_mug`, `libero_object_temp_x0.3`, …).

## 4. Datasets

*observed* in `benchmark_scripts/download_libero_datasets.py` and `libero/libero/utils/download_utils.py`:

```bash
uv run python third_party/LIBERO/benchmark_scripts/download_libero_datasets.py \
    --datasets libero_10 --use-huggingface --download-dir "$WMM_SCRATCH/datasets"
```

- `--datasets` ∈ `{all, libero_goal, libero_spatial, libero_object, libero_100}`; `libero_100`
  contains both `libero_90` and `libero_10`.
- `--use-huggingface` pulls from `yifengzhu-hf/LIBERO-datasets` via `huggingface_hub.snapshot_download`.
  Without it the script uses UT Box links that the code itself warns "may expire soon" and prompts
  interactively.
- Integrity check expects **10 `.hdf5` files per suite** (90 for `libero_90`), one per task.
- Sizes: not measured this session. Download and record them here.

Each task file is a robomimic-format HDF5 of 50 human teleop demos (*recalled*; verify with
`h5py` once downloaded and replace this line with the observed keys and counts).

## 5. How a policy is evaluated

Everything below is *observed* from `libero/lifelong/metric.py`, `libero/lifelong/evaluate.py`,
`libero/libero/envs/env_wrapper.py` and `libero/configs/**.yaml` at `third_party/LIBERO`.

### Environment construction

```python
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_10"]()
task  = suite.get_task(0)
bddl  = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env   = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
env.seed(seed); env.reset()
init_states = suite.get_task_init_states(0)        # torch.load of init_files/<suite>/<task>.pruned_init
obs = env.set_init_state(init_states[k])           # fixed benchmark initial MuJoCo state k
for _ in range(5): obs, r, done, info = env.step(np.zeros(7))   # settle physics
```

`ControlEnv` defaults (`env_wrapper.py`): robot `Panda`, controller `OSC_POSE` (7-D action:
Δpos(3), Δrot(3), gripper(1)), `control_freq=20`, `horizon=1000`, cameras
`["agentview", "robot0_eye_in_hand"]` at `camera_heights=camera_widths=128`, offscreen renderer
only, sparse reward (+1 on success, README).

### Protocol (`evaluate_one_task_success`)

| Setting | Value | Source |
| --- | --- | --- |
| Episodes per task | `eval.n_eval = 20` | `configs/eval/default.yaml` |
| Parallel envs | `eval.num_procs = 20`, `use_mp: true` → `SubprocVectorEnv` | same |
| Max steps per episode | `eval.max_steps = 600` | same (`evaluate.py` hard-codes `env_num = 20`) |
| Init states | episode *i* uses `init_states[i % len(init_states)]` | `metric.py` |
| Settle | 5 zero-action steps after `set_init_state` | `metric.py` |
| Success | `done` from the env, which is `env._check_success()` = BDDL goal predicates all true | `env_wrapper.check_success`, `bddl_base_domain.py` |
| Success rate | `num_success / n_eval` per task | `metric.py` |
| Image size | `data.img_h = img_w = 128` | `configs/data/default.yaml` |
| Policy inputs | `agentview_rgb ← agentview_image`, `eye_in_hand_rgb ← robot0_eye_in_hand_image`, `gripper_states ← robot0_gripper_qpos`, `joint_states ← robot0_joint_pos` | `configs/data/default.yaml: obs_key_mapping` |

An episode counts as a success the first step `done` is true; the loop breaks when all parallel
envs are done or `max_steps` is reached.

VLA papers that report LIBERO numbers (OpenVLA, π0, …) generally use their own harness built on
the same `OffScreenRenderEnv`, with suite-specific horizons and 50 episodes per task
(*recalled*; see the research notes appended below for sourced values).

### Lifelong-learning metrics (`libero/lifelong/main.py`)

After learning task *k*, the agent is evaluated on tasks `0..k`, filling row *k* of a success
confusion matrix `S_conf_mat[k][j]`. The paper derives from it:

- **FWT** (forward transfer): how well task *k* is learned, from the per-epoch success AUC `S_fwd[k]`.
- **NBT** (negative backward transfer): drop on earlier tasks after learning later ones.
- **AUC**: area under the success curve across the sequence.

Exact formulas are in the paper, §4 (*recalled*; `main.py` stores `S_conf_mat`, `L_conf_mat`,
`S_fwd`, `L_fwd` in `result.pt`, *observed*).

For this project the only metric we need from the harness is the **per-task success rate**;
monitoring metrics are defined in `docs/pose_tracking_justification.md`.

## 6. Observations available to a monitor (ground-truth poses)

*observed* in `libero/libero/envs/bddl_base_domain.py` (`_setup_observables`,
`_create_obj_sensors`): for every object `obj` declared in the BDDL file the env registers
sensors in the `"object"` modality:

| Key | Shape | Meaning |
| --- | --- | --- |
| `<obj>_pos` | (3,) | world-frame position |
| `<obj>_quat` | (4,) | world-frame orientation (xyzw after `convert_quat`) |
| `<obj>_to_robot0_eef_pos` | (3,) | object position in the end-effector frame |
| `<obj>_to_robot0_eef_quat` | (4,) | object orientation in the end-effector frame |

Plus robosuite's standard proprioception: `robot0_eef_pos` (3,), `robot0_eef_quat` (4,),
`robot0_joint_pos` (7,), `robot0_gripper_qpos` (2,), and the camera images. The env also exposes
`env.obj_of_interest` (the BDDL `:obj_of_interest` list) and `env.get_sim_state()` (flattened
MuJoCo qpos/qvel) for exact replay.

These are the signals the pose-tracking monitor compares against the world model's predictions.
They cost nothing extra: they are computed from `sim.data` every step regardless of whether
images are rendered.

## 7. BDDL task files

*observed*: `third_party/LIBERO/libero/libero/bddl_files/<suite>/<TASK>.bddl`. One file per task,
PDDL-like. Example `libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl`:

- `(:language ...)` the instruction string
- `(:regions ...)` named sampling regions on fixtures with `(:ranges ...)` x/y bounds and `(:yaw_rotation ...)`
- `(:fixtures ...)` static scene elements (`kitchen_table`, `flat_stove_1`)
- `(:objects ...)` movable objects (`chefmate_8_frypan_1`, `moka_pot_1`)
- `(:obj_of_interest ...)` objects the task is about
- `(:init ...)` initial predicates, e.g. `(On moka_pot_1 kitchen_table_moka_pot_init_region)`
- `(:goal ...)` success predicates, e.g. `(And (Turnon flat_stove_1) (On moka_pot_1 flat_stove_1_cook_region))`

`bddl_utils.get_problem_info()` reads `problem_name` / `domain_name` / `language_instruction`;
`TASK_MAPPING[problem_name]` picks the robosuite env class. Companion `init_files/<suite>/<TASK>.pruned_init`
holds the fixed initial MuJoCo states used by the benchmark (`torch.load`-able zip, ~23 KB each).

LIBERO-PRO (*observed*, `third_party/LIBERO-PRO`) keeps this format and adds suites such as
`libero_goal_with_mug`, `libero_object_temp_x0.3`, `libero_10_with_red_box`, plus
`libero_ood/ood_{environment,spatial_relation,object,language,task}.yaml` and
`evaluation_config.yaml` toggles (`use_environment`, `use_swap`, `use_object`, `use_language`,
`use_task`). Its code changes relative to upstream are confined to
`benchmark/__init__.py`, `benchmark/libero_suite_task_map.py`, `envs/objects/*`,
`envs/regions/base_region_sampler.py`, `envs/utils.py` and `utils/*` (from `diff -rq`).

## 8. Verification log

Filled in as steps are actually run. Do not mark a row done from memory.

| Step | Where | Status |
| --- | --- | --- |
| `uv sync` resolves `hf-libero` + torch on Python 3.11 | ARC tc2 login node | pending |
| `import libero`, list suites | ARC | pending |
| `OffScreenRenderEnv` creates, renders 128×128 with `MUJOCO_GL=egl`, pose keys present | ARC | pending |
| Dataset download for one suite, HDF5 keys recorded | ARC scratch | pending |
| Full 20-episode eval of a dummy/zero policy on one task | ARC compute node | pending |

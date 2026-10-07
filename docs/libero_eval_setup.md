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
uv sync                                   # Python 3.12 (.python-version), deps from pyproject
bash scripts/write_libero_config.sh       # .libero/config.yaml with absolute paths into this venv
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
- `--datasets` has no `libero_10` choice. To fetch one suite, call `huggingface_hub.snapshot_download`
  directly with `allow_patterns="libero_10/*"` (that is what `download_from_huggingface` does
  internally). *observed*: this pulled `libero_10` to `$WMM_SCRATCH/datasets/libero_10` in 23 s.

| Suite | Files | Size | Source |
| --- | --- | --- | --- |
| `libero_spatial` | 10 | 6.24 GB | *observed* by the research agent via the HF API (LFS sizes) |
| `libero_object` | 10 | 7.44 GB | same |
| `libero_goal` | 10 | 6.37 GB | same |
| `libero_10` | 10 | 13.73 GB (13 GB `du -sh` on scratch, *observed* 2026-10-01) | same + scratch |
| `libero_90` | 90 | 66.66 GB | same |
| total | 130 | ≈ 100 GB | *inferred* (sum) |

The VLA community (OpenVLA, openpi) trains on **modified** datasets: 256×256 renders, no-op actions
removed, failed demos removed (`regenerate_libero_dataset.py` in OpenVLA, *observed* by the
research agent). Numbers from those papers are not on the raw HDF5s above.

HDF5 layout, *observed* with `h5py` on
`KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5` (1.32 GB):

- `data` group, attrs: `bddl_file_name`, `env_args` (JSON with `env_kwargs`, controller config),
  `env_name`, `macros_image_convention`, `num_demos`, `problem_info`, `tag`, `total`.
- `data/demo_<i>` for 50 demos, each with `actions (T,7)`, `dones (T,)`, `rewards (T,)`,
  `states (T,47)` (flattened MuJoCo state, replayable via `env.set_init_state`), `robot_states`, and
  `obs/`:

| `obs/` key | Shape (demo_0, T=272) | dtype |
| --- | --- | --- |
| `agentview_rgb` | (T,128,128,3) | uint8 |
| `eye_in_hand_rgb` | (T,128,128,3) | uint8 |
| `ee_pos` | (T,3) | float64 |
| `ee_ori` | (T,3) | float64 |
| `ee_states` | (T,6) | float64 |
| `gripper_states` | (T,2) | float64 |
| `joint_states` | (T,7) | float64 |

Note what is **absent**: object poses are not stored in the demos. For ground-truth object pose
during replay or training, reload `states[t]` into the env (`env.set_init_state(states[t])`) and
read the `<obj>_pos` / `<obj>_quat` observables (§6), or regenerate them in one pass and cache.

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

The LIBERO paper states the same protocol (*observed* by the research agent in the paper source):
"For each task, the agent is trained over 50 epochs on the 50 demonstration trajectories. We
evaluate the agent's average success rate over 20 test rollout trajectories of a maximum length
of 600 every 5 epochs," results "averaged over three seeds ... mean and standard error."

`evaluate.py` only loads checkpoints from LIBERO's own `experiments/<BENCH>/<Algo>/<Policy>_seed<S>/run_XXX/`
layout and hard-codes `cuda:`, so it is not a general harness for an external policy or world
model. We will write our own loop around `OffScreenRenderEnv` following the table above.

### The de-facto VLA protocol (OpenVLA lineage)

*observed* by the research agent in OpenVLA's `experiments/robot/libero/run_libero_eval.py` and
openpi's `examples/libero/main.py`:

| Setting | OpenVLA / openpi | Official LIBERO |
| --- | --- | --- |
| Episodes per task | 50 | 20 |
| Seeds | 3 (OpenVLA README: "3 random seeds x 500 rollouts each") | 3 |
| Max steps | spatial 220, object 280, goal 300, libero_10 520, libero_90 400 ("longest training demo has N steps") | 600 for all |
| Wait steps before policy | `num_steps_wait = 10` with dummy action `[0,0,0,0,0,0,-1]` | 5 zero-action steps |
| Render | 256×256, image flipped `img[::-1, ::-1]` to match training preprocessing | 128×128 |
| `env.seed` | `env.seed(0)` ("seed seems to affect object positions even when using fixed initial state") | `cfg.seed` |

LeRobot's `lerobot-eval --env.type=libero` recommends 10 episodes per task over 4 suites with
3 seeds and Wilson CIs, and uses 280 for spatial (*observed*, LeRobot docs; its LIBERO extra is
Linux-only). Pick one protocol and state it in every result table.

### Reference success rates on the unperturbed suites

Success %, Spatial / Object / Goal / Long(libero_10) / Avg, *observed* by the research agent in
the cited sources:

| Method | Spatial | Object | Goal | Long | Avg | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Diffusion Policy (scratch) | 78.3 | 92.5 | 68.3 | 50.5 | 72.4 | OpenVLA README |
| OpenVLA fine-tuned | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | OpenVLA README |
| π0 + FAST | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 | OpenVLA-OFT paper table |
| π0 | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 | OpenVLA-OFT paper table |
| OpenVLA-OFT (wrist + proprio) | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | arXiv 2502.19645 |
| π0.5 (openpi) | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 | openpi `examples/libero/README` |
| π0.5 (LeRobot) | 97.0 | 99.0 | 98.0 | 96.0 | 97.5 | LeRobot `libero.mdx` |

These are saturated, which is the point LIBERO-PRO and LIBERO-Plus make (success "collapses to
0.0%" and drops "from 95% to below 30%" respectively under perturbation, *observed* abstracts).

### Caveat on the success predicate itself

GitHub issue #157 on the LIBERO repo (opened 2026-09-26, third-party audit, *observed* by the
research agent) claims the `In` predicate for site regions ignores contact, `On` has no
orientation check, and there is no dwell requirement, so an episode is credited on the first
frame the goal is true. The research agent verified the first claim in source:
`SiteObjectState.check_contact` returns `True` unconditionally ("There is no dynamics for site
objects, so we return true all the time."). The no-dwell behaviour matches the eval loops read
above. The orientation and per-task counts in the issue are unverified. Relevance: if the monitor
is ever scored against `check_success()`, a predicted "success" can be a tipped-over object.

### Lifelong-learning metrics (`libero/lifelong/main.py`)

After learning task *k*, the agent is evaluated on tasks `0..k`, filling row *k* of a success
confusion matrix `S_conf_mat[k][j]`. The paper derives from it:

With `c_{i,j,e}` = success on task *j* after learning *i−1* prior tasks and *e* epochs on task *i*
(*e* ∈ {0, 5, …, 50}) and `c_{i,i} = max_e c_{i,i,e}` (*observed* by the research agent in the
paper's `experiment.tex`, "Evaluation Metrics"):

- **FWT_k** = (1/11) Σ_{e∈{0…50}} c_{k,k,e}   (forward transfer; higher is better)
- **NBT_k** = (1/(K−k)) Σ_{τ=k+1}^{K} (c_{k,k} − c_{τ,k})   (negative backward transfer; lower is better)
- **AUC_k** = (1/(K−k+1)) (FWT_k + Σ_{τ=k+1}^{K} c_{τ,k})   (higher is better)

Suite-level numbers are means over *k*. `main.py` stores `S_conf_mat`, `L_conf_mat`, `S_fwd`,
`L_fwd` in `result.pt` (*observed*).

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
`robot0_joint_pos` / `_cos` / `_sin` / `_vel` (7,), `robot0_gripper_qpos` / `_qvel` (2,), the
concatenated `robot0_proprio-state` (39,) and `object-state` (112 on `libero_10` task 0), and the
camera images. The env also exposes `env.obj_of_interest` (the BDDL `:obj_of_interest` list) and
`env.get_sim_state()` (flattened MuJoCo qpos/qvel) for exact replay. *observed* on ARC job
7807876 for the ten objects of `libero_10` task 0 and by the research agent on `libero_spatial`
task 0.

**Fixtures are not in `obs`.** Cabinets, drawers and stoves (`wooden_cabinet_1`, `flat_stove_1`)
have no `_pos`/`_quat` sensors; their articulation (drawer open, stove on) must be read from
`env.sim.data.qpos` by joint name. Several `libero_10` goals (`Turnon`, `Open`/`Close`) depend on
exactly those joints.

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

## 7b. lerobot as the harness

`lerobot[libero]` (PyPI 0.6.1, released 2026-08-03, *observed*) ships a gym wrapper
`lerobot.envs.libero.LiberoEnv` over hf-libero's `OffScreenRenderEnv`, env configs registered as
`libero` and `libero_plus` (*observed* in `src/lerobot/envs/configs.py` at tag v0.6.1), and the
`lerobot-eval` CLI. Its docs recommend 10 episodes per task over the four standard suites with
3 seeds (*observed*, `docs/source/libero.mdx`):

```bash
lerobot-eval --policy.path=<hf-id-or-local> --env.type=libero \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10 --eval.n_episodes=10
```

Facts that matter for the monitor (*observed* in `src/lerobot/envs/libero.py`, v0.5.2 checkout,
same code at v0.6.1):

- Constructor: `LiberoEnv(task_suite, task_id, task_suite_name, obs_type="pixels"|"pixels_agent_pos",
  observation_width/height=256, init_states=True, num_steps_wait=10, is_libero_plus=False, ...)`.
- Suites come from `libero.libero.benchmark.get_benchmark_dict()`, so any suite registered by the
  installed `libero` package works. LIBERO-PRO / LIBERO-Plus suites need their `bddl_files` and
  `init_files` dropped into the paths that `.libero/config.yaml` names.
- `_format_raw_obs` keeps only `pixels` and `robot_state` (eef pos/quat/mat, joints, gripper).
  **It drops every `<obj>_pos` / `<obj>_quat`.** Read them from `env._env.env._get_observations()`
  (verified, job 7847827) or wrap `LiberoEnv` to attach them to `info`.
- `obs_type="state"` raises: "The 'state' observation type is not supported in LiberoEnv."
- The wrapper calls `torch.load(..., weights_only=False)` itself, so the torch ≥ 2.6 pickle change
  does not bite here. hf-libero's own `benchmark.get_task_init_states` also worked on torch 2.14
  and 2.11 in our smoke jobs.

### LIBERO-plus (installed, opt-in)

LIBERO-plus (Fei et al., <https://arxiv.org/abs/2510.13626>, code `sylvestf/LIBERO-plus`, *observed*)
replaces the `libero` package with one whose four standard suites carry **2402 / 2518 / … tasks**
across 7 perturbation categories (Background Textures, Camera Viewpoints, Language Instructions,
Light Conditions, Objects Layout, Robot Initial States, Sensor Noise) with difficulty levels 1–5;
the mapping is `libero/libero/benchmark/task_classification.json` (*observed*). Its README says to
evaluate with `num_trials_per_task = 1` since each task is already a perturbed variant.

How it is wired here (all *observed* on ARC, job 7849192):

- Source: submodule `third_party/LIBERO-plus` @ `4976dc3` (2026-01-21). Assets (6.4 GB
  `assets.zip` from HF dataset `Sylvest/LIBERO-plus`) are unpacked to
  `third_party/LIBERO-plus/libero/libero/assets` (11 GB on disk) because LIBERO-plus resolves
  textures package-relative, ignoring `config.yaml` (lerobot's `Dockerfile.benchmark.libero_plus`
  says the same). That directory is excluded via the submodule's local `info/exclude`.
- Package precedence: hf-libero's `libero` is a regular package and LIBERO-plus's is a namespace
  package, so PYTHONPATH order alone cannot override it. `third_party/libero_plus_shim/libero/__init__.py`
  is a regular package whose `__path__` points at the clone; with the shim first on PYTHONPATH,
  `import libero` resolves there. No uninstalling.
- Toggle: `WMM_LIBERO_VARIANT=plus` in `.envrc` sets PYTHONPATH, `LIBERO_CONFIG_PATH=.libero-plus`,
  loads the `ImageMagick/7.1.2-7-GCCcore-14.3.0` module and `MAGICK_HOME` (LIBERO-plus's
  `env_wrapper.py` imports `wand`). Write the config with
  `WMM_LIBERO_VARIANT=plus bash scripts/write_libero_config.sh`.
- Extra deps in `pyproject.toml`: `wand`, `scikit-image`, `gym==0.26.2` (its `venv.py` imports the
  old `gym`; it builds and imports, with a deprecation banner).
- lerobot: `LiberoEnv(..., is_libero_plus=True)` or `--env.type=libero_plus`. Smoke test
  `scripts/smoke_libero_plus.sbatch` (pass `--export=ALL,WMM_TASK_ID=<n>` for a specific variant).
- Standard LIBERO stays the default; the two variants never share a config directory.

### LIBERO-VPro

LIBERO-VPro (Li et al., 2026, <https://arxiv.org/abs/2609.24350>, *observed* abstract) perturbs the
**visual evidence during closed-loop execution** along four dimensions: Visual Evidence Degradation,
Camera Staleness, Visual Source Consistency, Task-Relevant Scene Variation (12 categories, 96
settings, 3,296 task-condition cases). As of 2026-10-03 there is **no code release**: the GitHub
repo `huiqiongli/LIBERO-VPro` is a static project website (*observed* README: "Static project
page"), and the arXiv HTML contains no code link. So "setting up VPro" means implementing its
perturbation families ourselves. Because they act on the observation stream, not on BDDL or init
states, the natural place is a `gym.ObservationWrapper` around lerobot's `LiberoEnv` (degrade /
delay / swap camera frames, and scene-variation suites via LIBERO-PRO-style BDDL edits). That
keeps `lerobot-eval` unchanged and gives the monitor clean nominal-vs-perturbed pairs.

## 8. Verification log

Filled in as steps are actually run. Do not mark a row done from memory.

| Step | Where | Status |
| --- | --- | --- |
| `uv add hf-libero torch h5py imageio huggingface-hub "transformers>=4.40"` resolves on Python 3.11 | ARC tc2 login node | **done** 2026-10-01: 134 packages; hf-libero 0.1.4, robosuite 1.4.0, mujoco 3.8.1, torch 2.14.1, transformers 5.18.0, numpy 2.4.6, opencv-python 5.0.0.93, gymnasium 1.3.0. `.venv` is 6.9 GB (CUDA wheels). |
| `import libero`, list suites | ARC compute node (Slurm job 7807781, tc261) | **done**: suites `libero_spatial, libero_object, libero_goal, libero_90, libero_10, libero_100`. On first env build hf-libero downloads its asset pack to `~/.cache/libero/assets` (410 MB). |
| `import cv2` on a **login** node | tc2 | **fails**: SIGSEGV for opencv-python 4.x and 5.x alike; hard `ulimit -v` 8 GB cannot be raised. Everything that touches the env must run in a Slurm job. |
| `OffScreenRenderEnv` creates, renders 128×128 with `MUJOCO_GL=egl`, pose keys present | ARC compute node (job 7807876, tc197, CPU-only `normal_q`) | **done**: `libero_10` task 0 builds, `init_states` shape (50, 123), 25 zero-action steps, `agentview_image` (128,128,3) uint8 mean 69.2 (non-blank), all `<obj>_pos/_quat/_to_robot0_eef_*` keys present for 10 objects, `obj_of_interest = ['alphabet_soup_1','tomato_sauce_1','basket_1']`. Step rate **6 Hz** with Mesa software EGL on a CPU node; expect much faster on a GPU partition (not measured). Script: `scripts/smoke_libero.sbatch`. |
| Same, in jobs 7807781 and 7807848 | tc261, tc056 | **failed** with `RuntimeError: Caught an unknown exception!` from `MjSim.from_xml_string`. Cause: Slurm propagated the login node's 8 GB `ulimit -v` into the job (the job printed `ulimit -v: 8388608`). With torch + CUDA libraries mapped, MuJoCo's compile allocation failed. Fix: `#SBATCH --propagate=NONE` (job 7807876 printed `soft=unlimited hard=unlimited` and passed). `osmesa` is not an option: no `libOSMesa` on the nodes. |
| Dataset download for one suite, HDF5 keys recorded | ARC scratch | **done**: `libero_10`, 10 files, 13 GB, keys in §4. |
| `lerobot[libero]` 0.6.1 resolves alongside hf-libero | ARC | **done** 2026-10-03. Required bumping the project to **Python 3.12** (lerobot requires ≥3.12) and relaxing torch: lerobot caps `torch<2.12`, so with the old `torch>=2.14.1` pin uv silently picked **lerobot 0.3.2**, which predates the LIBERO wrapper. Final stack: lerobot 0.6.1, torch 2.11.0, torchvision 0.26.0, transformers 5.5.4, numpy 2.2.6, gymnasium 1.3.0, hf-libero 0.1.4, mujoco 3.8.1. |
| lerobot `LiberoEnv` wrapper builds, resets to a benchmark init state, steps, and exposes poses underneath | ARC compute node (job 7847827, tc012) | **done**: `observation_space` keys `['pixels', 'robot_state']`, `pixels = {image: (128,128,3), image2: (128,128,3)}`, 5.2 Hz on CPU EGL. **Object poses are not in the gym observation**; `env._env.env._get_observations()` returns the raw robosuite dict with all 35 `*_pos`/`*_quat` keys. Script: `scripts/smoke_lerobot_libero.sbatch`. First attempt (job 7847802) failed because `.libero/config.yaml` still pointed at the `python3.11` site-packages after the bump; `scripts/write_libero_config.sh` regenerates it from the live venv. |
| `pytest` (stdlib-only config regression tests, `tests/`) | ARC and Mac | **done**: 5 passed on both. |
| LIBERO-plus via shim + lerobot wrapper (`is_libero_plus=True`), `libero_spatial` task 0 | ARC compute node (job 7849192, tc049) | **done** 2026-10-04: `libero` resolved to the clone, ImageMagick 7.1.2 via Wand, suite reports 2402 tasks, env renders 128×128 (mean 70.8), 4.3 Hz CPU EGL, 23 raw pose keys. First attempt (job 7849137) silently ran the *standard* variant: sbatch forwards the submitting shell's `DIRENV_DIFF`/`DIRENV_WATCHES`, so `direnv export` in the job was a no-op. All sbatch scripts now `unset DIRENV_*` first, and a test enforces it. |
| Full 20-episode eval of a dummy/zero policy on one task | ARC compute node | pending |

Three install gotchas that cost time and are now encoded in the repo:

- Batch jobs inherit the login node's 8 GB `ulimit -v` unless the script sets
  `#SBATCH --propagate=NONE`; without it MuJoCo model compilation fails with an opaque
  `RuntimeError: Caught an unknown exception!` (*observed*, jobs 7807781/7807848 vs 7807876).

- `hf-egl-probe` ships a pre-3.5 `CMakeLists.txt`; CMake 4.2 on ARC refuses it. `.envrc` exports
  `CMAKE_POLICY_VERSION_MINIMUM=3.5` (*observed*: build fails without it, succeeds with it).
- Without an explicit `transformers>=4.40`, uv resolved `tokenizers==0.10.3` from source, which no
  longer compiles under current rustc (`casting &T to &mut T is undefined behavior`). The pin is in
  `pyproject.toml` (*observed*).

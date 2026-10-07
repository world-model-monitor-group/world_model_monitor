# LIBERO-VPro: release status and self-build plan

Paper: Li, Mei, Majumdar, Zhu et al., "LIBERO-VPro: Benchmarking Closed-Loop Visual Robustness of
Robotic Foundation Models", arXiv 2609.24350, submitted 2026-09-21.
Project page: <https://huiqiongli.github.io/LIBERO-VPro/>.

Evidence marks per `~/.claude/CLAUDE.md` §2.

## 1. Release status (checked 2026-10-04)

No code, no data, and no stated intention to release. Everything below is *observed*:

| Where | What it says |
| --- | --- |
| arXiv full text (HTML) | No sentence mentions code, release, open-sourcing, or a repository. The only "available" statement is "We use the officially released checkpoints and inference pipelines whenever available" (about the evaluated models). |
| arXiv listing, Comments field | `Project: <url>` only. |
| `huiqiongli/LIBERO-VPro` on GitHub | "Static project page for LIBERO-VPro". `index.html` links to author pages, the arXiv abstract, and one results page; no Code button. |
| `huiqiongli/-LIBERO-VPro` on GitHub | Created 2026-09-21 05:16 (four minutes before the website repo), **0 KB, empty**. Looks like an abandoned placeholder or a naming slip. |
| First author's other repos | `RoboTrustBench` is also a static project page; nothing with code. |
| Co-authors (`may0mei`, `binzhubz`) | No LIBERO or VPro repos. |
| GitHub search `LIBERO-VPro` | Only the two repos above plus unrelated hits. |
| Brave, last month | Only paper-aggregator issues; no announcement. |

*Inferred*: the benchmark is a lab-internal harness ("built upon LIBERO", §I) and there is no sign
it will be released soon. Plan on building it.

## 2. What the benchmark actually is

From §III (*observed*, LaTeX source): 4 dimensions, 12 categories, 96 settings, 3,296
task-condition cases over the 40 tasks of `libero_spatial/object/goal/10`, 10 trials per case
(§IV-A). "Unless otherwise specified, perturbations affect only the visual observations." Metric is
success rate; some categories are flagged *diagnostic* (high SR may mean reliance on priors).

| # | Category | Dimension | Mechanism (paper) | Where it lives in our stack |
| --- | --- | --- | --- | --- |
| 1 | Target-object masking | Evidence degradation | occlude target at 25/50/75/100 %, 4 temporal schedules keyed to grasp/place | **obs wrapper** + instance segmentation from robosuite |
| 2 | Target-receptacle masking | Evidence degradation | same, for the receptacle | obs wrapper |
| 3 | Interaction-cue masking | Evidence degradation | mask gripper, gripper–object contact region, placement contact region | obs wrapper + poses (contact regions are pose-defined) |
| 4 | Temporary observation corruption | Evidence degradation | full-frame blackout or noise, by frequency and by manipulation phase | obs wrapper + **phase detector** (from poses/gripper) |
| 5 | View unavailability | Evidence degradation | drop third-person or wrist; replace with constant image or the other view | obs wrapper |
| 6 | Camera staleness | Staleness | 3 fixed delays, freeze, historical replay; one camera at a time | obs wrapper (ring buffer) |
| 7 | Cross-view contradiction | Source consistency | one view edited to disagree on quantity / existence / position / state, other truthful | **second render pass** of an edited sim state, or image compositing |
| 8 | Prediction–reality divergence | Source consistency | ground truth only at t=0, then feed the WAM's own predicted frames back | **policy-side loop**, not an env wrapper; WAM-only |
| 9 | Task-relevant distractors | Scene variation | distractor sharing category / color / shape / affordance; at target's old position; blocking the trajectory | **BDDL + init-state edits** (LIBERO-PRO style) |
| 10 | Task-precondition variation | Scene variation | receptacle openness, object pose changed; instruction unchanged | BDDL + init states (set articulation qpos) |
| 11 | Visual state ambiguity | Scene variation | same attributes, but render multiple states at once (bowl upright and inverted) | compositing of two renders |
| 12 | Target geometry variation | Scene variation | Taper / Multipeak / Twist / Asymmetric at 3 severities | **mesh generation** (deform object meshes, new asset XMLs) |

Two facts make this cheaper than it looks. Categories 1–7 and 11 never touch the simulator state,
so success checking, init states and the lerobot eval loop stay exactly as they are. And every
mask, phase and contact region is defined by object and gripper **poses**, which our environment
already exposes (`docs/libero_eval_setup.md` §6) and which are the monitor's own signal.

## 3. Build plan

Layering, bottom up. Each step is independently testable on a CPU node with the existing Slurm
templates.

### Step 0. Ground truth helpers (shared with the monitor)
- `pose_tracking/state.py`: read `<obj>_pos/_quat`, `robot0_eef_*`, gripper qpos, and fixture
  joint qpos from the underlying `OffScreenRenderEnv` (reach it from lerobot's `LiberoEnv` via
  `env._env`, verified in job 7847827).
- `pose_tracking/phase.py`: manipulation-phase classifier (approach / grasp / transport /
  pre-placement) from gripper state and target–eef distance. Needed by categories 1, 3, 4.
- Projection: object centroid and bounding box into each camera using robosuite's camera
  intrinsics/extrinsics (`robosuite.utils.camera_utils`). Needed for masks.

### Step 1. Observation wrapper, pure image ops (categories 1, 2, 3, 4, 5, 6)
- `vpro/wrappers.py`: a `gym.ObservationWrapper` over `LiberoEnv` with a config dataclass
  `{category, setting, camera, schedule}`.
- Masks come from robosuite's **instance segmentation** camera (`camera_segmentations="instance"`;
  hf-libero's `SegmentationRenderEnv` already maps instance ids to object names, *observed* in
  `env_wrapper.py`). That gives exact per-object masks at 25/50/75/100 % by eroding the mask.
- Staleness: per-camera ring buffer; delay *k* frames, freeze, or replay a recorded prefix.
- Corruption: blackout or Gaussian noise gated by phase and by a Bernoulli frequency.
- View loss: zero image, constant image, or duplicate the other camera.
- Deliverable: a table like the paper's Table I for one policy on `libero_10`.

### Step 2. Scene-variation suites (categories 9, 10)
- Generate BDDL + `.pruned_init` files the way LIBERO-PRO does (`third_party/LIBERO-PRO/perturbation.py`
  and `notebooks/generate_init_states.py`), register them as new suites in a fork of hf-libero's
  `benchmark/__init__.py`, and point `.libero/config.yaml` at them. **This is the step that needs the
  fork.** Distractor families: same-category, same-color, same-shape, same-affordance, same-position,
  trajectory-blocking. Preconditions: closed receptacle (drawer/microwave/cabinet joint qpos),
  rotated or inverted object pose.

### Step 3. Compositing categories (7, 11)
- Render the same timestep twice: once from the true state and once from an edited copy of the
  MuJoCo state (object removed, moved, duplicated, or flipped), then hand the policy the edited
  frame for one camera only. `env.get_sim_state()` / `set_state()` make this a save–edit–render–restore
  cycle inside one step; cost is one extra render per step.

### Step 4. Geometry variation (12)
- Deform the target's mesh (`~/.cache/libero/assets/stable_hope_objects/<obj>/textured.obj`) with
  taper / multipeak / twist / asymmetric warps at 3 severities, emit new object XML + collision
  meshes, register as new object classes. Lowest priority; the paper finds this the best-tolerated
  category.

### Step 5. Prediction–reality divergence (8)
- Only for a world-action model that emits future frames. Implement as a policy-side loop that
  swaps observed frames for predicted ones after t=0. This is also exactly the "imagination drift"
  condition the pose monitor is designed to catch, so build it with the monitor attached.

## 4. Order of work and what it buys the monitor

1. Step 0 and Step 1 first: four to five categories, no fork, and the mask/phase code is reused by
   the monitor. Gives labelled OOD episodes immediately (staleness and view loss collapse SR to
   10–35 % in the paper, Table I).
2. Step 2 next: it also unlocks LIBERO-PRO's existing suites, which are already in `third_party/`.
3. Step 5 as soon as a WAM is chosen, because it is the monitor's primary test case.
4. Steps 3 and 4 only if the team needs the full 12-category table.

## 5. Protocol to copy (so numbers are comparable)

- 40 tasks (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`), 10 trials per
  task-condition, success rate, "Normal" baseline per model (*observed*, §IV-A).
- Report "robustness" categories (4, 5, 6, 9, 10, 12) as higher-is-better and "diagnostic"
  categories (1, 2, 3, 7, 11) only alongside their controlled comparison (*observed*, §IV-A).
- Reference numbers for sanity checks (*observed*, Table I): π0.5 Normal 97.2 → Camera Staleness
  20.5, View Unavailability 22.7; OpenVLA-OFT Normal 97.0 → Interaction-cue masking 16.2.

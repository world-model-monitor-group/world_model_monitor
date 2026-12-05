# Experiments

One script per deliverable (steps A–F in `README.md`). Each writes `results/<script>.csv` and
`results/<script>_*.tex`; raw runs go to `outputs/<script>/<run_id>/`.

| Script | Deliverable | Data |
|---|---|---|
| `gen_events.py` | builds the scripted events | → `data/events` |
| `libero_baseline.py` | 1. VLA success under camera staleness | LIBERO-Object |
| `oracle.py` | 2a. monitor with ground-truth pose | `data/events` |
| `oracle_degraded.py` | 2b. monitor under pose noise, dropout, lag | `data/events` |
| `foundation_pose.py` | 2c. FoundationPose pose error; monitor with its poses | `data/events` renders |
| `oracle_rollouts.py` | 3. monitor on the policies' own grasps | deliverable 1's state logs |
| `vlm_run.py`, `vlm_run_specialist.py` | 4. image-only VLM monitors | external frozen `data/events_v1` |
| `policy_monitor.py` | 5. policy-based monitor on the policies' own grasps | deliverable 1's state logs (chunks, token entropy) |

## 1. `libero_baseline.py` — does camera staleness break frozen VLAs?

- Policies: `smolvla` (`HuggingFaceVLA/smolvla_libero`; cameras agentview + wrist, plus joint
  state; `n_action_steps = 1`) and `openvla` (`openvla-7b-finetuned-libero-object`; agentview only).
  Both decide every 50 ms step, so a lag of N decisions is N × 0.05 s.
- Settings (LIBERO-VPro B1, applied per decision):

  | Setting | Lag | Stale cameras | Policies |
  |---|---|---|---|
  | Normal | — | none | both |
  | `delay1_agent`, `delay5_agent` | 0.05 s, 0.25 s | agentview | both |
  | `delay0.5s_agent`, `delay2.5s_agent` | 0.5 s, 2.5 s (VPro's delay1/delay5 in time: its reference policy replans every 10 steps) | agentview | both |
  | `freeze_agent` | frame from decision 2, held to episode end | agentview | both |
  | `*_both` (same five; our extension, not a VPro B1 setting: B1 defines one stale camera) | as above | agentview + wrist | smolvla |

  OpenVLA `*_agent` vs SmolVLA `*_both` compares the two with no live vision.
- Protocol: 10 tasks × 1 trial; trial i of task t starts from the same initial state in every
  setting. `num_steps_wait = 30`, episode limit 400 steps (VPro; upstream libero_object uses 280, so
  success@280 is also reported), env seed 7, 256 px renders on CPU (OSMesa).
  SmolVLA runs one env per process (a batched forward is not bitwise equal to batch size 1), so
  results do not depend on how episodes are dealt to processes; OpenVLA is called per env, up to 4
  envs per process.
- Logs, row-aligned per env step: `states/<episode>.npz` (ground-truth state, executed action, the policy's chunk and
  token uncertainty) and `frames/<episode>.npz` (the live agentview and wrist frames, before the staleness
  transform), so the pose, policy and VLM monitors can all be scored on the same grasp attempts. Frames are stored
  upside-down as the env returns them; `frame[::-1]` matches `data/events/images`. Schemas are in the run's
  `run.json`; `--no-frame-log` skips the frames (about 150 MB raw per 400-step episode before compression).
- Metrics: success (Wilson 95% CI); drop = Normal − setting (paired bootstrap 95% CI); flips S→F
  and F→S.

## The monitor (2a–2c, 3)

After a gripper action, the monitor checks whether the object moved with the gripper.
Object term O_k = ‖(p_obj(k) − p_obj(0)) − (p_eef(k) − p_eef(0))‖ (needs object pose); robot term
R_k = |finger opening − median successful opening| (proprioception); combined
C_k = max(O_k/τ_O, R_k/τ_R). Each τ is the ⌈0.95(n+1)⌉-th smallest score of the other fold's
natural SUCCESS events (2-fold cross-fitting; τ_C on a disjoint half), so each targets ≤ 5% false
alarms. The false-alarm rate's split-to-split spread comes from 500 random re-draws of both the fold
and the half. Cutoffs 5 / 10 / 20 steps (0.25 / 0.5 / 1 s).

Labels come from simulator contacts and the same object-vs-gripper displacement the object term
measures, so AUROC at 0.5–1 s is close to definitional: the headline is detection at 0.25 s and
time to detect. AMBIGUOUS events are reported in a separate row; injected faults that still end in SUCCESS
are reported as "held fault", not as false alarms. Metrics also include accuracy, precision, F1 and
decision-ready time (cutoff + inference), matching the teammate VLM benchmark (`data/events_v1`).

`data/events` (one `gen_events.py` command; a scripted controller acts, not a VLA):
- grasp (100 events, LIBERO-Object tasks 0–9): sources natural, suppress_close (fingers held
  open), shift_object (object teleported; a controlled test, reported with and without);
- transport (tasks 0, 2, 3, 4, 6, 7, 8, 9 × 25; tasks 1 and 5 skipped because the scripted grasp
  never holds): sources natural, slip (sliding friction of object + finger geoms × 0.003 or 0.01 at
  onset), drop (gripper opened for 5 or 7 steps).

### 2a. `oracle.py` — ground-truth pose
AUROC, recall, false-alarm rate and the metrics above, per term and cutoff, overall and by event
type and source.

### 2b. `oracle_degraded.py` — how accurate must the pose be?
Object position only: Gaussian noise σ = 0.5–5 cm per axis, dropout (hold last) 0.25 / 0.5, lag 2 /
5 steps, alone and with 1 cm noise; 20 seeds. Noise hits frame 0 too, so the displacement the
monitor uses has mean error ≈ 2.26σ. Seeds are common random numbers across settings; intervals
combine event bootstrap and seeds.

### 2c. `foundation_pose.py` — a real estimator
Register at frame 0, track frames 1–20; position, rotation, ADD-S, lost-track rate and ms/frame vs
simulator pose, per camera and resolution. The monitor is then scored with FoundationPose's object
positions and placed on the 2b curve by σ-equivalent = displacement error / 2.26; its ms/frame is
added to decision-ready time. Privileged: frame-0 registration uses the ground-truth mask and depth
is noise-free, so these are upper bounds. Not bit-reproducible: FoundationPose's GPU path varies run to
run (between two runs: AUROC within 0.014, false-alarm rate within 0.035, 23 of 6024 alarms flipped).

### 3. `oracle_rollouts.py` — does it work on the policies' own failures?
An attempt starts when the executed gripper command switches from open to close and the close holds
≥ 3 steps, ≥ 20 steps after the previous attempt's start (non-overlapping 20-step windows); windows cut
by the episode end are counted, not scored. Each attempt is labelled by contact alone: SUCCESS when
both finger pads touch the episode's target object 1 s after the close, else FAILURE (no pose enters
the label, so it does not depend on what the monitor measures); a grasp on another object is a FAILURE; attempts with the
gripper more than 5 cm from the target at the close are broken out as off-target. Primary scoring
uses conformal thresholds fitted once on `data/events` grasp natural SUCCESS events (a transfer test:
no rollout data touches them); secondary (not held out): 2-fold cross-fitting within the rollout
attempts, when there are ≥ 8 SUCCESS attempts. Bootstrap by episode (1000 draws). Per policy ×
setting: attempts, monitor metrics, the any-alarm false-alarm rate (SUCCESS attempts
with a per-step alarm at any step up to 0.25 s, and up to 1 s; the per-cutoff conformal bound does not
cover this rule), and coverage (failed episodes with ≥ 1 scored attempt / failed episodes;
episode-level recall; false-alarm episode rate).
Reference baselines: a frame-repeat check (alarms on a repeated policy-fed frame: catches
freeze, misses delay after its initial hold); a check of frame capture times would catch every B1 setting. The
monitor targets the failures those checks cannot see.

## 4. VLM monitors — can images alone reveal the mismatch early enough?

This is the VLM branch proposed in the group plan.  Unlike the oracle and FoundationPose monitors,
the VLM receives no simulator pose, contact, lift, source/injection name, or ground-truth label.  It
receives the task/subtask text plus agent and wrist images before the grasp and at exactly one cutoff.

The original `events_v1` benchmark is not the scripted `data/events` dataset above.  It is a frozen 69-event development set
(34 SUCCESS, 35 FAILURE) extracted from OpenVLA rollouts on LIBERO-Object tasks 0--2.  The 90 source
episodes use the same ten initial states under natural, suppress-close and shift-object conditions.
Labels use simulator contact, lift and object-with-gripper motion over the 20-step grasp window.  The
dataset was stratified after extraction and prompt/crop choices were later revised on it, so its results
must be reported as development/exploratory rather than a clean held-out test.

For the paired comparison, VLMs instead run directly on `data/events`.  `inputs.jsonl`,
`labels.jsonl` and `poses.jsonl` must have identical event-ID sets.  Model inference reads only
`inputs.jsonl`; ground truth and source are joined after the prediction is produced.  This makes the
VLM, oracle and FoundationPose results use exactly the same physical events rather than merely similar
LIBERO tasks.  Because the VLM prompt was developed on `events_v1`, unmodified full-frame evaluation
on `data/events` is a held-out transfer test.

Monitors:

- `qwen2.5-vl-7b`: general zero-shot Qwen2.5-VL-7B-Instruct with an action-effect prompt;
- `guardian-vanilla` and `guardian-thinking`: paper-native Guardian-FailCot execution-verification
  prompts and fine-tuned adapters;
- `ifailsense`: paper-native I-FailSense CALVIN two-camera classifier/voting input.

Each cutoff 5 / 10 / 20 steps is an independent query and never reads a later frame.  Metrics match
the other monitor deliverables: accuracy, precision, failure recall, F1, false-alarm rate, inference
time and decision-ready time (observation cutoff + measured processing).  Operational recall counts
only alarms actually available by the one-second deadline.  On `data/events`, the primary negative
class is natural SUCCESS, exactly as in `oracle.py`; injected faults that still succeed are reported
separately as held faults.  See `docs/VLM_MONITOR.md` and
`results/vlm_monitor.csv`.

## 5. `policy_monitor.py` — can the policy's own predictions reveal the mismatch?

The third monitor branch of the group plan: no pose, no second model. The monitor reads only what the frozen
policy already computes and the robot's proprioception. `libero_baseline.py` logs, at every decision, SmolVLA's
full 50-step action chunk (the rollout executes only its first action; the rest is the policy's forecast of what it
will do next) and OpenVLA's action-token distributions (entropy and std per action dimension; `openvla_server.py`
reproduces `predict_action` with `output_scores` and cross-checks it on the first call). `--no-chunk-log` turns
this off; the executed actions are unchanged either way.

Attempts, labels and event ids are exactly `oracle_rollouts.py`'s (same `episode()` extraction from the same
state logs), so the policy monitor and the oracle on the policies' own grasps are paired attempt by attempt.
Terms at cutoff k after the close at step j:

| Term | Policies | Score |
|---|---|---|
| plan | SmolVLA | max over i ≤ k of ‖a_{j+i} − chunk_j[i]‖: the actions it took vs the plan it had at the close |
| step | SmolVLA | max over i ≤ k of ‖a_{j+i} − chunk_{j+i−1}[1]‖: each action vs the previous decision's prediction of it |
| entropy | OpenVLA | mean over steps 0..k and the 7 action tokens of the token entropy (nats) |
| motion | both | ‖(eef_{j+k} − eef_j) − g · 0.05 m · Σ commanded deltas‖, g fitted on calibration successes |
| combined | both | max over the policy's terms of term / τ_term |

Scores are not comparable across policies, so thresholds are conformal per policy on its SUCCESS attempts
(`oracle.conformal`, 95 %): `thresholds=cross-fitted` is the 2-fold cross-fitting of `oracle.py` pooled over
settings (not held out across settings); `thresholds=normal` fits on the policy's Normal-setting successes and
applies them to the camera-staleness settings (a transfer test: calibrate on clean rollouts, deploy under
staleness). A policy with fewer than 8 calibration successes is not scored for that condition. Intervals
resample episodes. Decision-ready time = cutoff + scoring time, plus the policy's own mean per-step inference time
for plan, step and entropy (a_{j+k} is the action the policy chose from the observation at the cutoff; the time is
spent anyway, the monitor adds no model); the motion term uses state only.

Hypotheses the tables answer: under camera staleness the policy cannot see the mismatch, so plan and step should
lose recall exactly where the pose monitor (`oracle_rollouts`, same attempts) does not; entropy may rise before
the mismatch is visible at all; the motion term is expected to be weak on grasps (a light object does not
change end-effector tracking) and is kept as the literal action-effect baseline.

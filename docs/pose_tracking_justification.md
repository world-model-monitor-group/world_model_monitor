# Why the monitor tracks poses

**Claim.** A runtime monitor for a learned world model on LIBERO should compare the model's
predicted object and end-effector poses against the simulator's ground-truth poses, rather than
(or before) comparing decoded images against observed images.

Evidence marks follow `~/.claude/CLAUDE.md` §2. **observed** = the quoted wording was read in the
paper's abstract or PDF text by the research agent this session (arXiv URL given); **inferred** =
follows from an observed fact; **recalled** = from memory, not looked up. Venues are marked
recalled unless arXiv lists them. Every paper below was confirmed to exist through the arXiv API.

## 0. What "monitoring" means here

The world model takes the current observation and a proposed action sequence and imagines the
next *H* steps. The monitor's job is to decide, at runtime and per step, whether that imagined
future can be trusted. Three failure modes matter:

1. **Prediction error on the current step**: the model's one-step prediction disagrees with what
   the simulator actually did.
2. **Imagination drift**: multi-step rollouts diverge from reality as errors compound.
3. **Out-of-distribution scenes**: objects, positions or instructions the model never saw
   (exactly what LIBERO-PRO and LIBERO-Plus perturb).

A good monitor signal must (a) be sensitive to task-relevant dynamics, (b) be cheap enough to run
every control step at 20 Hz, (c) be interpretable enough to set thresholds and explain alarms.
Pose error satisfies all three; pixel error fails (a) and strains (b) and (c).

## 1. Pixel reconstruction is a poor proxy for task-relevant dynamics

The objects LIBERO tasks are *about* (a bowl, a moka pot, an alphabet-soup can) occupy a few
hundred pixels of a 128×128 frame. A pixel loss is dominated by table, walls and robot arm.

- **Okada & Taniguchi, "Dreaming: Model-based RL by Latent Imagination without Reconstruction",
  ICRA 2021.** <https://arxiv.org/abs/2007.14535> *observed* (PDF §I): "Since the reconstruction
  errors of small objects in the pixel space are insignificant compared to the errors of other
  objects and uninformative textures that occupy most parts of the image region, it is hard to
  train the encoder to perceive the small objects from the weak error signals." They name the
  failure "object vanishing."
- **Kipf, van der Pol, Welling, "Contrastive Learning of Structured World Models", ICLR 2020.**
  <https://arxiv.org/abs/1911.12247> *observed* (PDF §1): "Typical failure modes include ignoring
  visually small, but relevant features for predicting the future, such as a bullet in an Atari
  game ..., or wasting model capacity on visually rich, but otherwise potentially irrelevant
  features, such as static backgrounds."
- **Zhang, Jelley, McInroe, Storkey, Wang, "Object-Centric World Models from Few-Shot Annotations
  for Sample-Efficient RL" (OC-STORM), 2025.** <https://arxiv.org/abs/2501.16443> *observed*
  (abstract): "standard approaches that rely on pixel-level reconstruction losses often fail to
  capture small, task-critical objects in complex, dynamic scenes."
- **Seo, Hafner et al., "Masked World Models for Visual Control", CoRL 2022.**
  <https://arxiv.org/abs/2206.14244> *observed* (abstract): end-to-end pixel training makes it
  "difficult to accurately model the interaction between robots and small objects." This is a
  manipulation result (Meta-World, RLBench).
- **Lambert, Amos, Yadan, Calandra, "Objective Mismatch in Model-based RL", 2020.**
  <https://arxiv.org/abs/2002.04523> *observed* (abstract): "the likelihood of one-step ahead
  predictions is not always correlated with control performance." A training loss is therefore
  not a valid health signal by itself.
- Same direction, distractor-focused (*observed* abstracts): Fu et al., Task Informed Abstractions
  <https://arxiv.org/abs/2106.15612>; Deng, Jang, Ahn, DreamerPro <https://arxiv.org/abs/2110.14565>
  ("often fail to discard task-irrelevant details"); Wang et al., Denoised MDPs
  <https://arxiv.org/abs/2206.15477>; Pan et al., Iso-Dream <https://arxiv.org/abs/2205.13817>;
  Bharadhwaj et al., InfoPower, ICLR 2022 <https://arxiv.org/abs/2204.08585>.

**Consequence for a monitor** (*inferred*): if a world model mis-predicts where the moka pot goes
but gets the table right, the pixel residual barely moves. A pose residual on `moka_pot_1_pos`
moves by the full error. The monitor should look where the task lives.

**The honest counterpoint.** *observed* (DreamerV3 PDF, Fig. 6b discussion): "The performance of
Dreamer predominantly rests on the unsupervised reconstruction loss of its world model"
(Hafner et al., <https://arxiv.org/abs/2301.04104>). Reconstruction is a fine *training* signal.
This document argues about the *monitoring* signal, not about replacing the loss.

## 2. Object / pose state gives better dynamics models for manipulation

- **Mosbach, Ewertz, Villar-Corrales, Behnke, "SOLD: Slot Object-Centric Latent Dynamics Models
  for Relational Manipulation Learning from Pixels", 2024.** <https://arxiv.org/abs/2410.08822>
  *observed* (abstract): "SOLD outperforms DreamerV3 and TD-MPC2 ... across a range of benchmark
  robotic environments that require relational reasoning and manipulation." Venue ICML 2025
  (*recalled*). Directly compares against the two world-model families we are likely to monitor.
- **Manuelli, Li, Florence, Tedrake, "Keypoints into the Future", 2020.**
  <https://arxiv.org/abs/2009.05085> *observed* (abstract): keypoint dynamics models "show
  compelling performance improvements over alternative methods for vision-based RL with
  autoencoder-type vision training." CoRL 2020 (*recalled*).
- **Ye, Gandhi, Gupta, Tulsiani, "Object-centric Forward Modeling for Model Predictive Control",
  2019.** <https://arxiv.org/abs/1910.03568> *observed* (abstract): an explicit-location object
  model "leads to more sample-efficient and accurate predictions" and "improves over alternate
  implicit or pixel-space forward models." CoRL 2019 (*recalled*).
- **Minderer et al., "Unsupervised Learning of Object Structure and Dynamics from Videos",
  NeurIPS 2019.** <https://arxiv.org/abs/1906.07889> *observed* (abstract): "By modeling dynamics
  in the keypoint coordinate space, we achieve stable learning and avoid compounding of errors in
  pixel space."
- **Byravan & Fox, SE3-Nets, ICRA 2017** <https://arxiv.org/abs/1606.02378> and **Byravan, Leeb,
  Meier, Fox, SE3-Pose-Nets** <https://arxiv.org/abs/1710.00489>. *observed*: SE(3) prediction
  gives "a far more consistent prediction of object motion than traditional flow based networks";
  SE3-Pose-Nets controls "directly in the learned low-dimensional pose space" and "runs in
  real-time."
- Also verified (*observed* abstracts): Veerapaneni et al., OP3, CoRL 2019
  <https://arxiv.org/abs/1910.12827> ("two to three times better accuracy than a state-of-the-art
  video prediction model"); Ferraro et al., FOCUS <https://arxiv.org/abs/2307.02427>; Wu et al.,
  SlotFormer, ICLR 2023 <https://arxiv.org/abs/2210.05861>; Kulkarni et al., Transporter,
  NeurIPS 2019 <https://arxiv.org/abs/1906.11883>; Ferreira, Shao, Asfour, Bohg
  <https://arxiv.org/abs/1909.03749>.

**Consequence** (*inferred*): the quantity that the best manipulation dynamics models predict well
is object pose. A monitor that scores pose error is scoring the thing the model should be good at,
so an alarm is informative rather than noise.

## 3. Prediction error as a runtime monitor: prior art and what it lacks

- **Liu, Dass, Martín-Martín, Zhu, "Model-Based Runtime Monitoring with Interactive Imitation
  Learning", 2023.** <https://arxiv.org/abs/2310.17552> *observed* (abstract): "learns a
  latent-space dynamics model and a failure classifier, enabling our method to simulate future
  action outcomes and detect out-of-distribution and high-risk states preemptively." ICRA 2024
  (*recalled*). Same group as robosuite; the closest prior art.
- **Zhang et al., "Foresight: Failure Detection for Long-Horizon Robotic Manipulation with
  Action-Conditioned World Model Latents", 2026.** <https://arxiv.org/abs/2606.23085> *observed*:
  "monitors manipulation trajectories using latent representations from an action-conditioned
  world model"; evaluated "on LIBERO-Long."
- **Huang et al., FoMo-FD, 2026.** <https://arxiv.org/abs/2607.27511> *observed* (abstract): the
  method "outperforms observation-level anomaly baselines and a prediction-error variant of the
  same world model." Raw prediction error needs calibration or a density score; this is a design
  constraint for us, not a counter-argument to pose.
- **Ward et al., "Foundational World Models Accurately Detect Bimanual Manipulator Failures",
  ICRA 2026.** <https://arxiv.org/abs/2603.06987> *observed*: world-model uncertainty as conformal
  non-conformity scores for a runtime monitor.
- **Agia, Sinha et al., Sentinel, CoRL 2024.** <https://arxiv.org/abs/2410.04640> *observed*: "a
  statistical temporal action consistency measure ensures that we quickly detect ... erratic
  behavior at negligible computational cost"; combining detectors "detects 18% more failures."
- **Xu et al., FAIL-Detect, RSS 2025.** <https://arxiv.org/abs/2503.08558> *observed*: failure
  detection as "sequential out-of-distribution (OOD) detection" with conformal prediction.
- **Gu et al., SAFE, NeurIPS 2025.** <https://arxiv.org/abs/2506.09937> *observed* (PDF): uses VLA
  internal features; evaluated on LIBERO-10 with OpenVLA, π0 and π0-FAST.
- Background (*observed* that they exist): Chua et al., PETS, NeurIPS 2018
  <https://arxiv.org/abs/1805.12114>; Sekar et al., Plan2Explore, ICML 2020
  <https://arxiv.org/abs/2005.05960>; Sinha et al., system-level OOD
  <https://arxiv.org/abs/2212.14020> and RSS 2024 <https://arxiv.org/abs/2407.08735>.

**Gap** (*observed* across the 2026 LIBERO monitors above): every one works in latent or embedding
space. None scores the world model in pose space, and none reports an interpretable per-object
error. That is the gap this project fills, and it also means there is no direct prior result to
copy.

## 4. Imagination drift is real and is measured in state space

- **Lambert, Pister, Calandra, "Investigating Compounding Prediction Errors in Learned Dynamics
  Models", 2022.** <https://arxiv.org/abs/2203.09637> *observed*: one-step predictions "become
  inaccurate over longer horizons of composed prediction - called the compounding error problem";
  the underlying dynamics are "the strongest factor." Error is measured in state space.
- **Janner, Fu, Zhang, Levine, MBPO, NeurIPS 2019.** <https://arxiv.org/abs/1906.08253>
  *observed*: short "model-generated rollouts branched from real data" avoid the pitfalls of long
  imagination.
- **Motamed et al., "Do generative video models understand physical principles?" (Physics-IQ),
  2025.** <https://arxiv.org/abs/2501.09038> *observed*: physical understanding is "severely
  limited, and unrelated to visual realism ... visual realism does not imply physical
  understanding." A follow-up audit: <https://arxiv.org/abs/2606.18943>.
- **Chen et al., HaWMPO, 2026.** <https://arxiv.org/abs/2609.09941> *observed*: "long-horizon
  rollouts generated by world models often suffer from prediction hallucinations, producing biased
  state transitions"; evaluated on LIBERO.
- Benchmarks that already score "dynamics" separately from "quality" (*observed* abstracts):
  WorldScore, ICCV 2025 <https://arxiv.org/abs/2504.00983>; IRASim
  <https://arxiv.org/abs/2406.14540>; Genie Envisioner's EWMBench
  <https://arxiv.org/abs/2508.05635> ("visual fidelity, physical consistency, and
  instruction-action alignment").

**Consequence** (*inferred* from Physics-IQ and Lambert 2022): a rollout can look right and be
physically wrong, and the drift that matters is drift in state. PSNR/SSIM/LPIPS cannot see it;
pose error measures it directly. Not found in the literature: a paper that scores world-model
rollouts by object 6-DoF pose error specifically. We would be the first on LIBERO.

## 5. Pose metrics are cheap and interpretable

**What exists.** Pose error has standard, interpretable definitions from the 6-DoF estimation
literature: ADD / ADD-S (Xiang et al., PoseCNN, RSS 2018, <https://arxiv.org/abs/1711.00199>,
*observed* §VI-B: "We adopt the average distance (ADD) metric as proposed in [13]", where [13] is
Hinterstoisser et al. 2012, *recalled*), and the BOP pose-error functions that handle symmetric
objects (Hodaň et al., ECCV 2018, <https://arxiv.org/abs/1808.08319>, *observed*). By contrast,
PSNR and SSIM "fail to account for many nuances of human perception" (Zhang et al., LPIPS,
CVPR 2018, <https://arxiv.org/abs/1801.03924>, *observed*), and LPIPS needs a deep-network forward
pass per comparison.

**What does not exist.** No paper we found times a pose-based monitor against an image-based one.
The cost argument below is therefore ours (*inferred*), stated with numbers from this project's
own environment (`docs/libero_eval_setup.md` §6):

| Monitor signal | Per-step input | Per-step compute | Threshold meaning |
| --- | --- | --- | --- |
| Pose error | 7 floats per object (3 pos + 4 quat), 7 for the end-effector; ≈ 10 objects on `libero_10` task 0 | one L2 and one geodesic SO(3) distance per object, microseconds | "the model thinks the can is 4 cm from where it is" |
| Pixel error (PSNR/SSIM) | 128×128×3 per camera, two cameras | decoder forward pass + image metric | a number with no spatial or object meaning |
| LPIPS | same images | decoder + VGG/AlexNet forward pass | same, plus a learned metric's biases |

In simulation, ground-truth poses are free: robosuite computes `<obj>_pos` / `<obj>_quat` from
`sim.data` every step regardless of rendering (*observed* in `bddl_base_domain.py`). On a real
robot the same signal would come from a tracker; FoundationPose reports "Tracking runs much
faster at ∼32 Hz" (Wen et al., <https://arxiv.org/abs/2312.08344>, *observed* PDF), i.e. above
LIBERO's 20 Hz control rate, so the design transfers.

## 6. What the field does on LIBERO today, and why that is the opening

- **Cen et al., WorldVLA, 2025.** <https://arxiv.org/abs/2506.21539> *observed* (PDF §4.1): "For
  world model evaluation, we use the validation set and record the FVD, PSNR, SSIM, and LPIPS
  values." Pixel metrics only, on LIBERO.
- **Wang et al., EV-WM, 2026.** <https://arxiv.org/abs/2606.13053> *observed*: "visual or latent
  prediction alone does not determine whether an imagined future satisfies task-relevant
  predicates"; decodes rollouts into "structured event states"; used on LIBERO. Closest
  conceptual ally (predicates rather than poses).
- **Onto-EV-WM, 2026.** <https://arxiv.org/abs/2608.13901> *observed*: "grounding maps predicted
  or simulator-observed states to task ABoxes"; LIBERO-Goal and LIBERO-Plus.
- **Huang et al., H-WM, 2026.** <https://arxiv.org/abs/2602.11291> *observed*: builds
  LIBERO-Logic, pairing observations "with logical actions and predicate-based logical states";
  notes visual and latent world models are "prone to compounding errors over long horizons."
- **Perturbation suites as OOD triggers** (*observed* abstracts): LIBERO-Plus (Fei et al.,
  <https://arxiv.org/abs/2510.13626>): success drops "from 95% to below 30% under modest
  perturbations"; LIBERO-PRO (Zhou et al., <https://arxiv.org/abs/2510.03827>): "collapses to
  0.0%" under generalized perturbations. Both are in `third_party/` and give us labelled OOD
  episodes for free.
- Also on LIBERO: Foresight (LIBERO-Long), SAFE (LIBERO-10), HaWMPO, World-Env
  <https://arxiv.org/abs/2509.24948>, WorldAgen, AAAI 2026 <https://arxiv.org/abs/2609.08162>
  (its world-model head "predicts future states from past state-action trajectories" and its
  test-time training uses "ground-truth state transitions").

**Position** (*inferred*): LIBERO world models are evaluated with pixel metrics (WorldVLA) or
monitored in latent space (Foresight, FoMo-FD); the closest allies decode to symbolic predicates
(EV-WM, H-WM). Pose is the continuous, interpretable layer between those two: it is what the
predicates are computed from (`On`, `In` are pose tests in BDDL) and what the pixels render.
Monitoring there is cheaper than pixels and more informative than latents.

## 7. Concrete monitor definition (proposal)

For each step *t* and each object *o* in `env.obj_of_interest` plus the end-effector:

- position error `e_pos = ‖p̂_o(t) − p_o(t)‖₂`
- orientation error `e_rot = 2·arccos(|⟨q̂_o(t), q_o(t)⟩|)` (geodesic on SO(3), symmetric
  objects handled with the BOP-style minimum over the symmetry group)
- drift at horizon *H*: the same errors between an *H*-step imagined rollout started at *t−H*
  and the observed state at *t*

Alarm when a calibrated score exceeds a threshold; calibrate with conformal prediction on
successful nominal episodes (as FAIL-Detect and Ward et al. do, *observed*), because FoMo-FD
reports raw prediction error underperforming a calibrated score (*observed*). Validate against
labelled failures from the LIBERO-PRO / LIBERO-Plus perturbation suites.

## 8. Open items

- Measure the monitor's wall-clock cost in our own harness; nothing in the literature does.
- Decide how to score fixtures (stove, cabinet, drawer): they are not in the `obs` dict
  (`docs/libero_eval_setup.md` §6); read articulation from `sim.data.qpos`.
- Not checked this session: 1X world-model challenge, VBench, Cosmos-Predict on LIBERO,
  Hinterstoisser 2012 primary text, kPAM, UniVLA (Bu et al.).
- The research agent's PDF text extracts are in `/tmp/wmm/*.txt` on the Mac for re-quoting
  (ephemeral).

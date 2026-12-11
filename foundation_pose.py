"""FoundationPose (NVlabs, CVPR 2024) on simulator renders of the scripted events, and the monitor fed its poses.

    foundation_pose.py [--check]                 driver: one Ray GPU task per event of data/events, then report
    foundation_pose.py unit EVENT RUN_DIR        one event, inside the FoundationPose image
    foundation_pose.py scan --events E1,E2       refuse blank or broken renders (driver runs it)
    foundation_pose.py report RUN_DIR            pose_errors.csv, event_scores.csv, metrics, tables

Renders come from `gen_events.py` (data/events/renders: RGB-D npz per event / camera / resolution). Frame 0 is registered
with the simulator's ground-truth instance mask, frames 1..20 are tracked without a mask, and depth is noise-free
simulator depth. Both are privileged, so every number here is an upper bound on FoundationPose in this setting.

Pose errors are against the simulator pose (object in camera = inv(cam_in_world) @ obj_in_world). A frame is lost
when ADD-S > 5 cm. As a convention check, the mesh rendered at the ground-truth pose is compared with the
simulator's mask (recall: the fraction of mask pixels the render covers; the render also covers occluded parts, so
IoU is not informative) and depth (median residual): a wrong camera convention, K or mesh scale would show there.

The monitor with FoundationPose replaces each event's object positions by FoundationPose's (in world frame); the
end effector and gripper still come from proprioception. It is scored with the same 2-fold cross-fitted
thresholds as the ground-truth oracle, on the same events. Results are also broken down by event type
(grasp / transport) and fault source.
"""

import argparse
import getpass
import json
import os
import shlex
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent

# ---- setup: the reported protocol; argparse defaults read from here
DATA = "data/events"  # scripted events: poses.jsonl, labels.jsonl
RENDERS = "data/events/renders"  # gen_events.py output: events/<id>/<camera>_<res>.npz, meshes/, manifest.json
CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}  # our tag -> MuJoCo camera
RESOLUTIONS = (256, 512)  # square renders, pixels
FRAMES = list(range(21))  # register at frame 0 with the ground-truth mask, track frames 1..20
EST_REFINE_ITER = 5  # FoundationPose refinement iterations at registration
TRACK_REFINE_ITER = 2  # refinement iterations per tracked frame
LOST_CM = 5.0  # a frame is lost when ADD-S exceeds this
SURFACE_POINTS = 2000  # mesh points sampled for ADD / ADD-S
RENDER_MIN_DEPTH_M = 0.001  # rendered depth above this is object silhouette
REPORT_K = (0, 5, 10, 20)  # frames shown in overlays and per-frame metrics
OVERLAY_ALPHA = 0.55  # overlay: weight of the rendered mesh over the image
OVERLAY_AXIS_M = 0.05  # overlay: length of the drawn object axes
OVERLAY_SHRINK = 0.6  # overlay: downscale for images above the smallest resolution
CUTOFFS = (5, 10, 20)  # monitor cutoffs, steps after the action
MONITOR_TERMS = ("object", "combined")  # monitor terms that use the object pose
NOISE_CM = (1.0, 2.0, 5.0)  # degraded-oracle noise (per axis) on the same events
SEEDS = 20  # degraded-oracle seeds
DISP_PER_SIGMA = 2.257  # mean |error of p(k)-p(0)| per cm of iid per-axis noise: sqrt(2) * sqrt(8/pi)
RGB_STD_MIN = 2.0  # render scan: an all-black (failed render) frame has RGB std 0
DEPTH_STD_MIN_M = 1e-3  # render scan: minimum per-frame depth std

# ---- Ray pool: whole-GPU actors (num_gpus=1) with batched events per container invocation
PEAK_MIB = 4878  # measured peak GPU memory of one event (max of torch reserved and nvidia-smi)
CPUS = 2  # Ray CPUs per shard
MAX_RUNNING = 8  # max concurrent GPU actors
BATCH_EVENTS = 8  # events per container launch (amortizes Apptainer + weight load)

# ---- FoundationPose container
SCRATCH = f"/scratch/{getpass.getuser()}"  # bound into the container
SIF = f"{SCRATCH}/fp/foundationpose.sif"  # NVlabs' prebuilt image (wenbowen123/foundationpose), pulled by setup.sh
CODE_DIR = f"{SCRATCH}/fp/FoundationPose"  # unmodified upstream clone, with weights/
MYCPP_BUILD = f"{SCRATCH}/fp/mycpp_build"  # out-of-tree build of the clone's mycpp (setup.sh; the image does not ship it)
TORCH_EXT = f"{SCRATCH}/fp/torch_ext_compute80"  # nvdiffrast plugin build cache
APPTAINER = "/apps/common/software/apptainer/1.4.0/bin/apptainer"
HOST_CUDA_LIBS = "libcuda.so libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4"

PRIVILEGED = ("Frame-0 registration uses the simulator's ground-truth instance mask (privileged: a real system "
              "needs a detector/segmenter) and depth is noise-free simulator depth (privileged), so these numbers "
              "are an upper bound on FoundationPose in this setting.")

if os.environ.get("FP_IN_CONTAINER") == "1":
    if not list(Path(MYCPP_BUILD).glob("mycpp*.so")):
        sys.exit(f"build FoundationPose's mycpp first, inside the image: cmake -S {CODE_DIR}/mycpp -B {MYCPP_BUILD} "
                 f"-DPYTHON_EXECUTABLE=/opt/conda/envs/my/bin/python; make -C {MYCPP_BUILD}")
    import torch.utils.cpp_extension as _cpp_ext

    # Build compute_80 PTX for A100 GPUs under the container's nvcc 11.3.
    _cpp_ext._get_cuda_arch_flags = lambda cflags=None: ["-gencode=arch=compute_80,code=compute_80"]
    from estimater import *  # noqa: F403  (FoundationPose, ScorePredictor, PoseRefinePredictor, torch, np, cv2, trimesh, dr, ...)


def reexec_in_container():
    """FoundationPose needs its own stack (torch 2.0 cu118, nvdiffrast, pytorch3d, kaolin): rerun inside the image."""
    # the image's empty placeholder libcuda shadows the host driver; put only the host's compute libs first
    inner = ("export PATH=/opt/conda/envs/my/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; "
             "h=$(mktemp -d); for l in " + HOST_CUDA_LIBS + "; do ln -s /.singularity.d/libs/$l $h/$l; done; "
             "export LD_LIBRARY_PATH=$h:$LD_LIBRARY_PATH; "
             f"cd {shlex.quote(CODE_DIR)}; exec python -u {shlex.quote(str(Path(__file__).resolve()))} {shlex.join(sys.argv[1:])}")
    env = {"FP_IN_CONTAINER": "1", "PYTHONPATH": f"{MYCPP_BUILD}:{CODE_DIR}", "TORCH_EXTENSIONS_DIR": TORCH_EXT,
           "CUDA_HOME": "/usr/local/cuda", "OPENCV_IO_ENABLE_OPENEXR": "1",
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    cmd = [APPTAINER, "exec", "--nv", "--cleanenv", "--bind", SCRATCH]
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    os.execv(APPTAINER, cmd + [SIF, "bash", "-c", inner])


# ---- inside the container

def load_mesh(path):
    m = trimesh.load(path)
    if isinstance(m, trimesh.Scene):
        geoms = list(m.geometry.values())
        m = geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(geoms)
    return m


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def surface_points(mesh):
    pts, _ = trimesh.sample.sample_surface(mesh, SURFACE_POINTS, seed=0)
    return torch.as_tensor(np.asarray(pts), dtype=torch.float32, device="cuda")


def add_metrics(pts, T_est, T_gt):
    """ADD and ADD-S (symmetric: mean distance from each GT point to the nearest estimated point), in cm."""
    Te = torch.as_tensor(T_est, dtype=torch.float32, device="cuda")
    Tg = torch.as_tensor(T_gt, dtype=torch.float32, device="cuda")
    pe = pts @ Te[:3, :3].T + Te[:3, 3]
    pg = pts @ Tg[:3, :3].T + Tg[:3, 3]
    add = (pe - pg).norm(dim=1).mean().item()
    adds = torch.cdist(pg, pe).min(dim=1).values.mean().item()
    return add * 100.0, adds * 100.0


def render_pose(mesh_tensors, K, H, W, T, glctx):
    color, depth, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=torch.as_tensor(T[None], dtype=torch.float, device="cuda"),
                                        glctx=glctx, mesh_tensors=mesh_tensors)
    return color[0].cpu().numpy(), depth[0].cpu().numpy()


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def run_one(mesh, mesh_tensors, pts, scorer, refiner, glctx, d):
    K = d["K"].astype(np.float64)
    rgb, depth, mask = d["rgb"], d["depth"].astype(np.float32), d["mask"].astype(bool)
    H, W = rgb.shape[1:3]
    gt = np.linalg.inv(d["cam_in_world"]) @ d["obj_in_world"]  # object in OpenCV camera, per frame
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                         refiner=refiner, glctx=glctx, debug_dir="/tmp/fp_debug", debug=0)
    poses = np.zeros((len(FRAMES), 4, 4))
    ms = np.full(len(FRAMES), np.nan)
    err_msg = None
    for k in FRAMES:
        try:
            t0 = sync_time()
            if k == 0:
                poses[0] = est.register(K=K, rgb=rgb[0], depth=depth[0], ob_mask=mask[0], iteration=EST_REFINE_ITER)
            else:
                poses[k] = est.track_one(rgb=rgb[k], depth=depth[k], K=K, iteration=TRACK_REFINE_ITER)
            ms[k] = (sync_time() - t0) * 1000
        except Exception:  # keep the run; carry the last pose forward and say so
            err_msg = traceback.format_exc()
            print(err_msg, flush=True)
            poses[k] = poses[k - 1] if k > 0 else np.eye(4)
    pos = np.array([np.linalg.norm(poses[k][:3, 3] - gt[k][:3, 3]) * 100 for k in FRAMES])
    rot = np.array([rot_err_deg(poses[k][:3, :3], gt[k][:3, :3]) for k in FRAMES])
    am = np.array([add_metrics(pts, poses[k], gt[k]) for k in FRAMES])
    recall, resid = [], []
    for k in FRAMES:
        _, rd = render_pose(mesh_tensors, K, H, W, gt[k], glctx)
        sil = rd > RENDER_MIN_DEPTH_M
        recall.append(float((sil & mask[k]).sum() / max(1, mask[k].sum())))
        both = sil & mask[k] & (depth[k] > RENDER_MIN_DEPTH_M)
        resid.append(float(np.median(np.abs(rd[both] - depth[k][both])) * 1000) if both.any() else float("nan"))
    return {"pos_cm": pos, "rot_deg": rot, "add_cm": am[:, 0], "adds_cm": am[:, 1], "ms": ms, "est": poses, "gt": gt,
            "est_world": d["cam_in_world"] @ poses, "gt_world": d["obj_in_world"], "gt_render_mask_recall": np.array(recall),
            "gt_render_depth_resid_mm": np.array(resid), "mask_px": mask.reshape(len(FRAMES), -1).sum(1), "error": err_msg}


def overlay(path, d, gt, est_poses, mesh_tensors, glctx, adds, pos):
    """Rows k in REPORT_K; left the mesh at the GT pose, right at FoundationPose's."""
    K = d["K"].astype(np.float64)
    H, W = d["rgb"].shape[1:3]
    rows = []
    for k in REPORT_K:
        panels = []
        for tag, T in (("GT", gt[k]), ("FoundationPose", est_poses[k])):
            col, rd = render_pose(mesh_tensors, K, H, W, T, glctx)
            m = (rd > RENDER_MIN_DEPTH_M)[..., None]
            img = d["rgb"][k].astype(np.float32)
            img = np.where(m, (1 - OVERLAY_ALPHA) * img + OVERLAY_ALPHA * col * 255.0, img).astype(np.uint8)
            img = draw_xyz_axis(img, ob_in_cam=T, scale=OVERLAY_AXIS_M, K=K, thickness=2, transparency=0, is_input_rgb=True)
            txt = f"{tag} k={k}" + ("" if tag == "GT" else f"  pos {pos[k]:.1f}cm ADD-S {adds[k]:.1f}cm")
            img = np.ascontiguousarray(img)
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if W <= min(RESOLUTIONS) else 0.6, (255, 255, 0), 1, cv2.LINE_AA)
            panels.append(img)
        rows.append(np.concatenate(panels, 1))
    canvas = np.concatenate(rows, 0)
    if W > min(RESOLUTIONS):
        canvas = cv2.resize(canvas, None, fx=OVERLAY_SHRINK, fy=OVERLAY_SHRINK, interpolation=cv2.INTER_AREA)
    imageio.imwrite(path, canvas)


def gpu_mem_mib():
    """This process's GPU memory as nvidia-smi sees it (includes the CUDA context and nvdiffrast)."""
    out = os.popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits").read()
    for line in out.splitlines():
        pid, mib = (x.strip() for x in line.split(","))
        if pid == str(os.getpid()):
            return float(mib)
    return None


def unit(args):
    """Register + track one or more comma-separated events; write RUN_DIR/units/<event>.json."""
    set_logging_format(logging.WARNING)
    run_dir = Path(args.run_dir)
    (run_dir / "units").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    event_list = [e for e in args.event.split(",") if e]
    overlay_set = set(event_list) if args.overlay else {e for e in (args.overlays or "").split(",") if e}
    gpu = torch.cuda.get_device_name(0)
    print("GPU:", gpu, torch.cuda.get_device_capability(0), flush=True)
    scorer, refiner, glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    mesh_cache, warm = {}, False
    for ev in event_list:
        out_path = run_dir / "units" / f"{ev}.json"
        if out_path.exists():
            print("UNIT CACHED", ev, flush=True)
            continue
        edir = args.renders / "events" / ev
        meta = json.loads((edir / "meta.json").read_text())
        base = meta["target"].rsplit("_", 1)[0]
        if base not in mesh_cache:
            mesh = load_mesh(str(args.renders / "meshes" / base / "model.obj"))
            mt, pts = make_mesh_tensors(mesh), surface_points(mesh)
            print(f"MESH {base}: kind={mesh.visual.kind} verts={len(mesh.vertices)} extents_m={np.round(mesh.extents, 4).tolist()}", flush=True)
            mesh_cache[base] = (mesh, mt, pts)
        mesh, mt, pts = mesh_cache[base]
        set_seed(0)
        torch.cuda.reset_peak_memory_stats()
        runs = {}
        for cam in CAMERAS:
            for res in RESOLUTIONS:
                d = dict(np.load(edir / f"{cam}_{res}.npz"))
                if len(d["rgb"]) != len(FRAMES):
                    sys.exit(f"{edir}/{cam}_{res}.npz has {len(d['rgb'])} frames, expected {len(FRAMES)}")
                if not warm:  # CUDA / nvdiffrast / cudnn warm-up, not timed
                    run_one(mesh, mt, pts, scorer, refiner, glctx, d)
                    warm = True
                    set_seed(0)
                t0 = time.time()
                r = run_one(mesh, mt, pts, scorer, refiner, glctx, d)
                a = r["adds_cm"]
                ks, adds = "/".join(map(str, REPORT_K)), "/".join(f"{a[k]:.2f}" for k in REPORT_K)
                print(f"RUN {ev} {meta['source']} {meta['label']} {base} {cam} {res}: ADD-S k{ks}={adds} cm "
                      f"lost={int((a[1:] > LOST_CM).sum())}/{len(FRAMES) - 1} "
                      f"reg={r['ms'][0]:.0f}ms track={np.nanmedian(r['ms'][1:]):.1f}ms "
                      f"GT-render mask recall={np.nanmean(r['gt_render_mask_recall']):.3f} depth-resid={np.nanmedian(r['gt_render_depth_resid_mm']):.2f}mm "
                      f"({time.time() - t0:.1f}s)", flush=True)
                if ev in overlay_set:
                    overlay(str(run_dir / "figures" / f"overlay_{ev}_{cam}_{res}.png"), d, r["gt"], r["est"], mt, glctx,
                            r["adds_cm"], r["pos_cm"])
                runs[f"{cam}_{res}"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()}
        mem = {"nvidia_smi_mib": gpu_mem_mib(), "torch_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
               "torch_max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
        print("GPU_MEM", json.dumps(mem), flush=True)
        out = {"event_id": ev, "target": meta["target"], "source": meta["source"], "label": meta["label"],
               "gpu": gpu, "gpu_mem": mem, "runs": runs}
        out_path.write_text(json.dumps(out))
        print("UNIT DONE", ev, flush=True)


# ---- driver (Ray, Python 3.11, stdlib only)

def check_inputs(renders, data, events):
    """Every file a unit and the report read exists and matches the dataset; returns {event: (event_type, source)}."""
    import oracle

    steps = {e["event_id"]: len(e["steps"]) for e in oracle.load_jsonl(data / "poses.jsonl")}
    labels = {r["event_id"]: r for r in oracle.load_jsonl(data / "labels.jsonl")}
    types = oracle.event_types(data)
    problems, kinds = [], {}
    for e in events:
        edir = renders / "events" / e
        if not (edir / "meta.json").exists():
            problems.append(f"{e}: no meta.json")
            continue
        meta = json.loads((edir / "meta.json").read_text())
        mesh = renders / "meshes" / meta["target"].rsplit("_", 1)[0] / "model.obj"
        problems += [f"{e}: missing {p}" for p in [mesh] + [edir / f"{c}_{r}.npz" for c in CAMERAS for r in RESOLUTIONS]
                     if not p.exists()]
        if e not in types:
            problems.append(f"{e}: no event_type in {data / 'inputs.jsonl'}")
        elif meta["source"] != labels[e]["source"]:
            problems.append(f"{e}: renders say source {meta['source']}, labels.jsonl says {labels[e]['source']}")
        if steps.get(e) != len(FRAMES):
            problems.append(f"{e}: {steps.get(e)} steps in poses.jsonl, expected {len(FRAMES)}")
        kinds[e] = (types.get(e), meta["source"])
    if problems:
        sys.exit("input check failed:\n  " + "\n  ".join(problems))
    return kinds


def drive(args):
    import cluster
    import oracle
    from results import Run, dataset_ref

    if not (args.renders / "manifest.json").exists():
        sys.exit(f"no renders in {args.renders}: run gen_events.py first")
    data = (REPO / args.data).resolve()
    manifest = json.loads((args.renders / "manifest.json").read_text())
    scored = {e["event_id"] for e in oracle.load(data)[0]}
    rendered = args.events.split(",") if args.events else sorted(manifest["events"])
    events = [e for e in rendered if e in scored]
    kinds = check_inputs(args.renders, data, events)
    overlays = {next(e for e in events if kinds[e] == k) for k in set(kinds.values())}
    counts = {f"{t}/{s}": list(kinds.values()).count((t, s)) for t, s in sorted(set(kinds.values()))}
    print(f"{len(events)} scored events with renders ({len(rendered) - len(events)} rendered but not scored, "
          f"e.g. AMBIGUOUS); all inputs present; {counts}; overlays {sorted(overlays)}", flush=True)
    scan_cmd = [os.environ["UV"], "run", "--no-sync", "--project", str(REPO), "python", str(Path(__file__).resolve()),
                "scan", "--renders", str(args.renders), "--events", ",".join(events)]
    if subprocess.run(scan_cmd).returncode:
        sys.exit("render scan failed: blank or broken frames (see above)")
    if args.check:
        return
    gpus = cluster.gpu_fraction(PEAK_MIB)
    run = Run.start(
        "foundation_pose", data.name,
        config={"renders": str(args.renders), "data": str(data), "events": events,
                "cameras": CAMERAS, "resolutions": list(RESOLUTIONS),
                "init": "gt_mask", "depth": "simulator metric depth, noise-free",
                "frames": f"register at 0, track_one at 1..{FRAMES[-1]}", "est_refine_iter": EST_REFINE_ITER,
                "track_refine_iter": TRACK_REFINE_ITER, "lost_rule": f"adds_cm > {LOST_CM:g}",
                "summary_frames": "1..20 (tracking frames) pooled over events",
                "ms_per_frame_definition": "mean over frames 1..20 (track_one); register time is step 0 in pose_errors.csv",
                "weights": {"refiner": "2023-10-28-18-33-37", "scorer": "2024-01-11-20-02-45"},
                "weights_variant": "no_diffusion (public release)",
                "mesh": "visual mesh of the LIBERO asset, metres, MJCF object-body frame",
                "image_orientation": "upright OpenCV (lerobot native frame flipped vertically)",
                "ray_task": {"gpus": gpus, "cpus": CPUS, "peak_gpu_mib": PEAK_MIB, "sizing": "whole-GPU Ray actor (num_gpus=1)",
                             "max_running": MAX_RUNNING},
                "results_dir": str(Path(args.out) / "results") if args.out else None,
                "monitor": {"cutoffs": CUTOFFS, "folds": 2,
                            "threshold": "per term and combined: 95th pct of its score over SUCCESS events, other fold",
                            "object_position": "FoundationPose object-in-camera composed with cam_in_world (world "
                                               "frame); eef and gripper from proprioception (poses.jsonl)",
                            "degraded_noise_cm": NOISE_CM, "seeds": SEEDS},
                "foundationpose_commit": os.popen(f"git -C {CODE_DIR} rev-parse HEAD 2>/dev/null").read().strip()},
        datasets=[dataset_ref(data.name, data)],
        protocol=(f"{PRIVILEGED} Events: every event with renders ({len(events)}); nothing tuned on them. "
                  "ms/frame is measured on a dedicated GPU (one whole-GPU Ray actor per event). The ground-truth oracle, the degraded "
                  "oracle and the monitor on FoundationPose poses are scored on the same events, thresholds "
                  "cross-fitted on SUCCESS events of the other fold. "
                  "Labels come from the simulator physics the object term measures."),
        out_root=Path(args.out) / "outputs" if args.out else None)
    print("RUN_DIR", run.dir, flush=True)
    flags = ["--renders", str(args.renders)]
    shards = [events[i:i + BATCH_EVENTS] for i in range(0, len(events), BATCH_EVENTS)]
    jobs = {}
    for idx, shard in enumerate(shards):
        ov = [e for e in shard if e in overlays]
        jobs[f"shard_{idx:02d}"] = [
            "foundation_pose.py", "unit", ",".join(shard), str(run.dir), *flags,
            *(["--overlays", ",".join(ov)] if ov else []),
        ]
    t0 = time.time()
    done = cluster.run_all(jobs, run.dir / "logs", gpus=gpus, cpus=CPUS, max_running=MAX_RUNNING)
    hours = (time.time() - t0) / 3600
    print(f"{len(events)} units ({len(done)} shards) in {hours:.2f} h = {len(events) / hours:.1f} events/hour", flush=True)
    run.record["config"]["ray_task"]["events_per_hour"] = round(len(events) / hours, 1)
    (run.dir / "run.json").write_text(json.dumps(run.record, indent=2) + "\n")
    failed = [n for n, rc in done if rc]
    if failed:
        print("FAILED units:", failed, flush=True)
    [(_, rc)] = cluster.run_all({"report": ["foundation_pose.py", "report", str(run.dir)]}, run.dir / "logs", cpus=1)
    print("report log:", run.dir / "logs" / "report.log", flush=True)
    sys.exit(1 if failed or rc else 0)


# ---- report (main venv: numpy, pandas)

def scan(args):
    """Refuse blank or broken renders: per frame RGB std, finite non-constant depth, non-empty mask at frame 0."""
    import numpy as np

    bad, rows = [], {}
    for e in args.events.split(","):
        for cam in CAMERAS:
            for res in RESOLUTIONS:
                d = np.load(args.renders / "events" / e / f"{cam}_{res}.npz")
                rgb, depth, mask = d["rgb"].astype(np.float32), d["depth"], d["mask"].astype(bool)
                rgb_std = rgb.reshape(len(rgb), -1).std(1)
                finite = np.isfinite(depth).reshape(len(depth), -1).mean(1)
                depth_std = np.array([np.nanstd(np.where(np.isfinite(x), x, np.nan)) for x in depth])
                mask_px = mask.reshape(len(mask), -1).sum(1)
                r = rows.setdefault(f"{cam}_{res}", {"rgb_std": [], "depth_finite": [], "depth_std_m": [], "mask_px_k0": [],
                                                       "mask_empty_frames": 0})
                r["rgb_std"].append(rgb_std.min())
                r["depth_finite"].append(finite.min())
                r["depth_std_m"].append(depth_std.min())
                r["mask_px_k0"].append(mask_px[0])
                r["mask_empty_frames"] += int((mask_px == 0).sum())
                if rgb_std.min() < RGB_STD_MIN or finite.min() < 1 or depth_std.min() < DEPTH_STD_MIN_M or mask_px[0] == 0:
                    bad.append(f"{e} {cam}_{res}: min rgb std {rgb_std.min():.2f}, min finite depth {finite.min():.3f}, "
                               f"min depth std {depth_std.min():.4f} m, mask px at k=0 {mask_px[0]}")
    print(f"render scan, minimum over {len(args.events.split(','))} events x {len(FRAMES)} frames")
    for tag, r in rows.items():
        print(f"  {tag:<14} rgb std {min(r['rgb_std']):7.2f}  depth finite {min(r['depth_finite']):.3f}  "
              f"depth std {min(r['depth_std_m']):.4f} m  mask px k0 {min(r['mask_px_k0']):6d}  "
              f"frames with empty mask {r['mask_empty_frames']}")
    for b in bad:
        print("  BAD", b)
    sys.exit(1 if bad else 0)


POSE_METRICS = ["pos_err_cm_median", "pos_err_cm_p90", "pos_err_cm_mean", "disp_err_cm_mean", "sigma_equiv_cm",
                "rot_err_deg_median", "adds_cm_median", "lost_fraction", "pos_err_gt5cm_fraction", "ms_per_frame"]
BY_TYPE_METRICS = ["pos_err_cm_median", "pos_err_cm_p90", "disp_err_cm_mean", "lost_fraction", "pos_err_gt5cm_fraction"]
ORACLE_GROUP = "events=with_renders"  # the ground-truth oracle rows, on the same events as FoundationPose
UPPER_BOUND = "Ground-truth frame-0 mask and noise-free depth (privileged): an upper bound."
SPLIT = "group.str.contains('event_type=|source=|grasp_without_shift_object')"
TABLES = [
    {"name": "accuracy", "index": ["group"], "columns": ["metric"],
     "query": f"subject_type == 'estimator' and cutoff_steps.isna() and metric in {POSE_METRICS} and not {SPLIT}",
     "caption": "FoundationPose error against simulator ground truth, frames 1--20 pooled. Lost: ADD-S $>$ 5\\,cm. "
                "Displacement error: error of $p(k)-p(0)$, the object term's input; $\\sigma$-equivalent = "
                "displacement error / 2.26. ms/frame: {shared}. " + UPPER_BOUND},
    {"name": "accuracy_by_type", "index": ["group"], "columns": ["metric"],
     "query": f"subject_type == 'estimator' and cutoff_steps.isna() and metric in {BY_TYPE_METRICS} and {SPLIT}",
     "caption": "FoundationPose error by event type and source, frames 1--20 pooled. {finding_short} " + UPPER_BOUND},
    {"name": "headline", "index": ["subject", "group"], "columns": ["metric"],
     "query": f"subject_type == 'monitor' and condition == 'normal' and not {SPLIT} and ((cutoff_steps == "
              f"'{{cutoff}}' and metric in {{detection}}) or metric in {{ttd}})",
     "caption": "Monitor at 0.25\\,s with FoundationPose object positions vs the ground-truth oracle, same events. "
                "False alarms on natural successes; held faults separate. Decision-ready = cutoff time + pose latency + "
                "scoring time. " + UPPER_BOUND},
    {"name": "by_event_type", "index": ["group", "subject"], "columns": ["metric"],
     "query": "subject_type == 'monitor' and condition == 'normal' and (group.str.contains('event_type=') or "
              "group.str.contains('grasp_without_shift_object')) and ((cutoff_steps == '{cutoff}' and metric in "
              "['auroc', 'failure_recall', 'false_alarm_rate', 'held_fault_alarm_rate']) or "
              "metric == 'time_to_detect_median_steps')",
     "caption": "Monitor at 0.25\\,s by event type (thresholds pooled over all events). " + UPPER_BOUND},
    {"name": "by_source", "index": ["group", "subject"], "columns": ["metric"],
     "query": "subject_type == 'monitor' and condition == 'normal' and cutoff_steps == '{cutoff}' and "
              "group.str.contains('source=') and metric in ['failure_recall', 'false_alarm_rate', "
              "'held_fault_alarm_rate']",
     "caption": "Monitor at 0.25\\,s by event type and source. {finding_short} " + UPPER_BOUND},
    {"name": "label_sanity", "index": ["group", "subject", "cutoff_steps"], "columns": ["metric"],
     "query": "subject_type == 'monitor' and condition == 'normal' and cutoff_steps in ['10', '20'] and not "
              "group.str.contains('source=|grasp_without_shift_object') and metric in ['auroc', 'failure_recall', "
              "'false_alarm_rate']",
     "caption": "Label sanity check at 0.5\\,s and 1\\,s: the labels are defined from the same object-vs-gripper "
                "displacement the object term measures, so these cutoffs check the labels, not the monitor."},
    {"name": "degraded_subset", "index": ["subject", "condition"], "columns": ["cutoff_steps"],
     "query": "subject.str.startswith('degraded')",
     "caption": f"Degraded oracle (iid Gaussian noise on object position) on the same events, mean AUROC over {SEEDS} "
                "seeds (FAILURE vs natural successes)."},
]


def join(group, g):
    return group if g == "all" else f"{group},{g}"


def pose_metrics(rs):
    import numpy as np

    pos = np.array([r["pos_cm"] for r in rs])
    rot = np.array([r["rot_deg"] for r in rs])
    ad = np.array([r["adds_cm"] for r in rs])
    ms = np.array([r["ms"] for r in rs], dtype=float)
    est = np.array([r["est_world"] for r in rs])[..., :3, 3]
    gt = np.array([r["gt_world"] for r in rs])[..., :3, 3]
    disp = np.linalg.norm((est - est[:, :1]) - (gt - gt[:, :1]), axis=-1) * 100
    vals = {"pos_err_cm_median": np.median(pos[:, 1:]), "pos_err_cm_p90": np.percentile(pos[:, 1:], 90),
            "pos_err_cm_mean": pos[:, 1:].mean(), "disp_err_cm_mean": disp[:, 1:].mean(),
            "sigma_equiv_cm": disp[:, 1:].mean() / DISP_PER_SIGMA,
            "rot_err_deg_median": np.median(rot[:, 1:]), "adds_cm_median": np.median(ad[:, 1:]),
            "lost_fraction": (ad[:, 1:] > LOST_CM).mean(), "pos_err_gt5cm_fraction": (pos[:, 1:] > LOST_CM).mean(),
            "ms_per_frame": np.nanmean(ms[:, 1:])}
    return {k: float(v) for k, v in vals.items()}, pos, ad, ms


def pose_report(run, units, dataset, groups):
    """pose_errors.csv and the estimator metrics per camera and group; returns {camera_res: mean ms/frame}."""
    import numpy as np

    rows = []
    for u in units:
        for tag, r in u["runs"].items():
            cam, res = tag.rsplit("_", 1)
            for k in FRAMES:
                rows.append({"estimator": "foundationpose", "dataset": dataset, "event_id": u["event_id"], "camera": cam,
                             "resolution": int(res), "step": k, "pos_err_cm": r["pos_cm"][k], "rot_err_deg": r["rot_deg"][k],
                             "adds_cm": r["adds_cm"][k], "tracked": r["adds_cm"][k] <= LOST_CM, "ms": r["ms"][k]})
    run.write_units("pose_errors", rows)
    print(f"pose error, frames 1..{FRAMES[-1]} pooled over {len(units)} events")
    print(f"{'group':<62} {'n ev':>4} " + " ".join(f"{m[:9]:>9}" for m in POSE_METRICS))
    latency = {}
    for cam in CAMERAS:
        for res in RESOLUTIONS:
            group = f"camera={cam},res={res}"
            for g, ids in groups.items():
                rs = [u["runs"][f"{cam}_{res}"] for u in units if u["event_id"] in ids]
                vals, pos, ad, ms = pose_metrics(rs)
                base = dict(dataset=dataset, split="dev", subject_type="estimator", subject="foundationpose",
                            group=join(group, g))
                for metric, v in vals.items():
                    run.add_metric(**base, metric=metric, value=v, n=int(pos[:, 1:].size))
                print(f"{join(group, g):<62} {len(rs):4d} " + " ".join(f"{vals[m]:9.3f}" for m in POSE_METRICS))
                if g != "all":
                    continue
                latency[f"{cam}_{res}"] = vals["ms_per_frame"]
                recall = np.nanmean([r["gt_render_mask_recall"] for r in rs])
                resid = np.nanmedian([r["gt_render_depth_resid_mm"] for r in rs])
                run.add_metric(**base, metric="register_ms", value=float(np.nanmedian(ms[:, 0])), n=len(rs), notes="median")
                run.add_metric(**base, metric="gt_render_mask_recall", value=float(recall), n=int(pos.size),
                               notes="convention check: mask pixels covered by the mesh rendered at the GT pose")
                run.add_metric(**base, metric="gt_render_depth_resid_mm", value=float(resid), n=int(pos.size),
                               notes="convention check, median")
                for k in REPORT_K:
                    run.add_metric(**base, metric="pos_err_cm_median", value=float(np.median(pos[:, k])), n=len(rs),
                                   cutoff_steps=k)
                    run.add_metric(**base, metric="adds_cm_median", value=float(np.median(ad[:, k])), n=len(rs),
                                   cutoff_steps=k)
                print(f"{'':<62} convention check: GT-render mask recall {recall:.3f}, depth residual {resid:.2f} mm")
    return latency


def monitor_report(run, units, dataset, data, groups, latency):
    """Ground-truth oracle, monitor on FoundationPose positions and degraded oracle, all on the same scored events,
    with oracle.py's thresholds (oracle.score_events), metrics (oracle.detection, oracle.ttd_metrics) and groups."""
    import numpy as np
    import oracle
    from results import wilson_ci

    ids = {u["event_id"] for u in units}
    events, labels, _ = oracle.load(data)
    events = [e for e in events if e["event_id"] in ids]
    clean = {e["event_id"]: oracle.observed(e) for e in events}
    unit_rows = []

    def score(obs, subject, group, condition, terms, pose_s):
        t0 = time.perf_counter()
        recs = oracle.score_events(events, labels, obs)
        inference_s = (time.perf_counter() - t0) / (len(events) * len(CUTOFFS)) + pose_s
        first = oracle.first_alarms(events, labels, obs)
        unit_rows.extend({**r, "score": float(r["score"]), "alarm": bool(r["alarm"]), "monitor": f"{subject}.{r['term']}",
                          "dataset": dataset, "condition": condition, "inference_s": inference_s}
                         for r in recs if r["term"] in terms)
        base = dict(dataset=dataset, split="dev", subject_type="monitor")
        for g, gids in groups.items():
            for term in terms:
                for k in CUTOFFS:
                    sel = [r for r in recs if r["term"] == term and r["cutoff_steps"] == k and r["event_id"] in gids]
                    for metric, value, n, ci in oracle.detection(sel, inference_s if g == "all" else None):
                        notes = f"pose latency {pose_s * 1000:.1f} ms/frame" if metric == "decision_ready_s" else ""
                        run.add_metric(**base, subject=f"{subject}.{term}", group=join(group, g), metric=metric,
                                       value=value, n=n, cutoff_steps=k, ci=ci, notes=notes)
                        if g == "all" and k == oracle.HEADLINE_CUTOFF:
                            print(f"  {subject}.{term}@{k} {group:<28} {metric:<22} {value:.3f}  n={n}")
                if g.startswith("source="):
                    continue
                fails = {i: s for i, s in first[term].items() if i in gids and labels[i]["label"] == "FAILURE"}
                sequential = list(oracle.ttd_metrics(fails))
                succ = [s for i, s in first[term].items() if i in gids and oracle.natural_success(labels[i])]
                for metric, last in (("any_alarm_far_k5", oracle.HEADLINE_CUTOFF), ("any_alarm_far", oracle.WINDOW)):
                    hits = sum(s is not None and s <= last for s in succ)
                    sequential.append((metric, hits / len(succ), len(succ), wilson_ci(hits, len(succ))))
                for metric, value, n, ci in sequential:
                    run.add_metric(**base, subject=f"{subject}.{term}", group=join(group, g), metric=metric,
                                   value=value, n=n, ci=ci, notes="per-step alarms at k = 1..20")
                    if g == "all":
                        print(f"  {subject}.{term} {group:<31} {metric:<27} {value:.3f}  n={n}")
        for term, fars in oracle.resplit_far(events, labels, obs, oracle.HEADLINE_CUTOFF, oracle.RESPLITS).items():
            if term in terms:
                fars = sorted(fars)
                run.add_metric(**base, subject=f"{subject}.{term}", group=group, metric="false_alarm_rate_resplits",
                               value=sum(fars) / len(fars), n=oracle.RESPLITS, cutoff_steps=oracle.HEADLINE_CUTOFF,
                               ci=(fars[int(0.025 * len(fars))], fars[int(0.975 * len(fars)) - 1]),
                               notes=f"mean over {oracle.RESPLITS} random fold assignments; ci = 2.5-97.5 pct range")

    n_fail = sum(labels[e["event_id"]]["label"] == "FAILURE" for e in events)
    print(f"\nmonitor on {len(events)} scored events ({n_fail} FAILURE)")
    score(clean, "oracle", ORACLE_GROUP, "normal", oracle.TERMS, 0.0)
    for cam in CAMERAS:
        for res in RESOLUTIONS:
            fp = {u["event_id"]: np.array(u["runs"][f"{cam}_{res}"]["est_world"])[:, :3, 3] for u in units}
            obs = {i: (fp[i], eef, w) for i, (_, eef, w) in clean.items()}
            g = f"camera={cam},res={res}"
            score(obs, "foundationpose", g, g, MONITOR_TERMS, latency[f"{cam}_{res}"] / 1000)
    for noise in NOISE_CM:
        per_seed = {}
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            deg = {i: (oracle.degrade(o, rng, noise / 100), e, w) for i, (o, e, w) in clean.items()}
            recs = oracle.score_events(events, labels, deg)
            for term in MONITOR_TERMS:
                for k in CUTOFFS:
                    per_seed.setdefault((term, k), []).append(oracle.summarise(recs, term, k)[0]["auroc"][0])
        for (term, k), v in per_seed.items():
            run.add_metric(dataset=dataset, split="dev", subject_type="monitor", subject=f"degraded.{term}",
                           group=ORACLE_GROUP, condition=f"noise_cm={noise},drop_p=0.0,lag=0", metric="auroc",
                           value=float(np.mean(v)), n=len(events), cutoff_steps=k,
                           ci=(float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))),
                           notes=f"mean over {SEEDS} seeds; sd={np.std(v):.3f}; ci = seed 2.5-97.5 pct")
        print(f"degraded sigma={noise:g}cm (same events)  " + "  ".join(
            f"{t}@{k}={np.mean(v):.3f}" for (t, k), v in per_seed.items()))
    run.write_units("event_scores", unit_rows)


def group_label(group):
    """camera=wrist,res=256,source=transport/injected:slip -> wrist 256 px, transport: slip"""
    import oracle

    out = []
    for part in group.split(","):
        key, _, value = part.partition("=")
        if key == "camera":
            out.append(value)
        elif key == "res":
            out[-1] += f" {value}\\,px"
        elif key == "events":
            out.append("same events")
        elif key == "source":
            out.append(oracle.group_label(part))
        else:
            out.append(oracle.LABELS.get(part, part.replace("_", "\\_")))
    return ", ".join(out)


def lost_spans(run):
    """{"drop"|"slip": "a--b\\%"}: agentview frames with ADD-S > 5 cm after a drop / slip, from this run's metrics."""
    lost = {(m["group"].split(",")[1], m["group"].rsplit("/", 1)[-1]): m["value"] for m in run.metrics
            if m["subject_type"] == "estimator" and m["metric"] == "lost_fraction" and m["group"].startswith("camera=agentview")
            and m["group"].endswith(("injected:drop", "injected:slip"))}
    if not lost:
        return {}
    pct = {s: sorted(100 * v for (_, src), v in lost.items() if src.endswith(s)) for s in ("drop", "slip")}
    return {s: f"{v[0]:.0f}--{v[-1]:.0f}\\%" if round(v[0]) != round(v[-1]) else f"{v[0]:.0f}\\%" for s, v in pct.items()}


def finding(run):
    """The agentview drop/slip tracking loss, in words, from this run's metrics."""
    if not (span := lost_spans(run)):
        return ""
    return (f"On agentview, FoundationPose loses the object after a drop or slip ({span['drop']} of drop frames and "
            f"{span['slip']} of slip frames have ADD-S $>$ 5\\,cm), and its estimate drifts away from both the object "
            "and the gripper. The wrist camera tracks the same events. Because the drifting estimate also disagrees "
            "with the end-effector motion, the object term still alarms on these failures; a tracker that happened "
            "to follow the gripper would miss them instead.")


def finding_short(run):
    """finding(), in a caption's length."""
    if not (span := lost_spans(run)):
        return ""
    return (f"On agentview FoundationPose loses the object in {span['drop']} of drop and {span['slip']} of slip "
            "frames; the object term still alarms, as the drifting estimate disagrees with the end-effector motion.")


def report(args):
    import oracle
    import results
    from results import Run

    run_dir = Path(args.run_dir)
    record = json.loads((run_dir / "run.json").read_text())
    run = Run(record["experiment"], record["tag"], run_dir, record)
    data = Path(record["config"]["data"])
    units = [json.loads(p.read_text()) for p in sorted((run_dir / "units").glob("*.json"))]
    if not units:
        sys.exit(f"no unit outputs in {run_dir / 'units'}")
    missing = sorted(set(record["config"]["events"]) - {u["event_id"] for u in units})
    mems = [u["gpu_mem"]["nvidia_smi_mib"] for u in units if u["gpu_mem"]["nvidia_smi_mib"]]
    record["hardware"] = "cuda:" + ",".join(sorted({u["gpu"] for u in units}))
    record["datasets"] = [results.dataset_ref(data.name, data)]  # the report reads poses/labels/inputs now
    record["config"]["events_missing"] = missing
    reserved = max(u["gpu_mem"]["torch_max_reserved_mib"] for u in units)
    record["config"]["peak_gpu_mem_mib"] = {"nvidia_smi_max": max(mems, default=None), "torch_reserved_max": reserved,
                                            "measured_peak": max(mems + [reserved])}
    record["config"]["monitor"]["oracle"] = {"threshold": f"conformal rank ceil({oracle.THRESHOLD_PCT}/100 (n+1)) over "
                                                          "natural successes of the other fold",
                                             "folds": oracle.FOLDS, "headline_cutoff": oracle.HEADLINE_CUTOFF}
    print("events:", len(units), "missing:", missing, "peak GPU mem MiB:", record["config"]["peak_gpu_mem_mib"])
    _, labels, _ = oracle.load(data)
    groups = oracle.groups([u["event_id"] for u in units], oracle.event_types(data), labels)
    latency = pose_report(run, units, data.name, groups)
    folds = {zlib.crc32(u["event_id"].encode()) % oracle.FOLDS for u in units if oracle.natural_success(labels[u["event_id"]])}
    if len(folds) == oracle.FOLDS:  # thresholds are calibrated on natural successes of the other fold
        monitor_report(run, units, data.name, data, groups, latency)
    else:
        print("monitor skipped: needs natural successes in every fold")
    text = finding(run)
    record["protocol"] = record["protocol"].split(" On agentview, FoundationPose")[0] + (f" {text}" if text else "")
    run.finish("complete" if not missing else "partial")
    results.LABELS.update({
        "foundationpose": "FoundationPose", "foundationpose.object": "FoundationPose, object term",
        "foundationpose.combined": "FoundationPose, combined",
        **{m["group"]: group_label(m["group"]) for m in run.metrics if m["group"] != "all"},
        "pos_err_cm_median": "Pos.\\ med.\\ (cm)", "pos_err_cm_p90": "Pos.\\ p90 (cm)", "pos_err_cm_mean": "Pos.\\ mean (cm)",
        "disp_err_cm_mean": "Displ.\\ mean (cm)", "sigma_equiv_cm": "$\\sigma$-equiv.\\ (cm)",
        "rot_err_deg_median": "Rot.\\ med.\\ (deg)", "adds_cm_median": "ADD-S med.\\ (cm)", "lost_fraction": "Lost",
        "pos_err_gt5cm_fraction": "Pos.\\ $>$ 5\\,cm", "ms_per_frame": "ms/frame"})
    results.METRIC_ORDER.extend(m for m in POSE_METRICS + oracle.DETECTION + oracle.TIME_TO_DETECT
                                if m not in results.METRIC_ORDER)
    hw = record["hardware"].removeprefix("cuda:")
    shared = f"dedicated {hw}"
    fill = {"cutoff": oracle.HEADLINE_CUTOFF, "detection": oracle.DETECTION, "ttd": oracle.TIME_TO_DETECT,
            "finding_short": finding_short(run), "shared": shared}
    specs = [{**t, "query": t["query"].format(**fill), "caption": t["caption"].format(**fill), "percent": False,
              "ci": t["name"] == "headline"} for t in TABLES]
    out = results.write_tables([run_dir], specs, "foundation_pose", results_dir=record["config"]["results_dir"])
    print(f"\nRUN_ID {record['run_id']}\ntables in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    u = sub.add_parser("unit")
    u.add_argument("event")
    u.add_argument("run_dir")
    u.add_argument("--overlay", action="store_true", help="write GT-vs-FoundationPose overlay images")
    u.add_argument("--overlays", default="", help="comma-separated subset of events to render overlays for")
    r = sub.add_parser("report")
    r.add_argument("run_dir")
    sc = sub.add_parser("scan")
    sc.add_argument("--events", required=True)
    for p in (ap, u, sc):
        p.add_argument("--renders", default=RENDERS, help="gen_events.py renders")
    ap.add_argument("--data", default=DATA, help="dataset with poses.jsonl / labels.jsonl")
    ap.add_argument("--events", default="", help="comma-separated; default every event in the renders manifest")
    ap.add_argument("--check", action="store_true", help="check the inputs and exit; no Ray jobs")
    ap.add_argument("--out", help="write outputs/ and results/ under this dir instead of the repo (smoke tests)")
    args = ap.parse_args()
    if args.cmd != "report":
        args.renders = (REPO / args.renders).resolve()
    if args.cmd == "unit":
        if os.environ.get("FP_IN_CONTAINER") != "1":
            reexec_in_container()
        unit(args)
    elif args.cmd == "scan":
        scan(args)
    elif args.cmd == "report":
        report(args)
    else:
        drive(args)


if __name__ == "__main__":
    main()

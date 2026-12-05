"""Run repo scripts as Ray tasks on the shared cluster.

The cluster runs Python 3.11; lerobot needs 3.12. So drivers and Ray workers use this env
(third_party/ray-env), and each task runs its job in the main project as a subprocess. Home and
scratch are shared by every node, so nothing is uploaded. Launch a driver from the repo root,
with direnv loaded, on a cluster node:

    uv run --no-sync --project third_party/ray-env python oracle.py ...

Rendering is OSMesa (CPU), set by the repo's .envrc and forwarded to every task: NVIDIA EGL
faults (Xid 31) when it shares the GPU with CUDA.
"""

import os

# Ray's `uv run` hook would upload the repo as working_dir; every node already sees it.
os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"

import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ENV = Path(__file__).resolve().parent  # this env (third_party/ray-env)
REPO = ENV.parents[1]  # the main project, where every job runs
FORWARD = ("HF_", "UV_CACHE_DIR", "TORCH_HOME", "LIBERO_CONFIG_PATH", "MUJOCO_", "PYOPENGL_", "LP_NUM_THREADS",
           "WMM_", "PATH", "LD_LIBRARY_PATH")  # env var prefixes passed from the driver to every task
GPU_MIB = {"A100": 81920, "H200": 143771}  # nvidia-smi memory.total, by the worker's Ray accelerator_type
HEADROOM = 1.25  # gpu_fraction: claim this multiple of the measured peak


def connect():
    """Join the shared cluster: $RAY_ADDRESS, else the newest running cpu_head job (the head moves between nodes)."""
    import ray

    address = os.environ.get("RAY_ADDRESS")
    if not address:
        heads = subprocess.run(["squeue", "--me", "-h", "-n", "cpu_head", "-t", "R", "--sort=-S", "-o", "%N"],
                               capture_output=True, text=True, check=True).stdout.split()
        if not heads:
            sys.exit("no running cpu_head job: start the Ray head, or set RAY_ADDRESS")
        address = f"{heads[0]}:6379"
    ray.init(address=address, ignore_reinit_error=True, logging_level="ERROR")
    return ray


def gpu_fraction(peak_mib, headroom=HEADROOM):
    """Ray `gpus` for a job whose measured peak GPU memory is peak_mib, so Ray packs as many as fit.

    Sized for the smallest GPU among the live workers, so a job fits whichever worker Ray picks.
    """
    types = {r.split(":", 1)[1] for n in connect().nodes() if n["Alive"]
             for r in n["Resources"] if r.startswith("accelerator_type:")}
    if not types:
        sys.exit("no GPU worker is alive in the Ray cluster")
    return round(min(1.0, peak_mib * headroom / min(GPU_MIB[t] for t in types)), 3)


def _task(uv, argv, log):
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    cmd = [uv, "run", "--no-sync", "--project", str(REPO), "python", "-u", *argv]
    with open(log, "w") as fh:
        return subprocess.run(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def run_all(jobs, log_dir, gpus=0.0, cpus=1, max_running=None):
    """Run each job {name: argv} as one Ray task (argv is for the main project's python).

    max_running caps how many jobs are submitted at once (None: all). Output goes to
    <log_dir>/<name>.log; a progress bar counts finished jobs and failures are printed.
    Returns [(name, returncode)] in completion order.
    """
    if sys.version_info[:2] != (3, 11):
        sys.exit("run the driver with: uv run --no-sync --project third_party/ray-env python ...")
    if "LIBERO_CONFIG_PATH" not in os.environ:
        sys.exit("load the repo's direnv environment first")
    from tqdm import tqdm

    ray = connect()
    uv = os.environ["UV"]  # set by `uv run`: the real uv binary, not a shim
    env_vars = {k: v for k, v in os.environ.items() if k.startswith(FORWARD)}
    env_vars.update(RAY_ENABLE_UV_RUN_RUNTIME_ENV="0", VIRTUAL_ENV=str(ENV / ".venv"))
    runtime_env = {"py_executable": f"{uv} run --no-sync --project {ENV} python", "env_vars": env_vars}
    task = ray.remote(num_gpus=gpus, num_cpus=cpus, max_retries=0, runtime_env=runtime_env)(_task)
    todo, pending, done = list(jobs.items()), {}, []
    with tqdm(total=len(jobs), desc=Path(log_dir).name, unit="job", disable=not jobs) as bar:
        while todo or pending:
            while todo and len(pending) < (max_running or len(jobs)):
                name, argv = todo.pop(0)
                pending[task.remote(uv, argv, str(Path(log_dir) / f"{name}.log"))] = name
            [ref], _ = ray.wait(list(pending))
            name, rc = pending.pop(ref), ray.get(ref)
            done.append((name, rc))
            if rc:
                bar.write(f"FAILED {name} rc={rc}: {Path(log_dir) / f'{name}.log'}")
            bar.update()
    return done

"""What the repo promises: layout, pins, environment and the results schema. Standard library only."""

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKED = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split()
TOP_DIRS = {"docs", "policy", "results", "tests", "third_party"}  # tracked directories (outputs/ and data/ are gitignored)


def test_no_sbatch_files():
    assert not [f for f in TRACKED if f.endswith(".sbatch")]


def test_flat_layout():
    assert {f.split("/")[0] for f in TRACKED if "/" in f} <= TOP_DIRS


def test_pyproject_keeps_resolution_pins():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    # hf-libero is the runtime LIBERO; the upstream wheel installs zero modules.
    assert any(d.startswith("hf-libero") for d in deps), deps
    # Without this floor uv resolved tokenizers==0.10.3, which no longer builds under rustc.
    assert re.search(r"transformers>=4\.(4\d|[5-9]\d)|transformers>=[5-9]", " ".join(deps)), deps


def test_envrc():
    text = (ROOT / ".envrc").read_text()
    assert "export MUJOCO_GL=osmesa" in text  # NVIDIA EGL faults (Xid 31) beside CUDA
    assert "export PYOPENGL_PLATFORM=osmesa" in text
    assert "module load Mesa/" in text
    # hf-egl-probe ships a pre-3.5 CMakeLists.txt; CMake 4.x on ARC rejects it without this.
    assert "CMAKE_POLICY_VERSION_MINIMUM=3.5" in text
    assert "LIBERO_CONFIG_PATH" in text, "LIBERO prompts with input() on first import otherwise"
    assert "UV_PROJECT_ENVIRONMENT" not in text  # --project envs use their own .venv
    assert set(re.findall(r"WMM_\w+", text)) == {"WMM_SCRATCH"}  # no LIBERO variant switch


def test_ray_env_matches_cluster():
    project = tomllib.loads((ROOT / "third_party" / "ray-env" / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == "==3.11.*"
    assert "ray[default]==2.56.1" in project["dependencies"]


def test_results_columns_match_docs():
    spec = importlib.util.spec_from_file_location("results", ROOT / "results.py")
    results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    doc = (ROOT / "docs" / "RESULTS_FORMAT.md").read_text()
    metrics = doc.split("## metrics.csv", 1)[1].split("## Unit files", 1)[0]
    cells = re.findall(r"^\| (`\w+`(?:, `\w+`)*) \|", metrics, re.M)
    assert [c for cell in cells for c in re.findall(r"`(\w+)`", cell)] == results.METRIC_COLUMNS
    units = {name: [c.strip() for c in cols.split(",")]
             for name, cols in re.findall(r"`(\w+)\.csv` \([^)]*\): `([^`]*)`", doc)}
    assert units == results.UNIT_COLUMNS


def test_run_local_runs_jobs_in_order(tmp_path, monkeypatch):
    """WMM_LOCAL=1 replaces the Ray cluster: results.run_local runs the same {name: argv} jobs here, one at a time."""
    sys.path.insert(0, str(ROOT))
    import results

    monkeypatch.delenv(results.LOCAL_ENV, raising=False)
    assert not results.local_mode()
    monkeypatch.setenv(results.LOCAL_ENV, "1")
    assert results.local_mode()
    done = results.run_local({"a": ["-c", "print('hello')"], "b": ["-c", "import sys; sys.exit(3)"]}, tmp_path / "logs")
    assert done == [("a", 0), ("b", 3)]
    assert (tmp_path / "logs" / "a.log").read_text() == "hello\n"


"""Regression tests for cluster-config facts that were expensive to discover.

These run with the standard library only, so they pass on a machine that has no
simulator stack installed (the Mac). The simulator itself is exercised by the
Slurm smoke scripts on ARC, not here.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SBATCH_FILES = sorted((ROOT / "scripts").glob("*.sbatch"))


def test_sbatch_scripts_exist():
    assert SBATCH_FILES, "expected at least one scripts/*.sbatch"


def test_sbatch_scripts_do_not_inherit_login_ulimit():
    # Verified 2026-10-01: without --propagate=NONE a batch job inherits the login node's
    # 8 GB `ulimit -v` and MuJoCo model compilation dies with
    # "RuntimeError: Caught an unknown exception!" (jobs 7807781, 7807848 vs 7807876).
    for f in SBATCH_FILES:
        text = f.read_text()
        assert re.search(r"^#SBATCH --propagate=NONE\s*$", text, re.M), f"{f.name} lacks --propagate=NONE"


def test_sbatch_scripts_use_direnv_env_and_project_python():
    for f in SBATCH_FILES:
        text = f.read_text()
        assert 'eval "$(direnv export bash)"' in text, f"{f.name} must load .envrc"
        assert ".venv/bin/python" in text, f"{f.name} must use the project venv"
        # sbatch forwards the submitting shell's environment, including DIRENV_DIFF/DIRENV_WATCHES.
        # With those present, `direnv export` inside the job is a no-op (job 7849137 had an empty
        # PYTHONPATH and the LIBERO-plus toggle silently did nothing).
        unset = text.find("unset DIRENV_DIR DIRENV_FILE DIRENV_DIFF DIRENV_WATCHES")
        load = text.find('eval "$(direnv export bash)"')
        assert 0 <= unset < load, f"{f.name} must unset DIRENV_* before loading .envrc"


def test_pyproject_keeps_resolution_pins():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = data["project"]["dependencies"]
    joined = " ".join(deps)
    # hf-libero is the runtime LIBERO; the upstream wheel installs zero modules.
    assert any(d.startswith("hf-libero") for d in deps), deps
    # Without this floor uv resolved tokenizers==0.10.3, which no longer builds under rustc.
    assert re.search(r"transformers>=4\.(4\d|[5-9]\d)|transformers>=[5-9]", joined), deps


def test_envrc_sets_headless_rendering_and_cmake_policy():
    text = (ROOT / ".envrc").read_text()
    assert "export MUJOCO_GL=egl" in text
    # hf-egl-probe ships a pre-3.5 CMakeLists.txt; CMake 4.x on ARC rejects it without this.
    assert "CMAKE_POLICY_VERSION_MINIMUM=3.5" in text
    assert "LIBERO_CONFIG_PATH" in text, "LIBERO prompts with input() on first import otherwise"

"""CPU-only unit tests for out-of-the-box install.sh and launcher HF auto-discovery."""

from __future__ import annotations

import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = [
    "scripts/install.sh",
    "scripts/serve_local_24gb.sh",
    "scripts/serve_local_5080.sh",
    "scripts/serve_local_12gb.sh",
    "scripts/run_test_clean_hf_oob.sh",
]


def test_shell_scripts_syntax_valid():
    for rel in SCRIPTS:
        p = REPO_ROOT / rel
        assert p.is_file(), f"missing {rel}"
        res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {rel}: {res.stderr}"


def test_install_script_defaults_and_naming():
    src = (REPO_ROOT / "scripts/install.sh").read_text(encoding="utf-8")
    assert 'HF_REPO="rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA"' in src
    assert 'RELEASE_TAG="v1.1-frontier"' in src
    assert 'GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt' in src
    assert "museopt" not in src.lower()


def test_launchers_discover_glimmer_opt_home_and_f3_variant():
    for rel in (
        "scripts/serve_local_24gb.sh",
        "scripts/serve_local_5080.sh",
        "scripts/serve_local_12gb.sh",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'GLIMMER_OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"' in src
        assert "$GLIMMER_OPT_HOME/workers" in src
        assert "$GLIMMER_OPT_HOME/venv" in src
        assert "libcudart.so.13" in src
        assert "/usr/local/cuda-13.2/lib64" in src

    s5080 = (REPO_ROOT / "scripts/serve_local_5080.sh").read_text(encoding="utf-8")
    assert "*/sm120/model.pte" in s5080
    assert "$GLIMMER_OPT_HOME/models/sm120/model.pte" in s5080

    s12 = (REPO_ROOT / "scripts/serve_local_12gb.sh").read_text(encoding="utf-8")
    assert "*/sm120/model.pte|*/sm89/model.pte|*/sm86/model.pte" in s12
    assert "$GLIMMER_OPT_HOME/models/${ARCH}/model.pte" in s12

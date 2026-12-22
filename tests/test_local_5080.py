"""Offline sanity checks for local RTX 5080 launcher and DMA staging interposer."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_serve_local_5080_syntax_and_help():
    script = ROOT / "scripts" / "serve_local_5080.sh"
    assert script.is_file()
    r_syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r_syn.returncode == 0, r_syn.stderr
    r_help = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert r_help.returncode == 0, r_help.stderr
    for profile in ("balanced-256k", "fast-128k", "agent-cached", "deep-512k"):
        assert profile in r_help.stdout, f"missing profile {profile} in --help"


def test_muse_dma_stage_syntax():
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed")
    src = ROOT / "scripts" / "muse_dma_stage.cpp"
    r = subprocess.run(
        [gxx, "-fsyntax-only", "-Wall", "-Wextra", "-std=c++17", "-fPIC", str(src)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr

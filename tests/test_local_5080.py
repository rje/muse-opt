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
    for profile in ("balanced-256k", "fast-128k", "turbo-24k", "agent-cached", "deep-512k"):
        assert profile in r_help.stdout, f"missing profile {profile} in --help"
    txt = script.read_text(encoding="utf-8")
    for env in (
        "MUSE_OPT_KV_SINGLE_COL=1",
        "MUSE_OPT_MEMPOOL_RELEASE_MB=128",
        "MUSE_OPT_MANAGED_HOST_PREFERRED=1",
    ):
        assert env in txt, f"missing {env} in serve_local_5080.sh"


def test_serve_local_12gb_syntax_and_help():
    script = ROOT / "scripts" / "serve_local_12gb.sh"
    assert script.is_file()
    r_syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r_syn.returncode == 0, r_syn.stderr
    r_help = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert r_help.returncode == 0, r_help.stderr
    for profile in ("balanced-128k", "fast-64k", "deep-256k", "headless-64k"):
        assert profile in r_help.stdout, f"missing profile {profile} in --help"
    for flag in ("--arch", "--vram-cap-mb", "--no-rewind", "--no-dma"):
        assert flag in r_help.stdout, f"missing flag {flag} in --help"
    txt = script.read_text(encoding="utf-8")
    for env in (
        "MUSE_OPT_KV_SINGLE_COL=1",
        "MUSE_OPT_MEMPOOL_RELEASE_MB=128",
        "MUSE_OPT_MANAGED_HOST_PREFERRED=1",
        "MUSE_OPT_DMA_STAGE_SLOT_MBS",
        'DMA_SLOT_MBS="144,72"',
        'DMA_SLOT_MBS="134,68"',
    ):
        assert env in txt, f"missing {env} in serve_local_12gb.sh"
    val_script = ROOT / "scripts" / "run_val_12gb.sh"
    r_val = subprocess.run(["bash", "-n", str(val_script)], capture_output=True, text=True)
    assert r_val.returncode == 0, r_val.stderr
    val_code = [
        ln for ln in val_script.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith("#")
    ]
    assert all("pkill -f" not in ln for ln in val_code)
    assert "MUSE_OPT_DMA_STAGE_SLOT_MBS=134,68" in val_script.read_text(encoding="utf-8")


def test_bench_local_5080_matrix_syntax():
    script = ROOT / "scripts" / "bench_local_5080_matrix.sh"
    r_syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r_syn.returncode == 0, r_syn.stderr
    code_lines = [
        ln for ln in script.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith("#")
    ]
    assert all("pkill -f" not in ln for ln in code_lines)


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
    txt = src.read_text(encoding="utf-8")
    for env in (
        "MUSE_OPT_DMA_STAGE_EARLY_FORK",
        "MUSE_OPT_DMA_STAGE_SLOT_MB",
        "MUSE_OPT_DMA_STAGE_SLOT_MBS",
        "MUSE_OPT_DMA_STAGE_RING_SLOTS",
        "find_fitting_slot_locked",
    ):
        assert env in txt, f"missing {env} in muse_dma_stage.cpp"


def test_patch_executorch_c10_loads():
    import importlib.util

    path = ROOT / "scripts" / "patch_executorch_c10.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c10", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert hasattr(mod, "apply_all")
    assert hasattr(mod, "patch_serving_runtime_cpp")
    assert hasattr(mod, "patch_weight_cache_vram_cap")
    assert "MUSE_OPT_VRAM_CAP_MB" in path.read_text(encoding="utf-8")
    # Ensure help advertises --no-rewind
    r_help = subprocess.run(["bash", str(ROOT / "scripts" / "serve_local_5080.sh"), "--help"], capture_output=True, text=True)
    assert "--no-rewind" in r_help.stdout


def test_patch_executorch_c11_loads():
    import importlib.util

    path = ROOT / "scripts" / "patch_executorch_c11.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c11", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    for fn in (
        "patch_cuda_kv_pool",
        "patch_cuda_kv_cache",
        "patch_cuda_allocator",
        "patch_weight_cache_managed_host",
        "apply_all",
    ):
        assert hasattr(mod, fn), f"missing {fn} in patch_executorch_c11.py"
    txt = path.read_text(encoding="utf-8")
    for env in (
        "MUSE_OPT_KV_SINGLE_COL",
        "MUSE_OPT_MEMPOOL_RELEASE_MB",
        "MUSE_OPT_MANAGED_HOST_PREFERRED",
    ):
        assert env in txt, f"missing {env} in patch_executorch_c11.py"

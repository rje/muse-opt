"""Unit tests for scripts/patch_executorch_c2.py against real ExecuTorch HEAD."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "patch_executorch_c2.py"
ET_CACHE = Path("/mnt/data/muse-opt/build-cache/executorch")
TARGET_RELS = [
    "backends/cuda/runtime/cuda_delegate_handle.h",
    "backends/cuda/runtime/cuda_backend.cpp",
    "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h",
    "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp",
    "backends/cuda/runtime/cuda_kv_pool.cpp",
    "backends/cuda/runtime/cuda_weight_cache.cpp",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_executorch_c2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_executorch_c2_real_head(tmp_path):
    if not (ET_CACHE / ".git").exists():
        return
    mod = _load_patcher()
    for rel in TARGET_RELS:
        raw = subprocess.check_output(
            ["git", "-c", f"safe.directory={ET_CACHE}", "-C", str(ET_CACHE), "show", f"HEAD:{rel}"],
            text=True,
        )
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw, encoding="utf-8")

    mod1 = mod.apply_all(tmp_path)
    assert len(mod1) == 6
    assert mod.apply_all(tmp_path) == []

    h = (tmp_path / TARGET_RELS[0]).read_text()
    assert "host_mapped_ptr" in h
    assert "cudaFreeHost(host_mapped_ptr)" in h

    wc = (tmp_path / TARGET_RELS[5]).read_text()
    assert "MUSE_OPT_HOST_MAPPED_PATTERNS" in wc
    assert "MUSE_OPT_MANAGED_PATTERNS" in wc
    assert "MUSE_OPT_VRAM_RESERVE_MB" in wc
    assert "cudaHostAllocMapped" in wc
    assert "cudaHostGetDevicePointer" in wc
    assert "cudaMallocManaged" in wc
    assert "cudaMemAdviseSetReadMostly" in wc
    assert "matches_csv_patterns" in wc
    assert "[muse-opt C2]" in wc

    kv = (tmp_path / TARGET_RELS[4]).read_text()
    assert "MUSE_OPT_KV_VRAM_BUDGET_MB" in kv

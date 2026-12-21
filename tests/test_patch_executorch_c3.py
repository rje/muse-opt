"""Unit tests for scripts/patch_executorch_c3.py against real ExecuTorch HEAD."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "patch_executorch_c3.py"
ET_CACHE = Path("/mnt/data/muse-opt/build-cache/executorch")
TARGET_RELS = [
    "backends/cuda/runtime/cuda_delegate_handle.h",
    "backends/cuda/runtime/cuda_backend.cpp",
    "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h",
    "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp",
    "backends/cuda/runtime/cuda_kv_pool.cpp",
    "backends/cuda/runtime/cuda_weight_cache.cpp",
    "extension/cuda/cuda_allocator.cpp",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_executorch_c3", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_executorch_c3_real_head(tmp_path):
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
    assert len(mod1) == 7
    assert mod.apply_all(tmp_path) == []

    alloc = (tmp_path / TARGET_RELS[6]).read_text()
    assert "#include <cstdlib>" in alloc
    assert "MUSE_OPT_ALLOC_MANAGED_FALLBACK" in alloc
    assert "cudaMemPoolTrimTo(pool, 0)" in alloc
    assert "cudaMallocManaged(&ptr, nbytes)" in alloc
    assert "cudaMemoryTypeManaged" in alloc
    assert "[muse-opt C3]" in alloc

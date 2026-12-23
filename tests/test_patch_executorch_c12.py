"""Offline CPU tests for scripts/patch_executorch_c12.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")


def _load(name: str):
    p = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_c12_patches_apply_cleanly_and_are_idempotent():
    c12 = _load("patch_executorch_c12")
    exec_p = ET_CACHE / "backends/cuda/batching/cuda_executor.cpp"
    kv_p = ET_CACHE / "backends/cuda/runtime/cuda_kv_cache.cpp"
    if not (exec_p.is_file() and kv_p.is_file()):
        return

    exec_src = exec_p.read_text(encoding="utf-8")
    p1 = c12.patch_cuda_executor(exec_src)
    assert "pad_positions_for_static_step" in p1
    assert "position_values.resize(slice.width, 0);" not in p1
    assert "position_values.resize(width, 0);" not in p1
    assert c12.patch_cuda_executor(p1) == p1

    # Ensure c11 is applied first if cache is clean
    c11 = _load("patch_executorch_c11")
    kv_src = c11.patch_cuda_kv_cache(kv_p.read_text(encoding="utf-8"))
    k1 = c12.patch_cuda_kv_cache(kv_src)
    assert "c12_pad_ok" in k1
    assert "c12_pool_required" in k1
    assert c12.patch_cuda_kv_cache(k1) == k1

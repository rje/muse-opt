"""Unit tests for scripts/patch_executorch_c9.py (Thesis R2 async graph replay)."""

from __future__ import annotations

import importlib.util
import pathlib


def _load_c9():
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_c9.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c9", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_cuda_backend_c9_is_idempotent():
    c9 = _load_c9()
    sample = """
      ET_CUDA_CHECK_OR_RETURN_ERROR(cudaStreamSynchronize(cs));

      return commit_kv_step();
"""
    once = c9.patch_cuda_backend_c9(sample)
    assert "MUSE_OPT_ASYNC_GRAPH_EXEC" in once
    assert "if (!async_graph_exec)" in once
    assert "cudaStreamSynchronize(cs)" in once
    assert c9.patch_cuda_backend_c9(once) == once


def test_patch_cuda_backend_c9_applies_to_cached_source():
    src = pathlib.Path(
        "/mnt/data/muse-opt/build-cache/executorch/backends/cuda/runtime/cuda_backend.cpp"
    )
    if not src.exists():
        return
    c9 = _load_c9()
    patched = c9.patch_cuda_backend_c9(src.read_text(encoding="utf-8"))
    assert "MUSE_OPT_ASYNC_GRAPH_EXEC" in patched

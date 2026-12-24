"""CPU unit tests for workers/c15 offgraph_kv managed fallback stability fix."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_c15():
    p = ROOT / "scripts" / "patch_executorch_c15.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c15", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_patch_cuda_kv_pool_c15_idempotent_and_exact():
    c15 = _load_c15()
    sample = """
            error = cudaMallocManaged(&ptr, bytes);
            if (error == cudaSuccess) {
              ET_LOG(
                  Error,
                  "[muse-opt C5] offgraph_kv managed fallback (%zu bytes)",
                  bytes);
            }
      const cudaError_t copy_error = cudaMemcpyAsync(
          dst, src, live_bytes, cudaMemcpyDeviceToDevice, stream);
"""
    patched = c15.patch_cuda_kv_pool_c15(sample)
    assert "cudaMemAdviseSetPreferredLocation" in patched
    assert "cudaMemLocationTypeHost" in patched
    assert "cudaCpuDeviceId" in patched
    assert "cudaMemAdviseSetAccessedBy" in patched
    assert "[muse-opt C15] offgraph_kv managed fallback (Host-preferred, %zu bytes)" in patched
    assert "cudaMemcpyDefault" in patched
    assert "cudaMemcpyDeviceToDevice" not in patched
    # Idempotent
    assert c15.patch_cuda_kv_pool_c15(patched) == patched

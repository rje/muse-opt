"""Unit tests for scripts/patch_executorch_c4.py."""

from __future__ import annotations

import importlib.util
import pathlib


def _load(name: str):
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_c4_kv_pool_chunked_growth_and_idempotent():
    b2_kv = _load("patch_executorch_b2_kv")
    c4 = _load("patch_executorch_c4")

    sample = """#include <algorithm>
Error CudaKVPool::prepare() {
  if (required_rows > rows_ && rows_ < max_rows_) {
    const int64_t next = std::min<int64_t>(
        max_rows_, std::max<int64_t>(required_rows, rows_ * 2));
    ET_CHECK_OK_OR_RETURN_ERROR(grow(next, live_rows, stream));
  }
}
"""
    after_b2 = b2_kv.patch_cuda_kv_pool(sample)
    after_c4 = c4.patch_cuda_kv_pool_chunked(after_b2)
    assert "MUSE_OPT_KV_GROW_STEP_MB" in after_c4
    assert "quantized_req" in after_c4
    assert "step=%lld MiB" in after_c4
    # Idempotent
    assert c4.patch_cuda_kv_pool_chunked(after_c4) == after_c4


def test_c4_weight_cache_smart_reserve_and_idempotent():
    c2 = _load("patch_executorch_c2")
    c4 = _load("patch_executorch_c4")

    sample = """bool is_offgraph_kv_fqn(const std::string& fqn) {
  return fqn.rfind(kOffGraphKVFqnPrefix, 0) == 0;
}
void load() {
  void* storage_data = nullptr;
  const size_t allocation_size =
      std::max<size_t>(1, static_cast<size_t>(entry.storage_nbytes));
  if (is_cuda_storage) {
    const cudaError_t allocation_error =
        cudaMalloc(&storage_data, allocation_size);
    if (allocation_error != cudaSuccess) {
      host_data->Free();
      ET_LOG(
          Error,
          "cudaMalloc failed for FQN storage '%s': %s",
          entry.storage_key.c_str(),
          cudaGetErrorString(allocation_error));
      return Error::MemoryAllocationFailed;
    }
  } else {
    storage_data = std::malloc(allocation_size);
    if (storage_data == nullptr) {
      host_data->Free();
      ET_LOG(
          Error,
          "malloc failed for CPU FQN storage '%s'",
          entry.storage_key.c_str());
      return Error::MemoryAllocationFailed;
    }
  }

  const auto free_storage_data = [&]() {
    if (is_cuda_storage) {
      (void)cudaFree(storage_data);
    } else {
      std::free(storage_data);
    }
  };

  cudaError_t copy_error = cudaSuccess;
  if (entry.storage_nbytes > 0) {
    if (is_cuda_storage) {
      copy_error = cudaMemcpy(
          storage_data,
          host_data->data(),
          static_cast<size_t>(entry.storage_nbytes),
          cudaMemcpyHostToDevice);
    } else {
      std::memcpy(
          storage_data,
          host_data->data(),
          static_cast<size_t>(entry.storage_nbytes));
    }
  }
  host_data->Free();
  if (copy_error != cudaSuccess) {
    free_storage_data();
    ET_LOG(
        Error,
        "cudaMemcpy failed for FQN storage '%s': %s",
        entry.storage_key.c_str(),
        cudaGetErrorString(copy_error));
    return Error::Internal;
  }

  storage = std::make_shared<CudaWeightStorage>(
      storage_data,
      static_cast<size_t>(entry.storage_nbytes),
      device_type,
      storage_device_index);
}
"""
    after_c2 = c2.patch_cuda_weight_cache(sample)
    after_c4 = c4.patch_cuda_weight_cache_smart_reserve(after_c2)
    assert "MUSE_OPT_KEEP_VRAM_PATTERNS" in after_c4
    assert "MUSE_OPT_HOST_MAPPED_MIN_MB" in after_c4
    assert "!keep_in_vram && !too_small_for_hm" in after_c4
    # Idempotent
    assert c4.patch_cuda_weight_cache_smart_reserve(after_c4) == after_c4

"""Unit tests for scripts/patch_executorch_c5.py."""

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


def test_c5_executor_prefill_chunk_and_idempotent():
    c5 = _load("patch_executorch_c5")
    sample = """#include <algorithm>
Error CudaExecutor::load() {
  const auto dynamic = methods.end();
  const int max_step_tokens = methods.back().max_tokens;
  cfg.max_write = max_step_tokens;
  ET_CHECK_OK_OR_RETURN_ERROR(set_backend_options(options, methods));
  return Error::Ok;
}
"""
    patched = c5.patch_cuda_executor_prefill_chunk(sample)
    assert "#include <cstdlib>" in patched
    assert "MUSE_OPT_MAX_PREFILL_CHUNK" in patched
    assert "min_selected_rows" in patched
    assert "kv max_write stays %d" in patched
    # Clamp MUST happen AFTER cfg.max_write = max_step_tokens so KV ring-buffer shape matches .so
    assert patched.index("cfg.max_write = max_step_tokens;") < patched.index("MUSE_OPT_MAX_PREFILL_CHUNK")
    assert c5.patch_cuda_executor_prefill_chunk(patched) == patched


def test_c5_weight_cache_min_mb_hoisted_and_idempotent():
    c2 = _load("patch_executorch_c2")
    c4 = _load("patch_executorch_c4")
    c5 = _load("patch_executorch_c5")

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
    after_c4 = c4.patch_cuda_weight_cache_smart_reserve(c2.patch_cuda_weight_cache(sample))
    after_c5 = c5.patch_cuda_weight_cache_min_mb_patterns(after_c4)
    assert "matches_csv_patterns(host_mapped_env, entry.fqn) && !too_small_for_hm;" in after_c5
    assert after_c5.count("const bool too_small_for_hm") == 1
    assert c5.patch_cuda_weight_cache_min_mb_patterns(after_c5) == after_c5


def test_c5_kv_pool_managed_fallback_and_idempotent():
    c5 = _load("patch_executorch_c5")
    sample = """#include <algorithm>
#include <cstdlib>
runtime::Result<void*> CudaKVPool::allocate_storage(size_t bytes, cudaStream_t stream) {
  if (cudaMemPool_t pool = storage_pool()) {
    void* ptr = nullptr;
    cudaError_t error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
    if (error == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      if (release_shared_cache(stream)) {
        error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
      }
    }
    if (error != cudaSuccess) {
      return Error::MemoryAllocationFailed;
    }
    return ptr;
  }
}
void CudaKVPool::release_storage(void* ptr, cudaStream_t stream) {
  if (storage_pool_ != nullptr && ptr != nullptr) {
    const cudaError_t error = cudaFreeAsync(ptr, stream);
    return;
  }
}
"""
    patched = c5.patch_cuda_kv_pool_managed_fallback(sample)
    assert "MUSE_OPT_KV_MANAGED_FALLBACK" in patched
    assert "offgraph_kv managed fallback (%zu bytes)" in patched
    assert "cudaMemoryTypeManaged" in patched
    assert "cudaFree(ptr);" in patched
    assert c5.patch_cuda_kv_pool_managed_fallback(patched) == patched

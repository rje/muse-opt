#!/usr/bin/env python3
"""Track C2 patcher (16 GB partial-VRAM support): extends patch_executorch_b2_kv with
opt-in pinned host-mapped (zero-copy PCIe), CUDA managed memory, and VRAM-reserve
fallback placement for FQN weights in `backends/cuda/runtime/cuda_weight_cache.cpp`.

Controlled by environment variables (all default unset = stock VRAM behavior):
  - `MUSE_OPT_HOST_MAPPED_PATTERNS`: comma-separated FQN substrings allocated with
    `cudaHostAlloc(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer(...)`.
  - `MUSE_OPT_MANAGED_PATTERNS`: comma-separated FQN substrings allocated with
    `cudaMallocManaged(...)` + `cudaMemAdvise(..., cudaMemAdviseSetReadMostly, ...)`.
  - `MUSE_OPT_VRAM_RESERVE_MB`: positive integer MiB headroom to keep free on GPU;
    if `cudaMemGetInfo` reports `free < reserve + alloc_size`, or if `cudaMalloc`
    returns `cudaErrorMemoryAllocation`, falls back to host-mapped zero-copy memory.

Usage:
  python3 scripts/patch_executorch_c2.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_b2_kv():
    p = pathlib.Path(__file__).with_name("patch_executorch_b2_kv.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_b2_kv", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_delegate_handle(src: str) -> str:
    marker = "// [muse-opt C2] host_mapped_ptr for zero-copy cudaHostAllocMapped weights"
    if marker in src:
        return src

    old_storage = """struct CudaWeightStorage {
  void* data{nullptr};
  size_t nbytes{0};
  aoti::slim::c10::DeviceType device_type{aoti::slim::c10::DeviceType::CUDA};
  int device_index{0};

  CudaWeightStorage(
      void* data_,
      size_t nbytes_,
      aoti::slim::c10::DeviceType device_type_,
      int device_index_)
      : data(data_),
        nbytes(nbytes_),
        device_type(device_type_),
        device_index(device_index_) {}

  ~CudaWeightStorage() {
    if (data == nullptr) {
      return;
    }
    if (device_type == aoti::slim::c10::DeviceType::CPU) {
      std::free(data);
      return;
    }
    // A destructor cannot report, and the guard logs a failed restore itself.
    const auto guard =
        ::executorch::extension::cuda::CUDAGuard::create(device_index);
    (void)guard;
    (void)cudaFree(data);
  }"""

    new_storage = f"""struct CudaWeightStorage {{
  void* data{{nullptr}};
  size_t nbytes{{0}};
  aoti::slim::c10::DeviceType device_type{{aoti::slim::c10::DeviceType::CUDA}};
  int device_index{{0}};
  {marker}
  void* host_mapped_ptr{{nullptr}};

  CudaWeightStorage(
      void* data_,
      size_t nbytes_,
      aoti::slim::c10::DeviceType device_type_,
      int device_index_,
      void* host_mapped_ptr_ = nullptr)
      : data(data_),
        nbytes(nbytes_),
        device_type(device_type_),
        device_index(device_index_),
        host_mapped_ptr(host_mapped_ptr_) {{}}

  ~CudaWeightStorage() {{
    if (data == nullptr && host_mapped_ptr == nullptr) {{
      return;
    }}
    if (device_type == aoti::slim::c10::DeviceType::CPU) {{
      std::free(data);
      return;
    }}
    // A destructor cannot report, and the guard logs a failed restore itself.
    const auto guard =
        ::executorch::extension::cuda::CUDAGuard::create(device_index);
    (void)guard;
    if (host_mapped_ptr != nullptr) {{
      (void)cudaFreeHost(host_mapped_ptr);
      return;
    }}
    (void)cudaFree(data);
  }}"""

    return _replace_exact(src, old_storage, new_storage, "cuda_delegate_handle.CudaWeightStorage")


def patch_cuda_weight_cache(src: str) -> str:
    marker = "// [muse-opt C2] partial-VRAM weight placement helpers"
    if marker in src:
        return src

    old_helper_anchor = """bool is_offgraph_kv_fqn(const std::string& fqn) {
  return fqn.rfind(kOffGraphKVFqnPrefix, 0) == 0;
}"""

    new_helper_anchor = f"""bool is_offgraph_kv_fqn(const std::string& fqn) {{
  return fqn.rfind(kOffGraphKVFqnPrefix, 0) == 0;
}}

{marker}
bool matches_csv_patterns(const char* env_val, const std::string& fqn) {{
  if (env_val == nullptr || env_val[0] == '\\0') {{
    return false;
  }}
  const char* p = env_val;
  while (*p != '\\0') {{
    while (*p == ',' || *p == ' ' || *p == '\\t') {{
      ++p;
    }}
    const char* start = p;
    while (*p != '\\0' && *p != ',') {{
      ++p;
    }}
    const char* end = p;
    while (end > start && (end[-1] == ' ' || end[-1] == '\\t')) {{
      --end;
    }}
    if (end > start) {{
      const std::string_view token(start, static_cast<size_t>(end - start));
      if (fqn.find(token) != std::string::npos) {{
        return true;
      }}
    }}
    if (*p == ',') {{
      ++p;
    }}
  }}
  return false;
}}

size_t parse_env_mb_bytes(const char* name) {{
  const char* val = std::getenv(name);
  if (val == nullptr || val[0] == '\\0') {{
    return 0;
  }}
  const long long mb = std::strtoll(val, nullptr, 10);
  if (mb <= 0) {{
    return 0;
  }}
  return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
}}

cudaError_t try_alloc_host_mapped(
    size_t allocation_size,
    void** out_host,
    void** out_dev) {{
  *out_host = nullptr;
  *out_dev = nullptr;
  cudaError_t err = cudaHostAlloc(out_host, allocation_size, cudaHostAllocMapped);
  if (err != cudaSuccess) {{
    *out_host = nullptr;
    return err;
  }}
  err = cudaHostGetDevicePointer(out_dev, *out_host, 0);
  if (err != cudaSuccess) {{
    (void)cudaFreeHost(*out_host);
    *out_host = nullptr;
    *out_dev = nullptr;
    return err;
  }}
  return cudaSuccess;
}}"""

    src = _replace_exact(src, old_helper_anchor, new_helper_anchor, "cuda_weight_cache.helpers")

    old_alloc = """  void* storage_data = nullptr;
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
      storage_device_index);"""

    new_alloc = """  void* storage_data = nullptr;
  void* host_mapped_ptr = nullptr;
  bool is_managed = false;
  const size_t allocation_size =
      std::max<size_t>(1, static_cast<size_t>(entry.storage_nbytes));
  const double size_mb =
      static_cast<double>(entry.storage_nbytes) / (1024.0 * 1024.0);
  if (is_cuda_storage) {
    const char* host_mapped_env = std::getenv("MUSE_OPT_HOST_MAPPED_PATTERNS");
    const char* managed_env = std::getenv("MUSE_OPT_MANAGED_PATTERNS");
    const size_t reserve_bytes = parse_env_mb_bytes("MUSE_OPT_VRAM_RESERVE_MB");
    const bool want_host_mapped =
        matches_csv_patterns(host_mapped_env, entry.fqn);
    const bool want_managed =
        !want_host_mapped && matches_csv_patterns(managed_env, entry.fqn);

    if (want_host_mapped) {
      const cudaError_t err =
          try_alloc_host_mapped(allocation_size, &host_mapped_ptr, &storage_data);
      if (err != cudaSuccess) {
        host_data->Free();
        ET_LOG(
            Error,
            "[muse-opt C2] cudaHostAllocMapped failed for '%s' (%.2f MiB): %s",
            entry.fqn.c_str(),
            size_mb,
            cudaGetErrorString(err));
        return Error::MemoryAllocationFailed;
      }
      ET_LOG(
          Error,
          "[muse-opt C2] host-mapped '%s' (%.2f MiB)",
          entry.fqn.c_str(),
          size_mb);
    } else if (want_managed) {
      const cudaError_t err =
          cudaMallocManaged(&storage_data, allocation_size);
      if (err != cudaSuccess) {
        host_data->Free();
        ET_LOG(
            Error,
            "[muse-opt C2] cudaMallocManaged failed for '%s' (%.2f MiB): %s",
            entry.fqn.c_str(),
            size_mb,
            cudaGetErrorString(err));
        return Error::MemoryAllocationFailed;
      }
      is_managed = true;
      ET_LOG(
          Error,
          "[muse-opt C2] managed '%s' (%.2f MiB)",
          entry.fqn.c_str(),
          size_mb);
    } else {
      bool reserve_triggered = false;
      if (reserve_bytes > 0) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
          if (free_bytes < reserve_bytes ||
              free_bytes - reserve_bytes < allocation_size) {
            reserve_triggered = true;
            const cudaError_t err = try_alloc_host_mapped(
                allocation_size, &host_mapped_ptr, &storage_data);
            if (err != cudaSuccess) {
              host_data->Free();
              ET_LOG(
                  Error,
                  "[muse-opt C2] reserve fallback host-mapped failed for '%s' (%.2f MiB): %s",
                  entry.fqn.c_str(),
                  size_mb,
                  cudaGetErrorString(err));
              return Error::MemoryAllocationFailed;
            }
            ET_LOG(
                Error,
                "[muse-opt C2] reserve-fallback host-mapped '%s' (%.2f MiB; free=%.1f MiB, reserve=%.1f MiB)",
                entry.fqn.c_str(),
                size_mb,
                static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                static_cast<double>(reserve_bytes) / (1024.0 * 1024.0));
          }
        }
      }
      if (!reserve_triggered) {
        const cudaError_t allocation_error =
            cudaMalloc(&storage_data, allocation_size);
        if (allocation_error == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
          const cudaError_t err = try_alloc_host_mapped(
              allocation_size, &host_mapped_ptr, &storage_data);
          if (err != cudaSuccess) {
            host_data->Free();
            ET_LOG(
                Error,
                "cudaMalloc and host-mapped fallback failed for FQN '%s' (%.2f MiB): %s",
                entry.fqn.c_str(),
                size_mb,
                cudaGetErrorString(err));
            return Error::MemoryAllocationFailed;
          }
          ET_LOG(
              Error,
              "[muse-opt C2] oom-fallback host-mapped '%s' (%.2f MiB)",
              entry.fqn.c_str(),
              size_mb);
        } else if (allocation_error != cudaSuccess) {
          host_data->Free();
          ET_LOG(
              Error,
              "cudaMalloc failed for FQN storage '%s': %s",
              entry.storage_key.c_str(),
              cudaGetErrorString(allocation_error));
          return Error::MemoryAllocationFailed;
        }
      }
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
    if (host_mapped_ptr != nullptr) {
      (void)cudaFreeHost(host_mapped_ptr);
    } else if (is_cuda_storage) {
      (void)cudaFree(storage_data);
    } else {
      std::free(storage_data);
    }
  };

  cudaError_t copy_error = cudaSuccess;
  if (entry.storage_nbytes > 0) {
    if (host_mapped_ptr != nullptr) {
      std::memcpy(
          host_mapped_ptr,
          host_data->data(),
          static_cast<size_t>(entry.storage_nbytes));
    } else if (is_managed) {
      std::memcpy(
          storage_data,
          host_data->data(),
          static_cast<size_t>(entry.storage_nbytes));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
      cudaMemLocation host_loc{};
      host_loc.type = cudaMemLocationTypeHost;
      host_loc.id = 0;
      (void)cudaMemAdvise(
          storage_data, allocation_size, cudaMemAdviseSetReadMostly, host_loc);
#else
      (void)cudaMemAdvise(
          storage_data,
          allocation_size,
          cudaMemAdviseSetReadMostly,
          cudaCpuDeviceId);
#endif
    } else if (is_cuda_storage) {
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
      storage_device_index,
      host_mapped_ptr);"""

    return _replace_exact(src, old_alloc, new_alloc, "cuda_weight_cache.acquire_storage")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_b2_kv().apply_all(root))

    handle_path = root / "backends/cuda/runtime/cuda_delegate_handle.h"
    if not handle_path.is_file():
        raise FileNotFoundError(f"Missing target file: {handle_path}")
    orig_h = handle_path.read_text(encoding="utf-8")
    upd_h = patch_cuda_delegate_handle(orig_h)
    if upd_h != orig_h:
        handle_path.write_text(upd_h, encoding="utf-8")
        if handle_path not in modified:
            modified.append(handle_path)

    wc_path = root / "backends/cuda/runtime/cuda_weight_cache.cpp"
    if not wc_path.is_file():
        raise FileNotFoundError(f"Missing target file: {wc_path}")
    orig_wc = wc_path.read_text(encoding="utf-8")
    upd_wc = patch_cuda_weight_cache(orig_wc)
    if upd_wc != orig_wc:
        wc_path.write_text(upd_wc, encoding="utf-8")
        modified.append(wc_path)

    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c2] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

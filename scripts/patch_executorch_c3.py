#!/usr/bin/env python3
"""Track C3 patcher (OOM-free 16 GB activation allocator): extends patch_executorch_c2 with
opt-in pool-trim retry + `cudaMallocManaged` fallback in `extension/cuda/cuda_allocator.cpp`.

Controlled by env var `MUSE_OPT_ALLOC_MANAGED_FALLBACK=1` (default unset = stock behavior):
  - On `cudaErrorMemoryAllocation` inside `CudaAllocator::allocate_async(...)`:
    1. Clear sticky error, `cudaStreamSynchronize(stream)`, `cudaMemPoolTrimTo(pool, 0)`, retry.
    2. If retry still fails, clear error and fall back to `cudaMallocManaged(&ptr, nbytes)`.
  - Inside `CudaAllocator::deallocate_async(...)`:
    If `cudaPointerGetAttributes` reports `cudaMemoryTypeManaged`, synchronize stream and
    call `cudaFree(ptr)` instead of `cudaFreeAsync(ptr, stream)`.

Usage:
  python3 scripts/patch_executorch_c3.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c2():
    p = pathlib.Path(__file__).with_name("patch_executorch_c2.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c2", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_allocator(src: str) -> str:
    marker = "// [muse-opt C3] MUSE_OPT_ALLOC_MANAGED_FALLBACK pool-trim + managed fallback"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <atomic>\n",
            "#include <atomic>\n#include <cstdlib>\n",
            "cuda_allocator.include_cstdlib",
        )

    old_alloc = """  err = allocate_or_wait_and_retry(
      static_cast<DeviceIndex>(target), stream, allocate_on_stream);
#endif
  if (err != cudaSuccess) {"""

    new_alloc = f"""  err = allocate_or_wait_and_retry(
      static_cast<DeviceIndex>(target), stream, allocate_on_stream);
  {marker}
  if (err == cudaErrorMemoryAllocation) {{
    const char* fb_env = std::getenv("MUSE_OPT_ALLOC_MANAGED_FALLBACK");
    if (fb_env != nullptr && fb_env[0] == '1') {{
      (void)cudaGetLastError();
      (void)cudaStreamSynchronize(stream);
      if (pool != nullptr) {{
        (void)cudaMemPoolTrimTo(pool, 0);
      }}
      err = allocate_on_stream();
      if (err == cudaSuccess) {{
        ET_LOG(
            Error,
            "[muse-opt C3] allocate_async recovered after pool trim (%zu bytes)",
            nbytes);
      }} else {{
        (void)cudaGetLastError();
        err = cudaMallocManaged(&ptr, nbytes);
        if (err == cudaSuccess) {{
          ET_LOG(
              Error,
              "[muse-opt C3] allocate_async managed fallback (%zu bytes)",
              nbytes);
        }}
      }}
    }}
  }}
#endif
  if (err != cudaSuccess) {{"""

    src = _replace_exact(src, old_alloc, new_alloc, "cuda_allocator.allocate_async")

    old_dealloc = """#endif

  cudaError_t err = cudaFreeAsync(ptr, stream);"""

    new_dealloc = """#endif

#if !defined(EXECUTORCH_USE_HIP)
  // [muse-opt C3] free managed fallback blocks via cudaFree instead of cudaFreeAsync
  {
    const char* fb_env = std::getenv("MUSE_OPT_ALLOC_MANAGED_FALLBACK");
    if (fb_env != nullptr && fb_env[0] == '1') {
      cudaPointerAttributes fb_attrs{};
      if (cudaPointerGetAttributes(&fb_attrs, ptr) == cudaSuccess) {
        if (fb_attrs.type == cudaMemoryTypeManaged) {
          (void)cudaStreamSynchronize(stream);
          (void)cudaFree(ptr);
          return;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
  }
#endif

  cudaError_t err = cudaFreeAsync(ptr, stream);"""

    return _replace_exact(src, old_dealloc, new_dealloc, "cuda_allocator.deallocate_async")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_c2().apply_all(root))
    alloc_path = root / "extension/cuda/cuda_allocator.cpp"
    if not alloc_path.is_file():
        raise FileNotFoundError(f"Missing target file: {alloc_path}")
    orig = alloc_path.read_text(encoding="utf-8")
    updated = patch_cuda_allocator(orig)
    if updated != orig:
        alloc_path.write_text(updated, encoding="utf-8")
        modified.append(alloc_path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c3] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

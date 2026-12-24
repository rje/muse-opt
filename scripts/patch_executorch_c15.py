#!/usr/bin/env python3
"""Track C15 runtime patcher (workers/c15):
Extends patch_executorch_c14 with a stability fix for the pre-existing
`offgraph_kv managed fallback` illegal-memory-access race observed at 240K
(`growth_count=39` on 18mlp) in `backends/cuda/runtime/cuda_kv_pool.cpp`:

  1. In `CudaKVPool::allocate_storage()`: right after `cudaMallocManaged`
     succeeds, advise `cudaMemAdviseSetPreferredLocation=cudaCpuDeviceId` and
     `cudaMemAdviseSetAccessedBy=device_` (matching C11's embed_tokens fix) so
     managed KV blocks remain stably mapped without thrashing/fault races.
  2. In `CudaKVPool::grow()`: switch `cudaMemcpyAsync` from
     `cudaMemcpyDeviceToDevice` to `cudaMemcpyDefault` so device<->managed and
     managed<->managed growth copies always obey CUDA UVA direction semantics.

Usage:
  python3 scripts/patch_executorch_c15.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c14():
    p = pathlib.Path(__file__).with_name("patch_executorch_c14.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c14", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_kv_pool_c15(src: str) -> str:
    marker = "[muse-opt C15] offgraph_kv managed fallback"
    if marker in src:
        return src

    old_alloc = """            error = cudaMallocManaged(&ptr, bytes);
            if (error == cudaSuccess) {
              ET_LOG(
                  Error,
                  "[muse-opt C5] offgraph_kv managed fallback (%zu bytes)",
                  bytes);
            }"""

    new_alloc = f"""            error = cudaMallocManaged(&ptr, bytes);
            if (error == cudaSuccess) {{
              // Advise host-preferred + GPU-accessed so UVM KV blocks stay
              // stably mapped across pool growth and Triton attention launches.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
              cudaMemLocation host_loc{{}};
              host_loc.type = cudaMemLocationTypeHost;
              host_loc.id = 0;
              cudaMemLocation dev_loc{{}};
              dev_loc.type = cudaMemLocationTypeDevice;
              dev_loc.id = device_;
              if (cudaMemAdvise(
                      ptr,
                      bytes,
                      cudaMemAdviseSetPreferredLocation,
                      host_loc) != cudaSuccess) {{
                (void)cudaGetLastError();
              }}
              if (cudaMemAdvise(
                      ptr,
                      bytes,
                      cudaMemAdviseSetAccessedBy,
                      dev_loc) != cudaSuccess) {{
                (void)cudaGetLastError();
              }}
#else
              if (cudaMemAdvise(
                      ptr,
                      bytes,
                      cudaMemAdviseSetPreferredLocation,
                      cudaCpuDeviceId) != cudaSuccess) {{
                (void)cudaGetLastError();
              }}
              if (cudaMemAdvise(
                      ptr,
                      bytes,
                      cudaMemAdviseSetAccessedBy,
                      device_) != cudaSuccess) {{
                (void)cudaGetLastError();
              }}
#endif
              ET_LOG(
                  Error,
                  "{marker} (Host-preferred, %zu bytes)",
                  bytes);
            }}"""

    src = _replace_exact(src, old_alloc, new_alloc, "cuda_kv_pool.c15_advise")

    old_copy = """      const cudaError_t copy_error = cudaMemcpyAsync(
          dst, src, live_bytes, cudaMemcpyDeviceToDevice, stream);"""

    new_copy = """      // [muse-opt C15] Use cudaMemcpyDefault for device<->managed growth copies.
      const cudaError_t copy_error = cudaMemcpyAsync(
          dst, src, live_bytes, cudaMemcpyDefault, stream);"""

    src = _replace_exact(src, old_copy, new_copy, "cuda_kv_pool.c15_memcpy_default")
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c14 = _load_c14()
    modified = list(c14.apply_all(root))

    p = root / "backends/cuda/runtime/cuda_kv_pool.cpp"
    orig = p.read_text(encoding="utf-8")
    upd = patch_cuda_kv_pool_c15(orig)
    if upd != orig:
        p.write_text(upd, encoding="utf-8")
        if p not in modified:
            modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c15] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

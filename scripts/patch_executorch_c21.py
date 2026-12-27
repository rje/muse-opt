#!/usr/bin/env python3
"""workers/c21 — Add Marlin-Sm120 Pro sm_120a AOTI CUDA C shims to libaoti_cuda_shims.so.

Extends `scripts/patch_executorch_c20.py`:
  1. Installs `marlin_sm120_shims.{h,cu}` into `backends/cuda/runtime/shims/`.
  2. Patches `backends/cuda/CMakeLists.txt` to:
     - Rewrite `120-real` -> `120a-real` in `_executorch_cuda_arch_numeric`
       (keeping `120-virtual` intact for forward-compat PTX).
     - Rewrite PyTorch's injected `arch=compute_120,code=sm_120` ->
       `arch=compute_120a,code=sm_120a` in `CMAKE_CUDA_FLAGS` /
       `CMAKE_CUDA_FLAGS_RELEASE` so no non-`a` `sm_120` `__trap()` cubin
       shadows `sm_120a`.
     - Append `runtime/shims/marlin_sm120_shims.cu` directly into
       `_aoti_cuda_shim_sources` with `--use_fast_math` (automatically
       inheriting `-DC10_USING_CUSTOM_GENERATED_MACROS` and all ExecuTorch
       and c10 include paths identically to `int4mm.cu`).

Usage:
  python3 scripts/patch_executorch_c21.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys


def _load_c20():
    p = pathlib.Path(__file__).with_name("patch_executorch_c20.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c20", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_cmake_c21(src: str) -> str:
    marker = "# [muse-opt C21] Marlin-Sm120 Pro sm_120a shims"
    if marker in src:
        return src

    # 1. Map 120-real -> 120a-real while preserving 120-virtual.
    arch_anchor = '  set(CMAKE_CUDA_ARCHITECTURES "${_executorch_cuda_arch_numeric}")'
    arch_replacement = (
        f"  {marker}\n"
        '  list(TRANSFORM _executorch_cuda_arch_numeric REPLACE "^120-real$" "120a-real")\n'
        f"{arch_anchor}"
    )
    src = _replace_exact(src, arch_anchor, arch_replacement, "cuda_cmake.c21_arch_real")

    # 2. Rewrite PyTorch-injected compute_120,code=sm_120 -> compute_120a,code=sm_120a.
    torch_anchor = "find_package_torch()"
    torch_replacement = (
        f"{torch_anchor}\n"
        f"{marker}\n"
        'string(REPLACE "arch=compute_120,code=sm_120" "arch=compute_120a,code=sm_120a"\n'
        '               CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")\n'
        "if(DEFINED CMAKE_CUDA_FLAGS_RELEASE)\n"
        '  string(REPLACE "arch=compute_120,code=sm_120" "arch=compute_120a,code=sm_120a"\n'
        '                 CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE}")\n'
        "endif()"
    )
    src = _replace_exact(src, torch_anchor, torch_replacement, "cuda_cmake.c21_torch_flags")

    # 3. Compile marlin_sm120_shims.cu directly inside aoti_cuda_shims.
    sources_anchor = (
        "  list(APPEND _aoti_cuda_shim_sources runtime/shims/index.cu\n"
        "       runtime/shims/int4mm.cu runtime/shims/sort.cu runtime/shims/rand.cu\n"
        "  )"
    )
    sources_replacement = (
        f"{sources_anchor}\n"
        f"  {marker}\n"
        '  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/shims/marlin_sm120_shims.cu")\n'
        "    list(APPEND _aoti_cuda_shim_sources runtime/shims/marlin_sm120_shims.cu)\n"
        "    set_source_files_properties(\n"
        "      runtime/shims/marlin_sm120_shims.cu\n"
        '      PROPERTIES COMPILE_OPTIONS "--use_fast_math"\n'
        "    )\n"
        "  endif()"
    )
    return _replace_exact(src, sources_anchor, sources_replacement, "cuda_cmake.c21_shim_sources")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c20 = _load_c20()
    modified: list[pathlib.Path] = list(c20.apply_all(root))

    here = pathlib.Path(__file__).resolve().parent
    shim_dir = root / "backends/cuda/runtime/shims"
    if shim_dir.is_dir():
        for fname in ("marlin_sm120_shims.h", "marlin_sm120_shims.cu"):
            src = here / fname
            dst = shim_dir / fname
            if not dst.exists() or dst.read_bytes() != src.read_bytes():
                shutil.copy2(src, dst)
                modified.append(dst)

    cmake_path = root / "backends/cuda/CMakeLists.txt"
    if cmake_path.is_file():
        orig = cmake_path.read_text(encoding="utf-8")
        upd = patch_cuda_cmake_c21(orig)
        if upd != orig:
            cmake_path.write_text(upd, encoding="utf-8")
            modified.append(cmake_path)

    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c21] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

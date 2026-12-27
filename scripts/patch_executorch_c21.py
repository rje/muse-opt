#!/usr/bin/env python3
"""workers/c21 — Add Marlin-Sm120 Pro sm_120a AOTI CUDA C shims to libaoti_cuda_shims.so.

Extends `scripts/patch_executorch_c20.py`:
  1. Installs `marlin_sm120_shims.{h,cu}` into `backends/cuda/runtime/shims/`.
  2. Patches `backends/cuda/CMakeLists.txt` to compile `marlin_sm120_shims.cu`
     as a dedicated `sm_120a` (`CUDA_ARCHITECTURES "120a-real"`) OBJECT library
     linked directly into `aoti_cuda_shims` (keeping `sm_80/86/89` untouched and
     exposing all 6 `aoti_torch_cuda_marlin_sm120_*` C shim symbols).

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
    marker = "# [muse-opt C21] dedicated sm_120a Marlin-Sm120 Pro OBJECT library"
    if marker in src:
        return src

    target = """add_library(aoti_cuda_shims SHARED ${_aoti_cuda_shim_sources})"""
    replacement = f"""{marker}
set(_marlin_sm120_obj_target "")
if(NOT EXECUTORCH_BUILD_ROCM AND CMAKE_CUDA_COMPILER)
  if(EXISTS "${{CMAKE_CURRENT_SOURCE_DIR}}/runtime/shims/marlin_sm120_shims.cu")
    add_library(
      marlin_sm120_objs OBJECT runtime/shims/marlin_sm120_shims.cu
    )
    set_target_properties(
      marlin_sm120_objs
      PROPERTIES POSITION_INDEPENDENT_CODE ON
                 CUDA_ARCHITECTURES "120a-real"
                 CUDA_STANDARD 17
                 CUDA_STANDARD_REQUIRED ON
    )
    target_compile_definitions(marlin_sm120_objs PRIVATE CUDA_AVAILABLE=1)
    target_include_directories(
      marlin_sm120_objs
      PUBLIC ${{_cuda_include_directories}} $<BUILD_INTERFACE:${{EXECUTORCH_ROOT}}>
             $<INSTALL_INTERFACE:include>
    )
    target_compile_options(
      marlin_sm120_objs
      PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
    set(_marlin_sm120_obj_target "$<TARGET_OBJECTS:marlin_sm120_objs>")
  endif()
endif()

add_library(aoti_cuda_shims SHARED ${{_aoti_cuda_shim_sources}} ${{_marlin_sm120_obj_target}})"""
    return _replace_exact(src, target, replacement, "cuda_cmake.c21_marlin_sm120")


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

#!/usr/bin/env python3
"""workers/c22 — Add Float8_e4m3fn SlimTensor dtype shim + tuned sm_120a Marlin tiles.

Extends `scripts/patch_executorch_c21.py`:
  1. Adds `ScalarType::Float8_e4m3fn = 24` to ExecuTorch SlimTensor's
     `backends/aoti/slim/c10/core/ScalarType.h` (`elementSize=1`, `toString`,
     `isFloatingType`, `isValidScalarType`).
  2. Exports `aoti_torch_dtype_float8_e4m3fn()` returning `24` from
     `backends/aoti/common_shims_slim.{h,cpp}` (required by `f7` AOTI `.so`s).
  3. Picks up the RTX 5080-tuned tile configs in `scripts/marlin_sm120_shims.cu`
     (`w4a16 ST2 SK4`, `w4a8 BK1 ST2 SK4`, `w4a4 ST4 SK4`, `gate_up ST3`).

Usage:
  python3 scripts/patch_executorch_c22.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c21():
    p = pathlib.Path(__file__).with_name("patch_executorch_c21.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c21", p)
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


def patch_scalar_type_h(src: str) -> str:
    if "Float8_e4m3fn = 24" in src:
        return src
    src = _replace_exact(
        src,
        "  BFloat16 = 15, // bfloat16\n  Undefined = -1,",
        "  BFloat16 = 15, // bfloat16\n  Float8_e4m3fn = 24, // float8_e4m3fn (muse-opt C22)\n  Undefined = -1,",
        "ScalarType.h.enum",
    )
    src = _replace_exact(
        src,
        "constexpr ScalarType kBFloat16 = ScalarType::BFloat16;",
        "constexpr ScalarType kBFloat16 = ScalarType::BFloat16;\nconstexpr ScalarType kFloat8_e4m3fn = ScalarType::Float8_e4m3fn;",
        "ScalarType.h.alias",
    )
    src = _replace_exact(
        src,
        "    case ScalarType::BFloat16:\n      return sizeof(BFloat16);",
        "    case ScalarType::BFloat16:\n      return sizeof(BFloat16);\n    case ScalarType::Float8_e4m3fn:\n      return 1;",
        "ScalarType.h.elementSize",
    )
    src = _replace_exact(
        src,
        '    case ScalarType::BFloat16:\n      return "BFloat16";',
        '    case ScalarType::BFloat16:\n      return "BFloat16";\n    case ScalarType::Float8_e4m3fn:\n      return "Float8_e4m3fn";',
        "ScalarType.h.toString",
    )
    src = _replace_exact(
        src,
        "      t == ScalarType::Double || t == ScalarType::BFloat16;",
        "      t == ScalarType::Double || t == ScalarType::BFloat16 ||\n      t == ScalarType::Float8_e4m3fn;",
        "ScalarType.h.isFloatingType",
    )
    src = _replace_exact(
        src,
        "    case ScalarType::BFloat16:\n      return true;",
        "    case ScalarType::BFloat16:\n    case ScalarType::Float8_e4m3fn:\n      return true;",
        "ScalarType.h.isValidScalarType",
    )
    return src


def patch_common_shims_slim_h(src: str) -> str:
    if "aoti_torch_dtype_float8_e4m3fn" in src:
        return src
    return _replace_exact(
        src,
        "AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_bool();",
        "AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_bool();\nAOTI_SHIM_EXPORT int32_t aoti_torch_dtype_float8_e4m3fn();",
        "common_shims_slim.h.fp8",
    )


def patch_common_shims_slim_cpp(src: str) -> str:
    if "aoti_torch_dtype_float8_e4m3fn" in src:
        return src
    return _replace_exact(
        src,
        "int32_t aoti_torch_dtype_bool() {\n  return 11; // ScalarType::Bool\n}",
        "int32_t aoti_torch_dtype_bool() {\n  return 11; // ScalarType::Bool\n}\n\n"
        "int32_t aoti_torch_dtype_float8_e4m3fn() {\n  return 24; // ScalarType::Float8_e4m3fn\n}",
        "common_shims_slim.cpp.fp8",
    )


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c21 = _load_c21()
    modified: list[pathlib.Path] = list(c21.apply_all(root))

    for rel, fn in (
        ("backends/aoti/slim/c10/core/ScalarType.h", patch_scalar_type_h),
        ("backends/aoti/common_shims_slim.h", patch_common_shims_slim_h),
        ("backends/aoti/common_shims_slim.cpp", patch_common_shims_slim_cpp),
    ):
        p = root / rel
        if p.is_file():
            orig = p.read_text(encoding="utf-8")
            upd = fn(orig)
            if upd != orig:
                p.write_text(upd, encoding="utf-8")
                modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c22] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

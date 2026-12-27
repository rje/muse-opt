#!/usr/bin/env python3
"""Phase 5 Blackwell (sm_120a) F7 Frontier Export Patcher (Marlin-Sm120 Pro).

Extends `scripts/patch_executorch_export_f6_frontier_sm120.py`:
  1. Installs `scripts/marlin_sm120_ops.py` into `backends/cuda/marlin_sm120_ops.py`.
  2. Patches `backends/cuda/cuda_backend.py`:
     - Exposes all 6 `aoti_torch_cuda_marlin_sm120_*` fallback symbols.
     - Enters `marlin_sm120_ops.patch_aoti_c_shims()` beside `helion_cute.link_exported_launches()`.
  3. Patches `examples/models/muse-glimmer/source_transformations/cuda.py`:
     - Routes the 3 off-graph attention forward paths through
       `self.qkv_proj.forward_from_norm(x, self.qkv_proj_norm)` when `qkv_proj`
       is a `MarlinSm120W4A8Linear`.
  4. Patches `examples/models/muse-glimmer/export/export_solo.py`:
     - Calls `install_marlin_sm120_modules(model)` after
       `install_nvfp4_gate_up_epilogues(model)` when `MUSE_OPT_MARLIN_SM120=1`
       (default) on SM >= 12.0 GPUs.

Usage:
  python3 scripts/patch_executorch_export_f7_frontier_sm120.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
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


def patch_cuda_backend_f7(src: str) -> str:
    marker = "# [muse-opt F7-SM120] Marlin-Sm120 Pro AOTI C shims"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "            # The Helion CuTe launches LowerHelionPass compiled into C shims.\n"
        "            **helion_cute.exported_fallback_kernels(),",
        "            # The Helion CuTe launches LowerHelionPass compiled into C shims.\n"
        "            **helion_cute.exported_fallback_kernels(),\n"
        f"            {marker}\n"
        "            **__import__('executorch.backends.cuda.marlin_sm120_ops', fromlist=['MARLIN_SM120_FALLBACK_KERNELS']).MARLIN_SM120_FALLBACK_KERNELS,",
        "cuda_backend.f7_fallback_kernels",
    )
    return _replace_exact(
        src,
        "                stack.enter_context(helion_cute.link_exported_launches())",
        "                stack.enter_context(helion_cute.link_exported_launches())\n"
        f"                {marker}\n"
        "                stack.enter_context(__import__('executorch.backends.cuda.marlin_sm120_ops', fromlist=['patch_aoti_c_shims']).patch_aoti_c_shims())",
        "cuda_backend.f7_c_shims",
    )


def patch_glimmer_cuda_f7(src: str) -> str:
    marker = "# [muse-opt F7-SM120] fused RMSNorm -> FP8 QKV dispatch"
    if marker in src:
        return src

    helper = f"""{marker}
def _norm_project_qkvo(self, x: torch.Tensor):
    if getattr(getattr(self, "qkv_proj", None), "_marlin_w4a8", False):
        qkv = self.qkv_proj.forward_from_norm(x, self.qkv_proj_norm)
        q_end = self.q_dim
        k_end = q_end + self.kv_dim
        v_end = k_end + self.kv_dim
        xq = qkv[..., :q_end]
        xk = qkv[..., q_end:k_end]
        xv = qkv[..., k_end:v_end]
        og = qkv[..., v_end:] if self.use_o_gate else None
        return xq, xk, xv, og
    h = self.qkv_proj_norm(x)
    return _project_qkvo(self, h)


"""
    src = _replace_exact(
        src,
        "def _project_qkvo(self, h: torch.Tensor):",
        helper + "def _project_qkvo(self, h: torch.Tensor):",
        "glimmer_cuda.f7_helper",
    )

    call_old = "    h = self.qkv_proj_norm(x)\n    xq, xk, xv, og = _project_qkvo(self, h)"
    count = src.count(call_old)
    if count != 3:
        raise RuntimeError(f"[glimmer_cuda.f7_calls] expected exact anchor count 3, got {count}")
    return src.replace(call_old, "    xq, xk, xv, og = _norm_project_qkvo(self, x)")


def patch_export_solo_f7(src: str) -> str:
    marker = "# [muse-opt F7-SM120] install Marlin-Sm120 Pro modules on sm_120+"
    if marker in src:
        return src

    target = """    if nvfp4_epilogues:
        print(
            f"[muse_glimmer cuda batching] NVFP4 gate/up epilogues: {nvfp4_epilogues}"
        )"""
    replacement = f"""{target}
    {marker}
    if (
        nvfp4_epilogues
        and __import__("os").environ.get("MUSE_OPT_MARLIN_SM120", "1") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    ):
        from executorch.backends.cuda.marlin_sm120_ops import (
            install_marlin_sm120_modules,
        )

        install_marlin_sm120_modules(model)"""
    return _replace_exact(src, target, replacement, "export_solo.f7_install")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f6 = _load_sibling("patch_executorch_export_f6_frontier_sm120")
    modified: list[pathlib.Path] = list(f6.apply_all(root))

    here = pathlib.Path(__file__).resolve().parent
    ops_src = here / "marlin_sm120_ops.py"
    ops_dst = root / "backends/cuda/marlin_sm120_ops.py"
    if not ops_dst.exists() or ops_dst.read_bytes() != ops_src.read_bytes():
        shutil.copy2(ops_src, ops_dst)
        if ops_dst not in modified:
            modified.append(ops_dst)

    patches = (
        ("backends/cuda/cuda_backend.py", patch_cuda_backend_f7),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", patch_glimmer_cuda_f7),
        ("examples/models/muse-glimmer/export/export_solo.py", patch_export_solo_f7),
    )
    for rel, fn in patches:
        p = root / rel
        orig = p.read_text(encoding="utf-8")
        upd = fn(orig)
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
    print(f"[patch_executorch_export_f7_frontier_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU-only unit tests for scripts/patch_executorch_export_f6_frontier_sm120.py."""

from __future__ import annotations

import importlib.util
import pathlib
import py_compile
import shutil

import pytest

ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
PATCHER_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "scripts"
    / "patch_executorch_export_f6_frontier_sm120.py"
)

REL_FILES = [
    "backends/cuda/triton/kernels/quant_kv.py",
    "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_quantized_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_mxfp8.py",
    "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py",
    "backends/cuda/triton/kernels/sdpa_varlen.py",
    "backends/cuda/passes/lower_offgraph_kv.py",
    "extension/llm/cache/update_and_attend.py",
    "examples/models/muse-glimmer/source_transformations/cuda.py",
    "examples/models/muse-glimmer/source_transformations/nvfp4.py",
    "examples/models/muse-glimmer/loaders/checkpoint_loader.py",
    "examples/models/muse-glimmer/model/model.py",
    "examples/models/muse-glimmer/export/export_solo.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_f6", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch cache not present")
def test_f6_frontier_patcher_applies_idempotently_and_compiles(tmp_path: pathlib.Path) -> None:
    for rel in REL_FILES:
        src = ET_CACHE / rel
        if not src.exists():
            pytest.skip(f"Missing {src}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    mod = _load_patcher()
    modified1 = mod.apply_all(tmp_path)
    assert len(modified1) >= 12
    all_files = REL_FILES + [
        "backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py",
        "backends/cuda/triton/kernels/w8a16_conv_proj.py",
    ]
    snap1 = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in all_files}

    # Verify byte-for-byte idempotency on second run.
    mod.apply_all(tmp_path)
    snap2 = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in all_files}
    assert snap1 == snap2

    # Verify every touched file compiles cleanly.
    for rel in all_files:
        py_compile.compile(str(tmp_path / rel), doraise=True)

    # Assert key F6 markers.
    gu = (tmp_path / "backends/cuda/triton/kernels/nvfp4_gated_gemm.py").read_text()
    assert "[muse-opt F6-SM120]" in gu
    assert '{"BM": 32, "BN": 128, "BK": 512}' in gu
    assert "if _n == 39936 and _k == 6656:" in gu

    qg = (tmp_path / "backends/cuda/triton/kernels/nvfp4_quantized_gemm.py").read_text()
    assert "[muse-opt F6-SM120]" in qg
    assert '{"BM": 32, "BN": 64, "BK": 512, "GROUP_M": 1}' in qg
    assert "split_k=2, output_dtype=output_dtype," in qg

    sm = (tmp_path / "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py").read_text()
    assert "[muse-opt F6-SM120]" in sm
    assert "if _n == 8704 and _k == 6656 and _sk == 2 and _m <= 32:" in sm
    assert "_sk = 1 if bucket == 32 else 4" in sm

    mx = (tmp_path / "backends/cuda/triton/kernels/nvfp4_mxfp8.py").read_text()
    assert "[muse-opt F6-SM120]" in mx
    assert "if _n >= 150000 and _m <= 32 and _sk == 1:" in mx

    sdpa = (tmp_path / "backends/cuda/triton/kernels/sdpa_varlen.py").read_text()
    assert "[muse-opt F6-SM120]" in sdpa
    assert "block_m = (32 if M > 16 else 16) if (window > 0 and M <= 32) else 64" in sdpa
    assert "num_splits = 4 if window > 0 else 8" in sdpa

    # Functional AST check: every patched module that calls _size_hint must import it,
    # and every patched _prune_* function must execute cleanly without NameError and pin exact tiles.
    import ast
    import types

    class _Cfg:
        def __init__(self, kwargs, num_warps, num_stages):
            self.kwargs = kwargs
            self.num_warps = num_warps
            self.num_stages = num_stages

    def _imported_names(src: str) -> set[str]:
        tree = ast.parse(src)
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    names.add(a.asname or a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    names.add(a.asname or a.name.split(".")[0])
        return names

    def _exec_prune(src: str, fn_name: str, extra_ns: dict):
        tree = ast.parse(src)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        mod_ast = ast.Module(body=[fn_node], type_ignores=[])
        ns = dict(extra_ns)
        exec(compile(mod_ast, f"<{fn_name}>", "exec"), ns)
        return ns[fn_name]

    def _fake_size_hint(x):
        return int(x)

    def _fake_prune_stages(configs, named_args, **kwargs):
        return list(configs)

    fake_triton = types.SimpleNamespace(next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length() if n > 0 else 1)

    for rel, fn_name in [
        ("backends/cuda/triton/kernels/nvfp4_gated_gemm.py", "_prune_gate_up_to_nvfp4"),
        ("backends/cuda/triton/kernels/nvfp4_quantized_gemm.py", "_prune_w4a4"),
        ("backends/cuda/triton/kernels/nvfp4_small_m_gemm.py", "_prune_w4a16"),
        ("backends/cuda/triton/kernels/nvfp4_mxfp8.py", "_prune_native"),
    ]:
        src = (tmp_path / rel).read_text(encoding="utf-8")
        assert "_size_hint" in _imported_names(src), f"{rel} calls _size_hint without importing it!"

    # 1. _prune_gate_up_to_nvfp4
    p_gu = _exec_prune(gu, "_prune_gate_up_to_nvfp4", {"_size_hint": _fake_size_hint})
    gu_cfgs = [
        _Cfg({"BM": 32, "BN": 128, "BK": 512}, 4, 2),
        _Cfg({"BM": 16, "BN": 128, "BK": 256}, 4, 3),
        _Cfg({"BM": 16, "BN": 64, "BK": 256}, 4, 2),
    ]
    assert [c.kwargs["BM"] for c in p_gu(gu_cfgs, {"M": 32, "N": 39936, "K": 6656})] == [32]
    assert [c.kwargs["BM"] for c in p_gu(gu_cfgs, {"M": 16, "N": 39936, "K": 6656})] == [16]
    assert len(p_gu(gu_cfgs, {"M": 128, "N": 39936, "K": 6656})) == 3

    # 2. _prune_w4a4
    dn_small = [
        _Cfg({"BM": 32, "BN": 64, "BK": 512, "GROUP_M": 1}, 4, 2),
        _Cfg({"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}, 4, 3),
    ]
    dn_big = [_Cfg({"BM": 64, "BN": 64, "BK": 128, "GROUP_M": 1}, 4, 3)]
    p_dn = _exec_prune(qg, "_prune_w4a4", {
        "_size_hint": _fake_size_hint,
        "_SMALL_M_CONFIGS": dn_small,
        "prune_nvfp4_stages": _fake_prune_stages,
    })
    assert [c.kwargs["BM"] for c in p_dn(dn_small + dn_big, {"M": 32, "N": 6656, "K": 19968, "SPLIT_K": 2})] == [32]
    assert [c.kwargs["BM"] for c in p_dn(dn_small + dn_big, {"M": 16, "N": 6656, "K": 19968, "SPLIT_K": 2})] == [16]
    assert len(p_dn(dn_small + dn_big, {"M": 128, "N": 6656, "K": 19968, "SPLIT_K": 2})) == 1

    # 3. _prune_w4a16
    sm_cfgs = [
        _Cfg({"BM": 32, "BN": 64, "BK": 128}, 4, 3),
        _Cfg({"BM": 16, "BN": 64, "BK": 128}, 4, 3),
        _Cfg({"BM": 32, "BN": 64, "BK": 256}, 8, 3),
        _Cfg({"BM": 64, "BN": 64, "BK": 128}, 4, 3),
    ]
    p_sm = _exec_prune(sm, "_prune_w4a16", {
        "_size_hint": _fake_size_hint,
        "triton": fake_triton,
        "prune_nvfp4_stages": _fake_prune_stages,
    })
    assert [c.kwargs["BM"] for c in p_sm(sm_cfgs, {"M": 32, "N": 8704, "K": 6656, "SPLIT_K": 2})] == [32]
    assert [c.kwargs["BM"] for c in p_sm(sm_cfgs, {"M": 16, "N": 8704, "K": 6656, "SPLIT_K": 2})] == [16]
    assert [c.num_warps for c in p_sm(sm_cfgs, {"M": 32, "N": 6656, "K": 4096, "SPLIT_K": 1})] == [8]
    assert len(p_sm(sm_cfgs, {"M": 128, "N": 8704, "K": 6656, "SPLIT_K": 2})) == 4

    # 4. _prune_native
    mx_small = [
        _Cfg({"BM": 32, "BN": 64, "BK": 256, "GROUP_M": 1}, 4, 3),
        _Cfg({"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}, 4, 3),
    ]
    mx_big = [_Cfg({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, 8, 3)]
    p_mx = _exec_prune(mx, "_prune_native", {
        "_size_hint": _fake_size_hint,
        "_NATIVE_SMALL_M_MAX_ROWS": 64,
        "_NATIVE_SMALL_M_CONFIGS": mx_small,
        "_NATIVE_CONFIGS": mx_big,
        "prune_nvfp4_stages": _fake_prune_stages,
    })
    assert [c.kwargs["BM"] for c in p_mx(mx_small + mx_big, {"M": 32, "N": 201088, "K": 6656, "SPLIT_K": 1})] == [32]
    assert [c.kwargs["BM"] for c in p_mx(mx_small + mx_big, {"M": 16, "N": 201088, "K": 6656, "SPLIT_K": 1})] == [16]
    assert len(p_mx(mx_small + mx_big, {"M": 128, "N": 201088, "K": 6656, "SPLIT_K": 1})) == 1

"""Local RTX 5080 tests for Track A `triton::sdpa_varlen_tree` and lowering.

Run on GPU machine with:
  /home/rje/anaconda3/bin/python -m pytest tests/test_tree_verify_triton.py -v

Automatically skipped when CUDA or ExecuTorch build-cache tree is unavailable.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

ET_ROOT = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
PATCHER = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_export_f2_tree_sm120.py"

if not torch.cuda.is_available() or not ET_ROOT.is_dir():
    pytest.skip("CUDA or ExecuTorch source tree not available", allow_module_level=True)


def _load_tree_ops():
    """Patch a clean temp copy of sdpa_varlen.py & import the Triton op directly."""
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location("patch_f2_tree", PATCHER)
    assert spec and spec.loader
    patcher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = patcher
    spec.loader.exec_module(patcher)

    # Ensure executorch.backends.cuda.triton.kernels is importable from ET_ROOT
    # without touching installed packages.
    if str(ET_ROOT.parent) not in sys.path:
        pass

    # Build a minimal namespace loader so we test the exact patched kernel code!
    import tempfile
    import shutil

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="muse_tree_triton_"))
    pkg_root = tmp / "et_tree_test"
    shutil.copytree(ET_ROOT / "backends" / "cuda" / "triton", pkg_root / "backends" / "cuda" / "triton")
    shutil.copytree(ET_ROOT / "backends" / "cuda" / "autotune", pkg_root / "backends" / "cuda" / "autotune")
    # Also copy tiny stubs/files if needed
    sdpa_varlen_p = pkg_root / "backends" / "cuda" / "triton" / "kernels" / "sdpa_varlen.py"
    sdpa_varlen_p.write_text(patcher.patch_sdpa_varlen(sdpa_varlen_p.read_text()))

    # Create lightweight executorch namespace pointing to pkg_root
    def _ensure_pkg(name: str, path: pathlib.Path | None = None):
        if name in sys.modules:
            return sys.modules[name]
        mod = types.ModuleType(name)
        if path is not None:
            mod.__path__ = [str(path)]
        else:
            mod.__path__ = []
        sys.modules[name] = mod
        return mod

    # Remove previously imported modules so we get our patched sdpa_varlen
    for k in list(sys.modules):
        if k.startswith("executorch.backends.cuda.triton.kernels.sdpa_varlen"):
            del sys.modules[k]

    et_mod = _ensure_pkg("executorch")
    bk_mod = _ensure_pkg("executorch.backends")
    cu_mod = _ensure_pkg("executorch.backends.cuda", ET_ROOT / "backends" / "cuda")
    _ensure_pkg("executorch.backends.cuda.autotune", pkg_root / "backends" / "cuda" / "autotune")
    _ensure_pkg("executorch.backends.cuda.triton", pkg_root / "backends" / "cuda" / "triton")
    _ensure_pkg("executorch.backends.cuda.triton.kernels", pkg_root / "backends" / "cuda" / "triton" / "kernels")
    # Attach nvfp4_tensor needed by nvfp4_kv.py if imported
    et_mod.__path__ = [str(ET_ROOT)]
    bk_mod.__path__ = [str(ET_ROOT / "backends")]
    cu_mod.__path__ = [str(ET_ROOT / "backends" / "cuda")]

    # Patch sdpa_varlen in a dedicated module name so it doesn't conflict
    from executorch.backends.cuda.triton.kernels import quant_kv, seq_info  # noqa: F401
    sv_spec = importlib.util.spec_from_file_location(
        "executorch.backends.cuda.triton.kernels.sdpa_varlen", sdpa_varlen_p
    )
    assert sv_spec and sv_spec.loader
    sv_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules[sv_spec.name] = sv_mod
    sv_spec.loader.exec_module(sv_mod)
    return sv_mod, quant_kv, tmp


@pytest.fixture(scope="module")
def tree_env():
    sv_mod, quant_kv, tmp = _load_tree_ops()
    yield sv_mod, quant_kv
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def _make_branching_tree(m: int, device: torch.device):
    """Build a realistic branching tree of m nodes with shared sibling depths."""
    depths = [0]
    parents = [-1]
    # Root has 4 children, each has branches, etc.
    for i in range(1, m):
        if i <= 4:
            p = 0
        elif i <= 16:
            p = 1 + (i - 5) % 4
        else:
            p = 5 + (i - 17) % min(i - 5, 16)
        parents.append(p)
        depths.append(depths[p] + 1)
    mask = torch.zeros((m, m), dtype=torch.uint8, device=device)
    for i in range(m):
        cur = i
        while cur >= 0:
            mask[i, cur] = 1
            cur = parents[cur]
    return torch.tensor(depths, dtype=torch.long, device=device), mask


def _pack_nvfp4_rows(x_bf16: torch.Tensor) -> torch.Tensor:
    """Reference NVFP4 packer matching quant_kv._load_nvfp4_tile."""
    rows, cols, h_kv, d = x_bf16.shape
    x = x_bf16.float().reshape(rows, cols, h_kv, d // 16, 16)
    amax = x.abs().amax(dim=-1, keepdim=True)
    # E4M3 scale clamped to [0, 448]
    s_f32 = (amax * (1.0 / 6.0)).clamp(0.0, 448.0)
    s_fp8 = s_f32.to(torch.float8_e4m3fn)
    s_val = s_fp8.float()
    safe = torch.where(s_val != 0, s_val, torch.ones_like(s_val))
    v = torch.where(s_val != 0, x / safe, torch.zeros_like(x))
    # Quantize to E2M1 codes (0..15)
    a = v.abs()
    c = torch.zeros_like(a, dtype=torch.uint8)
    c = torch.where(a > 0.25, 1, c)
    c = torch.where(a >= 0.75, 2, c)
    c = torch.where(a > 1.25, 3, c)
    c = torch.where(a >= 1.75, 4, c)
    c = torch.where(a > 2.5, 5, c)
    c = torch.where(a >= 3.5, 6, c)
    c = torch.where(a > 5.0, 7, c)
    sign = (v < 0).to(torch.uint8) << 3
    codes = (c | sign).reshape(rows, cols, h_kv, d // 2, 2)
    packed_q = codes[..., 0] | (codes[..., 1] << 4)
    packed_s = s_fp8.view(torch.uint8).reshape(rows, cols, h_kv, d // 16)
    return torch.cat([packed_q, packed_s], dim=-1).contiguous()


def _dequant_nvfp4_rows(packed: torch.Tensor, d: int) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=packed.device,
        dtype=torch.float32,
    )
    q = packed[..., : d // 2]
    s = packed[..., d // 2 :].view(torch.float8_e4m3fn).float()
    lo = lut[(q & 15).long()]
    hi = lut[(q >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], d // 16, 16)
    return (vals * s.unsqueeze(-1)).reshape(*packed.shape[:-1], d).to(torch.bfloat16)


def _ref_tree_attention(
    q: torch.Tensor,         # [1, Hq, M, D] bf16
    k_bf16: torch.Tensor,    # [rows, cols, Hkv, D] bf16
    v_bf16: torch.Tensor,    # [rows, cols, Hkv, D] bf16
    col: int,
    prefix_len: int,
    rope_pos: torch.Tensor,  # [M]
    tree_mask: torch.Tensor, # [M, M] uint8
    scale: float,
    window: int,
    ring: int,
) -> torch.Tensor:
    _, h_q, m, d = q.shape
    h_kv = k_bf16.shape[2]
    kv_end = prefix_len + m
    if window > 0:
        start = max(0, prefix_len - window + 1)
        if ring > 0:
            start = max(start, kv_end - ring)
    else:
        start = 0
    pos = torch.arange(start, kv_end, device=q.device, dtype=torch.long)
    rows = pos % ring if ring > 0 else pos
    k_seq = k_bf16[rows, col].permute(1, 0, 2)  # [Hkv, K, D]
    v_seq = v_bf16[rows, col].permute(1, 0, 2)
    rep = h_q // h_kv
    k_full = k_seq.repeat_interleave(rep, dim=0)
    v_full = v_seq.repeat_interleave(rep, dim=0)

    # Visibility [M, K]
    in_tree = pos >= prefix_len
    k_local = torch.where(in_tree, pos - prefix_len, torch.zeros_like(pos))
    tmask = tree_mask[:, k_local] != 0
    if window > 0:
        pvis = pos[None, :] > (rope_pos[:, None] - window)
    else:
        pvis = torch.ones((m, pos.shape[0]), dtype=torch.bool, device=q.device)
    vis = torch.where(in_tree[None, :], tmask, pvis)

    scores = torch.matmul(q[0].float(), k_full.float().transpose(-1, -2)) * scale
    scores = scores.masked_fill(~vis.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(v_full.dtype)
    out = torch.matmul(probs.float(), v_full.float()).to(torch.bfloat16)
    return out.unsqueeze(0)


@pytest.mark.parametrize("m", [64, 128])
@pytest.mark.parametrize("prefix_len", [0, 17, 256, 2048])
@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("kv_mode", ["bf16", "nvfp4"])
def test_sdpa_varlen_tree_global(tree_env, m, prefix_len, columns, kv_mode):
    sv_mod, quant_kv = tree_env
    device = torch.device("cuda")
    torch.manual_seed(42 + m + prefix_len + columns)
    h_q, h_kv, d = 32, 2, 128
    max_rows = prefix_len + m + 16
    scale = d ** -0.5
    col = columns - 1

    q = torch.randn((1, h_q, m, d), device=device, dtype=torch.bfloat16)
    k_src = torch.randn((max_rows, columns, h_kv, d), device=device, dtype=torch.bfloat16)
    v_src = torch.randn((max_rows, columns, h_kv, d), device=device, dtype=torch.bfloat16)
    if kv_mode == "nvfp4":
        k_st = _pack_nvfp4_rows(k_src)
        v_st = _pack_nvfp4_rows(v_src)
        k_ref = _dequant_nvfp4_rows(k_st, d)
        v_ref = _dequant_nvfp4_rows(v_st, d)
        kv_fmt = quant_kv.KV_FORMAT_NVFP4
    else:
        k_st, v_st = k_src, v_src
        k_ref, v_ref = k_src, v_src
        kv_fmt = quant_kv.KV_FORMAT_BF16

    depths, tree_mask = _make_branching_tree(m, device)
    rope_pos = prefix_len + depths
    seq_info = torch.zeros((4, 5), dtype=torch.int32, device=device)
    seq_info[0] = torch.tensor([0, m, col, prefix_len + m, columns], dtype=torch.int32)

    out = sv_mod.sdpa_varlen_tree(
        q, k_st, v_st, seq_info, rope_pos, tree_mask, scale, 0, 0, kv_fmt
    )
    ref = _ref_tree_attention(q, k_ref, v_ref, col, prefix_len, rope_pos, tree_mask, scale, 0, 0)
    max_diff = (out.float() - ref.float()).abs().max().item()
    mean_diff = (out.float() - ref.float()).abs().mean().item()
    # 0.015625 is 1 ULP of BF16 at magnitude ~2.0 (short prefix has higher variance).
    assert max_diff <= 0.015625 and mean_diff < 1e-3, (
        f"m={m} prefix={prefix_len} cols={columns} mode={kv_mode} "
        f"max_diff={max_diff} mean_diff={mean_diff}"
    )


@pytest.mark.parametrize("m", [64, 128])
@pytest.mark.parametrize("prefix_len", [0, 50, 1024, 5100, 6000])
@pytest.mark.parametrize("columns", [1, 2])
def test_sdpa_varlen_tree_sliding_ring(tree_env, m, prefix_len, columns):
    sv_mod, quant_kv = tree_env
    device = torch.device("cuda")
    torch.manual_seed(123 + m + prefix_len)
    h_q, h_kv, d = 32, 2, 128
    window, ring = 1024, 5119
    scale = d ** -0.5
    col = 0

    q = torch.randn((1, h_q, m, d), device=device, dtype=torch.bfloat16)
    k_st = torch.randn((ring, columns, h_kv, d), device=device, dtype=torch.bfloat16)
    v_st = torch.randn((ring, columns, h_kv, d), device=device, dtype=torch.bfloat16)

    depths, tree_mask = _make_branching_tree(m, device)
    rope_pos = prefix_len + depths
    seq_info = torch.zeros((4, 5), dtype=torch.int32, device=device)
    seq_info[0] = torch.tensor([0, m, col, prefix_len + m, columns], dtype=torch.int32)

    out = sv_mod.sdpa_varlen_tree(
        q, k_st, v_st, seq_info, rope_pos, tree_mask, scale, window, ring, quant_kv.KV_FORMAT_BF16
    )
    ref = _ref_tree_attention(q, k_st, v_st, col, prefix_len, rope_pos, tree_mask, scale, window, ring)
    max_diff = (out.float() - ref.float()).abs().max().item()
    mean_diff = (out.float() - ref.float()).abs().mean().item()
    assert max_diff <= 0.015625 and mean_diff < 1e-3, (
        f"sliding m={m} prefix={prefix_len} cols={columns} "
        f"max_diff={max_diff} mean_diff={mean_diff}"
    )


def test_sdpa_varlen_tree_cudagraph_replay(tree_env):
    sv_mod, quant_kv = tree_env
    device = torch.device("cuda")
    torch.manual_seed(7)
    h_q, h_kv, d, m = 32, 2, 128, 64
    max_rows, columns = 4096, 1
    scale = d ** -0.5

    q = torch.randn((1, h_q, m, d), device=device, dtype=torch.bfloat16)
    k_src = torch.randn((max_rows, columns, h_kv, d), device=device, dtype=torch.bfloat16)
    v_src = torch.randn((max_rows, columns, h_kv, d), device=device, dtype=torch.bfloat16)
    k_st = _pack_nvfp4_rows(k_src)
    v_st = _pack_nvfp4_rows(v_src)
    k_ref = _dequant_nvfp4_rows(k_st, d)
    v_ref = _dequant_nvfp4_rows(v_st, d)

    depths, tree_mask = _make_branching_tree(m, device)
    rope_pos = torch.zeros((m,), dtype=torch.long, device=device)
    seq_info = torch.zeros((4, 5), dtype=torch.int32, device=device)
    seq_info[0] = torch.tensor([0, m, 0, 64 + m, columns], dtype=torch.int32)
    rope_pos.copy_(64 + depths)

    # Warmup & capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = sv_mod.sdpa_varlen_tree(q, k_st, v_st, seq_info, rope_pos, tree_mask, scale, 0, 0, quant_kv.KV_FORMAT_NVFP4)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = sv_mod.sdpa_varlen_tree(q, k_st, v_st, seq_info, rope_pos, tree_mask, scale, 0, 0, quant_kv.KV_FORMAT_NVFP4)

    for prefix_len in (64, 512, 2048):
        seq_info[0, 3] = prefix_len + m
        rope_pos.copy_(prefix_len + depths)
        g.replay()
        ref = _ref_tree_attention(q, k_ref, v_ref, 0, prefix_len, rope_pos, tree_mask, scale, 0, 0)
        max_diff = (g_out.float() - ref.float()).abs().max().item()
        mean_diff = (g_out.float() - ref.float()).abs().mean().item()
        assert max_diff <= 0.015625 and mean_diff < 1e-3, (
            f"cudagraph replay prefix={prefix_len} max_diff={max_diff} mean_diff={mean_diff}"
        )


def test_sdpa_varlen_tree_make_fx_and_functionalize(tree_env):
    """Verify sdpa_varlen_tree traces cleanly under make_fx + functionalize."""
    from torch.fx.experimental.proxy_tensor import make_fx

    sv_mod, quant_kv = tree_env
    device = torch.device("cuda")
    m, h_q, h_kv, d = 64, 32, 2, 128
    q = torch.randn((1, h_q, m, d), device=device, dtype=torch.bfloat16)
    k = torch.zeros((256, 2, h_kv, quant_kv.kv_format_spec(quant_kv.KV_FORMAT_NVFP4).row_width(d)), device=device, dtype=torch.uint8)
    v = torch.zeros_like(k)
    seq_info = torch.zeros((4, 5), dtype=torch.int32, device=device)
    seq_info[0] = torch.tensor([0, m, 0, 128 + m, 1], dtype=torch.int32)
    rope_pos = torch.arange(128, 128 + m, device=device, dtype=torch.long)
    tree_mask = torch.tril(torch.ones((m, m), dtype=torch.uint8, device=device))

    def fn(q_, k_, v_, si_, rp_, tm_):
        return torch.ops.triton.sdpa_varlen_tree(
            q_, k_, v_, si_, rp_, tm_, d ** -0.5, 0, 0, quant_kv.KV_FORMAT_NVFP4
        )

    traced = make_fx(torch.func.functionalize(fn, remove="mutations"))(
        q, k, v, seq_info, rope_pos, tree_mask
    )
    assert any("sdpa_varlen_tree" in str(n.target) for n in traced.graph.nodes)
    # Also test CUDA path on BF16 sliding-window
    def fn_bf16(q_, k_, v_, si_, rp_, tm_):
        return torch.ops.triton.sdpa_varlen_tree(
            q_, k_, v_, si_, rp_, tm_, d ** -0.5, 1024, 5119, quant_kv.KV_FORMAT_BF16
        )

    k_b = torch.zeros((5119, 2, h_kv, d), device=device, dtype=torch.bfloat16)
    v_b = torch.zeros_like(k_b)
    traced_b = make_fx(fn_bf16)(q, k_b, v_b, seq_info, rope_pos, tree_mask)
    assert any("sdpa_varlen_tree" in str(n.target) for n in traced_b.graph.nodes)

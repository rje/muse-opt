#!/usr/bin/env python3
"""Track A Blackwell (sm_120) F2 + DFlash-2 Tree Verification export patcher.

Extends `scripts/patch_executorch_export_f2_sm120.py` so the exported model
keeps every F2 SM120 optimization (K1a/K1b, pinned qkv/o split_k, fused
post_attn_norm + residual + mlp.norm + NVFP4 quant, NVFP4 KV cache) AND adds
static tree-verification entrypoints `forward_tree_{M}` (e.g. M=64, M=128 via
`MUSE_OPT_TREE_SIZES=64,128`).

Changes:
  1. `extension/llm/cache/update_and_attend.py`:
     Register `kvcache::update_and_attend_tree(q, k, v, kv_pos, rope_pos, tree_mask, layer_id, scale, out_dtype)`.
  2. `backends/cuda/triton/kernels/sdpa_varlen.py`:
     Add static-grid, CUDA-graph-capturable `triton::sdpa_varlen_tree` kernel
     supporting BF16, q4_gs32_zpf16, and NVFP4 KV storage, runtime column pitch,
     sliding-window ring wraparound, and split-K=8 for full-attention layers.
  3. `backends/cuda/passes/lower_offgraph_kv.py`:
     Lower `kvcache::update_and_attend_tree` in `LowerOffGraphKVPass` and accept
     it in `CheckOffGraphKVStepWidthPass` (step width at arg 3 = `kv_pos`).
  4. `examples/models/muse-glimmer/source_transformations/cuda.py`:
     Route `_offgraph_attention_forward` through `update_and_attend_tree` when
     `_tree_step_args = (kv_pos, tree_mask)` is temporarily bound on the module.
  5. `examples/models/muse-glimmer/export/export_solo.py` & `export_dflash.py`:
     Add `tree_step_forward`, export `forward_tree_{M}` for each size in
     `MUSE_OPT_TREE_SIZES`, bind step-width spec `b"2:0"`, and widen
     `sample_argmax` / `dflash_target_sample` max rows to cover `max(tree_sizes)`
     while leaving `forward_others` `max_selected_rows = 64` unchanged.

Usage:
  python3 scripts/patch_executorch_export_f2_tree_sm120.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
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


UPDATE_AND_ATTEND_TREE_APPENDIX = '''

# [muse-opt TREE] kvcache::update_and_attend_tree for speculative tree verify.
@torch.library.custom_op("kvcache::update_and_attend_tree", mutates_args=())
def update_and_attend_tree(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Append K/V at contiguous ``kv_pos`` and attend with ``tree_mask``."""
    cache = REGISTRY.current()
    specs = cache.update_and_fetch(layer_id, k, v, kv_pos)
    _refuse_unless_answered(cache, sum(spec.q_len for spec in specs), q)
    # Eager reference fallback: prefix keys visible per window, tree keys per tree_mask.
    spec = specs[0]
    B, Hq, M, D = q.shape
    prefix_len = spec.k.shape[2] - M
    # Broadcast GQA
    rep = Hq // spec.k.shape[1]
    k_full = spec.k.repeat_interleave(rep, dim=1) if rep > 1 else spec.k
    v_full = spec.v.repeat_interleave(rep, dim=1) if rep > 1 else spec.v
    scores = torch.matmul(q.float(), k_full.float().transpose(-1, -2)) * scale
    vis = torch.ones((M, spec.k.shape[2]), dtype=torch.bool, device=q.device)
    if prefix_len > 0 and spec.mask is not None:
        # Use causal window implied by rope_pos if ring/windowed
        pass
    if prefix_len >= 0:
        vis[:, prefix_len:] = tree_mask != 0
    scores = scores.masked_fill(~vis.unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(v_full.dtype)
    return torch.matmul(probs, v_full).to(out_dtype)


@update_and_attend_tree.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=out_dtype)
'''


def patch_update_and_attend(src: str) -> str:
    marker = "# [muse-opt TREE] kvcache::update_and_attend_tree"
    if marker in src:
        return src
    return src + UPDATE_AND_ATTEND_TREE_APPENDIX


SDPA_VARLEN_TREE_APPENDIX = '''

# [muse-opt TREE] Static-grid, CUDA-graph-capturable tree verification attention.
@triton.jit
def _sdpa_varlen_tree_split_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    Info_ptr,
    RopePos_ptr,
    TreeMask_ptr,
    stride_qh,
    stride_qt,
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    M_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
):
    sm_scale = sm_scale.to(tl.float32)
    pid_ms = tl.program_id(0)
    h_kv = tl.program_id(1)
    m_tile = pid_ms // NUM_SPLITS
    split = pid_ms % NUM_SPLITS
    n_m_tiles = tl.num_programs(0) // NUM_SPLITS

    stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    col = tl.load(Info_ptr + _INFO_COL)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    prefix_len = kv_end - M_TOKENS

    offs_p = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS

    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        Q_ptr + h_q[:, None] * stride_qh + r[:, None] * stride_qt + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if WINDOW > 0:
        q_rope = tl.load(RopePos_ptr + r, mask=row_valid, other=0).to(tl.int32)
    else:
        q_rope = tl.zeros([BLOCK_M], dtype=tl.int32)

    stop = kv_end
    if WINDOW > 0:
        # Prefix rows visible to any tree node (tree nodes have rope_pos >= prefix_len).
        start = tl.maximum(0, prefix_len - WINDOW + 1)
        if RING > 0:
            start = tl.maximum(start, kv_end - RING)
    else:
        start = 0

    span = tl.maximum(stop - start, 0)
    chunk = tl.cdiv(tl.cdiv(span, NUM_SPLITS), BLOCK_N) * BLOCK_N
    s_start = start + split * chunk
    s_stop = tl.minimum(s_start + chunk, stop)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if KV_FORMAT == _BF16:
        k_base = K_ptr + col * stride_kc + h_kv * stride_kh
        v_base = V_ptr + col * stride_vc + h_kv * stride_vh
    else:
        k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH
        v_base = V_ptr + col * stride_vc + h_kv * ROW_WIDTH

    offs_n_init = tl.arange(0, BLOCK_N)
    if s_start < s_stop:
        for n0 in tl.range(s_start, s_stop, BLOCK_N):
            offs_n = n0 + offs_n_init
            n_valid = offs_n < s_stop
            if RING > 0:
                rows = offs_n % RING
            else:
                rows = offs_n
            k = _load_kv_tile(
                k_base, rows, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            if n0 + BLOCK_N <= prefix_len:
                if WINDOW > 0:
                    visible = n_valid[None, :] & (offs_n[None, :] > q_rope[:, None] - WINDOW)
                    qk = tl.where(visible, qk, -float("inf"))
                else:
                    qk = tl.where(n_valid[None, :], qk, -float("inf"))
            else:
                in_tree = offs_n >= prefix_len
                k_local = tl.where(in_tree, offs_n - prefix_len, 0)
                tmask = (
                    tl.load(
                        TreeMask_ptr + r[:, None] * M_TOKENS + k_local[None, :],
                        mask=row_valid[:, None] & in_tree[None, :] & n_valid[None, :],
                        other=0,
                    )
                    != 0
                )
                if WINDOW > 0:
                    prefix_vis = offs_n[None, :] > q_rope[:, None] - WINDOW
                    visible = n_valid[None, :] & tl.where(in_tree[None, :], tmask, prefix_vis)
                else:
                    visible = n_valid[None, :] & tl.where(in_tree[None, :], tmask, True)
                qk = tl.where(visible, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
            p = tl.exp(qk - safe_m[:, None])
            alpha = tl.exp(m_i - safe_m)
            v = _load_kv_tile(
                v_base, rows, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij

    if NUM_SPLITS == 1:
        out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            O_ptr + h_q[:, None] * stride_oh + r[:, None] * stride_ot + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        slot = ((m_tile * NUM_SPLITS + split) * tl.num_programs(1) + h_kv) * BLOCK_M + tl.arange(0, BLOCK_M)
        tl.store(
            O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :],
            acc,
            mask=(m_i > -float("inf"))[:, None],
        )
        tl.store(M_part_ptr + slot, m_i)
        tl.store(L_part_ptr + slot, l_i)


@triton.jit
def _sdpa_varlen_tree_merge_kernel(
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    O_ptr,
    stride_oh,
    stride_ot,
    M_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    m_tile = tl.program_id(0)
    h_kv = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_p = m_tile * BLOCK_M + offs_m
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < M_TOKENS
    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for s in range(0, NUM_SPLITS):
        slot = ((m_tile * NUM_SPLITS + s) * tl.num_programs(1) + h_kv) * BLOCK_M + offs_m
        m_s = tl.load(M_part_ptr + slot)
        l_s = tl.load(L_part_ptr + slot)
        valid = m_s > -float("inf")
        o_s = tl.load(
            O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        m_ij = tl.maximum(m_i, m_s)
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
        beta = tl.where(valid, tl.exp(m_s - safe_m), 0.0)
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        l_i = l_i * alpha + l_s * beta
        m_i = m_ij

    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(
        O_ptr + h_q[:, None] * stride_oh + r[:, None] * stride_ot + offs_d[None, :],
        out.to(O_ptr.dtype.element_ty),
        mask=row_valid[:, None],
    )


@triton_op("triton::sdpa_varlen_tree", mutates_args={})
def sdpa_varlen_tree(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    seq_info: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    scale: float,
    window: int = 0,
    ring: int = 0,
    kv_format: int = KV_FORMAT_BF16,
) -> torch.Tensor:
    """Static-grid speculative tree verification attention over batched-sequence KV."""
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError("sdpa_varlen_tree: query, key, value must be rank 4")
    if query.shape[0] != 1:
        raise ValueError("sdpa_varlen_tree: query must have shape [1, H_q, M, D]")
    fmt = kv_format_spec(kv_format)
    _, Hq, M, D = query.shape
    _, _, Hkv, Dkv = key.shape
    row_width = fmt.row_width(D)
    if Dkv != row_width:
        raise ValueError(f"sdpa_varlen_tree: expected row_width={row_width}, got {Dkv}")
    if (
        query.dtype != torch.bfloat16
        or key.dtype != fmt.storage_dtype
        or value.dtype != key.dtype
    ):
        raise ValueError("sdpa_varlen_tree: dtype mismatch")
    if Hkv == 0 or Hq % Hkv != 0:
        raise ValueError(f"sdpa_varlen_tree: H_q={Hq} not multiple of H_kv={Hkv}")
    if D < fmt.min_head_dim or D > 256 or D & (D - 1):
        raise ValueError("sdpa_varlen_tree: invalid head_dim")
    if kv_format != KV_FORMAT_BF16 and any(
        s.stride(2) != Dkv
        or s.stride(0) % 4
        or s.stride(1) % 4
        or s.storage_offset() % 4
        for s in (key, value)
    ):
        raise ValueError("sdpa_varlen_tree: packed storage must be 4-byte aligned")
    _check_runtime_pitch_kv(key, value)
    if seq_info.dtype != torch.int32 or seq_info.dim() != 2 or seq_info.shape[1] != 5:
        raise ValueError("sdpa_varlen_tree: seq_info must be Int32[S, 5]")
    if rope_pos.dtype != torch.int64 or tuple(rope_pos.shape) != (M,):
        raise ValueError("sdpa_varlen_tree: rope_pos must be Int64[M]")
    if tree_mask.dtype != torch.uint8 or tuple(tree_mask.shape) != (M, M):
        raise ValueError("sdpa_varlen_tree: tree_mask must be Uint8[M, M]")

    rope_pos = rope_pos.contiguous()
    tree_mask = tree_mask.contiguous()
    seq_info = seq_info.contiguous()
    out = torch.empty_like(query)

    groups = Hq // Hkv
    block_m = 64
    block_n = 64 if D <= 128 else 32
    num_splits = 1 if window > 0 else 8
    n_m_tiles = triton.cdiv(M * groups, block_m)

    if num_splits > 1:
        slots = n_m_tiles * num_splits * Hkv * block_m
        o_part = torch.empty((slots, D), device=query.device, dtype=torch.float32)
        m_part = torch.empty((slots,), device=query.device, dtype=torch.float32)
        l_part = torch.empty((slots,), device=query.device, dtype=torch.float32)
    else:
        o_part = torch.empty((1, D), device=query.device, dtype=torch.float32)
        m_part = torch.empty((1,), device=query.device, dtype=torch.float32)
        l_part = torch.empty((1,), device=query.device, dtype=torch.float32)

    wrap_triton(_sdpa_varlen_tree_split_kernel)[(n_m_tiles * num_splits, Hkv)](
        query,
        key,
        value,
        out,
        o_part,
        m_part,
        l_part,
        seq_info,
        rope_pos,
        tree_mask,
        query.stride(1),
        query.stride(2),
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        out.stride(1),
        out.stride(2),
        float(scale),
        M_TOKENS=M,
        NUM_SPLITS=num_splits,
        WINDOW=int(window),
        RING=int(ring),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        KV_FORMAT=kv_format,
        ROW_WIDTH=row_width,
        num_warps=4,
    )
    if num_splits > 1:
        wrap_triton(_sdpa_varlen_tree_merge_kernel)[(n_m_tiles, Hkv)](
            o_part,
            m_part,
            l_part,
            out,
            out.stride(1),
            out.stride(2),
            M_TOKENS=M,
            NUM_SPLITS=num_splits,
            BLOCK_M=block_m,
            HEAD_DIM=D,
            NUM_GROUPS=groups,
            num_warps=4,
        )
    return out


@sdpa_varlen_tree.register_fake
def _sdpa_varlen_tree_fake(
    query,
    key,
    value,
    seq_info,
    rope_pos,
    tree_mask,
    scale,
    window=0,
    ring=0,
    kv_format=KV_FORMAT_BF16,
):
    _check_declared_kv_rows(key, value)
    return torch.empty_like(query)
'''


def patch_sdpa_varlen(src: str) -> str:
    marker = "# [muse-opt TREE] Static-grid, CUDA-graph-capturable tree verification attention."
    if marker in src:
        return src
    return src + SDPA_VARLEN_TREE_APPENDIX


LOWER_OFFGRAPH_TREE_HELPERS = '''

# [muse-opt TREE] Batched-sequence tree verification step lowering.
def batched_sequence_tree_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    seq_cols: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
    rows: int,
    columns: int,
    window: int,
    ring: bool,
    out_dtype: torch.dtype | None = None,
    kv_dtype: str = "bf16",
    k_norm_eps: float | None = None,
    inv_freq: torch.Tensor | None = None,
) -> torch.Tensor:
    kv_pos = kv_pos.reshape(-1)
    rope_pos = rope_pos.reshape(-1)
    seq_cols = seq_cols[: k.shape[2]]
    if kv_dtype == "q4_gs32_zpf16":
        if inv_freq is not None:
            raise ValueError("the q4_gs32_zpf16 store does not apply RoPE")
        q4_gs32_zpf16_kv_store(
            k, v, kv_pos, k_storage, v_storage, seq_cols, rows, seq_info[0, 4:], k_norm_eps
        )
    elif kv_dtype == "nvfp4":
        nvfp4_kv_store(
            k, v, kv_pos, k_storage, v_storage, rows, seq_info[0, 4:], seq_cols, inv_freq, k_norm_eps
        )
    else:
        if k_norm_eps is not None:
            raise ValueError("BF16 storage does not apply K's RMS norm")
        pitch = seq_info[0, 4].to(torch.int64)
        slots = (kv_pos % rows) * pitch + seq_cols
        _write(k_storage, slots, k)
        _write(v_storage, slots, v)
    heads, width = k_storage.shape[2], k_storage.shape[3]
    out = torch.ops.triton.sdpa_varlen_tree(
        q,
        k_storage.view(rows, columns, heads, width),
        v_storage.view(rows, columns, heads, width),
        seq_info,
        rope_pos,
        tree_mask,
        scale,
        window,
        rows if ring else 0,
        kv_format_id(kv_dtype),
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out


def _batched_sequence_tree_step_fn(
    scale: float,
    rows: int,
    columns: int,
    window: int,
    ring: bool,
    out_dtype,
    kv_dtype: str = "bf16",
    prologue=None,
):
    def fn(q, k, v, kv_pos, rope_pos, tree_mask, k_storage, v_storage, seq_cols, seq_info, *inv_freq):
        k, v, k_norm_eps = _store_operands(prologue, k, v)
        return batched_sequence_tree_step(
            q, k, v, kv_pos, rope_pos, tree_mask, k_storage, v_storage,
            seq_cols, seq_info, scale, rows, columns, window, ring, out_dtype,
            kv_dtype, k_norm_eps, *inv_freq,
        )

    return fn
'''


def patch_lower_offgraph_kv(src: str) -> str:
    marker = "# [muse-opt TREE] Batched-sequence tree verification step lowering."
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """from executorch.backends.cuda.triton.kernels.sdpa_varlen import (  # noqa: F401
    sdpa_varlen,
)""",
        """from executorch.backends.cuda.triton.kernels.sdpa_varlen import (  # noqa: F401
    sdpa_varlen,
    sdpa_varlen_tree,
)""",
        "lower_offgraph_kv.import",
    )

    src = _replace_exact(
        src,
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        for node in graph.nodes:
            if node.op != "call_function" or node.target != target:
                continue""",
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        tree_target = exir_ops.edge.kvcache.update_and_attend_tree.default
        for node in graph.nodes:
            if node.op != "call_function" or node.target not in (target, tree_target):
                continue""",
        "lower_offgraph_kv.check_step_width",
    )

    src = _replace_exact(
        src,
        """    def _ring_mask(self, graph, position, buf_size: int, window: int, before):""",
        """    def _lower_batched_sequence_tree(
        self, exported_program, node, layer, k_storage, v_storage, out_dtype
    ):
        device = node.args[1].meta["val"].device
        seq_cols = self._cell_buffer(
            exported_program,
            OFFGRAPH_KV_SEQ_COLS_FQN,
            (self._manifest["max_write"],),
            torch.int64,
            device,
        )
        seq_info = self._cell_buffer(
            exported_program,
            OFFGRAPH_KV_SEQ_INFO_FQN,
            (self._manifest["max_segments"], SEQ_INFO_WIDTH),
            torch.int32,
            device,
        )
        prologue = _quantized_store_prologue(node, layer)
        call_args = (
            *_qkv(node, prologue),
            node.args[3],  # kv_pos
            node.args[4],  # rope_pos
            node.args[5],  # tree_mask
            k_storage,
            v_storage,
            seq_cols,
            seq_info,
            *_rope_args(prologue),
        )
        example_args = tuple(n.meta["val"] for n in call_args)
        ring = layer["policy"] == "ring"
        fn = _batched_sequence_tree_step_fn(
            node.args[7],  # scale
            self._layer_capacity(layer),
            self._columns,
            layer["window"] if ring else 0,
            ring,
            out_dtype,
            layer["kv_dtype"],
            prologue,
        )
        return fn, call_args, example_args

    def _ring_mask(self, graph, position, buf_size: int, window: int, before):""",
        "lower_offgraph_kv.method",
    )

    src = _replace_exact(
        src,
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        modified = False
        # Every quantized layer traces the same store kernel.
        with triton_mutation_cache.enabled():
            for node in list(graph_module.graph.nodes):
                if node.op != "call_function" or node.target != target:
                    continue
                layer_id = node.args[4]
                if not isinstance(layer_id, int):
                    raise ValueError("off-graph layer_id must be a graph constant")
                layer = self._manifest["layers_by_id"].get(layer_id)
                if layer is None:
                    raise ValueError(f"off-graph manifest has no layer {layer_id}")

                self._check_supported(node)
                out_dtype = (
                    node.args[6] if len(node.args) > 6 else node.kwargs.get("out_dtype")
                )
                k_storage, v_storage = self._storage_nodes(
                    exported_program, node, layer
                )
                if self._cell_layout:
                    fn, call_args, example_args = self._lower_cell(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                elif self._batched_sequence_layout:
                    fn, call_args, example_args = self._lower_batched_sequence(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                else:
                    fn, call_args, example_args = self._lower_sequence(
                        graph_module.graph, node, layer, k_storage, v_storage, out_dtype
                    )""",
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        tree_target = exir_ops.edge.kvcache.update_and_attend_tree.default
        modified = False
        # Every quantized layer traces the same store kernel.
        with triton_mutation_cache.enabled():
            for node in list(graph_module.graph.nodes):
                if node.op != "call_function" or node.target not in (target, tree_target):
                    continue
                is_tree = node.target == tree_target
                layer_id = node.args[6] if is_tree else node.args[4]
                if not isinstance(layer_id, int):
                    raise ValueError("off-graph layer_id must be a graph constant")
                layer = self._manifest["layers_by_id"].get(layer_id)
                if layer is None:
                    raise ValueError(f"off-graph manifest has no layer {layer_id}")

                self._check_supported(node)
                if is_tree:
                    out_dtype = (
                        node.args[8] if len(node.args) > 8 else node.kwargs.get("out_dtype")
                    )
                else:
                    out_dtype = (
                        node.args[6] if len(node.args) > 6 else node.kwargs.get("out_dtype")
                    )
                k_storage, v_storage = self._storage_nodes(
                    exported_program, node, layer
                )
                if is_tree:
                    if not self._batched_sequence_layout:
                        raise ValueError("update_and_attend_tree requires batched-sequence layout")
                    fn, call_args, example_args = self._lower_batched_sequence_tree(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                elif self._cell_layout:
                    fn, call_args, example_args = self._lower_cell(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                elif self._batched_sequence_layout:
                    fn, call_args, example_args = self._lower_batched_sequence(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )
                else:
                    fn, call_args, example_args = self._lower_sequence(
                        graph_module.graph, node, layer, k_storage, v_storage, out_dtype
                    )""",
        "lower_offgraph_kv.call",
    )
    return src + LOWER_OFFGRAPH_TREE_HELPERS


def patch_muse_cuda_source_transforms(src: str) -> str:
    marker = "# [muse-opt TREE] route tree verification steps"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """    # The neutral op takes per-token positions as [q_len, n_dims].
    y = torch.ops.kvcache.update_and_attend(
        xq,
        xk,
        xv,
        input_pos.reshape(-1, 1),
        self.layer_idx,
        self.attn_scale,
        xq.dtype,
    )""",
        f"""    {marker}
    tree_args = getattr(self, "_tree_step_args", None)
    if tree_args is not None:
        kv_pos, tree_mask = tree_args
        y = torch.ops.kvcache.update_and_attend_tree(
            xq,
            xk,
            xv,
            kv_pos.reshape(-1, 1),
            input_pos,
            tree_mask,
            self.layer_idx,
            self.attn_scale,
            xq.dtype,
        )
    else:
        # The neutral op takes per-token positions as [q_len, n_dims].
        y = torch.ops.kvcache.update_and_attend(
            xq,
            xk,
            xv,
            input_pos.reshape(-1, 1),
            self.layer_idx,
            self.attn_scale,
            xq.dtype,
        )""",
        "source_transformations.cuda.offgraph_attn",
    )


def patch_export_solo(src: str) -> str:
    marker = "# [muse-opt TREE] forward_tree_{M} export"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """def step_width_spec(method: str) -> bytes:
    \"\"\"``delegate_input:dim`` of input_pos[T], the step's token count.

    Every forward method's delegate keeps the exported (tokens, input_pos,
    logits_to_keep) input order. The CUDA backend's CheckOffGraphKVStepWidthPass
    fails the export if this is wrong.
    \"\"\"
    return b"1:0\"""",
        f"""{marker}
def _parse_tree_verify_sizes() -> tuple[int, ...]:
    import os
    raw = os.environ.get("MUSE_OPT_TREE_SIZES", "").strip()
    if not raw:
        return ()
    return tuple(sorted({{int(s) for s in raw.split(",") if s.strip()}}))


def tree_step_forward(
    model: MuseGlimmerModel,
    tokens: torch.Tensor,
    rope_pos: torch.Tensor,
    kv_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    logits_to_keep: torch.Tensor,
) -> torch.Tensor:
    \"\"\"Tree verification forward: RoPE uses ``rope_pos``, KV writes use ``kv_pos``.\"\"\"
    for layer in model.layers:
        layer.self_attn._tree_step_args = (kv_pos, tree_mask)
    try:
        return embeddings_step_forward(
            model, model.embed_text(tokens), rope_pos, logits_to_keep
        )
    finally:
        for layer in model.layers:
            if hasattr(layer.self_attn, "_tree_step_args"):
                del layer.self_attn._tree_step_args


def step_width_spec(method: str) -> bytes:
    \"\"\"``delegate_input:dim`` of input_pos[T] (or kv_pos[T] for tree steps).\"\"\"
    if method.startswith("forward_tree_"):
        return b"2:0"
    return b"1:0\"""",
        "export_solo.tree_helpers",
    )

    src = _replace_exact(
        src,
        """def sampler_programs(vocab_size: int, max_rows: int = MAX_SAMPLE_ROWS):
    \"\"\"The device samplers, over up to ``max_rows`` float32 logits rows.\"\"\"
    from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
        TOP_K_THEN_TOP_P,
    )
    from executorch.extension.llm.batching.sampler import (
        BatchArgmax,
        BatchSampler,
        NUM_PARAMS,
    )
    from torch.export import Dim, export

    rows = Dim("sample_rows", min=1, max=max_rows)
    tune_rows = min(SAMPLE_TUNE_ROWS, max_rows)
    logits = torch.zeros(tune_rows, vocab_size)
    params = torch.zeros(tune_rows, NUM_PARAMS)
    keys = torch.zeros(tune_rows, 2, dtype=torch.long)
    return {
        SAMPLE_METHOD: export(
            BatchSampler(top_k_then_top_p=TOP_K_THEN_TOP_P),
            (logits, params, keys),
            dynamic_shapes=({0: rows}, {0: rows}, {0: rows}),
            strict=True,
        ),
        ARGMAX_METHOD: export(
            BatchArgmax(), (logits,), dynamic_shapes=({0: rows},), strict=True
        ),
    }""",
        """def sampler_programs(
    vocab_size: int,
    max_rows: int = MAX_SAMPLE_ROWS,
    argmax_max_rows: int | None = None,
):
    \"\"\"The device samplers, over up to ``max_rows`` (or ``argmax_max_rows``) rows.\"\"\"
    from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
        TOP_K_THEN_TOP_P,
    )
    from executorch.extension.llm.batching.sampler import (
        BatchArgmax,
        BatchSampler,
        NUM_PARAMS,
    )
    from torch.export import Dim, export

    rows = Dim("sample_rows", min=1, max=max_rows)
    am_max = max_rows if argmax_max_rows is None else max(max_rows, argmax_max_rows)
    am_rows = Dim("argmax_rows", min=1, max=am_max)
    tune_rows = min(SAMPLE_TUNE_ROWS, max_rows)
    logits = torch.zeros(tune_rows, vocab_size)
    params = torch.zeros(tune_rows, NUM_PARAMS)
    keys = torch.zeros(tune_rows, 2, dtype=torch.long)
    return {
        SAMPLE_METHOD: export(
            BatchSampler(top_k_then_top_p=TOP_K_THEN_TOP_P),
            (logits, params, keys),
            dynamic_shapes=({0: rows}, {0: rows}, {0: rows}),
            strict=True,
        ),
        ARGMAX_METHOD: export(
            BatchArgmax(), (logits,), dynamic_shapes=({0: am_rows},), strict=True
        ),
    }""",
        "export_solo.sampler_programs",
    )

    src = _replace_exact(
        src,
        """            programs[f"forward_{n}"] = export(
                model,
                (
                    torch.zeros((1, n), dtype=torch.long),
                    torch.arange(n, dtype=torch.long),
                    torch.zeros(n, dtype=torch.long),
                ),
                strict=True,
            )""",
        """            programs[f"forward_{n}"] = export(
                model,
                (
                    torch.zeros((1, n), dtype=torch.long),
                    torch.arange(n, dtype=torch.long),
                    torch.zeros(n, dtype=torch.long),
                ),
                strict=True,
            )
    tree_sizes = _parse_tree_verify_sizes() if sequence_layout else ()
    if tree_sizes:
        with (
            common.BoundMethodForward(model, types.MethodType(tree_step_forward, model)),
            torch.no_grad(),
        ):
            for m in tree_sizes:
                print(f"Exporting forward_tree_{m} (M={m})...")
                tmask = torch.tril(torch.ones((m, m), dtype=torch.uint8))
                programs[f"forward_tree_{m}"] = export(
                    model,
                    (
                        torch.zeros((1, m), dtype=torch.long),
                        torch.arange(m, dtype=torch.long),
                        torch.arange(m, dtype=torch.long),
                        tmask,
                        torch.arange(m, dtype=torch.long),
                    ),
                    strict=True,
                )
    with (
        common.BoundMethodForward(model, types.MethodType(step_forward, model)),
        torch.no_grad(),
    ):""",
        "export_solo.export_tree_methods",
    )

    src = _replace_exact(
        src,
        """    if device_sampling:
        print(f"Exporting {SAMPLE_METHOD} and {ARGMAX_METHOD}...")
        programs.update(sampler_programs(config.vocab_size))
        if "draft_forward" in programs:
            from executorch.examples.models.muse_glimmer.export.export_dflash import (
                cuda_owner_verifier_programs,
                SELECTOR_TOP_K_METHOD,
            )

            speculative_methods = cuda_owner_verifier_programs(
                config.vocab_size,
                max_draft_owners,
                draft_metadata["get_block_size"],
                draft_metadata.get(SELECTOR_TOP_K_METHOD, 0),
            )""",
        """    if device_sampling:
        _max_tree_rows = max((MAX_SAMPLE_ROWS, *tree_sizes))
        print(f"Exporting {SAMPLE_METHOD} and {ARGMAX_METHOD} (argmax_max_rows={_max_tree_rows})...")
        programs.update(sampler_programs(config.vocab_size, argmax_max_rows=_max_tree_rows))
        if "draft_forward" in programs:
            from executorch.examples.models.muse_glimmer.export.export_dflash import (
                cuda_owner_verifier_programs,
                SELECTOR_TOP_K_METHOD,
            )

            speculative_methods = cuda_owner_verifier_programs(
                config.vocab_size,
                max_draft_owners,
                draft_metadata["get_block_size"],
                draft_metadata.get(SELECTOR_TOP_K_METHOD, 0),
                target_sample_max_rows=_max_tree_rows,
            )""",
        "export_solo.widen_samplers",
    )
    return src


def patch_export_dflash(src: str) -> str:
    marker = "target_sample_max_rows: int | None = None"
    if marker in src:
        return src
    src = _replace_exact(
        src,
        """def cuda_owner_verifier_programs(
    vocab_size: int, max_owners: int, block: int, selector_top_k: int = 0
) -> dict[str, torch.export.ExportedProgram]:""",
        """def cuda_owner_verifier_programs(
    vocab_size: int,
    max_owners: int,
    block: int,
    selector_top_k: int = 0,
    target_sample_max_rows: int | None = None,
) -> dict[str, torch.export.ExportedProgram]:""",
        "export_dflash.sig",
    )
    src = _replace_exact(
        src,
        """    # Coupled target rows outside verification, as many as the target
    # samplers take.
    max_rows = MAX_SAMPLE_ROWS
    rows = {0: Dim("gumbel_rows", min=1, max=max_rows)}""",
        """    # Coupled target rows outside verification (widened for tree verify when requested).
    max_rows = MAX_SAMPLE_ROWS if target_sample_max_rows is None else max(MAX_SAMPLE_ROWS, target_sample_max_rows)
    rows = {0: Dim("gumbel_rows", min=1, max=max_rows)}""",
        "export_dflash.max_rows",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f2 = _load_sibling("patch_executorch_export_f2_sm120")
    modified: list[pathlib.Path] = list(f2.apply_all(root))

    for rel, fn in [
        ("extension/llm/cache/update_and_attend.py", patch_update_and_attend),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", patch_sdpa_varlen),
        ("backends/cuda/passes/lower_offgraph_kv.py", patch_lower_offgraph_kv),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", patch_muse_cuda_source_transforms),
        ("examples/models/muse-glimmer/export/export_solo.py", patch_export_solo),
        ("examples/models/muse-glimmer/export/export_dflash.py", patch_export_dflash),
    ]:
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
    print(f"[patch_executorch_export_f2_tree_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

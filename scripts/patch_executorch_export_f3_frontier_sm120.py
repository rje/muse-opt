#!/usr/bin/env python3
"""Phase 2B Blackwell (sm_120) F3 Frontier Export Patcher.

Extends `scripts/patch_executorch_export_f2_tree_sm120.py` with:
  1. Widened DFlash verifiers (`dflash_verify`, `dflash_verify_gumbel`,
     `dflash_verify_argmax`) max width `16` -> `32` so SAM-Decoding can
     propose 31 tokens into `forward_32`.
  2. **TidalDecode-3L** sparse global decode (`MUSE_OPT_TIDAL_DECODE=1`):
     - Anchor global layers `{3, 19, 35}` run 100% exact dense attention AND
       emit top-128 block-64 indices (`8,192` tokens, forcing `4` sink + `8`
       local blocks, race-free zero-atomic block-max write on `m_tile == 0`).
     - Sparse global layers `{7,11,15,23,27,31,39,43,47,51}` run exact dense
       attention whenever `kv_end <= 16384` (GPU check inside Triton) and
       attend ONLY to those `128` blocks (`8,192` tokens) when `kv_end > 16384`.
     - Applied to static `forward_tree_{M}`, `forward_16`, and `forward_32`
       using ExecuTorch's exact native PTX `_load_kv_tile`.
  3. **XAttention** antidiagonal stride-8 sparse global prefill
     (`MUSE_OPT_XATTN_PREFILL=1`):
     - Pure-Triton scorer + 16-bin histogram adaptive threshold + compacted
       block-index attend (ZERO `torch.topk`, ZERO dynamic `k`, 100% safe for
       `torch.export` & AOTInductor!).
     - Keeps 100% of causal blocks when `kv_end <= 16384` (exact dense),
       ~`sp=0.75` (sink=4, local=8 guaranteed) when `kv_end > 16384`.

Usage:
  python3 scripts/patch_executorch_export_f3_frontier_sm120.py /opt/executorch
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


UPDATE_AND_ATTEND_F3_APPENDIX = '''

# [muse-opt F3] TidalDecode-3L custom ops (tree and linear decode).
@torch.library.custom_op("kvcache::update_and_attend_tree_tidal", mutates_args=())
def update_and_attend_tree_tidal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
    tidal_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tree verify step with TidalDecode-3L anchor/sparse global attention."""
    out = update_and_attend_tree(
        q, k, v, kv_pos, rope_pos, tree_mask, layer_id, scale, out_dtype
    )
    return out, tidal_blocks_in.clone()


@update_and_attend_tree_tidal.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
    tidal_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=out_dtype),
        tidal_blocks_in.new_empty(tidal_blocks_in.shape, dtype=torch.int32),
    )


@torch.library.custom_op("kvcache::update_and_attend_tidal", mutates_args=())
def update_and_attend_tidal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
    tidal_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear decode step (M=16/32) with TidalDecode-3L anchor/sparse global attention."""
    out = update_and_attend(q, k, v, kv_pos, layer_id, scale, out_dtype)
    return out, tidal_blocks_in.clone()


@update_and_attend_tidal.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    layer_id: int,
    scale: float,
    out_dtype: torch.dtype,
    tidal_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=out_dtype),
        tidal_blocks_in.new_empty(tidal_blocks_in.shape, dtype=torch.int32),
    )
'''


def patch_update_and_attend_f3(src: str) -> str:
    marker = "# [muse-opt F3] TidalDecode-3L custom ops"
    if marker in src:
        return src
    return src + UPDATE_AND_ATTEND_F3_APPENDIX


SDPA_VARLEN_F3_APPENDIX = '''

# [muse-opt F3] TidalDecode-3L + XAttention Prefill (native NVFP4 _load_kv_tile).
_TIDAL_TOP_B = 128            # 128 * 64 = 8,192 tokens
_TIDAL_MAX_BLOCKS = 8192      # covers up to 524,288 tokens
_TIDAL_SINK_BLOCKS = 4        # first 256 tokens always visible
_TIDAL_LOCAL_BLOCKS = 8       # last 512 tokens always visible
_TIDAL_DENSE_THRESHOLD = 16384


@triton.jit
def _tidal_select_topb_kernel(
    Scores_ptr,
    TidalOut_ptr,
    Info_ptr,
    M_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_B: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    SINK_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    h_kv = tl.program_id(0)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    prefix_len = tl.maximum(kv_end - M_TOKENS, 0)
    n_blk = tl.minimum(tl.cdiv(prefix_len, BLOCK_N), MAX_BLOCKS)
    sc_base = h_kv * MAX_BLOCKS
    out_base = h_kv * TOP_B

    if n_blk <= TOP_B:
        for bi in range(0, TOP_B):
            tl.store(TidalOut_ptr + out_base + bi, tl.where(bi < n_blk, bi, -1).to(tl.int32))
    else:
        mid_start = SINK_BLOCKS
        mid_end = n_blk - LOCAL_BLOCKS
        target_keep = TOP_B - SINK_BLOCKS - LOCAL_BLOCKS
        offs_v = tl.arange(0, 256)

        # Pass 1: vectorized [s_min, s_max] over middle blocks.
        s_min = tl.full([], 1.0e9, dtype=tl.float32)
        s_max = tl.full([], -1.0e9, dtype=tl.float32)
        for b0 in range(mid_start, mid_end, 256):
            idx = b0 + offs_v
            m = idx < mid_end
            v = tl.load(Scores_ptr + sc_base + idx, mask=m, other=0.0)
            s_min = tl.minimum(s_min, tl.min(tl.where(m, v, 1.0e9), axis=0))
            s_max = tl.maximum(s_max, tl.max(tl.where(m, v, -1.0e9), axis=0))

        # 12-iteration vectorized binary search for exact ~target_keep threshold.
        lo = s_min
        hi = s_max
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            cnt = tl.zeros([], dtype=tl.int32)
            for b0 in range(mid_start, mid_end, 256):
                idx = b0 + offs_v
                m = idx < mid_end
                v = tl.load(Scores_ptr + sc_base + idx, mask=m, other=-1.0e9)
                cnt = cnt + tl.sum((m & (v >= mid)).to(tl.int32), axis=0)
            lo = tl.where(cnt > target_keep, mid, lo)
            hi = tl.where(cnt > target_keep, hi, mid)

        # Count blocks strictly above hi to budget exact ties.
        n_above = tl.zeros([], dtype=tl.int32)
        for b0 in range(mid_start, mid_end, 256):
            idx = b0 + offs_v
            m = idx < mid_end
            v = tl.load(Scores_ptr + sc_base + idx, mask=m, other=-1.0e9)
            n_above = n_above + tl.sum((m & (v > hi)).to(tl.int32), axis=0)
        tie_budget = tl.maximum(target_keep - n_above, 0).to(tl.int32)

        # Pass 2: branchless masked compaction (sink + top middle + local).
        out_n = tl.zeros([], dtype=tl.int32)
        for bi in range(0, SINK_BLOCKS):
            tl.store(TidalOut_ptr + out_base + out_n, bi)
            out_n = out_n + 1

        for bi in range(mid_start, mid_end):
            sc = tl.load(Scores_ptr + sc_base + bi)
            strict = sc > hi
            tie = (~strict) & (sc >= lo) & (tie_budget > 0)
            take = strict | tie
            tl.store(TidalOut_ptr + out_base + out_n, bi, mask=take)
            out_n = out_n + take.to(tl.int32)
            tie_budget = tie_budget - tie.to(tl.int32)

        for bi in range(mid_end, n_blk):
            tl.store(TidalOut_ptr + out_base + out_n, bi)
            out_n = out_n + 1


@triton.jit
def _sdpa_varlen_tidal_split_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    Info_ptr,
    TreeMask_ptr,
    BlockScores_ptr,
    TidalBlocks_ptr,
    stride_qh,
    stride_qt,
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    sm_scale,
    M_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_TREE_MASK: tl.constexpr,
    TIDAL_MODE: tl.constexpr,     # 1 = anchor (dense + emit block scores), 2 = sparse (use TidalBlocks)
    TOP_B: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    DENSE_THRESHOLD: tl.constexpr,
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

    stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    col = tl.load(Info_ptr + _INFO_COL)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    prefix_len = tl.maximum(kv_end - M_TOKENS, 0)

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
    run_sparse = (TIDAL_MODE == 2) & (kv_end > DENSE_THRESHOLD)

    if run_sparse:
        # Sparse path: iterate disjoint splits over the TOP_B selected prefix blocks.
        b_chunk = tl.cdiv(TOP_B, NUM_SPLITS)
        b_start = split * b_chunk
        b_end = tl.minimum(b_start + b_chunk, TOP_B)
        tb_base = TidalBlocks_ptr + h_kv * TOP_B
        n_prefix_blk = tl.cdiv(prefix_len, BLOCK_N)

        for bi in range(b_start, b_end):
            blk = tl.load(tb_base + bi).to(tl.int32)
            blk_ok = (blk >= 0) & (blk < n_prefix_blk)
            safe_blk = tl.where(blk_ok, blk, 0)
            offs_n = safe_blk * BLOCK_N + offs_n_init
            n_valid = blk_ok & (offs_n < prefix_len)
            k = _load_kv_tile(k_base, offs_n, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            qk = tl.where(n_valid[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
            p = tl.exp(qk - safe_m[:, None])
            alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
            v = _load_kv_tile(v_base, offs_n, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij

        # Split 0 also attends to the active query tail [prefix_len, kv_end).
        if split == 0:
            for t0 in tl.range(prefix_len, kv_end, BLOCK_N):
                offs_n = t0 + offs_n_init
                n_valid = offs_n < kv_end
                k = _load_kv_tile(k_base, offs_n, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT)
                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
                k_local = tl.maximum(offs_n - prefix_len, 0)
                if USE_TREE_MASK:
                    tmask = (
                        tl.load(
                            TreeMask_ptr + r[:, None] * M_TOKENS + k_local[None, :],
                            mask=row_valid[:, None] & n_valid[None, :],
                            other=0,
                        )
                        != 0
                    )
                    visible = n_valid[None, :] & tmask
                else:
                    visible = n_valid[None, :] & (k_local[None, :] <= r[:, None])
                qk = tl.where(visible, qk, -float("inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
                p = tl.exp(qk - safe_m[:, None])
                alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
                v = _load_kv_tile(v_base, offs_n, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_ij
    else:
        # Dense path (all anchor layers, or sparse layers when kv_end <= DENSE_THRESHOLD).
        chunk = tl.cdiv(tl.cdiv(kv_end, NUM_SPLITS), BLOCK_N) * BLOCK_N
        s_start = split * chunk
        s_stop = tl.minimum(s_start + chunk, kv_end)
        if s_start < s_stop:
            for n0 in tl.range(s_start, s_stop, BLOCK_N):
                offs_n = n0 + offs_n_init
                n_valid = offs_n < s_stop
                k = _load_kv_tile(k_base, offs_n, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT)
                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

                if TIDAL_MODE == 1 and m_tile == 0:
                    blk_id = n0 // BLOCK_N
                    if blk_id < MAX_BLOCKS and n0 < prefix_len:
                        # Race-free: each split covers a disjoint range of BLOCK_N-aligned blocks.
                        b_sc = tl.max(tl.max(tl.where(n_valid[None, :], qk, -1.0e9), axis=1), axis=0)
                        tl.store(BlockScores_ptr + h_kv * MAX_BLOCKS + blk_id, b_sc)

                if n0 + BLOCK_N <= prefix_len:
                    qk = tl.where(n_valid[None, :], qk, -float("inf"))
                else:
                    in_tree = offs_n >= prefix_len
                    k_local = tl.where(in_tree, offs_n - prefix_len, 0)
                    if USE_TREE_MASK:
                        tmask = (
                            tl.load(
                                TreeMask_ptr + r[:, None] * M_TOKENS + k_local[None, :],
                                mask=row_valid[:, None] & in_tree[None, :] & n_valid[None, :],
                                other=0,
                            )
                            != 0
                        )
                        visible = n_valid[None, :] & tl.where(in_tree[None, :], tmask, True)
                    else:
                        visible = n_valid[None, :] & tl.where(in_tree[None, :], k_local[None, :] <= r[:, None], True)
                    qk = tl.where(visible, qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
                p = tl.exp(qk - safe_m[:, None])
                alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
                v = _load_kv_tile(v_base, offs_n, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_ij

    slot = ((m_tile * NUM_SPLITS + split) * tl.num_programs(1) + h_kv) * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(
        O_part_ptr + slot[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(m_i > -float("inf"))[:, None],
    )
    tl.store(M_part_ptr + slot, m_i)
    tl.store(L_part_ptr + slot, l_i)


@triton_op("triton::sdpa_varlen_tidal", mutates_args={})
def sdpa_varlen_tidal(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    seq_info: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    scale: float,
    tidal_mode: int,
    kv_format: int = KV_FORMAT_BF16,
    tree_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-grid, CUDA-graph-capturable TidalDecode-3L global attention."""
    fmt = kv_format_spec(kv_format)
    _, Hq, M, D = query.shape
    _, _, Hkv, Dkv = key.shape
    row_width = fmt.row_width(D)
    groups = Hq // Hkv
    block_m = 64
    block_n = 64 if D <= 128 else 32
    num_splits = 8
    n_m_tiles = triton.cdiv(M * groups, block_m)
    use_tree = tree_mask is not None
    if use_tree:
        tmask_arg = tree_mask.contiguous()
    else:
        tmask_arg = torch.empty((1, 1), device=query.device, dtype=torch.uint8)

    out = torch.empty_like(query)
    slots = n_m_tiles * num_splits * Hkv * block_m
    o_part = torch.empty((slots, D), device=query.device, dtype=torch.float32)
    m_part = torch.empty((slots,), device=query.device, dtype=torch.float32)
    l_part = torch.empty((slots,), device=query.device, dtype=torch.float32)

    if tidal_mode == 1:
        block_scores = torch.empty((Hkv, _TIDAL_MAX_BLOCKS), device=query.device, dtype=torch.float32)
    else:
        block_scores = torch.empty((1, 1), device=query.device, dtype=torch.float32)

    wrap_triton(_sdpa_varlen_tidal_split_kernel)[(n_m_tiles * num_splits, Hkv)](
        query,
        key,
        value,
        o_part,
        m_part,
        l_part,
        seq_info,
        tmask_arg,
        block_scores,
        tidal_blocks_in,
        query.stride(1),
        query.stride(2),
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        float(scale),
        M_TOKENS=M,
        NUM_SPLITS=num_splits,
        USE_TREE_MASK=use_tree,
        TIDAL_MODE=int(tidal_mode),
        TOP_B=_TIDAL_TOP_B,
        MAX_BLOCKS=_TIDAL_MAX_BLOCKS,
        DENSE_THRESHOLD=_TIDAL_DENSE_THRESHOLD,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        KV_FORMAT=kv_format,
        ROW_WIDTH=row_width,
        num_warps=4,
    )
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
    if tidal_mode == 1:
        tidal_out = torch.empty((Hkv, _TIDAL_TOP_B), device=query.device, dtype=torch.int32)
        wrap_triton(_tidal_select_topb_kernel)[(Hkv,)](
            block_scores,
            tidal_out,
            seq_info,
            M_TOKENS=M,
            BLOCK_N=block_n,
            TOP_B=_TIDAL_TOP_B,
            MAX_BLOCKS=_TIDAL_MAX_BLOCKS,
            SINK_BLOCKS=_TIDAL_SINK_BLOCKS,
            LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            num_warps=4,
        )
    else:
        tidal_out = tidal_blocks_in.clone()
    return out, tidal_out


@sdpa_varlen_tidal.register_fake
def _sdpa_varlen_tidal_fake(
    query,
    key,
    value,
    seq_info,
    tidal_blocks_in,
    scale,
    tidal_mode,
    kv_format=KV_FORMAT_BF16,
    tree_mask=None,
):
    _check_declared_kv_rows(key, value)
    return (
        torch.empty_like(query),
        tidal_blocks_in.new_empty(tidal_blocks_in.shape, dtype=torch.int32),
    )


# --- XAttention Prefill (pure Triton, zero torch.topk, zero dynamic k) ---
@triton.jit
def _xattn_score_kernel(
    Q_ptr,
    K_ptr,
    Scores_ptr,
    Info_ptr,
    n_k_blks,
    stride_qh,
    stride_qt,
    stride_kc,
    stride_kh,
    sm_scale,
    T_Q,
    G_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_ANTI: tl.constexpr,
    ANTI_STRIDE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    DENSE_THRESHOLD: tl.constexpr,
    SINK_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    sm_scale = sm_scale.to(tl.float32)
    pid_q = tl.program_id(1)
    h_kv = tl.program_id(2)

    q0_start = tl.load(Info_ptr + _INFO_Q_START)
    q0_len = tl.load(Info_ptr + _INFO_Q_LEN)
    col = tl.load(Info_ptr + _INFO_COL)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)

    q_blk_start = pid_q * BLOCK_N
    q_abs_end = (kv_end - q0_len) + tl.minimum(q_blk_start + BLOCK_N, q0_len)
    n_causal = tl.minimum(tl.cdiv(q_abs_end, BLOCK_N), n_k_blks)

    if (
        (q0_start == 0)
        & (q0_len == T_Q)
        & (kv_end > DENSE_THRESHOLD)
        & (n_causal > SINK_BLOCKS + LOCAL_BLOCKS + 4)
    ):
        mid_start = SINK_BLOCKS
        mid_end = n_causal - LOCAL_BLOCKS
        stride_kr, _ = _storage_pitch(Info_ptr, stride_kc, stride_kc)
        if KV_FORMAT == _BF16:
            k_base = K_ptr + col * stride_kc + h_kv * stride_kh
        else:
            k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH

        offs_a = tl.arange(0, N_ANTI)
        q_rows = q_blk_start + offs_a * ANTI_STRIDE
        q_valid = q_rows < q0_len
        offs_d = tl.arange(0, HEAD_DIM)
        row_out_base = (h_kv * tl.num_programs(1) + pid_q) * n_k_blks

        for pid_k in range(mid_start + tl.program_id(0), mid_end, tl.num_programs(0)):
            k_blk_start = pid_k * BLOCK_N
            k_rows = k_blk_start + (BLOCK_N - 1 - offs_a * ANTI_STRIDE)
            k_valid = k_rows < kv_end
            k = _load_kv_tile(k_base, k_rows, k_valid, stride_kr, N_ANTI, HEAD_DIM, KV_FORMAT).to(tl.float32)

            acc_max = tl.full([], -1.0e9, dtype=tl.float32)
            acc_sum = tl.zeros([], dtype=tl.float32)
            for g in range(G_SIZE):
                h_q = h_kv * G_SIZE + g
                q = tl.load(
                    Q_ptr + h_q * stride_qh + q_rows[:, None] * stride_qt + offs_d[None, :],
                    mask=q_valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                dots = tl.sum(q * k, axis=1) * sm_scale
                dots = tl.where(q_valid & k_valid, dots, -1.0e9)
                m_g = tl.max(dots, axis=0)
                new_m = tl.maximum(acc_max, m_g)
                acc_sum = acc_sum * tl.exp(acc_max - new_m) + tl.sum(tl.exp(dots - new_m), axis=0)
                acc_max = new_m

            lse = acc_max + tl.log(tl.maximum(acc_sum, 1.0e-12))
            tl.store(Scores_ptr + row_out_base + pid_k, lse)


@triton.jit
def _xattn_select_histogram_kernel(
    Scores_ptr,
    SelIdx_ptr,
    SelCount_ptr,
    Info_ptr,
    n_k_blks,
    T_Q,
    BLOCK_N: tl.constexpr,
    SINK_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    DENSE_THRESHOLD: tl.constexpr,
):
    pid_q = tl.program_id(0)
    h_kv = tl.program_id(1)
    row_base = (h_kv * tl.num_programs(0) + pid_q) * n_k_blks

    q0_start = tl.load(Info_ptr + _INFO_Q_START)
    q0_len = tl.load(Info_ptr + _INFO_Q_LEN)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    q_blk_start = pid_q * BLOCK_N
    q_abs_end = (kv_end - q0_len) + tl.minimum(q_blk_start + BLOCK_N, q0_len)
    n_causal = tl.minimum(tl.cdiv(q_abs_end, BLOCK_N), n_k_blks)

    # Exact dense fallback when short context or unexpected multi-segment layout.
    if (q0_start != 0) | (q0_len != T_Q) | (kv_end <= DENSE_THRESHOLD) | (n_causal <= SINK_BLOCKS + LOCAL_BLOCKS + 4):
        for bi in range(n_causal):
            tl.store(SelIdx_ptr + row_base + bi, bi)
        tl.store(SelCount_ptr + h_kv * tl.num_programs(0) + pid_q, n_causal)
    else:
        mid_start = SINK_BLOCKS
        mid_end = n_causal - LOCAL_BLOCKS
        n_mid = mid_end - mid_start
        target_keep = tl.maximum(1, n_mid // 4)  # sp = 0.75

        # Pass 1: find [s_min, s_max] over middle blocks.
        s_min = tl.full([], 1.0e9, dtype=tl.float32)
        s_max = tl.full([], -1.0e9, dtype=tl.float32)
        for bi in range(mid_start, mid_end):
            sc = tl.load(Scores_ptr + row_base + bi)
            s_min = tl.minimum(s_min, sc)
            s_max = tl.maximum(s_max, sc)

        # 8-step binary search refinement over [s_min, s_max] -> exact ~25% quantile.
        lo = s_min
        hi = s_max
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            cnt = tl.zeros([], dtype=tl.int32)
            for bi in range(mid_start, mid_end):
                cnt = cnt + (tl.load(Scores_ptr + row_base + bi) >= mid).to(tl.int32)
            lo = tl.where(cnt > target_keep, mid, lo)
            hi = tl.where(cnt > target_keep, hi, mid)

        # Count blocks strictly above hi (guaranteed <= target_keep) to budget exact ties.
        n_above = tl.zeros([], dtype=tl.int32)
        for bi in range(mid_start, mid_end):
            n_above = n_above + (tl.load(Scores_ptr + row_base + bi) > hi).to(tl.int32)
        tie_budget = tl.maximum(target_keep - n_above, 0).to(tl.int32)

        # Pass 2: branchless masked store (sink + selected middle + local).
        out_n = tl.zeros([], dtype=tl.int32)
        for bi in range(0, SINK_BLOCKS):
            tl.store(SelIdx_ptr + row_base + out_n, bi)
            out_n = out_n + 1

        for bi in range(mid_start, mid_end):
            sc = tl.load(Scores_ptr + row_base + bi)
            strict = sc > hi
            tie = (~strict) & (sc >= lo) & (tie_budget > 0)
            take = strict | tie
            tl.store(SelIdx_ptr + row_base + out_n, bi, mask=take)
            out_n = out_n + take.to(tl.int32)
            tie_budget = tie_budget - tie.to(tl.int32)

        for bi in range(mid_end, n_causal):
            tl.store(SelIdx_ptr + row_base + out_n, bi)
            out_n = out_n + 1

        tl.store(SelCount_ptr + h_kv * tl.num_programs(0) + pid_q, out_n)


@triton.jit
def _xattn_attend_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    SelIdx_ptr,
    SelCount_ptr,
    Info_ptr,
    n_k_blks,
    stride_qh,
    stride_qt,
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    T_Q,
    G_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
):
    sm_scale = sm_scale.to(tl.float32)
    pid_q = tl.program_id(0)
    h_q = tl.program_id(1)
    h_kv = h_q // G_SIZE

    n_q_blks = tl.num_programs(0)
    row_base = (h_kv * n_q_blks + pid_q) * n_k_blks
    n_sel = tl.load(SelCount_ptr + h_kv * n_q_blks + pid_q)

    stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    col = tl.load(Info_ptr + _INFO_COL)
    kv_end = tl.load(Info_ptr + _INFO_KV_END)
    q_start = tl.load(Info_ptr + _INFO_Q_START)
    q_len = tl.load(Info_ptr + _INFO_Q_LEN)
    prefix_len = kv_end - q_len

    offs_m = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
    m_valid = (offs_m >= q_start) & (offs_m < q_start + q_len)
    q_abs = prefix_len + (offs_m - q_start)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        Q_ptr + h_q * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )

    if KV_FORMAT == _BF16:
        k_base = K_ptr + col * stride_kc + h_kv * stride_kh
        v_base = V_ptr + col * stride_vc + h_kv * stride_vh
    else:
        k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH
        v_base = V_ptr + col * stride_vc + h_kv * ROW_WIDTH

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    offs_n_loc = tl.arange(0, BLOCK_N)

    for si in range(n_sel):
        blk = tl.load(SelIdx_ptr + row_base + si).to(tl.int32)
        offs_n = blk * BLOCK_N + offs_n_loc
        n_valid = offs_n < kv_end
        k = _load_kv_tile(k_base, offs_n, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        visible = n_valid[None, :] & (offs_n[None, :] <= q_abs[:, None])
        qk = tl.where(visible, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.exp(qk - safe_m[:, None])
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - safe_m), 0.0)
        v = _load_kv_tile(v_base, offs_n, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(
        O_ptr + h_q * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :],
        out.to(O_ptr.dtype.element_ty),
        mask=m_valid[:, None],
    )
'''


def patch_sdpa_varlen_f3(src: str) -> str:
    marker = "# [muse-opt F3] TidalDecode-3L + XAttention Prefill"
    if marker in src:
        return src

    # Inject XAttention prefill dispatch right inside `if by_segment:` in sdpa_varlen.
    anchor = """    if by_segment:
        # Several launches read the query. Inductor copies an input it has
        # not materialized once per launch, so pin it to one buffer.
        query = query.as_strided(query.shape, query.stride(), query.storage_offset())
        # Uncovered rows stay zero.
        out = torch.zeros_like(query)"""

    replacement = """    import os as _os_f3
    _xattn_prefill = (
        _os_f3.environ.get("MUSE_OPT_XATTN_PREFILL") == "1"
        and by_segment
        and not window
        and not ring
        and is_causal
        and not context_window
        and not symmetric_window
        and kv_format != KV_FORMAT_BF16
    )
    if _xattn_prefill:
        query = query.as_strided(query.shape, query.stride(), query.storage_offset())
        out = torch.zeros_like(query)
        n_q_blks = (T + 63) // 64
        n_k_blks = (available + 63) // 64
        scores = torch.empty((Hkv, n_q_blks, n_k_blks), device=query.device, dtype=torch.float32)
        sel_idx = torch.empty((Hkv, n_q_blks, n_k_blks), device=query.device, dtype=torch.int32)
        sel_count = torch.empty((Hkv, n_q_blks), device=query.device, dtype=torch.int32)
        wrap_triton(_xattn_score_kernel)[(64, n_q_blks, Hkv)](
            query, key, scores, seq_info, n_k_blks,
            query.stride(1), query.stride(2),
            key.stride(1), key.stride(2),
            float(scale), T,
            G_SIZE=Hq // Hkv, BLOCK_N=64, N_ANTI=8, ANTI_STRIDE=8,
            HEAD_DIM=D, KV_FORMAT=kv_format, ROW_WIDTH=row_width,
            DENSE_THRESHOLD=_TIDAL_DENSE_THRESHOLD,
            SINK_BLOCKS=_TIDAL_SINK_BLOCKS,
            LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            num_warps=4,
        )
        wrap_triton(_xattn_select_histogram_kernel)[(n_q_blks, Hkv)](
            scores, sel_idx, sel_count, seq_info, n_k_blks, T,
            BLOCK_N=64, SINK_BLOCKS=_TIDAL_SINK_BLOCKS, LOCAL_BLOCKS=_TIDAL_LOCAL_BLOCKS,
            DENSE_THRESHOLD=_TIDAL_DENSE_THRESHOLD,
            num_warps=1,
        )
        wrap_triton(_xattn_attend_kernel)[(n_q_blks, Hq)](
            query, key, value, out, sel_idx, sel_count, seq_info, n_k_blks,
            query.stride(1), query.stride(2),
            key.stride(1), key.stride(2),
            value.stride(1), value.stride(2),
            out.stride(1), out.stride(2),
            float(scale), T,
            G_SIZE=Hq // Hkv, BLOCK_M=64, BLOCK_N=64,
            HEAD_DIM=D, KV_FORMAT=kv_format, ROW_WIDTH=row_width,
            num_warps=4,
            num_stages=2,
        )
        return out
    if by_segment:
        # Several launches read the query. Inductor copies an input it has
        # not materialized once per launch, so pin it to one buffer.
        query = query.as_strided(query.shape, query.stride(), query.storage_offset())
        # Uncovered rows stay zero.
        out = torch.zeros_like(query)"""

    src = _replace_exact(src, anchor, replacement, "sdpa_varlen.xattn_dispatch")
    return src + SDPA_VARLEN_F3_APPENDIX


LOWER_OFFGRAPH_F3_HELPERS = '''

# [muse-opt F3] TidalDecode-3L batched-sequence lowering helpers.
def batched_sequence_tree_tidal_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    seq_cols: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
    rows: int,
    columns: int,
    out_dtype: torch.dtype | None = None,
    kv_dtype: str = "bf16",
    k_norm_eps: float | None = None,
    inv_freq: torch.Tensor | None = None,
    tidal_mode: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    kv_pos = kv_pos.reshape(-1)
    seq_cols = seq_cols[: k.shape[2]]
    if kv_dtype == "nvfp4":
        nvfp4_kv_store(
            k, v, kv_pos, k_storage, v_storage, rows, seq_info[0, 4:], seq_cols, inv_freq, k_norm_eps
        )
    elif kv_dtype == "q4_gs32_zpf16":
        q4_gs32_zpf16_kv_store(
            k, v, kv_pos, k_storage, v_storage, seq_cols, rows, seq_info[0, 4:], k_norm_eps
        )
    else:
        pitch = seq_info[0, 4].to(torch.int64)
        slots = (kv_pos % rows) * pitch + seq_cols
        _write(k_storage, slots, k)
        _write(v_storage, slots, v)
    heads, width = k_storage.shape[2], k_storage.shape[3]
    out, tidal_out = torch.ops.triton.sdpa_varlen_tidal(
        q,
        k_storage.view(rows, columns, heads, width),
        v_storage.view(rows, columns, heads, width),
        seq_info,
        tidal_blocks_in,
        scale,
        tidal_mode,
        kv_format_id(kv_dtype),
        tree_mask,
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out, tidal_out


def batched_sequence_linear_tidal_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pos: torch.Tensor,
    tidal_blocks_in: torch.Tensor,
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    seq_cols: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
    rows: int,
    columns: int,
    out_dtype: torch.dtype | None = None,
    kv_dtype: str = "bf16",
    k_norm_eps: float | None = None,
    inv_freq: torch.Tensor | None = None,
    tidal_mode: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    kv_pos = kv_pos.reshape(-1)
    seq_cols = seq_cols[: k.shape[2]]
    if kv_dtype == "nvfp4":
        nvfp4_kv_store(
            k, v, kv_pos, k_storage, v_storage, rows, seq_info[0, 4:], seq_cols, inv_freq, k_norm_eps
        )
    elif kv_dtype == "q4_gs32_zpf16":
        q4_gs32_zpf16_kv_store(
            k, v, kv_pos, k_storage, v_storage, seq_cols, rows, seq_info[0, 4:], k_norm_eps
        )
    else:
        pitch = seq_info[0, 4].to(torch.int64)
        slots = (kv_pos % rows) * pitch + seq_cols
        _write(k_storage, slots, k)
        _write(v_storage, slots, v)
    heads, width = k_storage.shape[2], k_storage.shape[3]
    out, tidal_out = torch.ops.triton.sdpa_varlen_tidal(
        q,
        k_storage.view(rows, columns, heads, width),
        v_storage.view(rows, columns, heads, width),
        seq_info,
        tidal_blocks_in,
        scale,
        tidal_mode,
        kv_format_id(kv_dtype),
        None,
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out, tidal_out


def _batched_sequence_tree_tidal_step_fn(
    scale, rows, columns, out_dtype, kv_dtype, prologue, tidal_mode
):
    def fn(q, k, v, kv_pos, rope_pos, tree_mask, tidal_blocks_in, k_storage, v_storage, seq_cols, seq_info, *inv_freq):
        k, v, k_norm_eps = _store_operands(prologue, k, v)
        return batched_sequence_tree_tidal_step(
            q, k, v, kv_pos, rope_pos, tree_mask, tidal_blocks_in,
            k_storage, v_storage, seq_cols, seq_info, scale, rows, columns,
            out_dtype, kv_dtype, k_norm_eps, *inv_freq, tidal_mode=tidal_mode,
        )
    return fn


def _batched_sequence_linear_tidal_step_fn(
    scale, rows, columns, out_dtype, kv_dtype, prologue, tidal_mode
):
    def fn(q, k, v, kv_pos, tidal_blocks_in, k_storage, v_storage, seq_cols, seq_info, *inv_freq):
        k, v, k_norm_eps = _store_operands(prologue, k, v)
        return batched_sequence_linear_tidal_step(
            q, k, v, kv_pos, tidal_blocks_in,
            k_storage, v_storage, seq_cols, seq_info, scale, rows, columns,
            out_dtype, kv_dtype, k_norm_eps, *inv_freq, tidal_mode=tidal_mode,
        )
    return fn
'''


def patch_lower_offgraph_kv_f3(src: str) -> str:
    marker = "# [muse-opt F3] TidalDecode-3L batched-sequence lowering helpers."
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """from executorch.backends.cuda.triton.kernels.sdpa_varlen import (  # noqa: F401
    sdpa_varlen,
    sdpa_varlen_tree,
)""",
        """from executorch.backends.cuda.triton.kernels.sdpa_varlen import (  # noqa: F401
    sdpa_varlen,
    sdpa_varlen_tidal,
    sdpa_varlen_tree,
)""",
        "lower_offgraph_kv_f3.import",
    )

    src = _replace_exact(
        src,
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        tree_target = exir_ops.edge.kvcache.update_and_attend_tree.default
        for node in graph.nodes:
            if node.op != "call_function" or node.target not in (target, tree_target):
                continue""",
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        tree_target = exir_ops.edge.kvcache.update_and_attend_tree.default
        tree_tidal_target = exir_ops.edge.kvcache.update_and_attend_tree_tidal.default
        lin_tidal_target = exir_ops.edge.kvcache.update_and_attend_tidal.default
        for node in graph.nodes:
            if node.op != "call_function" or node.target not in (
                target, tree_target, tree_tidal_target, lin_tidal_target
            ):
                continue""",
        "lower_offgraph_kv_f3.check_step_width",
    )

    src = _replace_exact(
        src,
        """    def _ring_mask(self, graph, position, buf_size: int, window: int, before):""",
        """    def _lower_batched_sequence_tidal(
        self, exported_program, node, layer, k_storage, v_storage, out_dtype, is_tree: bool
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
        if is_tree:
            call_args = (
                *_qkv(node, prologue),
                node.args[3],  # kv_pos
                node.args[4],  # rope_pos
                node.args[5],  # tree_mask
                node.args[6],  # tidal_blocks_in
                k_storage,
                v_storage,
                seq_cols,
                seq_info,
                *_rope_args(prologue),
            )
            scale = node.args[8]
            tidal_mode = int(node.args[10])
            fn = _batched_sequence_tree_tidal_step_fn(
                scale, self._layer_capacity(layer), self._columns,
                out_dtype, layer["kv_dtype"], prologue, tidal_mode,
            )
        else:
            call_args = (
                *_qkv(node, prologue),
                node.args[3],  # kv_pos
                node.args[4],  # tidal_blocks_in
                k_storage,
                v_storage,
                seq_cols,
                seq_info,
                *_rope_args(prologue),
            )
            scale = node.args[6]
            tidal_mode = int(node.args[8])
            fn = _batched_sequence_linear_tidal_step_fn(
                scale, self._layer_capacity(layer), self._columns,
                out_dtype, layer["kv_dtype"], prologue, tidal_mode,
            )
        example_args = tuple(n.meta["val"] for n in call_args)
        return fn, call_args, example_args

    def _ring_mask(self, graph, position, buf_size: int, window: int, before):""",
        "lower_offgraph_kv_f3.method",
    )

    src = _replace_exact(
        src,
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
                    )""",
        """        target = exir_ops.edge.kvcache.update_and_attend.default
        tree_target = exir_ops.edge.kvcache.update_and_attend_tree.default
        tree_tidal_target = exir_ops.edge.kvcache.update_and_attend_tree_tidal.default
        lin_tidal_target = exir_ops.edge.kvcache.update_and_attend_tidal.default
        modified = False
        # Every quantized layer traces the same store kernel.
        with triton_mutation_cache.enabled():
            for node in list(graph_module.graph.nodes):
                if node.op != "call_function" or node.target not in (
                    target, tree_target, tree_tidal_target, lin_tidal_target
                ):
                    continue
                is_tree_tidal = node.target == tree_tidal_target
                is_lin_tidal = node.target == lin_tidal_target
                is_tree = node.target == tree_target
                if is_tree_tidal:
                    layer_id = node.args[7]
                    out_dtype = node.args[9]
                elif is_lin_tidal:
                    layer_id = node.args[5]
                    out_dtype = node.args[7]
                elif is_tree:
                    layer_id = node.args[6]
                    out_dtype = node.args[8] if len(node.args) > 8 else node.kwargs.get("out_dtype")
                else:
                    layer_id = node.args[4]
                    out_dtype = node.args[6] if len(node.args) > 6 else node.kwargs.get("out_dtype")
                if not isinstance(layer_id, int):
                    raise ValueError("off-graph layer_id must be a graph constant")
                layer = self._manifest["layers_by_id"].get(layer_id)
                if layer is None:
                    raise ValueError(f"off-graph manifest has no layer {layer_id}")

                self._check_supported(node)
                k_storage, v_storage = self._storage_nodes(
                    exported_program, node, layer
                )
                if is_tree_tidal or is_lin_tidal:
                    if not self._batched_sequence_layout:
                        raise ValueError("tidal update_and_attend requires batched-sequence layout")
                    fn, call_args, example_args = self._lower_batched_sequence_tidal(
                        exported_program, node, layer, k_storage, v_storage, out_dtype, is_tree_tidal
                    )
                elif is_tree:
                    if not self._batched_sequence_layout:
                        raise ValueError("update_and_attend_tree requires batched-sequence layout")
                    fn, call_args, example_args = self._lower_batched_sequence_tree(
                        exported_program, node, layer, k_storage, v_storage, out_dtype
                    )""",
        "lower_offgraph_kv_f3.call",
    )

    src = _replace_exact(
        src,
        """                new_node.meta = node.meta.copy()
                node.replace_all_uses_with(new_node)
                # The signature names the replacement where it named the call
                # (a program output).
                exported_program.graph_signature.replace_all_uses(
                    node.name, new_node.name
                )
                graph_module.graph.erase_node(node)""",
        """                if isinstance(new_node, tuple):
                    import operator as _operator
                    for user in list(node.users):
                        if (
                            user.op == "call_function"
                            and user.target is _operator.getitem
                            and len(user.args) == 2
                            and isinstance(user.args[1], int)
                        ):
                            rep = new_node[user.args[1]]
                            rep.meta = user.meta.copy()
                            user.replace_all_uses_with(rep)
                            exported_program.graph_signature.replace_all_uses(
                                user.name, rep.name
                            )
                            graph_module.graph.erase_node(user)
                        else:
                            raise RuntimeError(
                                f"unexpected user of tuple-returning tidal node: {user}"
                            )
                    graph_module.graph.erase_node(node)
                else:
                    new_node.meta = node.meta.copy()
                    node.replace_all_uses_with(new_node)
                    # The signature names the replacement where it named the call
                    # (a program output).
                    exported_program.graph_signature.replace_all_uses(
                        node.name, new_node.name
                    )
                    graph_module.graph.erase_node(node)""",
        "lower_offgraph_kv_f3.tuple_unwrap",
    )
    return src + LOWER_OFFGRAPH_F3_HELPERS


def patch_muse_cuda_source_transforms_f3(src: str) -> str:
    marker = "# [muse-opt F3] route global decode through TidalDecode-3L"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """    # [muse-opt TREE] route tree verification steps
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
        f"""    {marker}
    # [muse-opt TREE] route tree verification steps
    tree_args = getattr(self, "_tree_step_args", None)
    tidal_state = getattr(self, "_tidal_state", None)
    tidal_mode = getattr(self, "_tidal_mode", 0)
    if tidal_state is not None and tidal_mode in (1, 2):
        blocks_in = tidal_state["blocks"]
        if tree_args is not None:
            kv_pos, tree_mask = tree_args
            y, blocks_out = torch.ops.kvcache.update_and_attend_tree_tidal(
                xq, xk, xv, kv_pos.reshape(-1, 1), input_pos, tree_mask,
                blocks_in, self.layer_idx, self.attn_scale, xq.dtype, tidal_mode,
            )
        else:
            y, blocks_out = torch.ops.kvcache.update_and_attend_tidal(
                xq, xk, xv, input_pos.reshape(-1, 1),
                blocks_in, self.layer_idx, self.attn_scale, xq.dtype, tidal_mode,
            )
        tidal_state["blocks"] = blocks_out
    elif tree_args is not None:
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
        "source_transformations.cuda.tidal_route",
    )


def patch_export_solo_f3(src: str) -> str:
    marker = "# [muse-opt F3] TidalDecode-3L forward hook"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """def tree_step_forward(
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
                del layer.self_attn._tree_step_args""",
        f"""{marker}
_TIDAL_ANCHOR_LAYERS = frozenset((3, 19, 35))
_TIDAL_SPARSE_LAYERS = frozenset((7, 11, 15, 23, 27, 31, 39, 43, 47, 51))


def _tidal_decode_enabled() -> bool:
    import os
    return os.environ.get("MUSE_OPT_TIDAL_DECODE") == "1"


def _attach_tidal_state(model: MuseGlimmerModel, device: torch.device) -> None:
    state = {{"blocks": torch.zeros((2, 128), dtype=torch.int32, device=device)}}
    for i, layer in enumerate(model.layers):
        if i in _TIDAL_ANCHOR_LAYERS:
            layer.self_attn._tidal_state = state
            layer.self_attn._tidal_mode = 1
        elif i in _TIDAL_SPARSE_LAYERS:
            layer.self_attn._tidal_state = state
            layer.self_attn._tidal_mode = 2


def _detach_tidal_state(model: MuseGlimmerModel) -> None:
    for layer in model.layers:
        for attr in ("_tidal_state", "_tidal_mode"):
            if hasattr(layer.self_attn, attr):
                delattr(layer.self_attn, attr)


def tidal_step_forward(
    model: MuseGlimmerModel,
    tokens: torch.Tensor,
    input_pos: torch.Tensor,
    logits_to_keep: torch.Tensor,
) -> torch.Tensor:
    \"\"\"Linear decode forward (M=16/32) with TidalDecode-3L global attention.\"\"\"
    _attach_tidal_state(model, tokens.device)
    try:
        return embeddings_step_forward(
            model, model.embed_text(tokens), input_pos, logits_to_keep
        )
    finally:
        _detach_tidal_state(model)


def tree_step_forward(
    model: MuseGlimmerModel,
    tokens: torch.Tensor,
    rope_pos: torch.Tensor,
    kv_pos: torch.Tensor,
    tree_mask: torch.Tensor,
    logits_to_keep: torch.Tensor,
) -> torch.Tensor:
    \"\"\"Tree verification forward: RoPE uses ``rope_pos``, KV writes use ``kv_pos``.\"\"\"
    use_tidal = _tidal_decode_enabled()
    for layer in model.layers:
        layer.self_attn._tree_step_args = (kv_pos, tree_mask)
    if use_tidal:
        _attach_tidal_state(model, tokens.device)
    try:
        return embeddings_step_forward(
            model, model.embed_text(tokens), rope_pos, logits_to_keep
        )
    finally:
        if use_tidal:
            _detach_tidal_state(model)
        for layer in model.layers:
            if hasattr(layer.self_attn, "_tree_step_args"):
                del layer.self_attn._tree_step_args""",
        "export_solo_f3.helpers",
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
        """            if sequence_layout and _tidal_decode_enabled() and n in (16, 32):
                print(f"Exporting forward_{n} with TidalDecode-3L...")
                with common.BoundMethodForward(model, types.MethodType(tidal_step_forward, model)):
                    programs[f"forward_{n}"] = export(
                        model,
                        (
                            torch.zeros((1, n), dtype=torch.long),
                            torch.arange(n, dtype=torch.long),
                            torch.zeros(n, dtype=torch.long),
                        ),
                        strict=True,
                    )
            else:
                programs[f"forward_{n}"] = export(
                    model,
                    (
                        torch.zeros((1, n), dtype=torch.long),
                        torch.arange(n, dtype=torch.long),
                        torch.zeros(n, dtype=torch.long),
                    ),
                    strict=True,
                )""",
        "export_solo_f3.linear_tidal",
    )
    return src


def patch_export_dflash_f3(src: str) -> str:
    marker = "# [muse-opt F3] widen verifiers to max width 32"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """    # A one-proposal width would specialize its size-1 proposal axis.
    width = Dim("verify_width", min=3, max=block)
    logits = torch.zeros(max_owners, block, vocab_size)
    candidates = torch.zeros(max_owners, block, dtype=torch.long)
    params = torch.zeros(max_owners, block + 3)""",
        f"""    {marker} (unlocks SAM-Decoding prop=31 into forward_32)
    verify_max = max(block, 32)
    width = Dim("verify_width", min=3, max=verify_max)
    logits = torch.zeros(max_owners, verify_max, vocab_size)
    candidates = torch.zeros(max_owners, verify_max, dtype=torch.long)
    params = torch.zeros(max_owners, verify_max + 3)""",
        "export_dflash_f3.widen_verifiers",
    )


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f2_tree = _load_sibling("patch_executorch_export_f2_tree_sm120")
    modified: list[pathlib.Path] = list(f2_tree.apply_all(root))

    for rel, fn in [
        ("extension/llm/cache/update_and_attend.py", patch_update_and_attend_f3),
        ("backends/cuda/triton/kernels/sdpa_varlen.py", patch_sdpa_varlen_f3),
        ("backends/cuda/passes/lower_offgraph_kv.py", patch_lower_offgraph_kv_f3),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", patch_muse_cuda_source_transforms_f3),
        ("examples/models/muse-glimmer/export/export_solo.py", patch_export_solo_f3),
        ("examples/models/muse-glimmer/export/export_dflash.py", patch_export_dflash_f3),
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
    print(f"[patch_executorch_export_f3_frontier_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

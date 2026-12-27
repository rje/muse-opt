#!/usr/bin/env python3
"""Zero-dependency streaming converter from ExecuTorch `.ptd` FlatTensor to `.safetensors`.

Produces clean, self-describing, composable `.safetensors` files with full `__metadata__`:
  - `--mode text`:   `model.safetensors` (~16.24 GiB, target + DFlash2 drafter, zero unused constants)
  - `--mode vision`: `vision.safetensors` (~1.65 GiB, 50-layer ViT + embedded `pos_embed` FP32 tensor)

Usage:
  python3 scripts/convert_ptd_to_safetensors.py --mode text \
    --ptd /mnt/data/muse-opt/models/glimmer15-f7-frontier-sm120-v1/aoti_cuda_blob.ptd \
    --out /mnt/data/muse-opt/models/glimmer15-f7-safetensors/model.safetensors

  python3 scripts/convert_ptd_to_safetensors.py --mode vision \
    --ptd /mnt/data/muse-opt/hf-stage/sm120-vision/aoti_cuda_blob.ptd \
    --pos-embed /mnt/data/muse-opt/hf-stage/sm120-vision/pos_embed.bin \
    --out /mnt/data/muse-opt/models/glimmer15-f7-safetensors/vision.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DTYPE_BYTES = {
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


class FbTable:
    __slots__ = ("buf", "limit", "pos", "vtable", "vtable_len")

    def __init__(self, buf: memoryview, limit: int, pos: int) -> None:
        self.buf = buf
        self.limit = limit
        self.pos = pos
        (voff,) = struct.unpack_from("<i", buf, pos)
        vt = pos - voff
        if vt < 0 or vt + 2 > limit:
            raise ValueError(f"invalid vtable offset {vt}")
        self.vtable = vt
        (self.vtable_len,) = struct.unpack_from("<H", buf, vt)
        if self.vtable_len < 4 or vt + self.vtable_len > limit:
            raise ValueError(f"invalid vtable length {self.vtable_len}")

    def _field_pos(self, slot: int) -> int:
        if slot + 2 > self.vtable_len:
            return 0
        (rel,) = struct.unpack_from("<H", self.buf, self.vtable + slot)
        if rel == 0:
            return 0
        abs_p = self.pos + rel
        return abs_p if abs_p < self.limit else 0

    def get_u32(self, slot: int, default: int = 0) -> int:
        fp = self._field_pos(slot)
        return struct.unpack_from("<I", self.buf, fp)[0] if fp else default

    def get_u64(self, slot: int, default: int = 0) -> int:
        fp = self._field_pos(slot)
        return struct.unpack_from("<Q", self.buf, fp)[0] if fp else default

    def get_string(self, slot: int) -> str:
        fp = self._field_pos(slot)
        if not fp:
            return ""
        (rel,) = struct.unpack_from("<I", self.buf, fp)
        sp = fp + rel
        (slen,) = struct.unpack_from("<I", self.buf, sp)
        return bytes(self.buf[sp + 4 : sp + 4 + slen]).decode("utf-8")

    def get_vec_header(self, slot: int) -> Tuple[int, int]:
        fp = self._field_pos(slot)
        if not fp:
            return (0, 0)
        (rel,) = struct.unpack_from("<I", self.buf, fp)
        vp = fp + rel
        (cnt,) = struct.unpack_from("<I", self.buf, vp)
        return (vp + 4, cnt)


_HEX_RE = re.compile(r"^[0-9a-fA-F]{8,}$")


def canonicalize_fqn(raw_key: str) -> str:
    prefix = "cuda_fqn_weight:cuda:"
    if not raw_key.startswith(prefix):
        return raw_key
    rest = raw_key[len(prefix) :]
    if ":" in rest:
        head, tail = rest.rsplit(":", 1)
        if head and _HEX_RE.match(tail):
            return head
    return rest


def parse_ptd(mm: mmap.mmap) -> Dict[str, Tuple[int, int]]:
    mv = memoryview(mm)
    fsize = len(mm)
    if fsize < 64 or bytes(mv[4:8]) != b"FT01" or bytes(mv[8:12]) != b"FH01":
        raise ValueError("not a valid ExecuTorch FlatTensor (.ptd) file")
    (root_off,) = struct.unpack_from("<I", mv, 0)
    fb_off, fb_sz, seg_base, seg_sz = struct.unpack_from("<QQQQ", mv, 16)
    if seg_base + seg_sz > fsize:
        raise ValueError("segment region extends past EOF")
    fb_limit = min(fsize, fb_off + fb_sz) if fb_off + fb_sz > root_off else fsize
    root = FbTable(mv, fb_limit, root_off)

    seg_vec, seg_cnt = root.get_vec_header(6)
    segments: List[Tuple[int, int]] = []
    for i in range(seg_cnt):
        eslot = seg_vec + i * 4
        (rel,) = struct.unpack_from("<I", mv, eslot)
        seg = FbTable(mv, fb_limit, eslot + rel)
        off = seg.get_u64(4, 0)
        sz = seg.get_u64(6, 0)
        segments.append((seg_base + off, sz))

    nd_vec, nd_cnt = root.get_vec_header(8)
    entries: Dict[str, Tuple[int, int]] = {}
    for i in range(nd_cnt):
        eslot = nd_vec + i * 4
        (rel,) = struct.unpack_from("<I", mv, eslot)
        nd = FbTable(mv, fb_limit, eslot + rel)
        raw_key = nd.get_string(4)
        seg_idx = nd.get_u32(6, 0)
        fqn = canonicalize_fqn(raw_key)
        if fqn not in entries:
            entries[fqn] = segments[seg_idx]
    return entries


def check_tensor_bytes(name: str, dtype: str, shape: List[int], got_bytes: int) -> None:
    elems = 1
    for d in shape:
        elems *= d
    exp = elems * DTYPE_BYTES[dtype]
    if exp != got_bytes:
        raise ValueError(
            f"byte size mismatch for {name}: dtype={dtype} shape={shape} expects {exp} B, got {got_bytes} B"
        )


def write_safetensors(
    out_path: Path,
    metadata: Dict[str, str],
    tensors: List[Tuple[str, str, List[int], object]],
) -> None:
    """Write a spec-compliant safetensors file with 64-byte aligned data section.

    Each item in `tensors` is `(name, dtype, shape, source)` where `source` is either:
      - `("ptd", mm, file_offset, nbytes)`
      - `("file", Path, file_offset, nbytes)`
    """
    # Place large 2D weight tensors first (multiples of 128 B) and tiny norms/scalars last
    # so large packed buffers naturally sit on 64-byte/128-byte aligned offsets.
    def _nbytes(src: object) -> int:
        return int(src[3])  # type: ignore[index]

    ordered = sorted(tensors, key=lambda item: (0 if _nbytes(item[3]) >= 65536 else 1, item[0]))

    header: Dict[str, object] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    cur_off = 0
    for name, dtype, shape, src in ordered:
        nbytes = _nbytes(src)
        check_tensor_bytes(name, dtype, shape, nbytes)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cur_off, cur_off + nbytes],
        }
        cur_off += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    # Pad header with trailing ASCII spaces so (8 + len(hdr_bytes)) is a multiple of 64.
    pad = (-(8 + len(hdr_bytes))) % 64
    if pad:
        hdr_bytes += b" " * pad
    assert (8 + len(hdr_bytes)) % 64 == 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    chunk_sz = 16 * 1024 * 1024
    written = 0
    t0 = time.time()
    with open(tmp_path, "wb") as out:
        out.write(struct.pack("<Q", len(hdr_bytes)))
        out.write(hdr_bytes)
        for name, _dtype, _shape, src in ordered:
            kind = src[0]  # type: ignore[index]
            if kind == "ptd":
                _, mm, foff, nbytes = src  # type: ignore[misc]
                end = foff + nbytes
                pos = foff
                while pos < end:
                    step = min(chunk_sz, end - pos)
                    out.write(mm[pos : pos + step])
                    pos += step
            elif kind == "file":
                _, fpath, foff, nbytes = src  # type: ignore[misc]
                with open(fpath, "rb") as sf:
                    sf.seek(foff)
                    rem = nbytes
                    while rem > 0:
                        step = min(chunk_sz, rem)
                        buf = sf.read(step)
                        if len(buf) != step:
                            raise IOError(f"short read from {fpath}")
                        out.write(buf)
                        rem -= step
            else:
                raise ValueError(f"unknown source kind: {kind}")
            written += nbytes
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp_path, out_path)
    dt = time.time() - t0
    print(
        f"[convert] wrote {out_path} ({len(ordered)} tensors, "
        f"{written / (1024**3):.2f} GiB payload, hdr={len(hdr_bytes)} B) in {dt:.1f}s",
        flush=True,
    )


def build_text_spec(
    ptd_entries: Dict[str, Tuple[int, int]],
    mm: mmap.mmap,
) -> Tuple[Dict[str, str], List[Tuple[str, str, List[int], object]]]:
    V = 202048
    VP = 202112
    D = 6656
    F = 19968
    QDIM = 4096
    KVDIM = 256
    QKV = QDIM + 2 * KVDIM + QDIM  # 8704
    HD = 128
    NL = 52

    DL = 5
    DQDIM = 4096
    DKVDIM = 1024
    DCONV_OUT = 1664
    DSR = 256

    def req(key: str) -> Tuple[int, int]:
        if key not in ptd_entries:
            raise KeyError(f"missing required tensor in .ptd: {key}")
        return ptd_entries[key]

    def read_f32(key: str) -> Optional[float]:
        if key not in ptd_entries:
            return None
        off, sz = ptd_entries[key]
        if sz != 4:
            return None
        return float(struct.unpack_from("<f", mm, off)[0])

    tensors: List[Tuple[str, str, List[int], object]] = []

    def add_ptd(src_key: str, dst_name: str, dtype: str, shape: List[int]) -> None:
        off, sz = req(src_key)
        check_tensor_bytes(dst_name, dtype, shape, sz)
        tensors.append((dst_name, dtype, shape, ("ptd", mm, off, sz)))

    # Embeddings (preserve exact original3 float as inv_scale so engine 1.0f/raw is bit-exact).
    add_ptd("embed_tokens.parametrizations.weight.original0", "embed_tokens.qdata", "U8", [V, D // 2])
    add_ptd("embed_tokens.parametrizations.weight.original1", "embed_tokens.scale", "F8_E4M3", [V, D // 16])
    add_ptd("embed_tokens.parametrizations.weight.original3", "embed_tokens.inv_scale", "F32", [1])

    add_ptd("output_norm.weight", "output_norm.weight", "F32", [D])

    # Pre-packed Marlin lm_head.
    add_ptd("lm_head.b_pack", "lm_head.b_pack", "U8", [VP, D // 2])
    add_ptd("lm_head.s_pack", "lm_head.s_pack", "F8_E4M3", [VP, D // 16])
    add_ptd("lm_head.w_pts", "lm_head.w_pts", "F32", [1])

    # Target layers (52 layers; global NoPE on 3, 7, ..., 51).
    for i in range(NL):
        p = f"layers.{i}"
        is_global = ((NL - i - 1) % 4) == 0
        add_ptd(f"{p}.self_attn.qkv_proj_norm.weight", f"{p}.self_attn.qkv_proj_norm.weight", "F32", [D])
        add_ptd(f"{p}.post_attn_norm.weight", f"{p}.post_attn_norm.weight", "F32", [D])
        add_ptd(f"{p}.mlp.norm.weight", f"{p}.mlp.norm.weight", "F32", [D])
        add_ptd(f"{p}.post_ffn_norm.weight", f"{p}.post_ffn_norm.weight", "F32", [D])
        if not is_global:
            add_ptd(f"{p}.self_attn.inv_freq", f"{p}.self_attn.inv_freq", "F32", [HD // 2])

        add_ptd(f"{p}.self_attn.qkv_proj.b_pack", f"{p}.self_attn.qkv_proj.b_pack", "U8", [QKV, D // 2])
        add_ptd(f"{p}.self_attn.qkv_proj.s_pack", f"{p}.self_attn.qkv_proj.s_pack", "F8_E4M3", [QKV, D // 16])
        add_ptd(f"{p}.self_attn.qkv_proj.w_pts", f"{p}.self_attn.qkv_proj.w_pts", "F32", [1])

        add_ptd(f"{p}.self_attn.o_proj.b_pack", f"{p}.self_attn.o_proj.b_pack", "U8", [D, QDIM // 2])
        add_ptd(f"{p}.self_attn.o_proj.s_pack", f"{p}.self_attn.o_proj.s_pack", "F8_E4M3", [D, QDIM // 16])
        add_ptd(f"{p}.self_attn.o_proj.w_pts", f"{p}.self_attn.o_proj.w_pts", "F32", [1])

        add_ptd(f"{p}.mlp.gate_up_proj.b_pack", f"{p}.mlp.gate_up_proj.b_pack", "U8", [2 * F, D // 2])
        add_ptd(f"{p}.mlp.gate_up_proj.s_pack", f"{p}.mlp.gate_up_proj.s_pack", "F8_E4M3", [2 * F, D // 16])
        add_ptd(f"{p}.mlp.gate_up_proj.w_pts", f"{p}.mlp.gate_up_proj.w_pts", "F32", [1])
        add_ptd(f"{p}.mlp.gate_up_proj.a_gs", f"{p}.mlp.gate_up_proj.a_gs", "F32", [1])

        add_ptd(f"{p}.mlp.down_proj.b_pack", f"{p}.mlp.down_proj.b_pack", "U8", [D, F // 2])
        add_ptd(f"{p}.mlp.down_proj.s_pack", f"{p}.mlp.down_proj.s_pack", "F8_E4M3", [D, F // 16])
        add_ptd(f"{p}.mlp.down_proj.w_pts", f"{p}.mlp.down_proj.w_pts", "F32", [1])
        add_ptd(f"{p}.mlp.down_proj.a_gs", f"{p}.mlp.down_proj.a_gs", "F32", [1])

    # DFlash2 drafter.
    add_ptd("draft.fc.parametrizations.weight.original0", "draft.fc.qdata", "U8", [D, (5 * D) // 2])
    add_ptd("draft.fc.parametrizations.weight.original1", "draft.fc.scale", "F8_E4M3", [D, (5 * D) // 16])
    add_ptd("draft.fc.parametrizations.weight.original2", "draft.fc.w_pts", "F32", [1])
    add_ptd("draft.hidden_norm.weight", "draft.hidden_norm.weight", "BF16", [D])
    add_ptd("draft.norm.weight", "draft.norm.weight", "BF16", [D])
    add_ptd(
        "draft.candidate_selector.predecessor_codebook.weight",
        "draft.candidate_selector.predecessor_codebook.weight",
        "BF16",
        [V, DSR],
    )
    add_ptd(
        "draft.candidate_selector.successor_codebook.weight",
        "draft.candidate_selector.successor_codebook.weight",
        "BF16",
        [V, DSR],
    )
    add_ptd(
        "draft.candidate_selector.hidden_projection.weight",
        "draft.candidate_selector.hidden_projection.weight",
        "BF16",
        [DSR, D],
    )

    for i in range(DL):
        p = f"draft.layers.{i}"
        add_ptd(f"{p}.input_layernorm.weight", f"{p}.input_layernorm.weight", "BF16", [D])
        add_ptd(f"{p}.post_attention_layernorm.weight", f"{p}.post_attention_layernorm.weight", "BF16", [D])
        add_ptd(f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.q_norm.weight", "BF16", [HD])
        add_ptd(f"{p}.self_attn.k_norm.weight", f"{p}.self_attn.k_norm.weight", "BF16", [HD])
        add_ptd(f"{p}.self_attn.inv_freq", f"{p}.self_attn.inv_freq", "F32", [HD // 2])

        add_ptd(f"{p}.attention_conv.base_kernel", f"{p}.attention_conv.base_kernel", "BF16", [4, D])
        add_ptd(f"{p}.attention_conv.kernel_projection.q", f"{p}.attention_conv.kernel_projection.q", "I8", [DCONV_OUT, D])
        add_ptd(f"{p}.attention_conv.kernel_projection.scale", f"{p}.attention_conv.kernel_projection.scale", "BF16", [DCONV_OUT])

        add_ptd(f"{p}.mlp_conv.base_kernel", f"{p}.mlp_conv.base_kernel", "BF16", [4, D])
        add_ptd(f"{p}.mlp_conv.kernel_projection.q", f"{p}.mlp_conv.kernel_projection.q", "I8", [DCONV_OUT, D])
        add_ptd(f"{p}.mlp_conv.kernel_projection.scale", f"{p}.mlp_conv.kernel_projection.scale", "BF16", [DCONV_OUT])

        add_ptd(f"{p}.self_attn.q_proj.parametrizations.weight.original0", f"{p}.self_attn.q_proj.qdata", "U8", [DQDIM, D // 2])
        add_ptd(f"{p}.self_attn.q_proj.parametrizations.weight.original1", f"{p}.self_attn.q_proj.scale", "F8_E4M3", [DQDIM, D // 16])
        add_ptd(f"{p}.self_attn.q_proj.parametrizations.weight.original2", f"{p}.self_attn.q_proj.w_pts", "F32", [1])

        add_ptd(f"{p}.self_attn.k_proj.parametrizations.weight.original0", f"{p}.self_attn.k_proj.qdata", "U8", [DKVDIM, D // 2])
        add_ptd(f"{p}.self_attn.k_proj.parametrizations.weight.original1", f"{p}.self_attn.k_proj.scale", "F8_E4M3", [DKVDIM, D // 16])
        add_ptd(f"{p}.self_attn.k_proj.parametrizations.weight.original2", f"{p}.self_attn.k_proj.w_pts", "F32", [1])

        add_ptd(f"{p}.self_attn.v_proj.parametrizations.weight.original0", f"{p}.self_attn.v_proj.qdata", "U8", [DKVDIM, D // 2])
        add_ptd(f"{p}.self_attn.v_proj.parametrizations.weight.original1", f"{p}.self_attn.v_proj.scale", "F8_E4M3", [DKVDIM, D // 16])
        add_ptd(f"{p}.self_attn.v_proj.parametrizations.weight.original2", f"{p}.self_attn.v_proj.w_pts", "F32", [1])

        add_ptd(f"{p}.self_attn.o_proj.parametrizations.weight.original0", f"{p}.self_attn.o_proj.qdata", "U8", [D, DQDIM // 2])
        add_ptd(f"{p}.self_attn.o_proj.parametrizations.weight.original1", f"{p}.self_attn.o_proj.scale", "F8_E4M3", [D, DQDIM // 16])
        add_ptd(f"{p}.self_attn.o_proj.parametrizations.weight.original2", f"{p}.self_attn.o_proj.w_pts", "F32", [1])

        add_ptd(f"{p}.mlp.gate_up_q", f"{p}.mlp.gate_up.qdata", "U8", [2 * F, D // 2])
        add_ptd(f"{p}.mlp.gate_up_s", f"{p}.mlp.gate_up.scale", "F8_E4M3", [2 * F, D // 16])
        add_ptd(f"{p}.mlp.pts_g", f"{p}.mlp.gate_up.w_pts", "F32", [1])

        add_ptd(f"{p}.mlp.down_proj.parametrizations.weight.original0", f"{p}.mlp.down_proj.qdata", "U8", [D, F // 2])
        add_ptd(f"{p}.mlp.down_proj.parametrizations.weight.original1", f"{p}.mlp.down_proj.scale", "F8_E4M3", [D, F // 16])
        add_ptd(f"{p}.mlp.down_proj.parametrizations.weight.original2", f"{p}.mlp.down_proj.w_pts", "F32", [1])

    metadata = {
        "format": "glimmer-safetensors-v1",
        "model_name": "Muse-Glimmer-1.5-30B",
        "weight_layout": "marlin_sm120_f7",
        "num_layers": str(NL),
        "hidden_size": str(D),
        "ffn_dim": str(F),
        "num_heads": "32",
        "num_kv_heads": "2",
        "head_dim": str(HD),
        "vocab_size": str(V),
        "vocab_padded": str(VP),
        "sliding_window": "2048",
        "global_layer_period": "4",
        "norm_eps": "1e-5",
        "post_norm_eps": "1e-8",
        "rope_theta": "500000.0",
        "eos_token_id": "200001",
        "eot_token_id": "200008",
        "image_start_token_id": "200080",
        "image_end_token_id": "200081",
        "patch_token_id": "200092",
        "qkv_marlin_mode": "w4a8",
        "o_marlin_mode": "w4a16",
        "mlp_marlin_mode": "w4a4",
        "lm_head_marlin_mode": "w4a8",
        "draft_down_marlin_mode": "w4a16",
        "draft_layers": str(DL),
        "draft_hidden_size": str(D),
        "draft_ffn_dim": str(F),
        "draft_heads": "32",
        "draft_kv_heads": "8",
        "draft_head_dim": str(HD),
        "draft_window": "2048",
        "draft_mask_token_id": "201818",
        "draft_selector_rank": str(DSR),
        "draft_norm_eps": "1e-5",
        "draft_tap_layers": "2,14,26,38,50",
    }
    om = read_f32("output_multiplier")
    sc = read_f32("logit_softcap")
    if om is not None:
        metadata["output_multiplier"] = f"{om:.10g}"
    if sc is not None:
        metadata["logit_softcap"] = f"{sc:.10g}"
    return metadata, tensors


def build_vision_spec(
    ptd_entries: Dict[str, Tuple[int, int]],
    mm: mmap.mmap,
    pos_embed_path: Path,
) -> Tuple[Dict[str, str], List[Tuple[str, str, List[int], object]]]:
    NL = 50
    D = 1536
    MLP = 8960
    AD = 4096
    ENC_OUT = 6144
    TD = 6656
    PDIM = 2 * 3 * 14 * 14  # 1176
    GH, GW = 32, 32

    def q4_1_bytes(n: int, k: int) -> int:
        return (n * k // 32) * 20

    def q8_0_bytes(n: int, k: int) -> int:
        return (n * k // 32) * 34

    tensors: List[Tuple[str, str, List[int], object]] = []

    def add_ptd(src_key: str, dst_name: str, dtype: str, shape: List[int]) -> None:
        if src_key not in ptd_entries:
            raise KeyError(f"missing required vision tensor in .ptd: {src_key}")
        off, sz = ptd_entries[src_key]
        check_tensor_bytes(dst_name, dtype, shape, sz)
        tensors.append((dst_name, dtype, shape, ("ptd", mm, off, sz)))

    add_ptd("conv1_linear.weight", "conv1_linear.weight", "BF16", [D, PDIM])
    add_ptd("ln_pre.weight", "ln_pre.weight", "BF16", [D])
    add_ptd("ln_pre.bias", "ln_pre.bias", "BF16", [D])
    add_ptd("ln_post.weight", "ln_post.weight", "BF16", [D])
    add_ptd("ln_post.bias", "ln_post.bias", "BF16", [D])
    add_ptd("adapter_fc.weight", "adapter_fc.weight", "BF16", [AD, ENC_OUT])
    add_ptd("adapter_proj.weight", "adapter_proj.weight", "BF16", [AD, AD])
    add_ptd("vision_proj.weight", "vision_proj.weight", "BF16", [TD, AD])

    pos_sz = pos_embed_path.stat().st_size
    check_tensor_bytes("pos_embed", "F32", [GH, GW, D], pos_sz)
    tensors.append(("pos_embed", "F32", [GH, GW, D], ("file", pos_embed_path, 0, pos_sz)))

    for i in range(NL):
        p = f"blocks.{i}"
        add_ptd(f"{p}.ln_1.weight", f"{p}.ln_1.weight", "BF16", [D])
        add_ptd(f"{p}.ln_1.bias", f"{p}.ln_1.bias", "BF16", [D])
        add_ptd(f"{p}.attn.q_proj.parametrizations.weight.original0", f"{p}.attn.q_proj.q4_1", "U8", [q4_1_bytes(D, D)])
        add_ptd(f"{p}.attn.q_proj.bias", f"{p}.attn.q_proj.bias", "BF16", [D])
        add_ptd(f"{p}.attn.k_proj.parametrizations.weight.original0", f"{p}.attn.k_proj.q4_1", "U8", [q4_1_bytes(D, D)])
        add_ptd(f"{p}.attn.k_proj.bias", f"{p}.attn.k_proj.bias", "BF16", [D])
        add_ptd(f"{p}.attn.v_proj.parametrizations.weight.original0", f"{p}.attn.v_proj.q8_0", "U8", [q8_0_bytes(D, D)])
        add_ptd(f"{p}.attn.v_proj.bias", f"{p}.attn.v_proj.bias", "BF16", [D])
        add_ptd(f"{p}.attn.o_proj.parametrizations.weight.original0", f"{p}.attn.o_proj.q4_1", "U8", [q4_1_bytes(D, D)])
        add_ptd(f"{p}.attn.o_proj.bias", f"{p}.attn.o_proj.bias", "BF16", [D])
        add_ptd(f"{p}.ln_2.weight", f"{p}.ln_2.weight", "BF16", [D])
        add_ptd(f"{p}.ln_2.bias", f"{p}.ln_2.bias", "BF16", [D])
        add_ptd(f"{p}.mlp.c_fc.parametrizations.weight.original0", f"{p}.mlp.c_fc.q4_1", "U8", [q4_1_bytes(MLP, D)])
        add_ptd(f"{p}.mlp.c_fc.bias", f"{p}.mlp.c_fc.bias", "BF16", [MLP])
        add_ptd(f"{p}.mlp.c_proj.parametrizations.weight.original0", f"{p}.mlp.c_proj.q8_0", "U8", [q8_0_bytes(D, MLP)])
        add_ptd(f"{p}.mlp.c_proj.bias", f"{p}.mlp.c_proj.bias", "BF16", [D])

    metadata = {
        "format": "glimmer-vision-safetensors-v1",
        "model_name": "Muse-Glimmer-1.5-Vision",
        "vision_num_layers": str(NL),
        "vision_hidden_size": str(D),
        "vision_num_heads": "16",
        "vision_mlp_hidden": str(MLP),
        "vision_adapter_dim": str(AD),
        "vision_text_dim": str(TD),
        "vision_patch_size": "14",
        "vision_patch_temporal": "2",
        "vision_downsample": "2",
        "vision_sparse_factor": "4",
        "vision_pos_grid_h": str(GH),
        "vision_pos_grid_w": str(GW),
        "vision_eps": "1e-5",
        "vision_rope_theta": "10000.0",
        "pos_emb_ij": "true",
    }
    return metadata, tensors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["text", "vision"], required=True)
    ap.add_argument("--ptd", type=Path, required=True)
    ap.add_argument("--pos-embed", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "vision" and args.pos_embed is None:
        ap.error("--pos-embed is required for --mode vision")

    with open(args.ptd, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            entries = parse_ptd(mm)
            print(f"[convert] parsed {len(entries)} entries from {args.ptd}", flush=True)
            if args.mode == "text":
                meta, tensors = build_text_spec(entries, mm)
            else:
                assert args.pos_embed is not None
                meta, tensors = build_vision_spec(entries, mm, args.pos_embed)
            meta["source_ptd_name"] = args.ptd.name
            write_safetensors(args.out, meta, tensors)
        finally:
            mm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

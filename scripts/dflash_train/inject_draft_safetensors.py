"""Streaming safetensors draft-weight injector for glimmer-safetensors-v1.

Replaces all 153 `draft.*` tensors in a base `model.safetensors` while preserving
all target weights and `__metadata__` byte-for-byte via streaming copy.
Supports `--roundtrip-test` to verify quantize/dequantize fidelity against the base model.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from model_dflash2 import D, DFlash2DraftModel, F_DIM, NUM_LAYERS
from nvfp4_utils import quantize_conv_i8, quantize_nvfp4

TORCH_TO_ST_DTYPE = {
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    tc = t.detach().contiguous().cpu()
    if tc.dtype == torch.float8_e4m3fn:
        return tc.view(torch.uint8).numpy().tobytes()
    if tc.dtype == torch.bfloat16:
        return tc.view(torch.uint16).numpy().tobytes()
    return tc.numpy().tobytes()


def build_draft_replacement_tensors(
    sd: Dict[str, torch.Tensor],
    device: torch.device,
    base_wpts: Dict[str, float] | None = None,
) -> Dict[str, Tuple[str, List[int], bytes]]:
    """Quantize/pack merged BF16 draft state dict into exact glimmer-safetensors-v1 tensors."""
    out: Dict[str, Tuple[str, List[int], bytes]] = {}

    def put(name: str, t: torch.Tensor) -> None:
        dt = TORCH_TO_ST_DTYPE[t.dtype]
        out[name] = (dt, list(t.shape), tensor_to_bytes(t))

    def choose_wpts(prefix: str, tensors: List[torch.Tensor]) -> float:
        gmax = max(float(t.float().abs().amax().item()) for t in tensors)
        needed = gmax / (6.0 * 448.0) if gmax > 0.0 else 1.0
        # Reuse base w_pts whenever it fits without saturating UE4M3=448 (preserves exact scale grid).
        if base_wpts is not None and f"{prefix}.w_pts" in base_wpts:
            bw = base_wpts[f"{prefix}.w_pts"]
            if bw >= needed * (1.0 - 1e-6):
                return bw
        return needed

    def put_nvfp4(prefix: str, w: torch.Tensor, w_pts_override: float | None = None) -> None:
        qd, sc, wp = quantize_nvfp4(w.to(device=device), w_pts_override=w_pts_override)
        put(f"{prefix}.qdata", qd)
        put(f"{prefix}.scale", sc)
        put(f"{prefix}.w_pts", wp)

    put_nvfp4("draft.fc", sd["fc.weight"], w_pts_override=choose_wpts("draft.fc", [sd["fc.weight"]]))
    put("draft.hidden_norm.weight", sd["hidden_norm.weight"].to(torch.bfloat16))
    put("draft.norm.weight", sd["norm.weight"].to(torch.bfloat16))
    put("draft.candidate_selector.hidden_projection.weight", sd["candidate_selector.hidden_projection.weight"].to(torch.bfloat16))
    put("draft.candidate_selector.predecessor_codebook.weight", sd["candidate_selector.predecessor_codebook"].to(torch.bfloat16))
    put("draft.candidate_selector.successor_codebook.weight", sd["candidate_selector.successor_codebook"].to(torch.bfloat16))

    for i in range(NUM_LAYERS):
        sp = f"layers.{i}"
        dp = f"draft.layers.{i}"
        put(f"{dp}.input_layernorm.weight", sd[f"{sp}.input_layernorm.weight"].to(torch.bfloat16))
        put(f"{dp}.post_attention_layernorm.weight", sd[f"{sp}.post_attention_layernorm.weight"].to(torch.bfloat16))
        put(f"{dp}.self_attn.q_norm.weight", sd[f"{sp}.self_attn.q_norm.weight"].to(torch.bfloat16))
        put(f"{dp}.self_attn.k_norm.weight", sd[f"{sp}.self_attn.k_norm.weight"].to(torch.bfloat16))
        put(f"{dp}.self_attn.inv_freq", sd[f"{sp}.self_attn.inv_freq"].to(torch.float32))

        put(f"{dp}.attention_conv.base_kernel", sd[f"{sp}.attention_conv.base_kernel"].view(4, D).to(torch.bfloat16))
        aq, asc = quantize_conv_i8(sd[f"{sp}.attention_conv.kernel_projection.weight"].cpu())
        put(f"{dp}.attention_conv.kernel_projection.q", aq)
        put(f"{dp}.attention_conv.kernel_projection.scale", asc)

        put(f"{dp}.mlp_conv.base_kernel", sd[f"{sp}.mlp_conv.base_kernel"].view(4, D).to(torch.bfloat16))
        mq, msc = quantize_conv_i8(sd[f"{sp}.mlp_conv.kernel_projection.weight"].cpu())
        put(f"{dp}.mlp_conv.kernel_projection.q", mq)
        put(f"{dp}.mlp_conv.kernel_projection.scale", msc)

        # Share w_pts across (q_proj, k_proj, v_proj) matching Meta's ModelOpt NVFP4 export.
        q_w = sd[f"{sp}.self_attn.q_proj.weight"]
        k_w = sd[f"{sp}.self_attn.k_proj.weight"]
        v_w = sd[f"{sp}.self_attn.v_proj.weight"]
        qkv_wp = choose_wpts(f"{dp}.self_attn.q_proj", [q_w, k_w, v_w])
        put_nvfp4(f"{dp}.self_attn.q_proj", q_w, w_pts_override=qkv_wp)
        put_nvfp4(f"{dp}.self_attn.k_proj", k_w, w_pts_override=qkv_wp)
        put_nvfp4(f"{dp}.self_attn.v_proj", v_w, w_pts_override=qkv_wp)
        o_w = sd[f"{sp}.self_attn.o_proj.weight"]
        put_nvfp4(f"{dp}.self_attn.o_proj", o_w, w_pts_override=choose_wpts(f"{dp}.self_attn.o_proj", [o_w]))

        gu = torch.cat([sd[f"{sp}.mlp.gate_proj.weight"], sd[f"{sp}.mlp.up_proj.weight"]], dim=0)
        assert gu.shape == (2 * F_DIM, D)
        put_nvfp4(f"{dp}.mlp.gate_up", gu, w_pts_override=choose_wpts(f"{dp}.mlp.gate_up", [gu]))
        dn_w = sd[f"{sp}.mlp.down_proj.weight"]
        put_nvfp4(f"{dp}.mlp.down_proj", dn_w, w_pts_override=choose_wpts(f"{dp}.mlp.down_proj", [dn_w]))

    return out


def inject_draft(base_path: Path, replacements: Dict[str, Tuple[str, List[int], bytes]], out_path: Path) -> None:
    t0 = time.time()
    with open(base_path, "rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        base_hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len

        meta = base_hdr.pop("__metadata__", {})
        base_keys = set(base_hdr.keys())
        rep_keys = set(replacements.keys())
        missing = [k for k in base_keys if k.startswith("draft.") and k not in rep_keys]
        extra = [k for k in rep_keys if k not in base_keys]
        if missing or extra:
            raise ValueError(f"draft key mismatch: missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})")

        # Validate exact dtype & shape match against base model.
        for k, (dt, sh, buf) in replacements.items():
            bi = base_hdr[k]
            assert bi["dtype"] == dt, f"{k}: dtype {dt} != base {bi['dtype']}"
            assert bi["shape"] == sh, f"{k}: shape {sh} != base {bi['shape']}"
            exp_len = bi["data_offsets"][1] - bi["data_offsets"][0]
            assert len(buf) == exp_len, f"{k}: bytes {len(buf)} != base {exp_len}"

        ordered_names = sorted(
            base_hdr.keys(),
            key=lambda k: (
                0 if (base_hdr[k]["data_offsets"][1] - base_hdr[k]["data_offsets"][0]) >= 65536 else 1,
                k,
            ),
        )
        new_hdr: Dict[str, object] = {"__metadata__": meta}
        cur = 0
        for name in ordered_names:
            bi = base_hdr[name]
            nb = bi["data_offsets"][1] - bi["data_offsets"][0]
            new_hdr[name] = {
                "dtype": bi["dtype"],
                "shape": bi["shape"],
                "data_offsets": [cur, cur + nb],
            }
            cur += nb

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        pad = (-(8 + len(hdr_bytes))) % 64
        if pad:
            hdr_bytes += b" " * pad

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        chunk_sz = 16 * 1024 * 1024
        with open(tmp_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            for name in ordered_names:
                if name in replacements:
                    fout.write(replacements[name][2])
                else:
                    s, e = base_hdr[name]["data_offsets"]
                    fin.seek(data_start + s)
                    rem = e - s
                    while rem > 0:
                        step = min(chunk_sz, rem)
                        b = fin.read(step)
                        if len(b) != step:
                            raise IOError(f"short read on {name}")
                        fout.write(b)
                        rem -= step
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, out_path)
    print(
        f"[inject] wrote {out_path} ({len(ordered_names)} tensors, replaced {len(replacements)} draft tensors, "
        f"{cur / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s",
        flush=True,
    )


def save_packed_draft_safetensors(
    sd: Dict[str, torch.Tensor], out_path: Path, device: torch.device, base_wpts: Dict[str, float] | None = None
) -> None:
    """Write standalone safetensors containing ONLY the 153 packed draft.* tensors (~1.85 GB)."""
    reps = build_draft_replacement_tensors(sd, device, base_wpts=base_wpts)
    ordered = sorted(reps.keys())
    hdr: Dict[str, object] = {"__metadata__": {"format": "glimmer-draft-packed-v1"}}
    cur = 0
    for name in ordered:
        dt, sh, buf = reps[name]
        hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [cur, cur + len(buf)]}
        cur += len(buf)
    hdr_bytes = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    pad = (-(8 + len(hdr_bytes))) % 64
    if pad:
        hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    with open(tmp_path, "wb") as fout:
        fout.write(struct.pack("<Q", len(hdr_bytes)))
        fout.write(hdr_bytes)
        for name in ordered:
            fout.write(reps[name][2])
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp_path, out_path)
    print(f"[pack] wrote {out_path} ({len(ordered)} tensors, {cur / (1024**3):.2f} GiB)", flush=True)


def load_packed_draft_safetensors(packed_path: Path) -> Dict[str, Tuple[str, List[int], bytes]]:
    """Read raw tensor entries (dtype, shape, bytes) from a standalone packed draft safetensors."""
    out: Dict[str, Tuple[str, List[int], bytes]] = {}
    with open(packed_path, "rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        hdr.pop("__metadata__", None)
        for name, info in hdr.items():
            s, e = info["data_offsets"]
            fin.seek(data_start + s)
            buf = fin.read(e - s)
            if len(buf) != (e - s):
                raise IOError(f"short read on {name} from {packed_path}")
            out[name] = (info["dtype"], info["shape"], buf)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--draft-ckpt", type=Path, default=None)
    ap.add_argument("--draft-packed", type=Path, default=None, help="Standalone packed draft safetensors from train_dflash2_pilot.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--roundtrip-test", action="store_true")
    ap.add_argument("--extract-draft-only", action="store_true", help="Copy raw draft.* tensors out of --base-model into --out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.extract_draft_only:
        with open(args.base_model, "rb") as fin:
            hdr_len = struct.unpack("<Q", fin.read(8))[0]
            base_hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
            data_start = 8 + hdr_len
            base_hdr.pop("__metadata__", None)
            draft_keys = sorted(k for k in base_hdr.keys() if k.startswith("draft."))
            out_hdr: Dict[str, object] = {"__metadata__": {"format": "glimmer-draft-packed-v1"}}
            cur = 0
            for k in draft_keys:
                info = base_hdr[k]
                sz = info["data_offsets"][1] - info["data_offsets"][0]
                out_hdr[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur, cur + sz]}
                cur += sz
            hdr_bytes = json.dumps(out_hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
            pad = (-(8 + len(hdr_bytes))) % 64
            if pad:
                hdr_bytes += b" " * pad
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = args.out.with_suffix(args.out.suffix + ".part")
            with open(tmp_path, "wb") as fout:
                fout.write(struct.pack("<Q", len(hdr_bytes)))
                fout.write(hdr_bytes)
                for k in draft_keys:
                    s, e = base_hdr[k]["data_offsets"]
                    fin.seek(data_start + s)
                    fout.write(fin.read(e - s))
                fout.flush()
                os.fsync(fout.fileno())
            os.replace(tmp_path, args.out)
        print(f"[extract] wrote {args.out} ({len(draft_keys)} draft.* tensors, {cur / (1024**3):.2f} GiB)", flush=True)
        return

    if args.draft_packed is not None:
        print(f"[inject] loading packed draft tensors from {args.draft_packed}", flush=True)
        reps = load_packed_draft_safetensors(args.draft_packed)
        inject_draft(args.base_model, reps, args.out)
        return

    dev = torch.device(args.device)
    if args.roundtrip_test:
        print(f"[inject] roundtrip-test: dequantizing draft.* from {args.base_model}")
        m = DFlash2DraftModel.load_from_glimmer_safetensors(args.base_model, device="cpu")
        sd = m.export_merged_state_dict()
        del m
    else:
        assert args.draft_ckpt is not None, "--draft-ckpt or --draft-packed required unless --roundtrip-test"
        sd = torch.load(args.draft_ckpt, map_location="cpu", weights_only=True)

    from safetensors import safe_open
    base_wpts: Dict[str, float] = {}
    with safe_open(str(args.base_model), framework="pt", device="cpu") as bf:
        for k in bf.keys():
            if k.startswith("draft.") and k.endswith(".w_pts"):
                base_wpts[k] = float(bf.get_tensor(k).reshape(-1)[0].item())

    reps = build_draft_replacement_tensors(sd, dev, base_wpts=base_wpts)
    del sd
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    inject_draft(args.base_model, reps, args.out)


if __name__ == "__main__":
    main()

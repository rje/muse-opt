#!/usr/bin/env python3
"""v3.4.0 KV compression & multi-session Host-RAM KV cache benchmark suite.

Measures:
  1. W585 (Multi-session Host-RAM LRU KV cache):
     Alternating 16K Session A / Session B TTFT (cold vs Host-RAM swap) + exact token parity
     across qwen4, gemma4, qwen3-coder (and glimmer15 baseline).
  2. W583 (RoPE pre-key mean removal, arXiv:2612.40502 Sec 2.1):
     - Built-in GPU calibration via SMIDDY_CALIBRATE_KV_MU (~4K diverse code/prose tokens)
     - Quality & latency A/B on qwen3-coder and gemma4:
         BF16 KV (reference) vs Stock Q4 KV vs Mean-Removed Q4 KV (SMIDDY_KV_KEY_MEAN)
       measuring greedy agreement vs BF16, 24K/32K NIAH recall, and pure decode tok/s overhead.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import release_gate as rg  # noqa: E402


def _make_calibration_text() -> str:
    parts = [
        "Explain the mathematical and systems engineering trade-offs of KV cache quantization in modern transformers.",
        rg._make_filler_code(1800, seed_offset=7),
        rg._make_filler_code(1800, seed_offset=77),
        (
            "In distributed databases, consensus algorithms such as Raft and Paxos guarantee linearizability "
            "across replicated state machines even under network partitions and asymmetric packet loss. "
        ) * 30,
    ]
    return "\n\n".join(parts)


def bench_multisession_16k(
    smiddy_bin: str,
    engine_so: str,
    preset: str,
    port: int,
    log_dir: pathlib.Path,
) -> dict[str, Any]:
    spec = rg.DEFAULT_MODELS[preset]
    model_id = spec["model_id"]
    base_url = f"http://127.0.0.1:{port}"
    log_path = log_dir / f"v34_multisess_{preset}.log"
    proc, lf = rg.start_server(smiddy_bin, engine_so, preset, spec, port, log_path=log_path)
    try:
        rg.wait_ready(base_url, proc)
        blob_a = rg._make_filler_code(14000, seed_offset=311)
        blob_b = rg._make_filler_code(14000, seed_offset=619)
        re_opt = "low" if preset in ("glimmer15", "qwen4", "gemma4") else None
        a_m1 = [{"role": "user", "content": f"Session A (token=VERMILION-9042).\n```python\n{blob_a}\n```\nReply READY."}]
        b_m1 = [{"role": "user", "content": f"Session B (token=CERULEAN-5183).\n```python\n{blob_b}\n```\nReply READY."}]

        a_t1 = rg.stream_chat_completion(
            base_url=base_url, model=model_id, messages=a_m1, max_tokens=64,
            temperature=0.0, reasoning_effort=re_opt, keep_full_text=True,
        )
        b_t1 = rg.stream_chat_completion(
            base_url=base_url, model=model_id, messages=b_m1, max_tokens=64,
            temperature=0.0, reasoning_effort=re_opt, keep_full_text=True,
        )
        a_m2 = a_m1 + [
            {"role": "assistant", "content": a_t1.get("content_text") or "READY"},
            {"role": "user", "content": "What was the Session A token? Reply with just the token."},
        ]
        b_m2 = b_m1 + [
            {"role": "assistant", "content": b_t1.get("content_text") or "READY"},
            {"role": "user", "content": "What was the Session B token? Reply with just the token."},
        ]
        a_t2 = rg.stream_chat_completion(
            base_url=base_url, model=model_id, messages=a_m2, max_tokens=256,
            temperature=0.0, reasoning_effort=re_opt, keep_full_text=True,
        )
        b_t2 = rg.stream_chat_completion(
            base_url=base_url, model=model_id, messages=b_m2, max_tokens=256,
            temperature=0.0, reasoning_effort=re_opt, keep_full_text=True,
        )
        a_nc = rg.stream_chat_completion(
            base_url=base_url, model=model_id, messages=a_m2, max_tokens=256,
            temperature=0.0, reasoning_effort=re_opt, keep_full_text=True,
            extra_body={"prefix_cache": False}, extra_headers={"X-Smiddy-Prefix-Cache": "0"},
        )
        b_nc = rg.stream_chat_completion(
            base_url=base_url, model=model_id, messages=b_m2, max_tokens=256,
            temperature=0.0, reasoning_effort=re_opt, keep_full_text=True,
            extra_body={"prefix_cache": False}, extra_headers={"X-Smiddy-Prefix-Cache": "0"},
        )
        a_ttft_cold = float(a_nc.get("ttft_ms") or 0.0)
        a_ttft_ram = float(a_t2.get("ttft_ms") or 0.0)
        b_ttft_cold = float(b_nc.get("ttft_ms") or 0.0)
        b_ttft_ram = float(b_t2.get("ttft_ms") or 0.0)
        return {
            "preset": preset,
            "prompt_tokens_a": a_t2.get("prompt_tokens"),
            "prompt_tokens_b": b_t2.get("prompt_tokens"),
            "cached_tokens_a": a_t2.get("cached_tokens"),
            "cached_tokens_b": b_t2.get("cached_tokens"),
            "a_ttft_cold_ms": round(a_ttft_cold, 1),
            "a_ttft_ram_ms": round(a_ttft_ram, 1),
            "a_speedup_x": round(a_ttft_cold / max(a_ttft_ram, 0.1), 1),
            "b_ttft_cold_ms": round(b_ttft_cold, 1),
            "b_ttft_ram_ms": round(b_ttft_ram, 1),
            "b_speedup_x": round(b_ttft_cold / max(b_ttft_ram, 0.1), 1),
            "parity_a": (a_t2.get("content_text") or "").strip() == (a_nc.get("content_text") or "").strip(),
            "parity_b": (b_t2.get("content_text") or "").strip() == (b_nc.get("content_text") or "").strip(),
            "recall_a": "VERMILION-9042" in (a_t2.get("content_text") or ""),
            "recall_b": "CERULEAN-5183" in (b_t2.get("content_text") or ""),
        }
    finally:
        rg.stop_server(proc, lf)


def _eval_kv_arm(
    smiddy_bin: str,
    engine_so: str,
    preset: str,
    port: int,
    log_path: pathlib.Path,
    extra_env: dict[str, str],
    niah_tokens: int,
    prompts: list[str],
) -> dict[str, Any]:
    spec = rg.DEFAULT_MODELS[preset]
    model_id = spec["model_id"]
    base_url = f"http://127.0.0.1:{port}"
    re_opt = "low" if preset in ("glimmer15", "qwen4", "gemma4") else None
    proc, lf = rg.start_server(
        smiddy_bin, engine_so, preset, spec, port, extra_env=extra_env, log_path=log_path
    )
    try:
        rg.wait_ready(base_url, proc)
        outputs: list[str] = []
        decode_rates: list[float] = []
        for p in prompts:
            r = rg.stream_chat_completion(
                base_url=base_url, model=model_id,
                messages=[{"role": "user", "content": p}],
                max_tokens=192, temperature=0.0, reasoning_effort=re_opt,
                keep_full_text=True,
                extra_body={"prefix_cache": False}, extra_headers={"X-Smiddy-Prefix-Cache": "0"},
            )
            outputs.append((r.get("content_text") or "").strip())
            if r.get("decode_tok_s"):
                decode_rates.append(float(r["decode_tok_s"]))

        # Long-context NIAH + long-context decode latency check.
        half = niah_tokens // 2
        hay1 = rg._make_filler_code(half, seed_offset=901)
        hay2 = rg._make_filler_code(half, seed_offset=902)
        needle = "NEEDLE_V34_KEY = 'OBSIDIAN-64129'"
        niah_prompt = (
            f"Read this codebase carefully.\n```python\n{hay1}\n# {needle}\n{hay2}\n```\n"
            "First print the exact value of NEEDLE_V34_KEY, then write a 120-word technical summary "
            "of the module structure above."
        )
        rn = rg.stream_chat_completion(
            base_url=base_url, model=model_id,
            messages=[{"role": "user", "content": niah_prompt}],
            max_tokens=256, temperature=0.0, reasoning_effort=re_opt,
            keep_full_text=True,
            extra_body={"prefix_cache": False}, extra_headers={"X-Smiddy-Prefix-Cache": "0"},
        )
        niah_txt = (rn.get("content_text") or "").strip()
        return {
            "outputs": outputs,
            "mean_short_decode_tok_s": round(sum(decode_rates) / max(len(decode_rates), 1), 2),
            "niah_prompt_tokens": rn.get("prompt_tokens"),
            "niah_pass": "OBSIDIAN-64129" in niah_txt,
            "niah_ttft_ms": rn.get("ttft_ms"),
            "niah_decode_tok_s": rn.get("decode_tok_s"),
            "niah_preview": niah_txt[:140],
        }
    finally:
        rg.stop_server(proc, lf)


def _inspect_mu_file(mu_path: pathlib.Path) -> dict[str, Any]:
    if not mu_path.exists():
        return {"exists": False}
    data = mu_path.read_bytes()
    if len(data) < 16:
        return {"exists": True, "error": "truncated header"}
    magic, ver, n_layers, _ = struct.unpack_from("<4I", data, 0)
    off = 16
    layer_norms: list[tuple[int, float, float]] = []
    for _ in range(n_layers):
        if off + 16 > len(data):
            break
        li, kh, hd, cnt = struct.unpack_from("<4I", data, off)
        off += 16
        n_el = kh * hd
        if n_el > 0 and off + 4 * n_el <= len(data):
            vals = struct.unpack_from(f"<{n_el}f", data, off)
            off += 4 * n_el
            if cnt > 0:
                l2 = math.sqrt(sum(v * v for v in vals) / max(kh, 1))
                mx = max(abs(v) for v in vals)
                layer_norms.append((li, l2, mx))
    layer_norms.sort(key=lambda x: x[1], reverse=True)
    l2s = sorted(x[1] for x in layer_norms)
    return {
        "exists": True,
        "magic_ok": magic == 0x554D564B and ver == 1,
        "size_bytes": len(data),
        "calibrated_layers": len(layer_norms),
        "median_head_l2": round(l2s[len(l2s) // 2], 4) if l2s else 0.0,
        "max_head_l2": round(layer_norms[0][1], 4) if layer_norms else 0.0,
        "max_abs_mu": round(max((x[2] for x in layer_norms), default=0.0), 4),
        "top_layers": [{"layer": li, "head_l2": round(l2, 4), "max_abs": round(mx, 4)} for li, l2, mx in layer_norms[:5]],
    }


def bench_rope_mu(
    smiddy_bin: str,
    engine_so: str,
    preset: str,
    port: int,
    log_dir: pathlib.Path,
    niah_tokens: int,
) -> dict[str, Any]:
    spec = rg.DEFAULT_MODELS[preset]
    model_id = spec["model_id"]
    base_url = f"http://127.0.0.1:{port}"
    mu_path = log_dir / f"kv_mu_{preset}.smiddy"
    if mu_path.exists():
        mu_path.unlink()

    # Step 1: Built-in GPU calibration (~4K tokens, <1s).
    cal_log = log_dir / f"v34_cal_{preset}.log"
    t0 = time.perf_counter()
    proc, lf = rg.start_server(
        smiddy_bin, engine_so, preset, spec, port,
        extra_env={"SMIDDY_CALIBRATE_KV_MU": str(mu_path)},
        log_path=cal_log,
    )
    try:
        rg.wait_ready(base_url, proc)
        cal_text = _make_calibration_text()
        rg.stream_chat_completion(
            base_url=base_url, model=model_id,
            messages=[{"role": "user", "content": cal_text}],
            max_tokens=8, temperature=0.0, keep_full_text=True,
        )
    finally:
        rg.stop_server(proc, lf)
    cal_s = round(time.perf_counter() - t0, 2)
    cal_lines = [ln.strip() for ln in cal_log.read_text(errors="replace").splitlines() if "pre-key mean" in ln]

    prompts = [
        "Write a concise Python function to compute the longest increasing subsequence in O(n log n) time.",
        "Explain why IEEE-754 float16 overflows on 65504 while bfloat16 matches float32 exponent range.",
        f"Summarize the bug pattern in this snippet:\n```python\n{rg._make_filler_code(1500, seed_offset=55)}\n```",
    ]
    arm_stock = _eval_kv_arm(
        smiddy_bin, engine_so, preset, port,
        log_dir / f"v34_q4_stock_{preset}.log",
        {"SMIDDY_KV_Q4": "1"}, niah_tokens, prompts,
    )
    arm_mu = _eval_kv_arm(
        smiddy_bin, engine_so, preset, port,
        log_dir / f"v34_q4_mu_{preset}.log",
        {"SMIDDY_KV_Q4": "1", "SMIDDY_KV_KEY_MEAN": str(mu_path)}, niah_tokens, prompts,
    )
    # Optional BF16 reference (use smaller NIAH cap on 16GB cards if needed, or exact match on short prompts).
    arm_bf16 = _eval_kv_arm(
        smiddy_bin, engine_so, preset, port,
        log_dir / f"v34_bf16_ref_{preset}.log",
        {"SMIDDY_KV_Q4": "0", "SMIDDY_KV_I8": "0"}, min(niah_tokens, 8000), prompts,
    )

    def _prefix_match_ratio(a: str, b: str) -> float:
        if not a and not b:
            return 1.0
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return round(i / max(len(a), len(b), 1), 4)

    stock_matches = [_prefix_match_ratio(a, b) for a, b in zip(arm_stock["outputs"], arm_bf16["outputs"])]
    mu_matches = [_prefix_match_ratio(a, b) for a, b in zip(arm_mu["outputs"], arm_bf16["outputs"])]
    stk_dec = float(arm_stock.get("niah_decode_tok_s") or 0.0)
    mu_dec = float(arm_mu.get("niah_decode_tok_s") or 0.0)
    lat_delta_pct = round(((stk_dec - mu_dec) / stk_dec) * 100.0, 2) if stk_dec > 0 else 0.0

    return {
        "preset": preset,
        "mu_stats": _inspect_mu_file(mu_path),
        "cal_wall_s": cal_s,
        "cal_log": cal_lines,
        "stock_q4": arm_stock,
        "rope_mu_q4": arm_mu,
        "bf16_ref": arm_bf16,
        "bf16_prefix_match_stock": stock_matches,
        "bf16_prefix_match_mu": mu_matches,
        "niah_decode_overhead_pct": lat_delta_pct,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiddy", default=str(REPO_ROOT / "native/smiddy-serve/target/release/smiddy"))
    ap.add_argument("--engine-so", default="/mnt/data/smiddy/build-cache/build-smiddy/libsmiddy_engine.so")
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--multisession-models", default="qwen4,gemma4,qwen3-coder")
    ap.add_argument("--rope-mu-models", default="qwen3-coder,gemma4")
    ap.add_argument("--niah-tokens", type=int, default=24000)
    ap.add_argument("--out", default="/mnt/data/smiddy/runs/local-5080/v340_kv_bench.json")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_path.parent / "v34_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    res: dict[str, Any] = {"multisession_16k": {}, "rope_mu": {}}
    for m in [x.strip() for x in args.multisession_models.split(",") if x.strip()]:
        print(f"\n=== W585 16K Multi-Session Host-RAM KV Bench: {m} ===", flush=True)
        res["multisession_16k"][m] = bench_multisession_16k(args.smiddy, args.engine_so, m, args.port, log_dir)
        print(json.dumps(res["multisession_16k"][m], indent=2), flush=True)

    for m in [x.strip() for x in args.rope_mu_models.split(",") if x.strip()]:
        print(f"\n=== W583 RoPE Pre-Key Mean Removal Bench: {m} ===", flush=True)
        res["rope_mu"][m] = bench_rope_mu(args.smiddy, args.engine_so, m, args.port, log_dir, args.niah_tokens)
        print(json.dumps({k: v for k, v in res["rope_mu"][m].items() if k not in ("stock_q4", "rope_mu_q4", "bf16_ref")}, indent=2), flush=True)
        print("  stock_q4:", {k: v for k, v in res["rope_mu"][m]["stock_q4"].items() if k != "outputs"}, flush=True)
        print("  rope_mu_q4:", {k: v for k, v in res["rope_mu"][m]["rope_mu_q4"].items() if k != "outputs"}, flush=True)

    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

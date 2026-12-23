#!/usr/bin/env python3
"""Track C: Batched (B=8) Full HumanEval+ (n=164) Validation for Damped Mid-Layer Looping.

Implements exact left-padded batched KV-cache greedy decode (both unlooped and looped
with isolated pass-2 virtual KV slots) verified bit-exact vs B=1 on CPU.

Evaluates ALL 164 HumanEval+ tasks (exact Glimmer chat template, `reasoning_effort="low"`,
`max_new_tokens=1024`, graded via `/opt/venvs/eval/bin/evalplus.evaluate` when available
plus exact local `test` execution) for 4 configs:
  1. baseline
  2. loop_w12_26_a0.5  (previous 16/24 winner, +1 flip / 0 regressions)
  3. loop_w12_26_a0.4  (gentler damping)
  4. loop_w12_24_a0.5  (exact 4-layer global-attention-aligned block [12..23])
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def apply_loop_residual(h_in: torch.Tensor, h_loop: torch.Tensor, *, alpha: float = 0.0) -> torch.Tensor:
    if alpha == 0.0:
        return h_in
    out = h_in.float() + float(alpha) * (h_loop.float() - h_in.float())
    return out.to(h_in.dtype)


def _rope_batched(inv_freq: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """positions: [B, T] -> cos, sin: [B, 1, T, Hd/2]."""
    freqs = positions.float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    return torch.cos(freqs).unsqueeze(1), torch.sin(freqs).unsqueeze(1)


def _masks_prefill_batched(valid_mask: torch.Tensor, sliding_window: int) -> tuple[torch.Tensor, torch.Tensor]:
    """valid_mask: [B, L] bool -> (swa, glob) each [B, 1, L, L] bool."""
    b, l = valid_mask.shape
    device = valid_mask.device
    idx = torch.arange(l, device=device)
    delta = idx[:, None] - idx[None, :]  # [L, L]
    causal = (delta >= 0)[None, :, :]  # [1, L, L]
    win = ((delta >= 0) & (delta < sliding_window))[None, :, :]
    kv_ok = valid_mask[:, None, :]  # [B, 1, L]
    glob = kv_ok & causal
    swa = kv_ok & win
    # Prevent all-False NaN softmax on padded query rows (their outputs are ignored).
    pad_q = ~valid_mask  # [B, L]
    if pad_q.any():
        diag = torch.eye(l, dtype=torch.bool, device=device)[None, :, :]
        glob = torch.where(pad_q[:, :, None], diag, glob)
        swa = torch.where(pad_q[:, :, None], diag, swa)
    return swa.unsqueeze(1), glob.unsqueeze(1)


def _masks_decode_batched(valid_kv: torch.Tensor, sliding_window: int) -> tuple[torch.Tensor, torch.Tensor]:
    """valid_kv: [B, K_len] bool -> (swa, glob) each [B, 1, 1, K_len] bool."""
    k_len = valid_kv.shape[1]
    device = valid_kv.device
    dist = (k_len - 1) - torch.arange(k_len, device=device)
    in_win = (dist < sliding_window)[None, :]  # [1, K_len]
    glob = valid_kv.unsqueeze(1).unsqueeze(1)
    swa = (valid_kv & in_win).unsqueeze(1).unsqueeze(1)
    return swa, glob


@torch.no_grad()
def _alloc_batched_kv(n_layers: int, batch: int, max_len: int, device: torch.device, dtype: torch.dtype, loop_window: tuple[int, int] | None):
    base_kv = [
        (
            torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
            torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
        )
        for _ in range(n_layers)
    ]
    if loop_window is None:
        return base_kv, []
    s, e = loop_window
    pass2_kv = [
        (
            torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
            torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
        )
        for _ in range(e - s)
    ]
    return base_kv, pass2_kv


@torch.no_grad()
def _forward_step_batched(
    target,
    tokens: torch.Tensor,
    positions: torch.Tensor,
    swa_mask: torch.Tensor,
    glob_mask: torch.Tensor,
    pos_offset: int,
    base_kv,
    pass2_kv,
    *,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    cos, sin = _rope_batched(target.inv_freq, positions)
    x = target.embed_text(tokens)
    do_loop = loop_window is not None and alpha != 0.0 and len(pass2_kv) > 0
    start, end = loop_window if do_loop else (-1, -1)
    for i, layer in enumerate(target.layers):
        k_c, v_c = base_kv[i]
        x = layer.forward_kv(x, cos, sin, swa_mask, glob_mask, pos_offset, k_c, v_c)
        if do_loop and i == end - 1:
            h_in = x
            x_loop = h_in
            for off, j in enumerate(range(start, end)):
                k2, v2 = pass2_kv[off]
                x_loop = target.layers[j].forward_kv(x_loop, cos, sin, swa_mask, glob_mask, pos_offset, k2, v2)
            x = apply_loop_residual(h_in, x_loop, alpha=alpha)
    return F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(x.dtype)


@torch.no_grad()
def batched_greedy_generate(
    target,
    prompts_ids: list[list[int]],
    *,
    max_new_tokens: int = 1024,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 0.0,
    eos_ids: tuple[int, ...] = (200001, 200008),
    pad_token_id: int = 0,
) -> list[list[int]]:
    """Left-padded batched greedy decode with exact position IDs and EOS stopping."""
    b = len(prompts_ids)
    assert b >= 1
    device = target.lm_head_w.device
    kv_dtype = target.lm_head_w.dtype
    lens = [len(p) for p in prompts_ids]
    l_max = max(lens)
    max_len = l_max + max_new_tokens + 2

    toks = torch.full((b, l_max), pad_token_id, dtype=torch.long, device=device)
    valid_kv = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    pos_pre = torch.zeros((b, l_max), dtype=torch.long, device=device)
    for i, p in enumerate(prompts_ids):
        pad = l_max - len(p)
        toks[i, pad:] = torch.tensor(p, dtype=torch.long, device=device)
        valid_kv[i, pad:l_max] = True
        pos_pre[i, pad:] = torch.arange(len(p), dtype=torch.long, device=device)

    use_loop = loop_window is not None and alpha != 0.0
    base_kv, pass2_kv = _alloc_batched_kv(
        len(target.layers), b, max_len, device, kv_dtype, loop_window if use_loop else None
    )
    swa, glob = _masks_prefill_batched(valid_kv[:, :l_max], target.sliding_window)
    h = _forward_step_batched(
        target, toks, pos_pre, swa, glob, 0, base_kv, pass2_kv,
        loop_window=loop_window if use_loop else None, alpha=alpha,
    )
    nxt = target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).squeeze(-1)  # [B]
    outs: list[list[int]] = [[] for _ in range(b)]
    finished = [False] * b
    eos_set = set(eos_ids)
    for i in range(b):
        tid = int(nxt[i].item())
        if tid in eos_set:
            finished[i] = True
        else:
            outs[i].append(tid)

    cur_lens = torch.tensor(lens, dtype=torch.long, device=device)
    for step in range(max_new_tokens - 1):
        if all(finished):
            break
        k_pos = l_max + step
        valid_kv[:, k_pos] = True
        pos_dec = (cur_lens + step).unsqueeze(1)  # [B, 1]
        swa_d, glob_d = _masks_decode_batched(valid_kv[:, : k_pos + 1], target.sliding_window)
        h = _forward_step_batched(
            target, nxt.unsqueeze(1), pos_dec, swa_d, glob_d, k_pos, base_kv, pass2_kv,
            loop_window=loop_window if use_loop else None, alpha=alpha,
        )
        nxt = target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).squeeze(-1)
        for i in range(b):
            if finished[i]:
                continue
            tid = int(nxt[i].item())
            if tid in eos_set:
                finished[i] = True
            else:
                outs[i].append(tid)
    return outs


def _try_evalplus(samples_path: pathlib.Path) -> dict[str, Any] | None:
    evalplus_bin = pathlib.Path("/opt/venvs/eval/bin/evalplus.evaluate")
    if not evalplus_bin.is_file():
        return None
    proc = subprocess.run(
        [str(evalplus_bin), "--dataset", "humaneval", "--samples", str(samples_path)],
        capture_output=True, text=True, timeout=300,
    )
    res_file = samples_path.with_name(samples_path.stem + "_eval_results.json")
    if not res_file.is_file():
        return {"rc": proc.returncode, "stderr": (proc.stderr or "")[-200:]}
    data = json.loads(res_file.read_text())
    ev = data.get("eval") or {}
    base_ok = sorted(k for k, v in ev.items() if v and v[0].get("base_status") == "pass")
    plus_ok = sorted(k for k, v in ev.items() if v and v[0].get("plus_status") == "pass")
    return {"n_eval": len(ev), "base_pass": len(base_ok), "plus_pass": len(plus_ok), "plus_pass_ids": plus_ok, "base_pass_ids": base_ok}


def _run_he_test(prompt: str, code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> bool:
    src = code if f"def {entry_point}" in code else f"{prompt}{code}"
    prog = f"{src}\n\n{test_code}\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tf:
        tf.write(prog)
        tf.flush()
        try:
            return subprocess.run([sys.executable, tf.name], capture_output=True, timeout=timeout_s).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print('[loop_val] {"step": 20, "stage": "load_and_unpack_bf16"}', flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    mem_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[loop_val] unpacked BF16 in {time.time() - t0:.1f}s | VRAM={mem_gib:.2f} GiB", flush=True)

    he_ds = load_dataset("evalplus/humanevalplus", split="test")
    tasks = sorted([dict(r) for r in he_ds], key=lambda r: int(r["task_id"].split("/")[1]))
    # Sort by prompt length so left-padding inside each batch is minimal!
    task_prompts = []
    for r in tasks:
        rendered = bf16_mod.format_chat_prompt(tokenizer, r["prompt"])
        pids = tokenizer.encode(rendered, add_special_tokens=True)
        task_prompts.append((r, pids))
    task_prompts.sort(key=lambda pair: len(pair[1]))

    configs = [
        {"name": "baseline",         "loop": None,     "alpha": 0.0},
        {"name": "loop_w12_26_a0.5", "loop": (12, 26), "alpha": 0.5},
        {"name": "loop_w12_26_a0.4", "loop": (12, 26), "alpha": 0.4},
        {"name": "loop_w12_24_a0.5", "loop": (12, 24), "alpha": 0.5},
    ]

    results: dict[str, Any] = {}
    base_passed: set[str] = set()
    bs = args.batch_size
    n_batches = (len(task_prompts) + bs - 1) // bs

    for ci, cfg in enumerate(configs):
        name = cfg["name"]
        tc = time.time()
        passed_ids: list[str] = []
        samples_rows: list[dict[str, str]] = []
        step_base = 25 + ci * 18

        for bi in range(n_batches):
            chunk = task_prompts[bi * bs : (bi + 1) * bs]
            gen_lists = batched_greedy_generate(
                target,
                [p for _, p in chunk],
                max_new_tokens=args.max_new_tokens,
                loop_window=cfg["loop"],
                alpha=cfg["alpha"],
            )
            for (r, _), gids in zip(chunk, gen_lists):
                raw = tokenizer.decode(gids, skip_special_tokens=False)
                code = bf16_mod.extract_solution_code(raw)
                if _run_he_test(r["prompt"], code, r["test"], r["entry_point"]):
                    passed_ids.append(r["task_id"])
                sol = code if f"def {r['entry_point']}" in code else f"{r['prompt']}{code}"
                samples_rows.append({"task_id": r["task_id"], "solution": sol})
            step_now = step_base + int(17 * (bi + 1) / n_batches)
            print(f'[loop_val] {{"step": {step_now}, "cfg": "{name}", "batch": "{bi+1}/{n_batches}", "pass": {len(passed_ids)}}}', flush=True)

        samples_path = out_dir / f"samples_{name}.jsonl"
        samples_rows.sort(key=lambda x: int(x["task_id"].split("/")[1]))
        with open(samples_path, "w", encoding="utf-8") as sf:
            for row in samples_rows:
                sf.write(json.dumps(row) + "\n")
        ep_res = _try_evalplus(samples_path)
        pset = set(passed_ids)
        if name == "baseline":
            base_passed = pset
        results[name] = {
            "config": {"name": name, "loop": list(cfg["loop"]) if cfg["loop"] else None, "alpha": cfg["alpha"]},
            "local_base_pass": len(passed_ids),
            "total": len(tasks),
            "local_base_rate": round(len(passed_ids) / len(tasks), 4),
            "flipped_vs_baseline": sorted(pset - base_passed),
            "regressed_vs_baseline": sorted(base_passed - pset),
            "evalplus": ep_res,
            "elapsed_s": round(time.time() - tc, 1),
        }
        ep_str = f"ep_base={ep_res.get('base_pass')}/164 ep_plus={ep_res.get('plus_pass')}/164" if ep_res and "base_pass" in ep_res else "ep=N/A"
        print(f"[loop_val] {name:18s} local={len(passed_ids):3d}/164 flips={len(results[name]['flipped_vs_baseline'])} regress={len(results[name]['regressed_vs_baseline'])} {ep_str} t={results[name]['elapsed_s']:.1f}s", flush=True)

    report = {"elapsed_s": round(time.time() - t0, 1), "batch_size": bs, "vram_gib": round(mem_gib, 2), "results": results}
    (out_dir / "loop_val_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[loop_val] wrote {out_dir / 'loop_val_report.json'} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

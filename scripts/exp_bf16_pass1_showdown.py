#!/usr/bin/env python3
"""Fast BF16-cached A100 80 GB Pass@1 Showdown (Damped Looping + SwiGLU AWQ 3-Bit).

Unpacks `MuseGlimmerTargetINT4` weights to BF16 ONCE at startup (~55.6 GB / 80 GB VRAM)
so greedy decode avoids per-token INT4 dequantization (~8-10x faster!). Uses Glimmer's
exact chat template (`reasoning_effort="low"`, matching `scripts/eval_humaneval.py`) on a
24-task HumanEval+ diagnostic slice (all 11 baseline HumanEval+ failures + 13 evenly-spaced
baseline passes).

Evaluates 7 configs with per-config + per-6-task progress heartbeats:
  1. baseline             (unmodified 4-bit-unpacked BF16)
  2. loop_w12_26_a0.5_L1  (Wave 3B.1 best test6 NLL -0.03820 & best he_top1 0.8269)
  3. loop_w14_26_a0.5_L1  (Wave 3 best test5 NLL -0.03105)
  4. loop_w14_26_a0.25_L1 (low-drift tap49_cos=0.977)
  5. loop_w14_26_a0.25_L2 (double-loop)
  6. awq3_gs64_k28        (Wave 4B winner, KL=0.01547)
  7. awq3_gs64_k36        (stretch test, KL=0.02449)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

RANKED_LEAST_SENSITIVE = [
    50, 45, 49, 46, 48, 44, 51, 47, 43, 42, 33, 39, 35, 34, 32, 41, 37, 25,
    30, 24, 38, 36, 3, 31, 29, 40, 16, 5, 10, 23, 12, 2, 15, 18, 4, 21, 27, 9,
    20, 8, 26, 22, 19, 28, 6, 17, 0, 13, 11, 1, 14, 7,
]

BASELINE_HE_PLUS_FAILS = [
    "HumanEval/32", "HumanEval/86", "HumanEval/91", "HumanEval/99",
    "HumanEval/116", "HumanEval/125", "HumanEval/130", "HumanEval/132",
    "HumanEval/141", "HumanEval/151", "HumanEval/163",
]


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _BF16Linear(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.register_buffer("w", w.to(torch.bfloat16).contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.w.dtype), self.w)


def unpack_target_to_bf16(target, save_cpu_down_layers: list[int] | None = None) -> dict[int, torch.Tensor]:
    """Replace every PackedFQ4Linear on `target.layers` with a BF16 linear in-place."""
    cpu_backup: dict[int, torch.Tensor] = {}
    save_set = set(save_cpu_down_layers or [])
    for i, layer in enumerate(target.layers):
        for owner, attr in (
            (layer.attn, "q_proj"),
            (layer.attn, "k_proj"),
            (layer.attn, "v_proj"),
            (layer.attn, "gate_proj"),
            (layer.attn, "o_proj"),
            (layer, "gate_proj"),
            (layer, "up_proj"),
            (layer, "down_proj"),
        ):
            mod = getattr(owner, attr)
            if hasattr(mod, "dequant"):
                w_bf16 = mod.dequant().detach().to(torch.bfloat16)
                if attr == "down_proj" and i in save_set:
                    cpu_backup[i] = w_bf16.cpu().clone()
                setattr(owner, attr, _BF16Linear(w_bf16))
                del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cpu_backup


def extract_solution_code(raw_text: str) -> str:
    """Strip reasoning traces and extract the last ```python code block (or raw text)."""
    if not raw_text:
        return ""
    txt = raw_text
    for marker in ("<|channel|>final<|message|>", "</think>", "<|end_thought|>"):
        if marker in txt:
            txt = txt.rsplit(marker, 1)[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return txt.strip()


def format_chat_prompt(tokenizer, he_prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are a concise coding assistant. Return only the complete Python implementation inside a single ```python code block.",
        },
        {
            "role": "user",
            "content": f"Complete the following Python function:\n\n```python\n{he_prompt}\n```",
        },
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def select_he24_slice(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {r["task_id"]: r for r in tasks}
    fails = [by_id[tid] for tid in BASELINE_HE_PLUS_FAILS if tid in by_id]
    fail_set = {r["task_id"] for r in fails}
    passes = sorted(
        [r for r in tasks if r["task_id"] not in fail_set],
        key=lambda r: int(r["task_id"].split("/")[1]),
    )
    need = 24 - len(fails)
    step = len(passes) / float(need)
    picked_passes = [passes[min(len(passes) - 1, int(i * step))] for i in range(need)]
    return fails + picked_passes


def _run_he_test(prompt: str, code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    src = code if f"def {entry_point}" in code else f"{prompt}{code}"
    prog = f"{src}\n\n{test_code}\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tf:
        tf.write(prog)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, tf.name], capture_output=True, text=True, timeout=timeout_s
            )
            if proc.returncode == 0:
                return True, ""
            tail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()
            return False, (tail[-1] if tail else f"rc={proc.returncode}")[:160]
        except subprocess.TimeoutExpired:
            return False, "timeout"


@torch.no_grad()
def greedy_generate_chat(
    target,
    tokenizer,
    s3b_mod,
    he_prompt: str,
    *,
    max_new_tokens: int = 1024,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
    n_loops: int = 1,
    eos_ids: tuple[int, ...] = (200001, 200008),
) -> str:
    device = target.lm_head_w.device
    rendered = format_chat_prompt(tokenizer, he_prompt)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=True)
    max_len = len(prompt_ids) + max_new_tokens + 4
    eff_loops = n_loops if (loop_window is not None and alpha != 0.0) else 0
    base_kv, pass_kvs = s3b_mod.alloc_multi_loop_kv_cache(target, max_len, device, loop_window, eff_loops)

    p = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    h = s3b_mod.forward_step_kv_multi_loop(
        target, p, 0, base_kv, pass_kvs,
        loop_window=loop_window, alpha=alpha, norm_match=norm_match, n_loops=eff_loops,
    )
    next_tok = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
    out = [next_tok]
    pos = len(prompt_ids)
    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            out.pop()
            break
        t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        h = s3b_mod.forward_step_kv_multi_loop(
            target, t, pos, base_kv, pass_kvs,
            loop_window=loop_window, alpha=alpha, norm_match=norm_match, n_loops=eff_loops,
        )
        pos += 1
        next_tok = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
        out.append(next_tok)
    return tokenizer.decode(out, skip_special_tokens=False)


def _try_evalplus(samples_path: pathlib.Path) -> dict[str, Any] | None:
    evalplus_bin = pathlib.Path("/opt/venvs/eval/bin/evalplus.evaluate")
    if not evalplus_bin.is_file():
        return None
    proc = subprocess.run(
        [str(evalplus_bin), "--dataset", "humaneval", "--samples", str(samples_path)],
        capture_output=True, text=True, timeout=180,
    )
    res_file = samples_path.with_name(samples_path.stem + "_eval_results.json")
    if not res_file.is_file():
        return {"rc": proc.returncode, "stderr": (proc.stderr or "")[-200:]}
    data = json.loads(res_file.read_text())
    ev = data.get("eval") or {}
    base_ok = sorted(k for k, v in ev.items() if v and v[0].get("base_status") == "pass")
    plus_ok = sorted(k for k, v in ev.items() if v and v[0].get("plus_status") == "pass")
    return {
        "n_eval": len(ev),
        "base_pass": len(base_ok),
        "plus_pass": len(plus_ok),
        "base_pass_ids": base_ok,
        "plus_pass_ids": plus_ok,
    }


def run_dry_run(out_dir: pathlib.Path) -> int:
    class _FakeQ(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.randn(16, 16))
        def dequant(self):
            return self.w

    class _FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            for a in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
                setattr(self, a, _FakeQ())

    class _FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _FakeAttn()
            for a in ("gate_proj", "up_proj", "down_proj"):
                setattr(self, a, _FakeQ())

    class _FakeTarget(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer(), _FakeLayer()])

    t = _FakeTarget()
    bak = unpack_target_to_bf16(t, save_cpu_down_layers=[1])
    assert isinstance(t.layers[0].down_proj, _BF16Linear)
    assert t.layers[0].down_proj.w.dtype == torch.bfloat16
    assert 1 in bak and bak[1].device.type == "cpu"

    code = extract_solution_code("<think>hmm</think>\n```python\ndef f(x):\n    return x+1\n```")
    assert code == "def f(x):\n    return x+1"
    code2 = extract_solution_code("<|channel|>final<|message|>\n```python\ndef g(): return 2\n```")
    assert code2 == "def g(): return 2"
    sl = select_he24_slice([{"task_id": f"HumanEval/{i}"} for i in range(164)])
    assert len(sl) == 24
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"dry_run": True, "unpack_ok": True, "extract_ok": True, "slice_len": len(sl)}
    (out_dir / "showdown_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test6-jsonl", default="")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return run_dry_run(out_dir)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('[bf16] {"step": 30, "stage": "load_and_unpack_bf16"}', flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    s4 = _load_sibling("analyze_sub4bit_offload")
    s3b = _load_sibling("exp_stage3b_looping_and_awq3")

    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    top36 = RANKED_LEAST_SENSITIVE[:36]
    cpu_down_bak = unpack_target_to_bf16(target, save_cpu_down_layers=top36)
    mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[bf16] unpacked 52 layers to BF16 in {time.time() - t0:.1f}s | VRAM={mem_gb:.2f} GiB | cpu_bak={len(cpu_down_bak)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    he_ds = load_dataset("evalplus/humanevalplus", split="test")
    he24 = select_he24_slice([dict(r) for r in he_ds])

    # Collect SwiGLU down_proj input activation scales on 8 disjoint test6 prompts
    print('[bf16] {"step": 36, "stage": "collect_awq_scales"}', flush=True)
    t6_seqs: list[torch.Tensor] = []
    if args.test6_jsonl and pathlib.Path(args.test6_jsonl).is_file():
        with open(args.test6_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = row.get("question_content") or ""
                if len(txt) > 200:
                    ids = tokenizer.encode(txt[:3000], add_special_tokens=True)[:256]
                    if len(ids) >= 64:
                        t6_seqs.append(torch.tensor([ids], dtype=torch.long, device=device))
                if len(t6_seqs) >= 8:
                    break
    act_sums: dict[int, torch.Tensor] = {}
    act_cnts: dict[int, int] = {}
    hooks = []
    for li in top36:
        def _make_hook(idx: int):
            def _hook(_m, inp):
                x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1])
                s = x.sum(dim=0)
                if idx not in act_sums:
                    act_sums[idx] = s
                    act_cnts[idx] = x.shape[0]
                else:
                    act_sums[idx] += s
                    act_cnts[idx] += x.shape[0]
            return _hook
        hooks.append(target.layers[li].down_proj.register_forward_pre_hook(_make_hook(li)))
    with torch.no_grad():
        for s in t6_seqs:
            _ = s3b.forward_teacher_multi_loop(target, s, loop_window=None, alpha=0.0, n_loops=0)
    for hk in hooks:
        hk.remove()
    act_scales = {li: (act_sums[li] / max(act_cnts[li], 1)).cpu() for li in top36}
    del act_sums, t6_seqs
    torch.cuda.empty_cache()

    configs = [
        {"name": "baseline",             "loop": None,     "alpha": 0.0,  "n_loops": 0, "awq_k": 0},
        {"name": "loop_w12_26_a0.5_L1",  "loop": (12, 26), "alpha": 0.5,  "n_loops": 1, "awq_k": 0},
        {"name": "loop_w14_26_a0.5_L1",  "loop": (14, 26), "alpha": 0.5,  "n_loops": 1, "awq_k": 0},
        {"name": "loop_w14_26_a0.25_L1", "loop": (14, 26), "alpha": 0.25, "n_loops": 1, "awq_k": 0},
        {"name": "loop_w14_26_a0.25_L2", "loop": (14, 26), "alpha": 0.25, "n_loops": 2, "awq_k": 0},
        {"name": "awq3_gs64_k28",        "loop": None,     "alpha": 0.0,  "n_loops": 0, "awq_k": 28},
        {"name": "awq3_gs64_k36",        "loop": None,     "alpha": 0.0,  "n_loops": 0, "awq_k": 36},
    ]

    fail11_set = set(BASELINE_HE_PLUS_FAILS)
    results: dict[str, Any] = {}
    base_passed: set[str] = set()
    step_base = 40
    step_per_cfg = 8

    for ci, cfg in enumerate(configs):
        name = cfg["name"]
        step_now = step_base + ci * step_per_cfg
        print(f'[bf16] {{"step": {step_now}, "stage": "{name}"}}', flush=True)

        # Apply AWQ 3-bit down_proj if requested
        applied_layers: list[int] = []
        if cfg["awq_k"] > 0:
            applied_layers = RANKED_LEAST_SENSITIVE[: cfg["awq_k"]]
            for li in applied_layers:
                w_ref = cpu_down_bak[li].to(device)
                wq = s3b.fake_quant_awq_swiglu(
                    w_ref, act_scales[li], bits=3, group_size=64, beta=0.5, s4_mod=s4
                )
                target.layers[li].down_proj = _BF16Linear(wq)
                del w_ref

        tc = time.time()
        passed_ids, failed_items, samples_rows = [], [], []
        for idx, r in enumerate(he24, start=1):
            raw = greedy_generate_chat(
                target, tokenizer, s3b, r["prompt"],
                max_new_tokens=args.max_new_tokens,
                loop_window=cfg["loop"], alpha=cfg["alpha"],
                norm_match=False, n_loops=cfg["n_loops"],
            )
            code = extract_solution_code(raw)
            ok, err = _run_he_test(r["prompt"], code, r["test"], r["entry_point"])
            if ok:
                passed_ids.append(r["task_id"])
            else:
                failed_items.append({"task_id": r["task_id"], "err": err})
            samples_rows.append({"task_id": r["task_id"], "solution": code if f"def {r['entry_point']}" in code else f"{r['prompt']}{code}"})
            if idx % 6 == 0 or idx == len(he24):
                sub_step = step_now + int(step_per_cfg * idx / len(he24)) - 1
                print(f'[bf16] {{"step": {sub_step}, "cfg": "{name}", "task": "{idx}/{len(he24)}", "pass_so_far": {len(passed_ids)}}}', flush=True)

        # Restore original BF16 down_proj weights
        if applied_layers:
            for li in applied_layers:
                target.layers[li].down_proj = _BF16Linear(cpu_down_bak[li].to(device))
            torch.cuda.empty_cache()

        samples_path = out_dir / f"samples_{name}.jsonl"
        with open(samples_path, "w", encoding="utf-8") as sf:
            for row in samples_rows:
                sf.write(json.dumps(row) + "\n")
        ep_res = _try_evalplus(samples_path)

        pset = set(passed_ids)
        if name == "baseline":
            base_passed = pset
        results[name] = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "local_base_pass": len(passed_ids),
            "total": len(he24),
            "local_base_rate": round(len(passed_ids) / len(he24), 4),
            "passed_on_fail11": sorted(pset & fail11_set),
            "flipped_vs_baseline": sorted(pset - base_passed),
            "regressed_vs_baseline": sorted(base_passed - pset),
            "failed_items": failed_items,
            "evalplus": ep_res,
            "elapsed_s": round(time.time() - tc, 1),
        }
        ep_str = f"ep_base={ep_res.get('base_pass')}/24 ep_plus={ep_res.get('plus_pass')}/24" if ep_res and "base_pass" in ep_res else "ep=N/A"
        print(
            f"[showdown] {name:22s} local={len(passed_ids):2d}/24 "
            f"flips={len(results[name]['flipped_vs_baseline'])} "
            f"regress={len(results[name]['regressed_vs_baseline'])} "
            f"{ep_str} t={results[name]['elapsed_s']:.1f}s",
            flush=True,
        )

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "vram_after_unpack_gib": round(mem_gb, 2),
        "he24_task_ids": [r["task_id"] for r in he24],
        "results": results,
    }
    (out_dir / "showdown_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[bf16] wrote {out_dir / 'showdown_report.json'} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

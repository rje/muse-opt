"""Collect strict zero-overlap 2M-token on-policy coding pilot dataset on local RTX 5080.

Mix:
- Pure on-policy Glimmer 1.5 coding rollouts (~300K-400K generated tokens, local $0)
- SWE-smith real multi-turn coding trajectories (~1.6M tokens, trained via online KL on H100)
- Disjoint held-out validation set (50 pure on-policy sequences from repos disjoint from train)

Strict zero-overlap filter excludes ALL 12 SWE-bench_Lite repositories.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_MODEL = "/mnt/data/muse-opt/models/glimmer15-f7-safetensors/model.safetensors"
DEFAULT_LIB = "/mnt/data/muse-opt/build-cache/glimmer-engine-all/libglimmer_engine.so"
DEFAULT_TOK = "/mnt/data/muse-opt/cache/target/tokenizer.json"
DEFAULT_OUT_DIR = Path("/mnt/data/muse-opt/dflash_pilot")

SWEBENCH_LITE_REPOS = (
    "astropy",
    "django",
    "scikit-learn",
    "sympy",
    "matplotlib",
    "pytest",
    "sphinx",
    "requests",
    "flask",
    "pylint",
    "xarray",
    "seaborn",
)

ASCII_PLUS_EXTRA = set("–—…‘’“”•·×÷±≤≥≠→←↔≈°§©®™")


class EngineConfig(ctypes.Structure):
    _fields_ = [
        ("ptd_path", ctypes.c_char_p),
        ("max_ctx", ctypes.c_int32),
        ("offload_mlps", ctypes.c_int32),
        ("kv_dtype", ctypes.c_int32),
        ("use_tidal", ctypes.c_int32),
        ("tidal_topk", ctypes.c_int32),
        ("use_draft_graph", ctypes.c_int32),
        ("eos_token_id", ctypes.c_int32),
        ("sam_in_tree", ctypes.c_int32),
        ("tree_size", ctypes.c_int32),
        ("use_pdl", ctypes.c_int32),
        ("_reserved", ctypes.c_int32 * 1),
    ]


class Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("draft_steps", ctypes.c_int32),
        ("hit_eos", ctypes.c_int32),
        ("load_s", ctypes.c_double),
        ("prefill_s", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("avg_accept", ctypes.c_double),
        ("avg_draft_ms", ctypes.c_double),
        ("avg_target_ms", ctypes.c_double),
        ("reused_prompt_tokens", ctypes.c_int32),
        ("_reserved", ctypes.c_int32),
    ]


TOK_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p)


def repo_from_instance_id(iid: str) -> str:
    # e.g. "oauthlib__oauthlib.1fd52536.func_pm__abc" -> "oauthlib__oauthlib"
    return iid.split(".")[0].lower()


def is_excluded_instance(iid: str) -> bool:
    low = iid.lower()
    return any(bad in low for bad in SWEBENCH_LITE_REPOS)


def build_ascii_plus_shortlist(tok: Tokenizer) -> List[int]:
    vocab_size = tok.get_vocab_size()
    ids: List[int] = []
    for tid in range(min(200000, vocab_size)):
        s = tok.decode([tid], skip_special_tokens=False)
        if s and all(ord(c) < 128 or c in ASCII_PLUS_EXTRA for c in s):
            ids.append(tid)
    ids.extend(range(200000, vocab_size))
    return ids


def parse_messages(raw_msgs) -> List[dict]:
    if isinstance(raw_msgs, str):
        try:
            return json.loads(raw_msgs)
        except Exception:
            return []
    if isinstance(raw_msgs, list):
        return raw_msgs
    return []


def format_turn_text(role: str, content: str) -> str:
    r = role.lower()
    if r not in ("system", "user", "assistant", "tool"):
        r = "user"
    return f"<|start|>{r}<|message|>{content}<|eot|>"


def extract_prompt_and_full_seqs(
    shards: List[Path],
    tok: Tokenizer,
    max_seq_len: int,
    min_seq_len: int,
    target_swesmith_toks: int,
    n_rollout_prompts: int,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], dict]:
    rng = random.Random(seed)
    excluded_count = 0
    seen_ids = set()
    candidates: List[Tuple[str, str, List[dict]]] = []

    for sp in shards:
        table = pq.read_table(sp, columns=["instance_id", "messages"])
        iids = table["instance_id"].to_pylist()
        msgs_col = table["messages"].to_pylist()
        for iid, raw_m in zip(iids, msgs_col):
            if not iid or iid in seen_ids:
                continue
            seen_ids.add(iid)
            if is_excluded_instance(iid):
                excluded_count += 1
                continue
            msgs = parse_messages(raw_m)
            if len(msgs) < 4:
                continue
            repo = repo_from_instance_id(iid)
            candidates.append((repo, iid, msgs))

    rng.shuffle(candidates)
    all_repos = sorted({c[0] for c in candidates})
    # Carve out ~12% of repos (min 2) strictly for held-out validation.
    val_repo_count = max(2, min(8, len(all_repos) // 8))
    val_repos = set(all_repos[:val_repo_count])
    print(
        f"[collect] scanned={len(seen_ids)} excluded_lite={excluded_count} kept={len(candidates)} "
        f"repos={len(all_repos)} val_repos={sorted(val_repos)}",
        flush=True,
    )

    swesmith_seqs: List[dict] = []
    rollout_prompts: List[dict] = []
    val_prompts: List[dict] = []
    swesmith_toks = 0

    for repo, iid, msgs in candidates:
        # Build a clean rollout prompt from the first user (+ optional first tool output) turn
        sys_txt = str(msgs[0].get("content") or "You are an expert software engineer.") if msgs else ""
        usr_txt = str(msgs[1].get("content") or "") if len(msgs) > 1 else ""
        if len(usr_txt) > 200:
            extra = ""
            if len(msgs) > 3 and isinstance(msgs[3].get("content"), str) and msgs[3]["content"]:
                extra = "\n\nRelevant code inspection output:\n" + msgs[3]["content"][:3500]
            prompt_text = (
                "<|begin_of_text|><|start|>system<|message|>" + sys_txt[:1500] + "<|eot|>"
                "<|start|>user<|message|>" + usr_txt[:4000] + extra + "<|eot|>"
                "<|start|>assistant"
            )
            pids = tok.encode(prompt_text, add_special_tokens=False).ids
            if 128 <= len(pids) <= 1500:
                item = {"repo": repo, "instance_id": iid, "prompt_ids": pids}
                if repo in val_repos and len(val_prompts) < 80:
                    val_prompts.append(item)
                elif repo not in val_repos and len(rollout_prompts) < n_rollout_prompts:
                    rollout_prompts.append(item)

        # Build multi-turn SWE-smith sequence for online KL distillation (train repos only!)
        if repo not in val_repos and swesmith_toks < target_swesmith_toks:
            ids: List[int] = tok.encode("<|begin_of_text|>", add_special_tokens=False).ids
            asst_mask_ranges: List[Tuple[int, int]] = []
            for m in msgs:
                role = str(m.get("role") or "user")
                content = m.get("content") or ""
                if not isinstance(content, str):
                    content = json.dumps(content)
                if not content.strip():
                    continue
                if len(content) > 6000:
                    content = content[:6000]
                t_ids = tok.encode(format_turn_text(role, content), add_special_tokens=False).ids
                if len(ids) + len(t_ids) > max_seq_len:
                    rem = max_seq_len - len(ids)
                    if rem < 64:
                        break
                    t_ids = t_ids[:rem]
                s0 = len(ids)
                ids.extend(t_ids)
                if role.lower() == "assistant" and len(t_ids) >= 24:
                    asst_mask_ranges.append((s0, len(ids)))
                if len(ids) >= max_seq_len:
                    break
            if len(ids) >= min_seq_len and asst_mask_ranges:
                swesmith_seqs.append({
                    "ids": torch.tensor(ids, dtype=torch.int32),
                    "asst_ranges": asst_mask_ranges,
                    "is_onpolicy": False,
                    "repo": repo,
                    "instance_id": iid,
                })
                swesmith_toks += len(ids)

        if (
            swesmith_toks >= target_swesmith_toks
            and len(rollout_prompts) >= n_rollout_prompts
            and len(val_prompts) >= 50
        ):
            break

    stats = {
        "excluded_swebench_lite": excluded_count,
        "train_repos": sorted({s["repo"] for s in swesmith_seqs} | {p["repo"] for p in rollout_prompts}),
        "val_repos": sorted({p["repo"] for p in val_prompts}),
        "swesmith_seqs": len(swesmith_seqs),
        "swesmith_tokens": swesmith_toks,
        "n_train_rollout_prompts": len(rollout_prompts),
        "n_val_rollout_prompts": len(val_prompts),
    }
    return swesmith_seqs, rollout_prompts, val_prompts, stats


def run_local_rollouts(
    lib_path: str,
    model_path: str,
    tok: Tokenizer,
    prompts: List[dict],
    max_new: int = 512,
    max_ctx: int = 16384,
    label: str = "train",
) -> Tuple[List[dict], int]:
    if not prompts:
        return [], 0
    lib = ctypes.CDLL(lib_path)
    lib.glimmer_default_config.argtypes = [ctypes.c_char_p]
    lib.glimmer_default_config.restype = EngineConfig
    lib.glimmer_engine_create_with_shortlist.argtypes = [
        ctypes.POINTER(EngineConfig), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.glimmer_engine_create_with_shortlist.restype = ctypes.c_void_p
    lib.glimmer_engine_generate.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, TOK_CB, ctypes.c_void_p, ctypes.POINTER(Stats),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.glimmer_engine_generate.restype = ctypes.c_int32
    lib.glimmer_engine_destroy.argtypes = [ctypes.c_void_p]

    m_bytes = model_path.encode()
    cfg = lib.glimmer_default_config(m_bytes)
    cfg.ptd_path = m_bytes
    cfg.max_ctx = max_ctx
    cfg.offload_mlps = 0
    cfg.kv_dtype = 1
    cfg.use_tidal = 0
    cfg.use_draft_graph = 1
    cfg.sam_in_tree = 1
    cfg.tree_size = 32
    cfg.use_pdl = 1

    sl = build_ascii_plus_shortlist(tok)
    sl_arr = (ctypes.c_int32 * len(sl))(*sl)
    err = ctypes.create_string_buffer(512)
    eng = lib.glimmer_engine_create_with_shortlist(ctypes.byref(cfg), sl_arr, len(sl), err, len(err))
    if not eng:
        raise RuntimeError(f"engine create failed: {err.value.decode(errors='replace')}")

    seqs: List[dict] = []
    tot_gen = 0
    tot_dec_s = 0.0
    t0 = time.time()
    try:
        for i, p in enumerate(prompts):
            pids = p["prompt_ids"]
            arr = (ctypes.c_int32 * len(pids))(*pids)
            gen: List[int] = []

            @TOK_CB
            def cb(t, _):
                gen.append(int(t))
                return 0

            st = Stats()
            rc = lib.glimmer_engine_generate(eng, arr, len(pids), max_new, 1, cb, None, ctypes.byref(st), err, len(err))
            if rc < 0:
                print(f"[rollout:{label}] warn prompt {i}: {err.value.decode(errors='replace')}", flush=True)
                continue
            if len(gen) < 32:
                continue
            full_ids = pids + gen
            seqs.append({
                "ids": torch.tensor(full_ids, dtype=torch.int32),
                "asst_ranges": [(len(pids), len(full_ids))],
                "is_onpolicy": True,
                "repo": p["repo"],
                "instance_id": p["instance_id"],
            })
            tot_gen += len(gen)
            tot_dec_s += float(st.decode_s)
            if (i + 1) % 50 == 0 or (i + 1) == len(prompts):
                tps = tot_gen / max(tot_dec_s, 1e-6)
                print(
                    f"[rollout:{label}] {i+1}/{len(prompts)} seqs={len(seqs)} gen_toks={tot_gen} "
                    f"avg_dec={tps:.1f} tok/s elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
    finally:
        lib.glimmer_engine_destroy(eng)
    return seqs, tot_gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=DEFAULT_LIB)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", default=DEFAULT_TOK)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-shards", type=int, default=2)
    ap.add_argument("--swesmith-tokens", type=int, default=1_600_000)
    ap.add_argument("--n-train-rollouts", type=int, default=650)
    ap.add_argument("--n-val-rollouts", type=int, default=50)
    ap.add_argument("--rollout-max-new", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--min-seq-len", type=int, default=512)
    ap.add_argument("--skip-rollouts", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shards: List[Path] = []
    for idx in range(args.n_shards):
        fn = f"data/tool-{idx:05d}-of-00008.parquet"
        print(f"[collect] downloading SWE-bench/SWE-smith-trajectories {fn}...", flush=True)
        local = hf_hub_download(
            repo_id="SWE-bench/SWE-smith-trajectories",
            filename=fn,
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
        shards.append(Path(local))

    tok = Tokenizer.from_file(args.tokenizer)
    swesmith_seqs, train_prompts, val_prompts, stats = extract_prompt_and_full_seqs(
        shards=shards,
        tok=tok,
        max_seq_len=args.max_seq_len,
        min_seq_len=args.min_seq_len,
        target_swesmith_toks=args.swesmith_tokens,
        n_rollout_prompts=args.n_train_rollouts,
        seed=args.seed,
    )

    onpolicy_train: List[dict] = []
    onpolicy_val: List[dict] = []
    train_gen_toks = 0
    val_gen_toks = 0
    if not args.skip_rollouts:
        all_prompts = val_prompts[: args.n_val_rollouts] + train_prompts
        n_val = min(args.n_val_rollouts, len(val_prompts))
        rolled, _ = run_local_rollouts(
            args.lib, args.model, tok, all_prompts,
            max_new=args.rollout_max_new, label="val+train",
        )
        val_repo_set = set(stats["val_repos"])
        for seq in rolled:
            if seq["repo"] in val_repo_set:
                onpolicy_val.append(seq)
                val_gen_toks += len(seq["ids"]) - seq["asst_ranges"][0][0]
            else:
                onpolicy_train.append(seq)
                train_gen_toks += len(seq["ids"]) - seq["asst_ranges"][0][0]

    train_seqs = swesmith_seqs + onpolicy_train
    total_train_toks = sum(len(s["ids"]) for s in train_seqs)
    onpolicy_train_toks = sum(len(s["ids"]) for s in onpolicy_train)
    val_toks = sum(len(s["ids"]) for s in onpolicy_val)

    # Hard assertion: zero repo overlap with SWE-bench_Lite and zero train/val repo overlap.
    for s in train_seqs + onpolicy_val:
        assert not is_excluded_instance(s["instance_id"]), f"LEAK: {s['instance_id']}"
    tr_repos = {s["repo"] for s in train_seqs}
    va_repos = {s["repo"] for s in onpolicy_val}
    assert tr_repos.isdisjoint(va_repos), f"train/val repo overlap: {tr_repos & va_repos}"

    train_path = args.out_dir / "train_tokens_2m.pt"
    val_path = args.out_dir / "val_tokens_100k.pt"
    torch.save(train_seqs, train_path)
    torch.save(onpolicy_val, val_path)

    summary = {
        **stats,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_seqs_total": len(train_seqs),
        "train_tokens_total": total_train_toks,
        "onpolicy_train_seqs": len(onpolicy_train),
        "onpolicy_train_tokens": onpolicy_train_toks,
        "onpolicy_train_gen_tokens": train_gen_toks,
        "val_seqs": len(onpolicy_val),
        "val_tokens": val_toks,
        "val_gen_tokens": val_gen_toks,
        "train_bytes": train_path.stat().st_size,
        "val_bytes": val_path.stat().st_size,
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

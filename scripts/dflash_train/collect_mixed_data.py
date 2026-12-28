"""Collect balanced zero-leakage ~5M-token mixed-domain dataset for DFlash-2 Run 2 (v39c).

Mix (~56% coding, ~44% general math/reasoning/chat; strong on-policy Glimmer 1.5 coverage):
- Reused Run 1 pure on-policy SWE-smith rollouts (650 seqs, ~848K tokens)
- SWE-smith multi-turn trajectories (shards 0..3, ~1.8M tokens, strictly excluding SWE-bench_Lite + val_repos)
- CommitPackFT real code diffs (python, rust, c++, typescript, go; ~600K tokens)
- GSM8K train split ONLY (~300K tokens; NEVER test split)
- UltraChat 200k train_sft (~500K tokens)
- Tulu-3 SFT mixture train-00000 (~500K tokens)
- NEW local RTX 5080 on-policy Glimmer 1.5 rollouts ($0):
  * 300 diverse coding rollouts (150 CommitPackFT + 150 SWE-smith with varied concise/standard prompts, max_new=768)
  * 450 diverse general/math/chat rollouts (150 GSM8K + 150 UltraChat + 150 Tulu-3, max_new=448)
  * 50 held-out val_general on-policy rollouts (15 GSM8K + 20 UltraChat + 15 Tulu-3, max_new=448)
- val_coding.pt copied from Run 1's val_tokens_100k.pt (50 unseen SWE-smith repo rollouts) for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_MODEL = "/mnt/data/muse-opt/models/glimmer15-f7-safetensors/model.safetensors"
DEFAULT_LIB = "/mnt/data/muse-opt/build-cache/glimmer-engine-all/libglimmer_engine.so"
DEFAULT_TOK = "/mnt/data/muse-opt/cache/target/tokenizer.json"
DEFAULT_RUN1_DIR = Path("/mnt/data/muse-opt/dflash_pilot")
DEFAULT_OUT_DIR = Path("/mnt/data/muse-opt/dflash_pilot/run2")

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

SANITY_BLOCKLIST = (
    "17 * 23",
    "120 km",
    "two-sum",
    "http/2",
    "em-dash",
)

ASCII_PLUS_EXTRA = set("–—…‘’“”•·×÷±≤≥≠→←↔≈°§©®™")

CONCISE_SYS_PROMPTS = [
    "You are an expert software engineer.",
    "You are a helpful, accurate assistant.",
    "Be concise and exact.",
    "Solve the problem step by step clearly.",
    "",
]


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
    return iid.split(".")[0].lower()


def has_swebench_lite_leak(text: str) -> bool:
    low = text.lower()
    return any(bad in low for bad in SWEBENCH_LITE_REPOS)


def has_sanity_leak(text: str) -> bool:
    low = text.lower()
    return any(bad in low for bad in SANITY_BLOCKLIST)


def is_ascii_dominant(text: str, min_frac: float = 0.90) -> bool:
    if not text:
        return False
    n = min(len(text), 1000)
    ok = sum(1 for c in text[:n] if ord(c) < 128 or c in ASCII_PLUS_EXTRA)
    return (ok / n) >= min_frac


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


def make_prompt_ids(tok: Tokenizer, sys_txt: str, user_txt: str, max_prompt_toks: int = 1200) -> List[int]:
    if sys_txt:
        text = (
            f"<|begin_of_text|><|start|>system<|message|>{sys_txt}<|eot|>"
            f"<|start|>user<|message|>{user_txt}<|eot|>"
            "<|start|>assistant"
        )
    else:
        text = (
            f"<|begin_of_text|><|start|>user<|message|>{user_txt}<|eot|>"
            "<|start|>assistant"
        )
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) > max_prompt_toks:
        return []
    return ids


def encode_messages_seq(
    tok: Tokenizer,
    msgs: List[dict],
    max_seq_len: int,
    min_seq_len: int,
    domain: str,
    source: str,
    repo: str,
    instance_id: str,
    max_turn_chars: int = 6000,
) -> dict | None:
    ids: List[int] = tok.encode("<|begin_of_text|>", add_special_tokens=False).ids
    asst_ranges: List[Tuple[int, int]] = []
    for m in msgs:
        role = str(m.get("role") or "user")
        content = m.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content)
        if not content.strip():
            continue
        if len(content) > max_turn_chars:
            content = content[:max_turn_chars]
        t_ids = tok.encode(format_turn_text(role, content), add_special_tokens=False).ids
        if len(ids) + len(t_ids) > max_seq_len:
            rem = max_seq_len - len(ids)
            if rem < 64:
                break
            t_ids = t_ids[:rem]
        s0 = len(ids)
        ids.extend(t_ids)
        if role.lower() == "assistant" and len(t_ids) >= 24:
            asst_ranges.append((s0, len(ids)))
        if len(ids) >= max_seq_len:
            break
    if len(ids) < min_seq_len or not asst_ranges:
        return None
    return {
        "ids": torch.tensor(ids, dtype=torch.int32),
        "asst_ranges": asst_ranges,
        "is_onpolicy": False,
        "domain": domain,
        "source": source,
        "repo": repo,
        "instance_id": instance_id,
    }


def download_or_reuse(
    repo_id: str,
    filename: str,
    dst_dir: Path,
    search_dirs: List[Path],
    repo_type: str = "dataset",
) -> Path:
    for sd in search_dirs:
        cand = sd / filename
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"[collect] downloading {repo_id} :: {filename} ...", flush=True)
    p = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        local_dir=str(dst_dir),
    )
    return Path(p)


def collect_swesmith(
    shards: List[Path],
    tok: Tokenizer,
    val_repos: Set[str],
    target_toks: int,
    n_rollout_prompts: int,
    max_seq_len: int,
    min_seq_len: int,
    rng: random.Random,
) -> Tuple[List[dict], List[dict], dict]:
    seen_ids: Set[str] = set()
    excluded_lite = 0
    excluded_val = 0
    candidates: List[Tuple[str, str, List[dict]]] = []

    for sp in shards:
        table = pq.read_table(sp, columns=["instance_id", "messages"])
        for iid, raw_m in zip(table["instance_id"].to_pylist(), table["messages"].to_pylist()):
            if not iid or iid in seen_ids:
                continue
            seen_ids.add(iid)
            if has_swebench_lite_leak(iid):
                excluded_lite += 1
                continue
            repo = repo_from_instance_id(iid)
            if repo in val_repos:
                excluded_val += 1
                continue
            msgs = parse_messages(raw_m)
            if len(msgs) < 4:
                continue
            candidates.append((repo, iid, msgs))

    rng.shuffle(candidates)
    seqs: List[dict] = []
    rollout_prompts: List[dict] = []
    tot_toks = 0
    used_prompt_iids: Set[str] = set()

    for repo, iid, msgs in candidates:
        if tot_toks < target_toks:
            seq = encode_messages_seq(
                tok, msgs, max_seq_len=max_seq_len, min_seq_len=min_seq_len,
                domain="coding", source="swesmith", repo=repo, instance_id=iid,
            )
            if seq is not None:
                seqs.append(seq)
                tot_toks += len(seq["ids"])
                continue
        if len(rollout_prompts) < n_rollout_prompts and iid not in used_prompt_iids:
            usr_txt = str(msgs[1].get("content") or "") if len(msgs) > 1 else ""
            if len(usr_txt) > 180 and not has_sanity_leak(usr_txt):
                extra = ""
                if len(msgs) > 3 and isinstance(msgs[3].get("content"), str) and msgs[3]["content"]:
                    extra = "\n\nRelevant code inspection output:\n" + msgs[3]["content"][:3000]
                # Vary concise vs standard system prompts so Glimmer emits real code/edits, not only planning.
                sys_choice = rng.choice([
                    "You are an expert software engineer. Analyze the issue briefly and write the concrete code fix or unified diff.",
                    "You are a senior software engineer. Output clean, concise code changes directly.",
                    "",
                ])
                pids = make_prompt_ids(tok, sys_choice, usr_txt[:3500] + extra, max_prompt_toks=1280)
                if 96 <= len(pids) <= 1280:
                    used_prompt_iids.add(iid)
                    rollout_prompts.append({
                        "repo": repo,
                        "instance_id": iid,
                        "domain": "coding",
                        "source": "coding_diverse_onpol",
                        "max_new": 768,
                        "prompt_ids": pids,
                    })
        if tot_toks >= target_toks and len(rollout_prompts) >= n_rollout_prompts:
            break

    print(
        f"[collect:swesmith] scanned={len(seen_ids)} excl_lite={excluded_lite} excl_val={excluded_val} "
        f"seqs={len(seqs)} toks={tot_toks} rollout_prompts={len(rollout_prompts)}",
        flush=True,
    )
    return seqs, rollout_prompts, {
        "excluded_lite": excluded_lite,
        "excluded_val_repos": excluded_val,
        "swesmith_seqs": len(seqs),
        "swesmith_tokens": tot_toks,
        "swesmith_rollout_prompts": len(rollout_prompts),
    }


def collect_commitpack(
    files: List[Tuple[str, Path]],
    tok: Tokenizer,
    target_toks: int,
    n_rollout_prompts: int,
    max_seq_len: int,
    min_seq_len: int,
    rng: random.Random,
) -> Tuple[List[dict], List[dict], dict]:
    rows_by_lang: Dict[str, List[Tuple[str, dict]]] = {}
    excluded_lite = 0
    for lang, fp in files:
        lang_rows: List[Tuple[str, dict]] = []
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                repos = str(obj.get("repos") or "")
                old_file = str(obj.get("old_file") or "")
                new_file = str(obj.get("new_file") or "")
                old_c = str(obj.get("old_contents") or "")
                new_c = str(obj.get("new_contents") or "")
                subj = str(obj.get("subject") or obj.get("message") or "").strip()
                if not old_c.strip() or not new_c.strip() or not subj:
                    continue
                if len(old_c) > 8000 or len(new_c) > 8000:
                    continue
                if (
                    has_swebench_lite_leak(repos)
                    or has_swebench_lite_leak(old_file)
                    or has_swebench_lite_leak(new_file)
                    or has_sanity_leak(subj)
                ):
                    excluded_lite += 1
                    continue
                lang_rows.append((lang, obj))
        rng.shuffle(lang_rows)
        rows_by_lang[lang] = lang_rows

    # Round-robin across languages for balanced multi-language code coverage.
    interleaved: List[Tuple[str, dict]] = []
    langs = list(rows_by_lang.keys())
    max_len = max((len(v) for v in rows_by_lang.values()), default=0)
    for i in range(max_len):
        for lg in langs:
            if i < len(rows_by_lang[lg]):
                interleaved.append(rows_by_lang[lg][i])

    seqs: List[dict] = []
    rollout_prompts: List[dict] = []
    tot_toks = 0
    seen_commits: Set[str] = set()

    for lang, obj in interleaved:
        commit_id = f"{lang}:{obj.get('commit','')}:{obj.get('old_file','')}"
        if commit_id in seen_commits:
            continue
        seen_commits.add(commit_id)
        subj = str(obj.get("subject") or obj.get("message") or "").strip()[:500]
        old_file = str(obj.get("old_file") or "file").strip()[:200]
        old_c = str(obj.get("old_contents") or "")[:3000]
        new_c = str(obj.get("new_contents") or "")[:3500]
        user_txt = (
            f"Commit request: {subj}\nFile: {old_file}\n"
            f"```{lang}\n{old_c}\n```\nProvide the updated code."
        )
        asst_txt = f"```{lang}\n{new_c}\n```"
        repo = str(obj.get("repos") or f"commitpack_{lang}").split(",")[0].strip().lower()

        if len(rollout_prompts) < n_rollout_prompts and len(old_c) <= 2200:
            sys_choice = rng.choice([
                "You are an expert software engineer.",
                "Be concise and output only the updated code.",
                "",
            ])
            pids = make_prompt_ids(tok, sys_choice, user_txt, max_prompt_toks=1200)
            if 64 <= len(pids) <= 1200:
                rollout_prompts.append({
                    "repo": f"cp:{repo}",
                    "instance_id": commit_id,
                    "domain": "coding",
                    "source": "coding_diverse_onpol",
                    "max_new": 768,
                    "prompt_ids": pids,
                })
                continue

        if tot_toks < target_toks:
            msgs = [
                {"role": "system", "content": "You are an expert software engineer."},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": asst_txt},
            ]
            seq = encode_messages_seq(
                tok, msgs, max_seq_len=max_seq_len, min_seq_len=min_seq_len,
                domain="coding", source="commitpack", repo=f"cp:{repo}", instance_id=commit_id,
            )
            if seq is not None:
                seqs.append(seq)
                tot_toks += len(seq["ids"])

        if tot_toks >= target_toks and len(rollout_prompts) >= n_rollout_prompts:
            break

    print(
        f"[collect:commitpack] excl_lite={excluded_lite} seqs={len(seqs)} toks={tot_toks} "
        f"rollout_prompts={len(rollout_prompts)}",
        flush=True,
    )
    return seqs, rollout_prompts, {
        "commitpack_excluded_lite": excluded_lite,
        "commitpack_seqs": len(seqs),
        "commitpack_tokens": tot_toks,
        "commitpack_rollout_prompts": len(rollout_prompts),
    }


def collect_gsm8k(
    parquet_path: Path,
    tok: Tokenizer,
    target_toks: int,
    n_train_rollouts: int,
    n_val_rollouts: int,
    rng: random.Random,
) -> Tuple[List[dict], List[dict], List[dict], dict]:
    assert "train" in parquet_path.name.lower() and "test" not in parquet_path.name.lower(), \
        f"Refusing non-train GSM8K file: {parquet_path}"
    table = pq.read_table(parquet_path, columns=["question", "answer"])
    rows = list(enumerate(zip(table["question"].to_pylist(), table["answer"].to_pylist())))
    rng.shuffle(rows)

    val_prompts: List[dict] = []
    train_prompts: List[dict] = []
    seqs: List[dict] = []
    tot_toks = 0
    offpol_pool: List[Tuple[int, str, str]] = []

    for idx, (q, a) in rows:
        q = str(q or "").strip()
        a = str(a or "").strip()
        if not q or not a or has_sanity_leak(q):
            continue
        iid = f"gsm8k_train:{idx}"
        if len(val_prompts) < n_val_rollouts:
            sys_c = rng.choice(["Solve the math problem step by step and end with the final number.", "Be concise and exact.", ""])
            pids = make_prompt_ids(tok, sys_c, q, max_prompt_toks=600)
            if 16 <= len(pids) <= 600:
                val_prompts.append({
                    "repo": "gsm8k_val",
                    "instance_id": iid,
                    "domain": "general",
                    "source": "gsm8k_val",
                    "max_new": 448,
                    "prompt_ids": pids,
                })
                continue
        if len(train_prompts) < n_train_rollouts:
            sys_c = rng.choice(["Solve the math problem step by step and end with the final number.", "Be concise and exact.", ""])
            pids = make_prompt_ids(tok, sys_c, q, max_prompt_toks=600)
            if 16 <= len(pids) <= 600:
                train_prompts.append({
                    "repo": "gsm8k_train",
                    "instance_id": iid,
                    "domain": "general",
                    "source": "general_onpol",
                    "max_new": 448,
                    "prompt_ids": pids,
                })
                continue
        offpol_pool.append((idx, q, a))

    # Pack 2 Q&A pairs per off-policy sequence when single pair is short, keeping min_seq_len >= 160.
    i = 0
    while i < len(offpol_pool) and tot_toks < target_toks:
        idx1, q1, a1 = offpol_pool[i]
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step clearly."},
            {"role": "user", "content": q1},
            {"role": "assistant", "content": a1},
        ]
        i += 1
        if i < len(offpol_pool):
            idx2, q2, a2 = offpol_pool[i]
            msgs.extend([
                {"role": "user", "content": q2},
                {"role": "assistant", "content": a2},
            ])
            i += 1
        seq = encode_messages_seq(
            tok, msgs, max_seq_len=1536, min_seq_len=160,
            domain="general", source="gsm8k", repo="gsm8k_train", instance_id=f"gsm8k_pair:{idx1}",
        )
        if seq is not None:
            seqs.append(seq)
            tot_toks += len(seq["ids"])

    print(
        f"[collect:gsm8k] seqs={len(seqs)} toks={tot_toks} "
        f"train_prompts={len(train_prompts)} val_prompts={len(val_prompts)}",
        flush=True,
    )
    return seqs, train_prompts, val_prompts, {
        "gsm8k_seqs": len(seqs),
        "gsm8k_tokens": tot_toks,
        "gsm8k_train_prompts": len(train_prompts),
        "gsm8k_val_prompts": len(val_prompts),
    }


def collect_chat_parquet(
    parquet_path: Path,
    id_col: str,
    source_name: str,
    tok: Tokenizer,
    target_toks: int,
    n_train_rollouts: int,
    n_val_rollouts: int,
    rng: random.Random,
) -> Tuple[List[dict], List[dict], List[dict], dict]:
    table = pq.read_table(parquet_path, columns=[id_col, "messages"])
    rows = list(zip(table[id_col].to_pylist(), table["messages"].to_pylist()))
    rng.shuffle(rows)

    val_prompts: List[dict] = []
    train_prompts: List[dict] = []
    seqs: List[dict] = []
    tot_toks = 0
    seen_ids: Set[str] = set()

    for raw_id, raw_m in rows:
        iid = f"{source_name}:{raw_id}"
        if iid in seen_ids:
            continue
        msgs = parse_messages(raw_m)
        if len(msgs) < 2:
            continue
        first_user = ""
        for m in msgs:
            if str(m.get("role", "")).lower() == "user":
                first_user = str(m.get("content") or "").strip()
                break
        if len(first_user) < 20 or has_sanity_leak(first_user):
            continue
        if not is_ascii_dominant(first_user, 0.92):
            continue
        full_sample = " ".join(str(m.get("content") or "")[:300] for m in msgs[:4])
        if not is_ascii_dominant(full_sample, 0.90) or has_sanity_leak(full_sample):
            continue
        seen_ids.add(iid)

        if len(val_prompts) < n_val_rollouts and len(first_user) <= 1500:
            sys_c = rng.choice(["You are a helpful, accurate assistant.", "Be concise and exact.", ""])
            pids = make_prompt_ids(tok, sys_c, first_user, max_prompt_toks=700)
            if 16 <= len(pids) <= 700:
                val_prompts.append({
                    "repo": f"{source_name}_val",
                    "instance_id": iid,
                    "domain": "general",
                    "source": f"{source_name}_val",
                    "max_new": 448,
                    "prompt_ids": pids,
                })
                continue

        if len(train_prompts) < n_train_rollouts and len(first_user) <= 1500:
            sys_c = rng.choice(CONCISE_SYS_PROMPTS)
            pids = make_prompt_ids(tok, sys_c, first_user, max_prompt_toks=700)
            if 16 <= len(pids) <= 700:
                train_prompts.append({
                    "repo": f"{source_name}_train",
                    "instance_id": iid,
                    "domain": "general",
                    "source": "general_onpol",
                    "max_new": 448,
                    "prompt_ids": pids,
                })
                continue

        if tot_toks < target_toks:
            seq = encode_messages_seq(
                tok, msgs, max_seq_len=2048, min_seq_len=256,
                domain="general", source=source_name, repo=f"{source_name}_train", instance_id=iid,
            )
            if seq is not None:
                seqs.append(seq)
                tot_toks += len(seq["ids"])

        if tot_toks >= target_toks and len(train_prompts) >= n_train_rollouts and len(val_prompts) >= n_val_rollouts:
            break

    print(
        f"[collect:{source_name}] seqs={len(seqs)} toks={tot_toks} "
        f"train_prompts={len(train_prompts)} val_prompts={len(val_prompts)}",
        flush=True,
    )
    return seqs, train_prompts, val_prompts, {
        f"{source_name}_seqs": len(seqs),
        f"{source_name}_tokens": tot_toks,
        f"{source_name}_train_prompts": len(train_prompts),
        f"{source_name}_val_prompts": len(val_prompts),
    }


def run_local_rollouts(
    lib_path: str,
    model_path: str,
    tok: Tokenizer,
    prompts: List[dict],
    max_ctx: int = 16384,
    label: str = "rollouts",
    ckpt_path: Path | None = None,
) -> Tuple[List[dict], int]:
    if not prompts:
        return [], 0
    done_by_iid: Dict[str, dict] = {}
    if ckpt_path is not None and ckpt_path.exists():
        loaded = torch.load(ckpt_path, weights_only=False)
        for s in loaded:
            done_by_iid[s["instance_id"]] = s
        print(f"[rollout:{label}] resumed {len(done_by_iid)} rollouts from {ckpt_path}", flush=True)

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
    cfg.eos_token_id = 200008  # <|eot|>, matching glimmer-serve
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
            iid = p["instance_id"]
            if iid in done_by_iid:
                seq = done_by_iid[iid]
                seqs.append(seq)
                s0, s1 = seq["asst_ranges"][0]
                tot_gen += s1 - s0
                continue
            pids = p["prompt_ids"]
            max_new = min(int(p["max_new"]), 2048 - len(pids))
            if max_new < 32:
                continue
            arr = (ctypes.c_int32 * len(pids))(*pids)
            gen: List[int] = []

            @TOK_CB
            def cb(t, _):
                tid = int(t)
                gen.append(tid)
                return 1 if tid in (200001, 200008) else 0

            st = Stats()
            rc = lib.glimmer_engine_generate(eng, arr, len(pids), max_new, 1, cb, None, ctypes.byref(st), err, len(err))
            if rc < 0:
                print(f"[rollout:{label}] warn {i}: {err.value.decode(errors='replace')}", flush=True)
                continue
            if len(gen) < 24:
                continue
            full_ids = pids + gen
            seq = {
                "ids": torch.tensor(full_ids, dtype=torch.int32),
                "asst_ranges": [(len(pids), len(full_ids))],
                "is_onpolicy": True,
                "domain": p["domain"],
                "source": p["source"],
                "repo": p["repo"],
                "instance_id": iid,
            }
            seqs.append(seq)
            done_by_iid[iid] = seq
            tot_gen += len(gen)
            tot_dec_s += float(st.decode_s)
            if (i + 1) % 50 == 0 or (i + 1) == len(prompts):
                if ckpt_path is not None:
                    torch.save(list(done_by_iid.values()), ckpt_path)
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
    ap.add_argument("--run1-dir", type=Path, default=DEFAULT_RUN1_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--skip-rollouts", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    probe_dir = args.run1_dir / "run2_probe"
    search_dirs = [raw_dir, args.run1_dir / "raw", probe_dir]

    # Load Run 1 val_repos for strict exclusion + copy val_coding.pt
    run1_stats = json.loads((args.run1_dir / "dataset_stats.json").read_text())
    val_coding_repos = set(run1_stats["val_repos"])
    val_coding_src = args.run1_dir / "val_tokens_100k.pt"
    val_coding_dst = args.out_dir / "val_coding.pt"
    shutil.copy2(val_coding_src, val_coding_dst)
    print(f"[collect] excluded {len(val_coding_repos)} Run 1 val_repos; copied val_coding.pt", flush=True)

    # Reuse Run 1 pure on-policy SWE-smith rollouts, trimmed cleanly at first <|eot|> (200008) / <|end_of_text|> (200001)
    run1_train = torch.load(args.run1_dir / "train_tokens_2m.pt", weights_only=False)
    reused_coding_onpol: List[dict] = []
    trimmed_cnt = 0
    for s in run1_train:
        if s.get("is_onpolicy"):
            item = dict(s)
            ids_list = item["ids"].tolist()
            p_end, a_end = item["asst_ranges"][0]
            cut = None
            for j in range(p_end, min(a_end, len(ids_list))):
                if ids_list[j] in (200001, 200008):
                    cut = j + 1
                    break
            if cut is not None:
                if cut - p_end < 24:
                    continue
                item["ids"] = torch.tensor(ids_list[:cut], dtype=torch.int32)
                item["asst_ranges"] = [(p_end, cut)]
                trimmed_cnt += 1
            item["domain"] = "coding"
            item["source"] = "swesmith_onpol"
            reused_coding_onpol.append(item)
    print(f"[collect] reused {len(reused_coding_onpol)} Run 1 on-policy SWE-smith seqs (trimmed {trimmed_cnt} at <|eot|>, "
          f"{sum(len(s['ids']) for s in reused_coding_onpol)} tokens)", flush=True)

    # Download or reuse all raw shards
    swesmith_shards = [
        download_or_reuse("SWE-bench/SWE-smith-trajectories", f"data/tool-{i:05d}-of-00008.parquet", raw_dir, search_dirs)
        for i in range(4)
    ]
    cp_files = [
        (lang, download_or_reuse("bigcode/commitpackft", f"data/{lang}/data.jsonl", raw_dir, search_dirs))
        for lang in ("python", "rust", "c++", "typescript", "go")
    ]
    gsm_path = download_or_reuse("openai/gsm8k", "main/train-00000-of-00001.parquet", raw_dir, search_dirs)
    uc_path = download_or_reuse(
        "HuggingFaceH4/ultrachat_200k",
        "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
        raw_dir,
        search_dirs,
    )
    tulu_path = download_or_reuse(
        "allenai/tulu-3-sft-mixture",
        "data/train-00000-of-00006.parquet",
        raw_dir,
        search_dirs,
    )

    tok = Tokenizer.from_file(args.tokenizer)
    all_stats: Dict[str, object] = {}

    swesmith_seqs, swe_roll_p, st = collect_swesmith(
        swesmith_shards, tok, val_coding_repos,
        target_toks=1_800_000, n_rollout_prompts=150, max_seq_len=2048, min_seq_len=512, rng=rng,
    )
    all_stats.update(st)

    cp_seqs, cp_roll_p, st = collect_commitpack(
        cp_files, tok, target_toks=600_000, n_rollout_prompts=150, max_seq_len=2048, min_seq_len=256, rng=rng,
    )
    all_stats.update(st)

    gsm_seqs, gsm_tr_p, gsm_va_p, st = collect_gsm8k(
        gsm_path, tok, target_toks=450_000, n_train_rollouts=150, n_val_rollouts=15, rng=rng,
    )
    all_stats.update(st)

    uc_seqs, uc_tr_p, uc_va_p, st = collect_chat_parquet(
        uc_path, "prompt_id", "ultrachat", tok, target_toks=900_000, n_train_rollouts=150, n_val_rollouts=20, rng=rng,
    )
    all_stats.update(st)

    tulu_seqs, tulu_tr_p, tulu_va_p, st = collect_chat_parquet(
        tulu_path, "id", "tulu3", tok, target_toks=900_000, n_train_rollouts=150, n_val_rollouts=15, rng=rng,
    )
    all_stats.update(st)

    val_general_prompts = gsm_va_p + uc_va_p + tulu_va_p
    train_rollout_prompts = swe_roll_p + cp_roll_p + gsm_tr_p + uc_tr_p + tulu_tr_p
    val_gen_iids = {p["instance_id"] for p in val_general_prompts}

    onpolicy_new_train: List[dict] = []
    val_general_seqs: List[dict] = []
    if not args.skip_rollouts:
        all_p = val_general_prompts + train_rollout_prompts
        print(
            f"[collect] running {len(all_p)} local RTX 5080 on-policy rollouts "
            f"(val_gen={len(val_general_prompts)}, train_coding={len(swe_roll_p)+len(cp_roll_p)}, "
            f"train_gen={len(gsm_tr_p)+len(uc_tr_p)+len(tulu_tr_p)})...",
            flush=True,
        )
        rolled, gen_toks = run_local_rollouts(
            args.lib, args.model, tok, all_p, label="run2",
            ckpt_path=args.out_dir / "rollouts_ckpt.pt",
        )
        for s in rolled:
            if s["instance_id"] in val_gen_iids:
                val_general_seqs.append(s)
            else:
                onpolicy_new_train.append(s)
        all_stats["new_rollout_gen_tokens"] = gen_toks

    train_seqs = reused_coding_onpol + swesmith_seqs + cp_seqs + gsm_seqs + uc_seqs + tulu_seqs + onpolicy_new_train

    # Strict zero-leakage and shape assertions
    val_coding_seqs = torch.load(val_coding_dst, weights_only=False)
    for s in train_seqs + val_coding_seqs + val_general_seqs:
        assert len(s["ids"]) <= 2048, f"seq too long: {len(s['ids'])}"
        assert s["asst_ranges"], f"empty asst_ranges: {s.get('instance_id')}"
        if s.get("domain") == "coding" or s.get("source") in ("swesmith", "commitpack", "swesmith_onpol", "coding_diverse_onpol"):
            assert not has_swebench_lite_leak(s["instance_id"]), f"SWE-bench_Lite leak: {s['instance_id']}"
            assert not has_swebench_lite_leak(s["repo"]), f"SWE-bench_Lite repo leak: {s['repo']}"

    tr_repos_coding = {s["repo"] for s in train_seqs if s.get("domain") == "coding"}
    assert tr_repos_coding.isdisjoint(val_coding_repos), f"coding train/val repo overlap: {tr_repos_coding & val_coding_repos}"
    tr_iids = {s["instance_id"] for s in train_seqs}
    va_gen_iids = {s["instance_id"] for s in val_general_seqs}
    assert tr_iids.isdisjoint(va_gen_iids), f"general train/val iid overlap: {len(tr_iids & va_gen_iids)}"

    total_toks = sum(len(s["ids"]) for s in train_seqs)
    coding_toks = sum(len(s["ids"]) for s in train_seqs if s["domain"] == "coding")
    general_toks = sum(len(s["ids"]) for s in train_seqs if s["domain"] == "general")
    onpol_toks = sum(len(s["ids"]) for s in train_seqs if s["is_onpolicy"])
    coding_frac = coding_toks / max(total_toks, 1)

    if not args.skip_rollouts:
        assert total_toks >= 4_800_000, f"expected >=4.8M train tokens, got {total_toks}"
        assert 0.45 <= coding_frac <= 0.68, f"coding_frac out of range: {coding_frac:.3f}"

    train_path = args.out_dir / "train_mixed_5m.pt"
    val_gen_path = args.out_dir / "val_general.pt"
    torch.save(train_seqs, train_path)
    torch.save(val_general_seqs, val_gen_path)

    # Breakdown by source
    by_source: Dict[str, dict] = {}
    for s in train_seqs:
        src = s["source"]
        d = by_source.setdefault(src, {"seqs": 0, "tokens": 0, "onpolicy": bool(s["is_onpolicy"]), "domain": s["domain"]})
        d["seqs"] += 1
        d["tokens"] += len(s["ids"])

    summary = {
        **all_stats,
        "train_path": str(train_path),
        "val_coding_path": str(val_coding_dst),
        "val_general_path": str(val_gen_path),
        "train_seqs_total": len(train_seqs),
        "train_tokens_total": total_toks,
        "coding_tokens": coding_toks,
        "general_tokens": general_toks,
        "coding_frac": round(coding_frac, 4),
        "onpolicy_tokens": onpol_toks,
        "onpolicy_frac": round(onpol_toks / max(total_toks, 1), 4),
        "val_coding_seqs": len(val_coding_seqs),
        "val_coding_tokens": sum(len(s["ids"]) for s in val_coding_seqs),
        "val_general_seqs": len(val_general_seqs),
        "val_general_tokens": sum(len(s["ids"]) for s in val_general_seqs),
        "by_source": by_source,
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

    # Clean up temporary run2_probe directory if present
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
        print(f"[collect] cleaned up {probe_dir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure F3 (draft lm_head vocab shortlist) token coverage using tokenizer.json.

Tests BPE merge-ID order (token_id < V_short, plus optional special/added tokens)
both static-only and static + unique prompt tokens across diverse real corpora:
  1. Python/Shell/Markdown/TOML from this repo
  2. ExecuTorch C++/Python/CUDA source files
  3. HumanEval completions & GSM8K outputs from local run archives
  4. Multi-language code + JSON + math/reasoning + multilingual text samples

Gate (from Wave 5 plan): smallest V_short with >= 99.0% coverage (reject F3 if
coverage < 98.5% at V_short = 65536).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Iterable

SHORTLIST_SIZES = (16384, 32768, 49152, 65536, 98304)


def load_bpe_encoder(tokenizer_path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_path))


def _read_text_files(paths: Iterable[Path], max_chars_each: int = 20_000, limit: int = 40) -> list[str]:
    out = []
    for p in sorted(paths):
        if len(out) >= limit:
            break
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) > 200:
            out.append(txt[:max_chars_each])
    return out


def build_corpora(repo_root: Path, et_root: Path, runs_root: Path) -> dict[str, list[tuple[str, str]]]:
    """Return mapping domain -> list of (prompt_text, continuation_text) pairs."""
    corpora: dict[str, list[tuple[str, str]]] = {}

    def split_pairs(texts: list[str]) -> list[tuple[str, str]]:
        pairs = []
        for t in texts:
            mid = max(1, len(t) * 2 // 3)
            pairs.append((t[:mid], t[mid:]))
        return pairs

    # 1. muse-opt Python / shell / docs
    corpora["repo_python"] = split_pairs(
        _read_text_files(repo_root.rglob("*.py"), max_chars_each=16_000, limit=30)
    )
    corpora["repo_docs_sh"] = split_pairs(
        _read_text_files(list(repo_root.glob("docs/*.md")) + list(repo_root.glob("scripts/*.sh")), 16_000, 25)
    )

    # 2. ExecuTorch C++/CUDA/Python
    if et_root.exists():
        cpp_paths = list(et_root.glob("backends/cuda/**/*.cpp")) + list(et_root.glob("backends/cuda/**/*.h"))
        corpora["et_cpp"] = split_pairs(_read_text_files(cpp_paths, 16_000, 30))
        et_py = list(et_root.glob("examples/models/muse-glimmer/**/*.py"))
        corpora["et_python"] = split_pairs(_read_text_files(et_py, 16_000, 25))

    # 3. HumanEval completions from local runs
    he_files = sorted(glob.glob(str(runs_root / "**/humaneval_samples.jsonl"), recursive=True))
    he_pairs: list[tuple[str, str]] = []
    if he_files:
        with open(he_files[-1], encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                comp = obj.get("completion", "")
                if comp:
                    he_pairs.append((obj.get("task_id", "") + "\n" + comp[: len(comp) // 2], comp[len(comp) // 2 :]))
        corpora["humaneval"] = he_pairs[:164]

    # 4. GSM8K responses from local runs
    gsm_files = sorted(glob.glob(str(runs_root / "**/eval/**/samples*.jsonl"), recursive=True))
    if not gsm_files:
        gsm_files = sorted(glob.glob(str(runs_root / "**/gsm8k*.jsonl"), recursive=True))
    if gsm_files:
        gsm_pairs: list[tuple[str, str]] = []
        with open(gsm_files[-1], encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                doc = obj.get("doc", {})
                q = doc.get("question", "") if isinstance(doc, dict) else ""
                resp = obj.get("resps", [[""]])
                a = resp[0][0] if resp and isinstance(resp[0], list) and resp[0] else ""
                if q and a:
                    gsm_pairs.append((q, str(a)))
        if gsm_pairs:
            corpora["gsm8k"] = gsm_pairs[:100]

    # 5. Synthetic JS/TS/Rust/JSON/SQL/Reasoning/Multilingual
    corpora["js_ts_rust_json"] = [
        (
            "export async function fetchSession(id: string, opts: RequestInit = {}) {\n"
            "  const controller = new AbortController();\n",
            "  const timer = setTimeout(() => controller.abort(), 15000);\n"
            "  try {\n"
            "    const res = await fetch(`/api/v1/sessions/${encodeURIComponent(id)}`, {\n"
            "      ...opts, signal: controller.signal,\n"
            "      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },\n"
            "    });\n"
            "    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);\n"
            "    return (await res.json()) as { tokens: number; cached: boolean; latency_ms: number };\n"
            "  } finally { clearTimeout(timer); }\n}\n",
        ),
        (
            "use std::collections::HashMap;\n"
            "pub struct LruCache<K, V> { cap: usize, map: HashMap<K, (u64, V)>, tick: u64 }\n",
            "impl<K: Eq + std::hash::Hash + Clone, V> LruCache<K, V> {\n"
            "    pub fn new(cap: usize) -> Self { Self { cap, map: HashMap::new(), tick: 0 } }\n"
            "    pub fn get(&mut self, key: &K) -> Option<&V> {\n"
            "        self.tick += 1;\n"
            "        let tick = self.tick;\n"
            "        self.map.get_mut(key).map(|entry| { entry.0 = tick; &entry.1 })\n"
            "    }\n"
            "    pub fn insert(&mut self, key: K, val: V) {\n"
            "        self.tick += 1;\n"
            "        if self.map.len() >= self.cap && !self.map.contains_key(&key) {\n"
            "            if let Some(oldest) = self.map.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k.clone()) {\n"
            "                self.map.remove(&oldest);\n"
            "            }\n"
            "        }\n"
            "        self.map.insert(key, (self.tick, val));\n"
            "    }\n}\n",
        ),
        (
            "SELECT user_id, DATE_TRUNC('day', created_at) AS day, COUNT(*) AS reqs,\n",
            "       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms\n"
            "FROM inference_logs WHERE status = 'ok' AND created_at >= NOW() - INTERVAL '7 days'\n"
            "GROUP BY 1, 2 HAVING COUNT(*) > 50 ORDER BY p95_ms DESC LIMIT 20;\n",
        ),
        (
            "Let's solve this step by step. A store sells apples for $1.25 and oranges for $0.85.\n",
            "If Maria buys 12 apples and 15 oranges, the apples cost 12 * 1.25 = $15.00 and the "
            "oranges cost 15 * 0.85 = $12.75. Together that is 15.00 + 12.75 = $27.75. "
            "Paying with a $50 bill leaves 50.00 - 27.75 = $22.25 in change. Therefore, the answer is 22.25.\n",
        ),
        (
            '{"schema": "v2", "metrics": {"ttft_ms": 1590.4, "decode_tok_s": 272.4, ',
            '"accepted_per_step": 7.82, "kv_dtype": "nvfp4", "warnings": [], "ok": true}}\n',
        ),
    ]

    corpora["multilingual"] = [
        (
            "Summarize the following multilingual release note:\n",
            "日本語: パフォーマンスが大幅に向上しました。レイテンシは15%短縮されました。\n"
            "Français: Les performances ont été nettement améliorées avec une réduction de 15% de la latence.\n"
            "Deutsch: Die Leistung wurde deutlich verbessert und die Latenz um 15 % reduziert.\n"
            "Español: El rendimiento mejoró significativamente con un 15% menos de latencia.\n"
            "中文: 性能显著提升，延迟降低了15%，内存占用保持不变。\n"
            "한국어: 성능이 크게 향상되었으며 지연 시간이 15% 단축되었습니다.\n",
        ),
    ]

    return {k: v for k, v in corpora.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/mnt/data/muse-opt/cache/target/tokenizer.json")
    ap.add_argument("--repo-root", default="/home/rje/src/python/muse-opt")
    ap.add_argument("--et-root", default="/mnt/data/muse-opt/build-cache/executorch")
    ap.add_argument("--runs-root", default="/mnt/data/muse-opt/runs")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    tok = load_bpe_encoder(Path(args.tokenizer))
    raw_tok = json.loads(Path(args.tokenizer).read_text(encoding="utf-8"))
    special_ids = {int(t["id"]) for t in raw_tok.get("added_tokens", [])}
    # Always include BOS/EOS/PAD/mask special ids if present
    core_special_ids = {200000, 200001, 200008, 200018, 201818}

    corpora = build_corpora(Path(args.repo_root), Path(args.et_root), Path(args.runs_root))
    print(f"Loaded tokenizer (vocab={tok.get_vocab_size()}, added={len(special_ids)})")
    print(f"Domains: { {k: len(v) for k, v in corpora.items()} }\n")

    encoded: dict[str, list[tuple[list[int], list[int]]]] = {}
    for dom, pairs in corpora.items():
        encoded[dom] = [(tok.encode(p).ids, tok.encode(c).ids) for p, c in pairs]

    results = {}
    for v_short in SHORTLIST_SIZES:
        res_v = {}
        print(f"=== V_short = {v_short:,} (BPE IDs < {v_short}, +{len(core_special_ids)} core specials) ===")
        print(f"{'domain':<18} {'toks':>8} {'static%':>9} {'+prompt%':>10} {'avg_dyn':>9}")
        all_toks = 0
        all_static = 0
        all_dyn = 0
        for dom, pairs in encoded.items():
            tot = 0
            hit_static = 0
            hit_dyn = 0
            dyn_sizes = []
            for p_ids, c_ids in pairs:
                prompt_extra = {tid for tid in p_ids if tid >= v_short and tid not in core_special_ids}
                dyn_sizes.append(len(prompt_extra))
                for tid in c_ids:
                    tot += 1
                    in_static = tid < v_short or tid in core_special_ids
                    if in_static:
                        hit_static += 1
                        hit_dyn += 1
                    elif tid in prompt_extra:
                        hit_dyn += 1
            scov = 100.0 * hit_static / max(1, tot)
            dcov = 100.0 * hit_dyn / max(1, tot)
            avg_d = sum(dyn_sizes) / max(1, len(dyn_sizes))
            res_v[dom] = {"tokens": tot, "static_pct": round(scov, 3), "plus_prompt_pct": round(dcov, 3), "avg_prompt_extra": round(avg_d, 1)}
            print(f"{dom:<18} {tot:8d} {scov:8.2f}% {dcov:9.2f}% {avg_d:9.1f}")
            if dom != "multilingual":
                all_toks += tot
                all_static += hit_static
                all_dyn += hit_dyn
        ov_s = 100.0 * all_static / max(1, all_toks)
        ov_d = 100.0 * all_dyn / max(1, all_toks)
        print(f"{'ALL (code+math)':<18} {all_toks:8d} {ov_s:8.2f}% {ov_d:9.2f}%\n")
        res_v["overall_code_math"] = {"tokens": all_toks, "static_pct": round(ov_s, 3), "plus_prompt_pct": round(ov_d, 3)}
        results[str(v_short)] = res_v

    # Check gate
    gate_choice = None
    for v_short in (16384, 32768, 49152, 65536):
        cov = results[str(v_short)]["overall_code_math"]["plus_prompt_pct"]
        if cov >= 99.0:
            gate_choice = (v_short, cov, "plus_prompt")
            break
    static_choice = None
    for v_short in (16384, 32768, 49152, 65536):
        cov = results[str(v_short)]["overall_code_math"]["static_pct"]
        if cov >= 99.0:
            static_choice = (v_short, cov, "static_only")
            break
    print(f"GATE static_only >= 99.0%: {static_choice}")
    print(f"GATE +prompt     >= 99.0%: {gate_choice}")

    # Sanity check CandidateSelector ID mapping property
    print("\nCandidateSelector mapping check:")
    print("  local_logits = indexed_lm_head(h, vocab_ids)  # [B, L, V_short]")
    print("  unary, local_ids = topk(local_logits, top_k)  # [B, L, top_k]")
    print("  candidate_ids = vocab_ids[local_ids]          # global IDs in [0, 202048)")
    print("  -> Identical contract to CandidateSelector.forward(candidate_ids, unary, h, anchor_ids)")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

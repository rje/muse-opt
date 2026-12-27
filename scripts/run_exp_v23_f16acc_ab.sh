#!/usr/bin/env bash
# Same-host A/B benchmark for native v23: GLIMMER_PREFILL_F16ACC=0 (f32acc) vs 1 (f16acc, default).
# Works across RTX 5090 (sm_120: 128K/240K/480K needles + 5 prompts + MATH-500 L5 n=32)
# and quick arch checks on RTX 4090 (sm_89) / RTX 3090 (sm_86: 128K needle + 5 prompts).
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo '[ab] {"step": 5, "stage": "env_info"}'
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.graphics,clocks.max.mem,power.limit,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

PTD_PATH="${GLIMMER_PTD_PATH:-/opt/models/hf-sm120/sm120/aoti_cuda_blob.ptd}"
TOK_PATH="${GLIMMER_TOK_PATH:-/opt/models/hf-sm120/tokenizer.json}"
if [ ! -f "$PTD_PATH" ] || [ ! -f "$TOK_PATH" ]; then
  echo '[ab] {"step": 15, "stage": "download_hf_sm120"}'
  python3 -m pip install -q --break-system-packages huggingface_hub hf_xet || python3 -m pip install -q huggingface_hub hf_xet || true
  mkdir -p /opt/models/hf-sm120
  python3 - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA", filename="sm120/aoti_cuda_blob.ptd", local_dir="/opt/models/hf-sm120")
hf_hub_download(repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4", filename="tokenizer.json", local_dir="/opt/models/hf-sm120")
PY
fi

ENGINE_SO="${ENGINE_SO:-${DATA_DIR:-/workspace/data}/engine/libglimmer_engine.so}"
export ENGINE_SO PTD_PATH TOK_PATH REPO_ROOT RUN_DIR
sha256sum "$ENGINE_SO" | tee "$RUN_DIR/engine_sha256.txt"

echo '[ab] {"step": 30, "stage": "run_f16acc_ab"}'
python3 -u - <<'PY' 2>&1 | tee "$RUN_DIR/ab.log"
import json, os, pathlib, subprocess, sys

worker = r'''
import ctypes, json, os, pathlib, re

ptd = os.environ["PTD_PATH"].encode()
tok_json = json.loads(pathlib.Path(os.environ["TOK_PATH"]).read_text())
vocab = tok_json["model"]["vocab"]
id2 = {i: s for s, i in vocab.items()}
for add in tok_json.get("added_tokens", []):
    id2[add["id"]] = add["content"]
def decode_ids(ids):
    return "".join(id2.get(t, f"<{t}>") for t in ids).replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")

allowed = {'Ġ', 'Ċ', 'ċ', 'ĉ', 'č'}
hi_list = sorted({i for s, i in vocab.items() if i < 200000 and all(ord(c) < 128 or c in allowed for c in s)} | set(range(200000, 202048)))
hi_arr = (ctypes.c_int32 * len(hi_list))(*hi_list)
data = json.loads((pathlib.Path(os.environ["REPO_ROOT"]) / "scripts/native_5090_prompts.json").read_text())
prompts, nd = data["prompts"], data["needle"]
quick = os.environ.get("GLIMMER_QUICK_ARCH", "0") == "1"
tree_sz = int(os.environ.get("GLIMMER_TREE", "16" if quick else "32"))
sam_on = int(os.environ.get("GLIMMER_SAM", "0" if quick else "1"))

lib = ctypes.CDLL(os.environ["ENGINE_SO"])
class Cfg(ctypes.Structure):
    _fields_ = [("ptd_path", ctypes.c_char_p), ("max_ctx", ctypes.c_int32), ("offload_mlps", ctypes.c_int32),
                ("kv_dtype", ctypes.c_int32), ("use_tidal", ctypes.c_int32), ("tidal_topk", ctypes.c_int32),
                ("use_draft_graph", ctypes.c_int32), ("eos_token_id", ctypes.c_int32), ("sam_in_tree", ctypes.c_int32),
                ("tree_size", ctypes.c_int32), ("use_pdl", ctypes.c_int32), ("_reserved", ctypes.c_int32 * 1)]
class Stats(ctypes.Structure):
    _fields_ = [("prompt_tokens", ctypes.c_int32), ("generated_tokens", ctypes.c_int32),
                ("draft_steps", ctypes.c_int32), ("hit_eos", ctypes.c_int32),
                ("load_s", ctypes.c_double), ("prefill_s", ctypes.c_double), ("decode_s", ctypes.c_double),
                ("avg_accept", ctypes.c_double), ("avg_draft_ms", ctypes.c_double), ("avg_target_ms", ctypes.c_double),
                ("reused_prompt_tokens", ctypes.c_int32), ("_reserved", ctypes.c_int32)]
CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p)
lib.glimmer_default_config.argtypes = [ctypes.c_char_p]; lib.glimmer_default_config.restype = Cfg
lib.glimmer_engine_create_with_shortlist.argtypes = [ctypes.POINTER(Cfg), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
lib.glimmer_engine_create_with_shortlist.restype = ctypes.c_void_p
lib.glimmer_engine_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, CB, ctypes.c_void_p, ctypes.POINTER(Stats), ctypes.c_char_p, ctypes.c_size_t]
lib.glimmer_engine_destroy.argtypes = [ctypes.c_void_p]
lib.glimmer_engine_vram_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]

def make_eng(max_ctx, tree, sam, eos):
    cfg = lib.glimmer_default_config(ptd)
    cfg.max_ctx = max_ctx; cfg.offload_mlps = 0; cfg.kv_dtype = 1; cfg.use_tidal = 1
    cfg.tree_size = tree; cfg.sam_in_tree = sam; cfg.use_pdl = 1; cfg.eos_token_id = eos
    err = ctypes.create_string_buffer(512)
    eng = lib.glimmer_engine_create_with_shortlist(ctypes.byref(cfg), hi_arr, len(hi_list), err, 512)
    assert eng, err.value.decode(errors="replace")
    return eng, err

res = {"prompts": {}, "needles": {}, "math": {}}
eng, err = make_eng(131072 if quick else 262144, tree_sz, sam_on, 200001)
used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
res["vram_gib"] = round(used.value / 1e9, 2)
w = prompts["PROSE"]; st = Stats()
for _ in range(2):
    lib.glimmer_engine_generate(eng, (ctypes.c_int32*len(w))(*w), len(w), 128, 1, CB(lambda t,_:0), None, ctypes.byref(st), err, 512)
res["load_s"] = round(st.load_s, 3)
for k, ids in prompts.items():
    g = []; s = Stats()
    rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32*len(ids))(*ids), len(ids), 384, 1, CB(lambda t,_:(g.append(int(t)),0)[1]), None, ctypes.byref(s), err, 512)
    assert rc == 0, err.value.decode()
    tps = (s.generated_tokens - 1) / max(s.decode_s, 1e-6)
    res["prompts"][k] = {"tok_s": round(tps, 1), "acc": round(s.avg_accept, 2), "draft_ms": round(s.avg_draft_ms, 2), "target_ms": round(s.avg_target_ms, 2)}
lib.glimmer_engine_destroy(eng)

# Needles
needle_specs = [("128k", 130000, 131072)] if quick else [("128k", 130000, 140000), ("240k", 245760, 262144), ("480k", 480000, 491520)]
for nname, target_toks, mctx in needle_specs:
    f_ids = nd["filler"]
    reps = max(1, (target_toks - len(nd["prefix"]) - len(nd["needle"]) - len(nd["suffix"])) // len(f_ids))
    half = reps // 2
    n_ids = (nd["prefix"] + f_ids * half + nd["needle"] + f_ids * (reps - half) + nd["suffix"])[:target_toks]
    eng, err = make_eng(mctx, 16, 0, 200001)
    used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
    lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
    g = []; s = Stats()
    rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32*len(n_ids))(*n_ids), len(n_ids), 128, 0, CB(lambda t,_:(g.append(int(t)),0)[1]), None, ctypes.byref(s), err, 512)
    assert rc == 0, err.value.decode()
    txt = decode_ids(g)
    res["needles"][nname] = {
        "pass": nd["expected"] in txt, "prefill_tok_s": round(len(n_ids)/max(s.prefill_s,1e-6), 1),
        "prefill_s": round(s.prefill_s, 2), "decode_tok_s": round((s.generated_tokens-1)/max(s.decode_s,1e-6), 1),
        "draft_ms": round(s.avg_draft_ms, 2), "target_ms": round(s.avg_target_ms, 2),
        "vram_gib": round(used.value/1e9, 2), "txt": txt[:80],
    }
    lib.glimmer_engine_destroy(eng)

# MATH-500 L5 (n=32, max_new=1536) on full 5090 runs
if not quick:
    math_rows = json.loads((pathlib.Path(os.environ["REPO_ROOT"]) / "scripts/eval_math32_prompts.json").read_text())
    def norm_ans(s):
        s = s.strip().replace("$", "").replace(",", "").replace(" ", "").replace("\\left", "").replace("\\right", "")
        s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        return s.strip(".")
    def extract_boxed(t):
        idx = t.rfind("\\boxed{")
        if idx < 0: return ""
        d = 0; i = idx + 7
        for j in range(i, len(t)):
            if t[j] == "{": d += 1
            elif t[j] == "}":
                if d == 0: return t[i:j]
                d -= 1
        return ""
    eng, err = make_eng(32768, 32, 1, 200008)
    ok = 0; empty = 0; rows_out = []
    for r in math_rows:
        ids = r["ids"]; g = []; s = Stats()
        rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32*len(ids))(*ids), len(ids), 1536, 1, CB(lambda t,_:(g.append(int(t)),0)[1]), None, ctypes.byref(s), err, 512)
        assert rc == 0, err.value.decode()
        txt = decode_ids(g)
        pred = norm_ans(extract_boxed(txt))
        gold = norm_ans(r["answer"])
        if not pred: empty += 1
        hit = bool(pred) and (pred == gold)
        if hit: ok += 1
        rows_out.append({"id": r.get("id", len(rows_out)), "hit": hit, "pred": pred[:32], "gold": gold[:32], "gen": s.generated_tokens})
    res["math"] = {"correct": ok, "total": len(math_rows), "empty": empty, "pct": round(100.0 * ok / max(len(math_rows), 1), 1), "rows": rows_out}
    lib.glimmer_engine_destroy(eng)

print("JSON:" + json.dumps(res))
'''

summary = {}
for tag, val in [("f16acc0_f32", "0"), ("f16acc1_v23", "1")]:
    env = os.environ.copy(); env["GLIMMER_PREFILL_F16ACC"] = val
    print(f"\n=== RUNNING {tag} ===", flush=True)
    p = subprocess.run([sys.executable, "-c", worker], env=env, capture_output=True, text=True, check=True)
    for l in p.stdout.splitlines():
        if l.startswith("JSON:"):
            summary[tag] = json.loads(l[5:])
    d = summary[tag]
    print(f"  VRAM={d['vram_gib']} GB load={d['load_s']}s", flush=True)
    for nm, v in d["needles"].items():
        print(f"  nd_{nm}: pass={v['pass']} prefill={v['prefill_tok_s']} tok/s ({v['prefill_s']}s) dec={v['decode_tok_s']} vram={v['vram_gib']} GB", flush=True)
    for k, v in d["prompts"].items():
        print(f"  {k:12s}: {v['tok_s']} tok/s acc={v['acc']} d={v['draft_ms']}ms t={v['target_ms']}ms", flush=True)
    if d["math"]:
        print(f"  MATH-500 L5: {d['math']['correct']}/{d['math']['total']} ({d['math']['pct']}%, empty={d['math']['empty']})", flush=True)

pathlib.Path(os.environ["RUN_DIR"], "f16acc_ab_summary.json").write_text(json.dumps(summary, indent=2))
print("DONE f16acc_ab_summary.json", flush=True)
PY
echo '[ab] {"step": 100, "stage": "done"}'

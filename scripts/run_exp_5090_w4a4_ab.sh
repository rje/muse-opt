#!/usr/bin/env bash
# Same-host RTX 5090 A/B benchmark for native v21: o_proj & qkv_proj W4A4 vs base (o=W4A16, qkv=W4A8).
# Tests 128K/240K/480K needles, 5 coding/reasoning prompts, and 32 pre-tokenized MATH-500 L5 problems.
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

echo '[ab] {"step": 30, "stage": "run_ab_matrix"}'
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
math_rows = json.loads((pathlib.Path(os.environ["REPO_ROOT"]) / "scripts/eval_math32_prompts.json").read_text())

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
# 1) tree32+SAM 5 prompts
eng, err = make_eng(262144, 32, 1, 200001)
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

# 2) Needles 128K, 240K, 480K
for nname, target_toks, mctx in [("128k", 130000, 140000), ("240k", 245760, 262144), ("480k", 480000, 491520)]:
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

# 3) 32 MATH-500 L5 problems (max_new=1536, eos=<|eot|>)
def last_boxed(s):
    idx = s.rfind(r"\boxed{")
    if idx < 0: return ""
    i = idx + 7; d = 1
    while i < len(s) and d > 0:
        if s[i] == "{": d += 1
        elif s[i] == "}": d -= 1
        i += 1
    return s[idx+7:i-1].strip()
def norm(s): return re.sub(r"\s+|\\left|\\right|\\text\{|\$|,|\\!", "", s).rstrip("}")
eng, err = make_eng(4096, 32, 1, 200008)
ok = 0; tot_g = 0; tot_d = 0.0; details = []
for r in math_rows:
    ids = r["ids"]; g = []; s = Stats()
    rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32*len(ids))(*ids), len(ids), 1536, 0, CB(lambda t,_:(g.append(int(t)),0)[1]), None, ctypes.byref(s), err, 512)
    assert rc == 0, err.value.decode()
    pred = last_boxed(decode_ids(g))
    m = (norm(pred) == norm(r["answer"]))
    if m: ok += 1
    details.append({"id": r["id"], "ok": m, "pred": pred[:24], "gold": r["answer"][:24]})
    tot_g += max(0, s.generated_tokens - 1); tot_d += s.decode_s
lib.glimmer_engine_destroy(eng)
res["math"] = {"ok": ok, "total": len(math_rows), "pct": round(ok/len(math_rows)*100, 1), "dec_tok_s": round(tot_g/max(tot_d,1e-6), 1), "details": details}
print("JSON:" + json.dumps(res))
'''

arms = [
    ("base_o16_qkv8", {"GLIMMER_PREFILL_O": "a16", "GLIMMER_PREFILL_QKV": "a8"}),
    ("o_a4_gs1",      {"GLIMMER_PREFILL_O": "a4",  "GLIMMER_PREFILL_QKV": "a8", "GLIMMER_AGS": "1.0"}),
    ("both_a4_gs1",   {"GLIMMER_PREFILL_O": "a4",  "GLIMMER_PREFILL_QKV": "a4", "GLIMMER_AGS": "1.0"}),
]
all_res = {}
for idx, (name, extra) in enumerate(arms):
    env = os.environ.copy(); env.update(extra)
    print(f"\n=== ARM {name} ===", flush=True)
    p = subprocess.run([sys.executable, "-c", worker], env=env, capture_output=True, text=True, check=True)
    r = json.loads([l for l in p.stdout.splitlines() if l.startswith("JSON:")][-1][5:])
    all_res[name] = r
    print(f"  load={r['load_s']}s vram={r['vram_gib']}GB", flush=True)
    for k, v in r["prompts"].items():
        print(f"  {k:11s}: {v['tok_s']:6.1f} tok/s | acc={v['acc']:5.2f} d={v['draft_ms']:.2f} t={v['target_ms']:.2f}", flush=True)
    for nk, nv in r["needles"].items():
        print(f"  needle_{nk}: {'PASS' if nv['pass'] else 'FAIL'} | pref={nv['prefill_tok_s']} tok/s ({nv['prefill_s']}s) | dec={nv['decode_tok_s']} d={nv['draft_ms']} t={nv['target_ms']} | vram={nv['vram_gib']}GB", flush=True)
    m = r["math"]
    print(f"  MATH-500 L5: {m['ok']}/{m['total']} ({m['pct']}%) | dec={m['dec_tok_s']} tok/s", flush=True)
    step = 50 + idx * 15
    print(f'[ab] {{"step": {step}, "stage": "{name}"}}', flush=True)

out_p = pathlib.Path(os.environ["RUN_DIR"]) / "w4a4_ab_summary.json"
out_p.write_text(json.dumps(all_res, indent=2) + "\n")
print("WROTE", out_p, flush=True)
PY
echo '[ab] {"step": 100, "stage": "done"}'
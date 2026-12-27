#!/usr/bin/env bash
# RTX 5090 benchmark of the universal zero-Python cross-platform native engine
# (`libglimmer_engine.so`, sm_86;89;120a) loading `v1.4-frontier` (`f7`) from HuggingFace.
# Zero `tokenizers` dependency at runtime: uses pre-tokenized `scripts/native_5090_prompts.json`
# and stdlib JSON decoding of `tokenizer.json`.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo '[bench] {"step": 5, "stage": "env_info"}'
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.graphics,clocks.max.mem,power.limit,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 10, "stage": "install_hf"}'
export DEBIAN_FRONTEND=noninteractive
if [ -z "${GLIMMER_PTD_PATH:-}" ]; then
  python3 -m pip install -q --break-system-packages huggingface_hub hf_xet || python3 -m pip install -q huggingface_hub hf_xet || true
fi

echo '[bench] {"step": 20, "stage": "locate_native_engine"}'
ENGINE_SO="${ENGINE_SO:-}"
if [ -z "$ENGINE_SO" ]; then
  for cand in \
    "${DATA_DIR:-/workspace/data}/engine/libglimmer_engine.so" \
    "$REPO_ROOT/data/engine/libglimmer_engine.so" \
    "/root/data/engine/libglimmer_engine.so" \
    "/workspace/engine/libglimmer_engine.so" \
    "/tmp/glimmer-build/libglimmer_engine.so"; do
    if [ -f "$cand" ]; then
      ENGINE_SO="$cand"
      break
    fi
  done
fi
if [ -z "$ENGINE_SO" ]; then
  echo "Prebuilt libglimmer_engine.so not found; building from source..."
  apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake ninja-build build-essential || true
  cmake -S "$REPO_ROOT/native/glimmer-engine" -B /tmp/glimmer-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89;120a" > "$RUN_DIR/cmake.log" 2>&1
  cmake --build /tmp/glimmer-build --target glimmer_engine -j "$(nproc)" >> "$RUN_DIR/cmake.log" 2>&1
  ENGINE_SO="/tmp/glimmer-build/libglimmer_engine.so"
fi
export ENGINE_SO
echo "Using ENGINE_SO=$ENGINE_SO"
ls -lh "$ENGINE_SO"
ldd "$ENGINE_SO" | tee "$RUN_DIR/ldd.txt" || true
sha256sum "$ENGINE_SO" | tee "$RUN_DIR/engine_sha256.txt"
if [ -f "$(dirname "$ENGINE_SO")/bench_3090_bf16mma" ]; then
  chmod +x "$(dirname "$ENGINE_SO")/bench_3090_bf16mma"
  echo '[bench] {"step": 25, "stage": "bf16mma_microbench"}'
  "$(dirname "$ENGINE_SO")/bench_3090_bf16mma" | tee "$RUN_DIR/bf16mma_bench.txt"
fi

echo '[bench] {"step": 40, "stage": "download_hf_sm120_f7"}'
PTD_PATH="${GLIMMER_PTD_PATH:-/opt/models/hf-sm120/sm120/aoti_cuda_blob.ptd}"
TOK_PATH="${GLIMMER_TOK_PATH:-/opt/models/hf-sm120/tokenizer.json}"
if [ ! -f "$PTD_PATH" ] || [ ! -f "$TOK_PATH" ]; then
  mkdir -p /opt/models/hf-sm120
  python3 - <<'PY'
from huggingface_hub import hf_hub_download
p_ptd = hf_hub_download(
    repo_id="rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA",
    filename="sm120/aoti_cuda_blob.ptd",
    local_dir="/opt/models/hf-sm120",
)
p_tok = hf_hub_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    filename="tokenizer.json",
    local_dir="/opt/models/hf-sm120",
)
print("PTD:", p_ptd, "TOK:", p_tok, flush=True)
PY
fi
export PTD_PATH TOK_PATH PROMPTS_JSON="$REPO_ROOT/scripts/native_5090_prompts.json"

echo '[bench] {"step": 65, "stage": "bench_native_5090"}'
(set -o pipefail; RUN_DIR="$RUN_DIR" python3 -u - <<'PY' 2>&1 | tee "$RUN_DIR/bench.log"
import ctypes, json, os, pathlib

rd = pathlib.Path(os.environ["RUN_DIR"])
ptd = os.environ["PTD_PATH"].encode()
tok_json = json.loads(pathlib.Path(os.environ["TOK_PATH"]).read_text())
vocab = tok_json["model"]["vocab"]
id2tok = {i: s for s, i in vocab.items()}
for add in tok_json.get("added_tokens", []):
    id2tok[add["id"]] = add["content"]
def decode_ids(ids):
    return "".join(id2tok.get(t, f"<{t}>") for t in ids).replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")

data = json.loads(pathlib.Path(os.environ["PROMPTS_JSON"]).read_text())
prompts = data["prompts"]
nd = data["needle"]
allowed = {'Ġ', 'Ċ', 'ċ', 'ĉ', 'č'}
hi_list = sorted({i for s, i in vocab.items() if i < 200000 and all(ord(c) < 128 or c in allowed for c in s)} | set(range(200000, 202048)))
hi_arr = (ctypes.c_int32 * len(hi_list))(*hi_list)
local_smoke = os.environ.get("GLIMMER_LOCAL_SMOKE", "0") == "1"
offload = int(os.environ.get("GLIMMER_OFFLOAD", "0"))

lib = ctypes.CDLL(os.environ["ENGINE_SO"])
class Cfg(ctypes.Structure):
    _fields_ = [
        ("ptd_path", ctypes.c_char_p), ("max_ctx", ctypes.c_int32), ("offload_mlps", ctypes.c_int32),
        ("kv_dtype", ctypes.c_int32), ("use_tidal", ctypes.c_int32), ("tidal_topk", ctypes.c_int32),
        ("use_draft_graph", ctypes.c_int32), ("eos_token_id", ctypes.c_int32), ("sam_in_tree", ctypes.c_int32),
        ("tree_size", ctypes.c_int32), ("use_pdl", ctypes.c_int32), ("_reserved", ctypes.c_int32 * 1),
    ]
class Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32), ("generated_tokens", ctypes.c_int32),
        ("draft_steps", ctypes.c_int32), ("hit_eos", ctypes.c_int32),
        ("load_s", ctypes.c_double), ("prefill_s", ctypes.c_double), ("decode_s", ctypes.c_double),
        ("avg_accept", ctypes.c_double), ("avg_draft_ms", ctypes.c_double), ("avg_target_ms", ctypes.c_double),
        ("reused_prompt_tokens", ctypes.c_int32), ("_reserved", ctypes.c_int32),
    ]
CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p)
lib.glimmer_default_config.argtypes = [ctypes.c_char_p]
lib.glimmer_default_config.restype = Cfg
lib.glimmer_engine_create.argtypes = [ctypes.POINTER(Cfg), ctypes.c_char_p, ctypes.c_size_t]
lib.glimmer_engine_create.restype = ctypes.c_void_p
has_shortlist = hasattr(lib, "glimmer_engine_create_with_shortlist")
if has_shortlist:
    lib.glimmer_engine_create_with_shortlist.argtypes = [ctypes.POINTER(Cfg), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
    lib.glimmer_engine_create_with_shortlist.restype = ctypes.c_void_p
    print(f"Using split lm_head shortlist: {len(hi_list)} tokens", flush=True)
lib.glimmer_engine_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, CB, ctypes.c_void_p, ctypes.POINTER(Stats), ctypes.c_char_p, ctypes.c_size_t]
lib.glimmer_engine_generate.restype = ctypes.c_int32
lib.glimmer_engine_vram_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
lib.glimmer_engine_destroy.argtypes = [ctypes.c_void_p]

def make_engine(cfg, err):
    if has_shortlist:
        return lib.glimmer_engine_create_with_shortlist(ctypes.byref(cfg), hi_arr, len(hi_list), err, 512)
    return lib.glimmer_engine_create(ctypes.byref(cfg), err, 512)

noop = CB(lambda t, _: 0)
results = {}
arms = [
    ("lin16_pdl_262k", 4096 if local_smoke else 262144, 16, 0, 1),
]
if not local_smoke and os.environ.get("GLIMMER_QUICK_ARCH", "0") != "1":
    arms += [
        ("tree32_pdl_262k", 262144, 32, 0, 1),
        ("tree32_sam_pdl_262k", 262144, 32, 1, 1),
        ("lin16_nopdl_131k", 131072, 16, 0, 0),
    ]
    if os.environ.get("GLIMMER_TEST_TREE64", "0") == "1":
        arms += [("tree64_sam_pdl_262k", 262144, 64, 1, 1)]
elif os.environ.get("GLIMMER_QUICK_ARCH", "0") == "1":
    arms = [
        ("lin16_pdl_131k", 131072, 16, 0, 1),
        ("tree32_pdl_131k", 131072, 32, 0, 1),
    ]

for arm_name, max_ctx, tree, sam, pdl in arms:
    cfg = lib.glimmer_default_config(ptd)
    cfg.max_ctx = max_ctx; cfg.offload_mlps = offload; cfg.kv_dtype = 1; cfg.use_tidal = 1
    cfg.tree_size = tree; cfg.sam_in_tree = sam; cfg.use_pdl = pdl
    err = ctypes.create_string_buffer(512)
    eng = make_engine(cfg, err)
    assert eng, err.value.decode(errors="replace")
    used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
    lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
    wids = prompts["PROSE"]
    st = Stats()
    for _ in range(1 if local_smoke else 2):
        rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(wids))(*wids), len(wids), 160, 1, noop, None, ctypes.byref(st), err, 512)
        assert rc == 0, f"warmup failed rc={rc}: {err.value.decode(errors='replace')}"
    arm_out = {"load_s": round(st.load_s, 3), "vram_gib": round(used.value / 1e9, 2), "vram_total_gib": round(total.value / 1e9, 2), "cases": {}}
    print(f"\n=== {arm_name} load={st.load_s:.2f}s vram={used.value/1e9:.2f}/{total.value/1e9:.2f} GB ===", flush=True)
    for k, ids in prompts.items():
        gen = []
        cb = CB(lambda t, _: (gen.append(t), 0)[1])
        st = Stats()
        rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(ids))(*ids), len(ids), 160 if local_smoke else 384, 1, cb, None, ctypes.byref(st), err, 512)
        assert rc == 0, err.value.decode(errors="replace")
        tps = (st.generated_tokens - 1) / max(st.decode_s, 1e-6)
        arm_out["cases"][k] = {
            "tok_s": round(tps, 2), "gen": st.generated_tokens, "acc": round(st.avg_accept, 2),
            "draft_ms": round(st.avg_draft_ms, 2), "target_ms": round(st.avg_target_ms, 2),
            "step_ms": round(st.avg_draft_ms + st.avg_target_ms, 2),
            "preview": decode_ids(gen)[:120],
        }
        print(f"  {k:11s}: {tps:6.1f} tok/s | acc={st.avg_accept:5.2f} draft={st.avg_draft_ms:4.2f}ms target={st.avg_target_ms:5.2f}ms step={st.avg_draft_ms+st.avg_target_ms:5.2f}ms", flush=True)
    if "EDIT" in prompts:
        cfg_eot = lib.glimmer_default_config(ptd)
        cfg_eot.max_ctx = max_ctx; cfg_eot.offload_mlps = offload; cfg_eot.kv_dtype = 1; cfg_eot.use_tidal = 1
        cfg_eot.tree_size = tree; cfg_eot.sam_in_tree = sam; cfg_eot.use_pdl = pdl; cfg_eot.eos_token_id = 200008
        eng_eot = make_engine(cfg_eot, err)
        if eng_eot:
            g_eot = []; s_eot = Stats()
            eids = prompts["EDIT"]
            rc_e = lib.glimmer_engine_generate(eng_eot, (ctypes.c_int32 * len(eids))(*eids), len(eids), 384, 1, CB(lambda t, _: (g_eot.append(t), 0)[1]), None, ctypes.byref(s_eot), err, 512)
            if rc_e == 0:
                tps_e = (s_eot.generated_tokens - 1) / max(s_eot.decode_s, 1e-6)
                arm_out["cases"]["EDIT_eot"] = {
                    "tok_s": round(tps_e, 2), "gen": s_eot.generated_tokens, "hit_eos": s_eot.hit_eos,
                    "acc": round(s_eot.avg_accept, 2), "draft_ms": round(s_eot.avg_draft_ms, 2),
                    "target_ms": round(s_eot.avg_target_ms, 2),
                    "step_ms": round(s_eot.avg_draft_ms + s_eot.avg_target_ms, 2),
                }
                print(f"  {'EDIT_eot':11s}: {tps_e:6.1f} tok/s | gen={s_eot.generated_tokens} hit_eot={s_eot.hit_eos} acc={s_eot.avg_accept:5.2f} draft={s_eot.avg_draft_ms:4.2f}ms target={s_eot.avg_target_ms:5.2f}ms step={s_eot.avg_draft_ms+s_eot.avg_target_ms:5.2f}ms", flush=True)
            lib.glimmer_engine_destroy(eng_eot)
    results[arm_name] = arm_out
    lib.glimmer_engine_destroy(eng)

def run_needle(name, target_toks, max_ctx):
    print(f"\n=== {name} NEEDLE RECALL (offload={offload}, tree=16, tidal=1) ===", flush=True)
    f_ids = nd["filler"]
    reps = max(1, (target_toks - len(nd["prefix"]) - len(nd["needle"]) - len(nd["suffix"])) // len(f_ids))
    half = reps // 2
    n_ids = (nd["prefix"] + f_ids * half + nd["needle"] + f_ids * (reps - half) + nd["suffix"])[:target_toks]
    cfg = lib.glimmer_default_config(ptd)
    cfg.max_ctx = max_ctx; cfg.offload_mlps = offload; cfg.kv_dtype = 1; cfg.use_tidal = 1; cfg.tree_size = 16; cfg.use_pdl = 1
    err = ctypes.create_string_buffer(512)
    eng = make_engine(cfg, err)
    assert eng, err.value.decode(errors="replace")
    used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
    lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
    gen = []; st = Stats()
    rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(n_ids))(*n_ids), len(n_ids), 128, 0, CB(lambda t, _: (gen.append(t), 0)[1]), None, ctypes.byref(st), err, 512)
    assert rc == 0, err.value.decode(errors="replace")
    txt = decode_ids(gen)
    prefill_tps = len(n_ids) / max(st.prefill_s, 1e-6)
    decode_tps = (st.generated_tokens - 1) / max(st.decode_s, 1e-6)
    ok = nd["expected"] in txt
    results[f"needle_{name}"] = {
        "prompt_tokens": len(n_ids), "pass": ok, "prefill_s": round(st.prefill_s, 2),
        "prefill_tok_s": round(prefill_tps, 1), "decode_tok_s": round(decode_tps, 1),
        "draft_ms": round(st.avg_draft_ms, 2), "target_ms": round(st.avg_target_ms, 2),
        "vram_gib": round(used.value / 1e9, 2), "output": txt[:120],
    }
    print(f"  {name} ({len(n_ids)} tok): {'PASS' if ok else 'FAIL'} | prefill={prefill_tps:.1f} tok/s ({st.prefill_s:.2f}s) | decode={decode_tps:.1f} tok/s draft={st.avg_draft_ms:.2f}ms target={st.avg_target_ms:.2f}ms | vram={used.value/1e9:.2f} GB | {txt[:80]!r}", flush=True)
    lib.glimmer_engine_destroy(eng)

if local_smoke:
    run_needle("4k", 3500, 4096)
elif os.environ.get("GLIMMER_QUICK_ARCH", "0") == "1":
    run_needle("128k", 130000, 140000)
else:
    run_needle("128k", 130000, 140000)
    run_needle("240k", 245760, 262144)
    run_needle("480k", 480000, 491520)

(rd / "native_5090_summary.json").write_text(json.dumps(results, indent=2) + "\n")
print("WROTE", rd / "native_5090_summary.json", flush=True)
PY
)
echo '[bench] {"step": 100, "stage": "done"}'

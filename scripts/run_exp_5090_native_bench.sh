#!/usr/bin/env bash
# Fast RTX 5090 benchmark of the zero-Python cross-platform native engine (`libglimmer_engine.so`)
# loading `v1.4-frontier` (`f7` Marlin-Sm120 Pro `aoti_cuda_blob.ptd`) directly from HuggingFace!
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo '[bench] {"step": 5, "stage": "env_info"}'
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.graphics,clocks.max.mem,power.limit,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 10, "stage": "install_hf_and_tokenizers"}'
export DEBIAN_FRONTEND=noninteractive
python3 -m pip install -q --break-system-packages huggingface_hub hf_xet tokenizers || python3 -m pip install -q huggingface_hub hf_xet tokenizers || true

echo '[bench] {"step": 20, "stage": "locate_native_engine"}'
ENGINE_SO=""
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
if [ -z "$ENGINE_SO" ]; then
  echo "Prebuilt libglimmer_engine.so not found; building from source..."
  apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake ninja-build build-essential || true
  cmake -S "$REPO_ROOT/native/glimmer-engine" -B /tmp/glimmer-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a > "$RUN_DIR/cmake.log" 2>&1
  cmake --build /tmp/glimmer-build --target glimmer_engine -j "$(nproc)" >> "$RUN_DIR/cmake.log" 2>&1
  ENGINE_SO="/tmp/glimmer-build/libglimmer_engine.so"
fi
export ENGINE_SO
echo "Using ENGINE_SO=$ENGINE_SO"
ls -lh "$ENGINE_SO"
ldd "$ENGINE_SO" | tee "$RUN_DIR/ldd.txt" || true
sha256sum "$ENGINE_SO" | tee "$RUN_DIR/engine_sha256.txt"

echo '[bench] {"step": 40, "stage": "download_hf_sm120_f7"}'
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

echo '[bench] {"step": 65, "stage": "bench_native_5090"}'
(set -o pipefail; RUN_DIR="$RUN_DIR" python3 -u - <<'PY' 2>&1 | tee "$RUN_DIR/bench.log"
import ctypes, json, os, pathlib, time
from tokenizers import Tokenizer

rd = pathlib.Path(os.environ["RUN_DIR"])
tk = Tokenizer.from_file("/opt/models/hf-sm120/tokenizer.json")
ptd = b"/opt/models/hf-sm120/sm120/aoti_cuda_blob.ptd"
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
    tok_json = json.loads(pathlib.Path("/opt/models/hf-sm120/tokenizer.json").read_text())
    vocab = tok_json["model"]["vocab"]
    allowed = {'Ġ', 'Ċ', 'ċ', 'ĉ', 'č'}
    hi_list = sorted({i for s, i in vocab.items() if i < 200000 and all(ord(c) < 128 or c in allowed for c in s)} | set(range(200000, 202048)))
    hi_arr = (ctypes.c_int32 * len(hi_list))(*hi_list)
    print(f"Using split lm_head shortlist: {len(hi_list)} tokens", flush=True)
def make_engine(cfg, err):
    if has_shortlist:
        return lib.glimmer_engine_create_with_shortlist(ctypes.byref(cfg), hi_arr, len(hi_list), err, 512)
    return lib.glimmer_engine_create(ctypes.byref(cfg), err, 512)
lib.glimmer_engine_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, CB, ctypes.c_void_p, ctypes.POINTER(Stats), ctypes.c_char_p, ctypes.c_size_t]
lib.glimmer_engine_generate.restype = ctypes.c_int32
lib.glimmer_engine_vram_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
lib.glimmer_engine_destroy.argtypes = [ctypes.c_void_p]

def chat(msg):
    return (
        "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n\n"
        "Reasoning strength: low.\n\n# Valid recipients: \"self\", \"user\".<|eot|>"
        f"<|start|>user<|message|>{msg}<|eot|><|start|>assistant to=user<|message|>"
    )

prompts = {
    "EDIT": chat(
        "Refactor this Python class by renaming `timeout_s` to `deadline_s` while keeping ALL other lines identical:\n\n"
        "```python\nclass RetryPolicy:\n    def __init__(self, max_attempts=5, backoff_ms=100, timeout_s=30, jitter=True):\n"
        "        self.max_attempts = max_attempts\n        self.backoff_ms = backoff_ms\n"
        "        self.timeout_s = timeout_s\n        self.jitter = jitter\n"
        "    def compute_delay(self, attempt: int) -> float:\n"
        "        base = self.backoff_ms * (2 ** max(0, attempt - 1))\n"
        "        return min(base, self.timeout_s * 1000.0) / 1000.0\n"
        "    def should_retry(self, attempt: int, status_code: int) -> bool:\n"
        "        if attempt >= self.max_attempts:\n            return False\n"
        "        return status_code in (429, 500, 502, 503, 504)\n```\nOutput code only."
    ),
    "CODE": chat("Write a clean Python LRU cache class using OrderedDict with get, put, and docstrings."),
    "PROSE": chat("Explain Rayleigh scattering and why sunsets look red in two clear paragraphs."),
    "REASON": (
        "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n\n"
        "Reasoning strength: low.\n\n# Valid recipients: \"self\", \"user\".<|eot|>"
        "<|start|>user<|message|>A bat and a ball cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost? Explain step by step.<|eot|><|start|>assistant"
    ),
    "REASON_LONG": (
        "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n\n"
        "Reasoning strength: medium.\n\n# Valid recipients: \"self\", \"user\".<|eot|>"
        "<|start|>user<|message|>Prove cleanly that there are infinitely many primes congruent to 3 mod 4.<|eot|><|start|>assistant"
    ),
}

noop = CB(lambda t, _: 0)
results = {}

for arm_name, max_ctx, tree, sam, pdl in [
    ("lin16_pdl_262k", 262144, 16, 0, 1),
    ("tree32_pdl_262k", 262144, 32, 0, 1),
    ("tree32_sam_pdl_262k", 262144, 32, 1, 1),
    ("lin16_nopdl_131k", 131072, 16, 0, 0),
]:
    cfg = lib.glimmer_default_config(ptd)
    cfg.max_ctx = max_ctx
    cfg.offload_mlps = 0
    cfg.kv_dtype = 1
    cfg.use_tidal = 1
    cfg.tree_size = tree
    cfg.sam_in_tree = sam
    cfg.use_pdl = pdl
    err = ctypes.create_string_buffer(512)
    eng = make_engine(cfg, err)
    assert eng, err.value.decode()
    used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
    lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
    # Warmup
    wids = tk.encode(prompts["PROSE"], add_special_tokens=False).ids
    st = Stats()
    for _ in range(2):
        rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(wids))(*wids), len(wids), 160, 1, noop, None, ctypes.byref(st), err, 512)
        assert rc == 0, f"warmup failed rc={rc}: {err.value.decode(errors='replace')}"
    arm_out = {"load_s": round(st.load_s, 3), "vram_gib": round(used.value / 1e9, 2), "vram_total_gib": round(total.value / 1e9, 2), "cases": {}}
    print(f"\n=== {arm_name} load={st.load_s:.2f}s vram={used.value/1e9:.2f}/{total.value/1e9:.2f} GiB ===", flush=True)
    for k, text in prompts.items():
        ids = tk.encode(text, add_special_tokens=False).ids
        gen = []
        cb = CB(lambda t, _: (gen.append(t), 0)[1])
        st = Stats()
        rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(ids))(*ids), len(ids), 384, 1, cb, None, ctypes.byref(st), err, 512)
        assert rc == 0, err.value.decode()
        tps = (st.generated_tokens - 1) / max(st.decode_s, 1e-6)
        arm_out["cases"][k] = {
            "tok_s": round(tps, 2),
            "gen": st.generated_tokens,
            "acc": round(st.avg_accept, 2),
            "draft_ms": round(st.avg_draft_ms, 2),
            "target_ms": round(st.avg_target_ms, 2),
            "step_ms": round(st.avg_draft_ms + st.avg_target_ms, 2),
            "preview": tk.decode(gen)[:120],
        }
        print(f"  {k:11s}: {tps:6.1f} tok/s | acc={st.avg_accept:5.2f} draft={st.avg_draft_ms:4.2f}ms target={st.avg_target_ms:5.2f}ms step={st.avg_draft_ms+st.avg_target_ms:5.2f}ms", flush=True)
    results[arm_name] = arm_out
    lib.glimmer_engine_destroy(eng)

# Also run real 128K (~130K) needle recall + steady decode throughput on RTX 5090 (offload=0, tree=16, tidal=1)!
print("\n=== 128K NEEDLE RECALL (offload=0, tree=16, tidal=1) ===", flush=True)
filler = "Module telemetry_worker handles batch flushing, circuit breaker thresholds, and exponential retry jitter.\n"
needle = "CRITICAL CONFIG: The vault access code is 7394-OMEGA.\n"
parts = [filler] * 8200
parts[4100] = needle
doc = "".join(parts)
n_prompt = (
    "<|begin_of_text|><|start|>system<|message|>Answer concisely with only the requested code.<|eot|>"
    f"<|start|>user<|message|>{doc}\nWhat is the vault access code?<|eot|><|start|>assistant to=user<|message|>"
)
n_ids = tk.encode(n_prompt, add_special_tokens=False).ids[:130000]
cfg = lib.glimmer_default_config(ptd)
cfg.max_ctx = 140000; cfg.offload_mlps = 0; cfg.kv_dtype = 1; cfg.use_tidal = 1; cfg.tree_size = 16; cfg.use_pdl = 1
err = ctypes.create_string_buffer(512)
eng = make_engine(cfg, err)
assert eng, err.value.decode()
used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
gen = []; st = Stats()
rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(n_ids))(*n_ids), len(n_ids), 128, 0, CB(lambda t, _: (gen.append(t), 0)[1]), None, ctypes.byref(st), err, 512)
assert rc == 0, err.value.decode()
txt = tk.decode(gen)
prefill_tps = len(n_ids) / max(st.prefill_s, 1e-6)
decode_tps = (st.generated_tokens - 1) / max(st.decode_s, 1e-6)
results["needle_128k"] = {
    "prompt_tokens": len(n_ids),
    "pass": "7394-OMEGA" in txt,
    "prefill_s": round(st.prefill_s, 2),
    "prefill_tok_s": round(prefill_tps, 1),
    "decode_tok_s": round(decode_tps, 1),
    "draft_ms": round(st.avg_draft_ms, 2),
    "target_ms": round(st.avg_target_ms, 2),
    "vram_gib": round(used.value / 1e9, 2),
    "output": txt[:120],
}
print(f"  128K ({len(n_ids)} tok): {'PASS' if '7394-OMEGA' in txt else 'FAIL'} | prefill={prefill_tps:.1f} tok/s ({st.prefill_s:.2f}s) | decode={decode_tps:.1f} tok/s draft={st.avg_draft_ms:.2f}ms target={st.avg_target_ms:.2f}ms | vram={used.value/1e9:.2f} GiB | {txt[:80]!r}", flush=True)
lib.glimmer_engine_destroy(eng)

# Also run real 240K (~245K) needle check + steady decode throughput on RTX 5090 (offload=0, tree=16, tidal=1)!
print("\n=== 240K NEEDLE RECALL (offload=0, tree=16, tidal=1) ===", flush=True)
parts2 = [filler] * 15400
parts2[7700] = needle
n2_prompt = (
    "<|begin_of_text|><|start|>system<|message|>Answer concisely with only the requested code.<|eot|>"
    f"<|start|>user<|message|>{''.join(parts2)}\nWhat is the vault access code?<|eot|><|start|>assistant to=user<|message|>"
)
n2_ids = tk.encode(n2_prompt, add_special_tokens=False).ids[:245760]
cfg = lib.glimmer_default_config(ptd)
cfg.max_ctx = 262144; cfg.offload_mlps = 0; cfg.kv_dtype = 1; cfg.use_tidal = 1; cfg.tree_size = 16; cfg.use_pdl = 1
eng = make_engine(cfg, err)
assert eng, err.value.decode()
used, total = ctypes.c_uint64(0), ctypes.c_uint64(0)
lib.glimmer_engine_vram_info(eng, ctypes.byref(used), ctypes.byref(total))
gen = []; st = Stats()
rc = lib.glimmer_engine_generate(eng, (ctypes.c_int32 * len(n2_ids))(*n2_ids), len(n2_ids), 128, 0, CB(lambda t, _: (gen.append(t), 0)[1]), None, ctypes.byref(st), err, 512)
assert rc == 0, err.value.decode()
txt = tk.decode(gen)
prefill_tps = len(n2_ids) / max(st.prefill_s, 1e-6)
decode_tps = (st.generated_tokens - 1) / max(st.decode_s, 1e-6)
results["needle_240k"] = {
    "prompt_tokens": len(n2_ids),
    "pass": "7394-OMEGA" in txt,
    "prefill_s": round(st.prefill_s, 2),
    "prefill_tok_s": round(prefill_tps, 1),
    "decode_tok_s": round(decode_tps, 1),
    "draft_ms": round(st.avg_draft_ms, 2),
    "target_ms": round(st.avg_target_ms, 2),
    "vram_gib": round(used.value / 1e9, 2),
    "output": txt[:120],
}
print(f"  240K ({len(n2_ids)} tok): {'PASS' if '7394-OMEGA' in txt else 'FAIL'} | prefill={prefill_tps:.1f} tok/s ({st.prefill_s:.2f}s) | decode={decode_tps:.1f} tok/s draft={st.avg_draft_ms:.2f}ms target={st.avg_target_ms:.2f}ms | vram={used.value/1e9:.2f} GiB | {txt[:80]!r}", flush=True)
lib.glimmer_engine_destroy(eng)

(rd / "native_5090_summary.json").write_text(json.dumps(results, indent=2) + "\n")
PY
)
echo '[bench] {"step": 100, "stage": "done"}'

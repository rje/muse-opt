#!/usr/bin/env bash
# Phase 2B live server validation for glimmer15-f3-frontier-sm120-v1 + workers/c15.
#   MODE=5080: parity (p1..p5), 32K (SAM=0 vs SAM=1 min_match=12 max_prop=31),
#              128K/240K (18mlp, un-gated tree=64), 480K (24mlp, un-gated tree=64).
#   MODE=5090: parity (p1..p5), 32K (SAM=0 vs SAM=1 min_match=12 max_prop=31),
#              128K/240K/480K (full-VRAM, zero offload, un-gated tree=64).
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
MODE="${2:-5080}"
PORT="${MUSE_PORT:-8000}"
DATA_DIR="${DATA:-/workspace/data}"

MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR/agent" "$RUN_DIR/parity"

if [ ! -f "$RUN_DIR/env_info.txt" ]; then
  {
    echo "=== TIMESTAMP ==="
    date -u +%FT%TZ
    nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader || true
    lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
    free -h || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

# Deploy prebuilt workers/c15
MODEL_PATH="$DATA_DIR/model/model.pte"
PREBUILT_CAND="$DATA_DIR/worker/muse_glimmer_batching_worker"
test -f "$MODEL_PATH"
test -f "$PREBUILT_CAND"
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
sha256sum "$INSTALLED_BIN" "$WORKER_DIR/libmuse_dma_stage.so" > "$RUN_DIR/worker_sha256.txt"
cat "$RUN_DIR/worker_sha256.txt"

PAT_18MLP="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
PAT_24MLP="layers.2.mlp.,layers.4.mlp.,layers.6.mlp.,layers.8.mlp.,layers.10.mlp.,layers.12.mlp.,layers.14.mlp.,layers.16.mlp.,layers.18.mlp.,layers.20.mlp.,layers.22.mlp.,layers.24.mlp.,layers.26.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.34.mlp.,layers.36.mlp.,layers.38.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp."

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
  sleep 2
}
trap stop_server EXIT INT TERM

launch_server() {
  local name="$1"
  local profile="$2"     # 18mlp | 24mlp | fullvram
  local sam="$3"         # 0 | 1
  local ctx="$4"
  local log_file="$RUN_DIR/serve_${name}.log"
  stop_server

  local extra_env=()
  if [ "$profile" = "18mlp" ]; then
    extra_env=(
      LD_PRELOAD="$WORKER_DIR/libmuse_dma_stage.so"
      MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1
      MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 MUSE_OPT_DMA_STAGE_EARLY_FORK=1
      MUSE_OPT_DMA_STAGE_SLOT_MB=144 MUSE_OPT_DMA_STAGE_RING_SLOTS=2
      MUSE_OPT_HOST_MAPPED_PATTERNS="$PAT_18MLP" MUSE_OPT_HOST_MAPPED_MIN_MB="1.0"
      MUSE_OPT_MANAGED_PATTERNS="embed_tokens" MUSE_OPT_MANAGED_HOST_PREFERRED=1
      MUSE_OPT_KEEP_VRAM_PATTERNS="draft." MUSE_OPT_VRAM_RESERVE_MB=2400
      MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 MUSE_OPT_KV_MANAGED_FALLBACK=1
    )
  elif [ "$profile" = "24mlp" ]; then
    extra_env=(
      LD_PRELOAD="$WORKER_DIR/libmuse_dma_stage.so"
      MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1
      MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 MUSE_OPT_DMA_STAGE_EARLY_FORK=1
      MUSE_OPT_DMA_STAGE_SLOT_MB=144 MUSE_OPT_DMA_STAGE_RING_SLOTS=2
      MUSE_OPT_HOST_MAPPED_PATTERNS="$PAT_24MLP" MUSE_OPT_HOST_MAPPED_MIN_MB="1.0"
      MUSE_OPT_MANAGED_PATTERNS="embed_tokens" MUSE_OPT_MANAGED_HOST_PREFERRED=1
      MUSE_OPT_KEEP_VRAM_PATTERNS="draft." MUSE_OPT_VRAM_RESERVE_MB=2400
      MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 MUSE_OPT_KV_MANAGED_FALLBACK=1
    )
  else
    extra_env=(
      MUSE_OPT_DMA_STAGE=0
      MUSE_OPT_VRAM_RESERVE_MB=1024
    )
  fi

  env \
    GLIBC_TUNABLES="glibc.rtld.execstack=2" \
    "${extra_env[@]}" \
    MUSE_OPT_TREE_VERIFY=64 MUSE_OPT_TREE_TEMP=1.0 MUSE_OPT_TREE_MAX_FRONTIER=0 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_SAM_DECODING="$sam" MUSE_OPT_SAM_SHARED_POOL="$sam" \
    MUSE_OPT_SAM_MIN_MATCH=12 MUSE_OPT_SAM_MAX_PROPOSALS=31 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_KV_MAX_COLUMNS=2 MUSE_OPT_KV_SINGLE_COL=1 MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 MALLOC_ARENA_MAX=2 \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 MUSE_OPT_KV_GROW_STEP_MB=256 \
    "$MUSE_PY" scripts/serve_muse.py \
      --model "$MODEL_PATH" --port "$PORT" --dflash --context "$ctx" --concurrency 1 --prefix-cache-entries 0 \
      > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then tail -n 50 "$log_file"; return 1; fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[f3_val] $name ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  return 1
}

run_parity() {
  local name="$1"
  local out_json="$RUN_DIR/parity/${name}.json"
  PORT="$PORT" OUT_JSON="$out_json" "$MUSE_PY" - <<'PY'
import json, os, time, urllib.request
from pathlib import Path

base = f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions"
prompts = {
    "p1_quicksort": "Write concise Python function quicksort(arr) returning sorted list. Code only, no explanation.",
    "p2_arith": "Compute 17 * 23 + 19. Answer with just the number.",
    "p3_lru": "Implement concise O(1) LRU cache class in Python using OrderedDict with get and put methods. Code only.",
    "p4_edit": (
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
    "p5_edit_repeat": (
        "Now take that exact same RetryPolicy class and add a docstring to `should_retry`, keeping ALL other lines identical:\n\n"
        "```python\nclass RetryPolicy:\n    def __init__(self, max_attempts=5, backoff_ms=100, deadline_s=30, jitter=True):\n"
        "        self.max_attempts = max_attempts\n        self.backoff_ms = backoff_ms\n"
        "        self.deadline_s = deadline_s\n        self.jitter = jitter\n"
        "    def compute_delay(self, attempt: int) -> float:\n"
        "        base = self.backoff_ms * (2 ** max(0, attempt - 1))\n"
        "        return min(base, self.deadline_s * 1000.0) / 1000.0\n"
        "    def should_retry(self, attempt: int, status_code: int) -> bool:\n"
        "        if attempt >= self.max_attempts:\n            return False\n"
        "        return status_code in (429, 500, 502, 503, 504)\n```\nOutput code only."
    ),
}
out = {}
for k, msg in prompts.items():
    body = json.dumps({"model": "glimmer_1_5", "messages": [{"role": "user", "content": msg}], "max_tokens": 384, "temperature": 0.0}).encode()
    req = urllib.request.Request(base, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    el = time.perf_counter() - t0
    m = d["choices"][0]["message"]
    ct = d["usage"]["completion_tokens"]
    out[k] = {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "completion_tokens": ct, "elapsed_s": round(el, 3), "tok_s": round(ct / max(el, 1e-6), 2)}
    print(f"[parity {k}] {ct}t in {el:.3f}s ({ct/max(el,1e-6):.1f} tok/s)", flush=True)
Path(os.environ["OUT_JSON"]).write_text(json.dumps(out, indent=2))
PY
}

if [ "$MODE" = "5080" ]; then
  echo '[bench] {"step": 15, "stage": "f3_18mlp_nosam"}'
  if launch_server "f3_18mlp_nosam" "18mlp" "0" 327680; then
    run_parity "f3_18mlp_nosam"
    "$MUSE_PY" scripts/bench_coding_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "f3_18mlp_nosam_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 300 \
      --out "$RUN_DIR/agent/f3_18mlp_nosam_32k.json"
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --use-sessions --tiers "128k,240k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 900 \
      --out "$RUN_DIR/agent/f3_18mlp_128k_240k.json"
    stop_server
  fi

  echo '[bench] {"step": 50, "stage": "f3_18mlp_sam31"}'
  if launch_server "f3_18mlp_sam31" "18mlp" "1" 131072; then
    run_parity "f3_18mlp_sam31"
    "$MUSE_PY" scripts/bench_coding_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "f3_18mlp_sam31_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 300 \
      --out "$RUN_DIR/agent/f3_18mlp_sam31_32k.json"
    stop_server
  fi

  echo '[bench] {"step": 75, "stage": "f3_24mlp_480k"}'
  if launch_server "f3_24mlp_480k" "24mlp" "0" 524288; then
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --use-sessions --tiers "480k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 1200 \
      --out "$RUN_DIR/agent/f3_24mlp_480k.json"
    stop_server
  fi
else
  echo '[bench] {"step": 15, "stage": "f3_5090_nosam"}'
  if launch_server "f3_5090_nosam" "fullvram" "0" 524288; then
    run_parity "f3_5090_nosam"
    "$MUSE_PY" scripts/bench_coding_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "f3_5090_nosam_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 300 \
      --out "$RUN_DIR/agent/f3_5090_nosam_32k.json"
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --use-sessions --tiers "128k,240k,480k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 1200 \
      --out "$RUN_DIR/agent/f3_5090_long.json"
    stop_server
  fi

  echo '[bench] {"step": 75, "stage": "f3_5090_sam31"}'
  if launch_server "f3_5090_sam31" "fullvram" "1" 131072; then
    run_parity "f3_5090_sam31"
    "$MUSE_PY" scripts/bench_coding_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "f3_5090_sam31_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 300 \
      --out "$RUN_DIR/agent/f3_5090_sam31_32k.json"
    stop_server
  fi
fi

echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" MODE="$MODE" python3 - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
summary = {"mode": os.environ["MODE"], "agents": {}, "parity": {}, "logs": {}}
for p in sorted((rd / "agent").glob("*.json")):
    summary["agents"][p.stem] = json.loads(p.read_text())
for p in sorted((rd / "parity").glob("*.json")):
    summary["parity"][p.stem] = {k: {"tok_s": v["tok_s"], "tokens": v["completion_tokens"]} for k, v in json.loads(p.read_text()).items()}
for lp in sorted(rd.glob("serve_*.log")):
    txt = lp.read_text(errors="replace")
    summary["logs"][lp.stem] = {
        "sam_hits": re.findall(r"\[muse-opt C14\] sam_hit .*", txt)[:10],
        "sam_stats": re.findall(r"\[muse-opt C14\] sam_stats .*", txt)[:10],
        "c15_kv_fb": txt.count("[muse-opt C15] offgraph_kv managed fallback"),
        "alloc_fb": txt.lower().count("allocate_async managed fallback"),
        "oom": txt.lower().count("out of memory"),
        "illegal_mem": txt.lower().count("illegal memory access"),
        "forward_32": len(re.findall(r"forward_32", txt)),
    }
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary["logs"], indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'

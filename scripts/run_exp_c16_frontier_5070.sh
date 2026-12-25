#!/usr/bin/env bash
# Track 1: Real 12 GB Blackwell validation on Vast RTX 5070 (Gen5 x16):
#   glimmer15-f3-frontier-sm120-v1 + workers/c16 (<=10 GB VRAM target):
#     Stage 1: 5070_c16_bal128k      (40 MLPs, cap=9600M, ctx=131072, parity p1..p5 + 32K->40K agent)
#     Stage 2: 5070_c16_tiered_256k  (40 MLPs, cap=9600M, ctx=262144, Anchor-Pinned KV Tiering -> 128k/240k needles)
#     Stage 3: 5070_c16_headless_64k (38 MLPs, cap=11200M, ctx=65536, 32K->40K agent)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"
DATA_DIR="${DATA:-/workspace/data}"
MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR/agent" "$RUN_DIR/parity"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true
  lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
  free -h || true
  ldd --version | head -n 1 || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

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

SPARSE_GLOBAL_LAYERS="7,11,15,23,27,31,39,43,47,51"
ANCHOR_GLOBAL_LAYERS="3,19,35"

make_mlp_pat() {
  python3 - "$1" <<'PY'
import sys
n = int(sys.argv[1])
idxs = sorted(set(round(i * 51 / (n - 1)) for i in range(n)))
assert len(idxs) == n, (n, len(idxs))
print(",".join(f"layers.{i}.mlp." for i in idxs))
PY
}

SERVER_PID=""
VRAM_PID=""
stop_server() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -TERM -x muse_glimmer_batching_worker 2>/dev/null || true
  SERVER_PID=""
  VRAM_PID=""
  sleep 2
}
trap stop_server EXIT INT TERM

launch_server() {
  local name="$1" n_mlp="$2" cap_mb="$3" tiering="$4" ctx="$5"
  local pat log_file vram_csv
  pat="$(make_mlp_pat "$n_mlp")"
  log_file="$RUN_DIR/serve_${name}.log"
  vram_csv="$RUN_DIR/vram_${name}.csv"
  stop_server

  local tier_env=()
  if [ "$tiering" = "1" ]; then
    tier_env=(
      MUSE_OPT_KV_HOST_LAYERS="$SPARSE_GLOBAL_LAYERS"
      MUSE_OPT_KV_HOST_MIN_ROWS=65536
      MUSE_OPT_KV_ANCHOR_LAYERS="$ANCHOR_GLOBAL_LAYERS"
    )
  fi

  env \
    GLIBC_TUNABLES="glibc.rtld.execstack=2" \
    LD_PRELOAD="$WORKER_DIR/libmuse_dma_stage.so" \
    MUSE_OPT_DMA_STAGE=1 \
    MUSE_OPT_DMA_STAGE_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_EARLY_FORK=1 \
    MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_SLOT_MB=144 \
    MUSE_OPT_DMA_STAGE_SLOT_MBS=144,72 \
    MUSE_OPT_DMA_STAGE_RING_SLOTS=2 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$pat" \
    MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_MANAGED_PATTERNS="embed_tokens" \
    MUSE_OPT_MANAGED_HOST_PREFERRED=1 \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft.,lm_head" \
    MUSE_OPT_VRAM_RESERVE_MB=0 \
    MUSE_OPT_VRAM_CAP_MB="$cap_mb" \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    "${tier_env[@]}" \
    MUSE_OPT_TREE_VERIFY=64 \
    MUSE_OPT_TREE_TEMP=1.0 \
    MUSE_OPT_TREE_MAX_FRONTIER=0 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_SAM_IN_TREE=1 \
    MUSE_OPT_SAM_DECODING=0 \
    MUSE_OPT_SAM_SHARED_POOL=1 \
    MUSE_OPT_SAM_TREE_BRANCH=15 \
    MUSE_OPT_SAM_MIN_MATCH=6 \
    MUSE_OPT_SAM_MAX_PROPOSALS=31 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_SINGLE_COL=1 \
    MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
    MALLOC_ARENA_MAX=2 \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
    MUSE_OPT_KV_GROW_STEP_MB=128 \
    "$MUSE_PY" scripts/serve_muse.py \
      --model "$MODEL_PATH" --port "$PORT" --dflash --context "$ctx" --concurrency 1 --prefix-cache-entries 0 \
      > "$log_file" 2>&1 &
  SERVER_PID=$!

  (
    echo "ts,mem_used_mib,mem_free_mib,vm_rss_mib,vm_hwm_mib"
    while true; do
      g=$(nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null || echo ",,")
      wpid=$(pgrep -x muse_glimmer_ba 2>/dev/null | head -n1 || true)
      rss=""; hwm=""
      if [ -n "$wpid" ] && [ -r "/proc/$wpid/status" ]; then
        rss=$(awk '/^VmRSS:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
        hwm=$(awk '/^VmHWM:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
      fi
      echo "$g,$rss,$hwm"
      sleep 1
    done
  ) > "$vram_csv" 2>/dev/null &
  VRAM_PID=$!

  for i in $(seq 1 240); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[5070_c16] ERROR: $name exited early" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[5070_c16] $name ready in ${i}s (n_mlp=$n_mlp cap=${cap_mb}M tier=$tiering ctx=$ctx)"
      return 0
    fi
    sleep 1
  done
  echo "[5070_c16] ERROR: $name timed out" >&2
  return 1
}

run_parity() {
  local name="$1"
  PORT="$PORT" OUT_JSON="$RUN_DIR/parity/${name}.json" "$MUSE_PY" - <<'PY'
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
        "        self.max_attempts = max_attempts\n        self.backoff_ms = backoff_ms\n        self.deadline_s = deadline_s\n        self.jitter = jitter\n"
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
    out[k] = {
        "content": m.get("content") or "",
        "reasoning": m.get("reasoning_content") or "",
        "completion_tokens": ct,
        "elapsed_s": round(el, 3),
        "tok_s": round(ct / max(el, 1e-6), 2),
    }
    print(f"[parity {k}] {ct}t in {el:.2f}s ({ct/max(el,1e-6):.1f} tok/s) content={out[k]['content'][:32]!r}", flush=True)
Path(os.environ["OUT_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
PY
}

echo '[bench] {"step": 10, "stage": "5070_c16_bal128k"}'
if launch_server "5070_c16_bal128k" 40 9600 0 131072; then
  run_parity "5070_c16_bal128k" || echo "[5070_c16] WARNING: parity failed"
  "$MUSE_PY" scripts/bench_coding_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --tag "5070_c16_bal128k_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
    --out "$RUN_DIR/agent/5070_c16_bal128k_32k.json" || echo "[5070_c16] WARNING: bal128k agent failed"
  stop_server
fi

echo '[bench] {"step": 45, "stage": "5070_c16_tiered_256k"}'
if launch_server "5070_c16_tiered_256k" 40 9600 1 262144; then
  "$MUSE_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --use-sessions --tiers "128k,240k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1200 \
    --out "$RUN_DIR/agent/5070_c16_tiered_256k.json" || echo "[5070_c16] WARNING: tiered_256k failed"
  stop_server
fi

echo '[bench] {"step": 80, "stage": "5070_c16_headless_64k"}'
if launch_server "5070_c16_headless_64k" 38 11200 0 65536; then
  "$MUSE_PY" scripts/bench_coding_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --tag "5070_c16_headless_64k_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
    --out "$RUN_DIR/agent/5070_c16_headless_64k_32k.json" || echo "[5070_c16] WARNING: headless_64k agent failed"
  stop_server
fi

echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
summary = {"agents": {}, "parity": {}, "vram_rss": {}, "logs": {}}
for p in sorted((rd / "agent").glob("*.json")):
    summary["agents"][p.stem] = json.loads(p.read_text())
for p in sorted((rd / "parity").glob("*.json")):
    d = json.loads(p.read_text())
    summary["parity"][p.stem] = {k: {"tok_s": v["tok_s"], "tokens": v["completion_tokens"], "content": v["content"][:60]} for k, v in d.items()}
for cp in sorted(rd.glob("vram_*.csv")):
    peak_vram = 0.0
    peak_rss = 0.0
    with cp.open() as f:
        for row in csv.DictReader(f):
            try:
                peak_vram = max(peak_vram, float(row.get("mem_used_mib") or 0))
            except ValueError:
                pass
            for k in ("vm_rss_mib", "vm_hwm_mib"):
                try:
                    peak_rss = max(peak_rss, float(row.get(k) or 0))
                except ValueError:
                    pass
    summary["vram_rss"][cp.stem.replace("vram_", "")] = {
        "peak_vram_mib": peak_vram,
        "peak_rss_mib": peak_rss,
    }
for lp in sorted(rd.glob("serve_*.log")):
    txt = lp.read_text(errors="replace")
    summary["logs"][lp.stem.replace("serve_", "")] = {
        "dma_summary": re.findall(r"\[muse-opt DMA\] summary .*", txt)[-1:],
        "dma_graph_cap": re.findall(r"\[muse-opt DMA\] graph capture .*", txt)[-2:],
        "sam_tree_grafts": len(re.findall(r"\[muse-opt C16\] sam_tree_graft", txt)),
        "c16_host_kv_allocs": len(re.findall(r"\[muse-opt C16\] offgraph_kv anchor-tiered host alloc", txt)),
        "c15_kv_fb": txt.count("[muse-opt C15] offgraph_kv managed fallback"),
        "alloc_fb": txt.lower().count("allocate_async managed fallback"),
        "oom": txt.lower().count("out of memory"),
        "illegal_mem": txt.lower().count("illegal memory access"),
    }
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"vram_rss": summary["vram_rss"], "logs": summary["logs"]}, indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'

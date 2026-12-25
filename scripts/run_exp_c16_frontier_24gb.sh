#!/usr/bin/env bash
# 24 GB RTX 4090 / RTX 3090 validation harness for glimmer15-f3-frontier-sm{89,86}-v1 + workers/c16.
#   Stage 1 (sam0, ctx=131072): parity p1..p5 (greedy SHA-256) + 32K->40K agent + bench_muse
#   Stage 2 (sam1, ctx=131072): parity p1..p5 (SHA-256 match vs sam0!) + 32K->40K agent
#                               + optional LCB-Hard20 synthetic input generation for CodeT
#   Stage 3 (longctx, sam1):    ctx=262144 -> 128k,240k needles (required)
#                               + optional ctx=524288 -> 480k needles (non-fatal if >24 GB VRAM)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"
DATA_DIR="${DATA:-/workspace/data}"
MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"
GEN_LCB_SYNTH="${GEN_LCB_SYNTH_INPUTS:-0}"

mkdir -p "$RUN_DIR/agent" "$RUN_DIR/parity" "$RUN_DIR/bench"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader || true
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
sha256sum "$INSTALLED_BIN" "$MODEL_PATH" > "$RUN_DIR/artifact_sha256.txt"
cat "$RUN_DIR/artifact_sha256.txt"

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
  local name="$1" ctx="$2" sam_in_tree="$3"
  local log_file vram_csv
  log_file="$RUN_DIR/serve_${name}.log"
  vram_csv="$RUN_DIR/vram_${name}.csv"
  stop_server

  local sam_env=()
  if [ "$sam_in_tree" = "1" ]; then
    sam_env=(
      MUSE_OPT_SAM_IN_TREE=1
      MUSE_OPT_SAM_DECODING=0
      MUSE_OPT_SAM_SHARED_POOL=1
      MUSE_OPT_SAM_TREE_BRANCH=15
      MUSE_OPT_SAM_MIN_MATCH=6
      MUSE_OPT_SAM_MAX_PROPOSALS=31
    )
  else
    sam_env=(MUSE_OPT_SAM_IN_TREE=0 MUSE_OPT_SAM_DECODING=0)
  fi

  env \
    GLIBC_TUNABLES="glibc.rtld.execstack=2" \
    "${sam_env[@]}" \
    MUSE_OPT_TREE_VERIFY=64 \
    MUSE_OPT_TREE_TEMP=1.0 \
    MUSE_OPT_TREE_MAX_FRONTIER=0 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_SINGLE_COL=1 \
    MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
    MALLOC_ARENA_MAX=2 \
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
      echo "[24gb_f3] ERROR: $name exited early" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[24gb_f3] $name ready in ${i}s (ctx=$ctx sam_in_tree=$sam_in_tree)"
      return 0
    fi
    sleep 1
  done
  echo "[24gb_f3] ERROR: $name timed out" >&2
  return 1
}

run_parity() {
  local name="$1"
  PORT="$PORT" OUT_JSON="$RUN_DIR/parity/${name}.json" "$MUSE_PY" - <<'PY'
import hashlib, json, os, time, urllib.request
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
    content = m.get("content") or ""
    reasoning = m.get("reasoning_content") or ""
    sha = hashlib.sha256((reasoning + "\x00" + content).encode("utf-8")).hexdigest()[:16]
    out[k] = {
        "content": content,
        "reasoning": reasoning,
        "sha256": sha,
        "completion_tokens": ct,
        "elapsed_s": round(el, 3),
        "tok_s": round(ct / max(el, 1e-6), 2),
    }
    print(f"[parity {k}] {ct}t in {el:.2f}s ({ct/max(el,1e-6):.1f} tok/s) sha={sha} content={content[:32]!r}", flush=True)
Path(os.environ["OUT_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
PY
}

echo '[bench] {"step": 10, "stage": "sam0_131k"}'
launch_server "sam0_131k" 131072 0
run_parity "sam0_131k"
"$MUSE_PY" scripts/bench_coding_agent.py \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "sam0_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/agent/sam0_32k.json"
"$MUSE_PY" scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
  --tag "sam0_bench" --out "$RUN_DIR/bench/sam0_bench.json"
stop_server

echo '[bench] {"step": 40, "stage": "sam1_131k"}'
launch_server "sam1_131k" 131072 1
run_parity "sam1_131k"
"$MUSE_PY" scripts/bench_coding_agent.py \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "sam1_32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/agent/sam1_32k.json"
"$MUSE_PY" scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
  --tag "sam1_bench" --out "$RUN_DIR/bench/sam1_bench.json"

if [ "$GEN_LCB_SYNTH" = "1" ]; then
  LCB_DS=""
  for cand in \
    "$DATA_DIR/lcb_hard20_fresh/livecodebench_hard20_fresh.jsonl" \
    "$DATA_DIR/lcb_hard20_fresh/lcb_hard20_fresh.jsonl"; do
    [ -f "$cand" ] && LCB_DS="$cand" && break
  done
  if [ -n "$LCB_DS" ]; then
    echo '[bench] {"step": 60, "stage": "gen_lcb_synth_inputs"}'
    "$MUSE_PY" scripts/generate_lcb_synthetic_inputs.py \
      --dataset "$LCB_DS" \
      --out "$RUN_DIR/lcb_hard20_synthetic_inputs.jsonl" \
      --base-url "http://127.0.0.1:$PORT" \
      --n-inputs 8 --max-tokens 2048 --reasoning-effort low --temperature 0.0 \
      || echo "[24gb_f3] WARNING: synthetic input generation failed"
  else
    echo "[24gb_f3] NOTE: GEN_LCB_SYNTH_INPUTS=1 but dataset not found under $DATA_DIR/lcb_hard20_fresh"
  fi
fi
stop_server

echo '[bench] {"step": 70, "stage": "longctx_256k"}'
launch_server "longctx_256k" 262144 1
"$MUSE_PY" scripts/bench_256k_agent.py \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --use-sessions --tiers "128k,240k" --tokenizer "$TOK_DIR" \
  --max-tokens 256 --reasoning-effort low --timeout 1200 \
  --out "$RUN_DIR/agent/longctx_256k.json"
stop_server

echo '[bench] {"step": 88, "stage": "longctx_512k_optional"}'
if launch_server "longctx_512k" 524288 1; then
  "$MUSE_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --use-sessions --tiers "480k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1800 \
    --out "$RUN_DIR/agent/longctx_480k.json" || echo "[24gb_f3] NOTE: 480k run non-fatal failure"
  stop_server
else
  echo "[24gb_f3] NOTE: 512K context did not fit in VRAM (expected on some 24 GB GPUs)"
fi

echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, json, os
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
summary = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "agents": {},
    "bench": {},
    "parity": {},
    "parity_sam_exact_match": {},
    "vram_rss": {},
    "has_lcb_synth": (rd / "lcb_hard20_synthetic_inputs.jsonl").exists(),
}
for p in sorted((rd / "agent").glob("*.json")):
    summary["agents"][p.stem] = json.loads(p.read_text())
for p in sorted((rd / "bench").glob("*.json")):
    summary["bench"][p.stem] = json.loads(p.read_text())
for p in sorted((rd / "parity").glob("*.json")):
    d = json.loads(p.read_text())
    summary["parity"][p.stem] = {
        k: {"sha256": v.get("sha256"), "tok_s": v["tok_s"], "tokens": v["completion_tokens"], "content": v["content"][:80]}
        for k, v in d.items()
    }
if "sam0_131k" in summary["parity"] and "sam1_131k" in summary["parity"]:
    for k in summary["parity"]["sam0_131k"]:
        s0 = summary["parity"]["sam0_131k"][k].get("sha256")
        s1 = summary["parity"]["sam1_131k"].get(k, {}).get("sha256")
        summary["parity_sam_exact_match"][k] = (s0 == s1)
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
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Wrote", rd / "summary.json", "parity_match=", summary["parity_sam_exact_match"], flush=True)
PY

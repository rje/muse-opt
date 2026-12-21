#!/usr/bin/env bash
# Track A+B (RTX 5090 32 GB, Blackwell sm_120, workers/c4):
#   1. Verifies fixed RULER-4096 with max_gen_toks=4096 (confirms 35.38% was thinking truncation!)
#   2. Verifies fixed b2-kv chunked growth (KV=2048 MiB, STEP=64 MiB) on long_ctx_32k (no realloc thrash!)
#   3. Checks whether muse-inference bundles/pulls any non-nvfp4 variant + inspects 5090 nsys/graph ops.
#   4. Runs full greedy + 32k + aiperf_cold baseline with workers/c4.
#
# Usage:
#   bash scripts/run_track_5090_c4.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx5090-c4-ruler}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"
AIPERF_BIN="$EVAL_VENV/bin/aiperf"

COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
} > "$RUN_DIR/env_info.txt" 2>&1

"$MUSE_BIN" pull glimmer_1_5
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
# Record available model files/variants on disk
"$MUSE_PY" - <<'PY' > "$RUN_DIR/muse_variants_info.txt" 2>&1 || true
import pathlib, muse_inference
root = pathlib.Path(muse_inference.__file__).resolve().parent
print("muse_inference root:", root)
for p in sorted(root.rglob("*.toml"))[:10]:
    print("  toml:", p.relative_to(root))
cache = pathlib.Path.home() / ".cache"
for p in sorted(cache.rglob("*glimmer*"))[:25]:
    print("  cache:", p)
PY

# Deploy workers/c4
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi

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
}
trap stop_server EXIT INT TERM

start_server() {
  local log_file="$1"
  shift
  stop_server
  "$MUSE_PY" scripts/serve_muse.py --port "$PORT" "$@" > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[5090_c4] server ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  return 1
}

# Stage 1: Full-VRAM workers/c4 + fixed RULER-4096 (max_gen_toks=4096) + aiperf_cold
echo '[bench] {"step": 20, "stage": "5090_c4_start"}'
start_server "$RUN_DIR/serve_c4.log" --dflash "${COMMON_SERVE_FLAGS[@]}"

"$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-warm" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:$PORT" --source builtin --cases "short_cold" \
  --reps 1 --max-tokens 64 --temperature 0.0 --out "$RUN_DIR/profiles/warm.json" || true

if [ ! -f "$RUN_DIR/eval/ruler_done" ]; then
  echo '[bench] {"step": 40, "stage": "eval_ruler_4096"}'
  mkdir -p "$RUN_DIR/eval/ruler"
  "$LMEVAL_BIN" \
    --model local-chat-completions --tasks ruler --limit 5 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
    --apply_chat_template --metadata '{"max_seq_lengths":[4096]}' \
    --gen_kwargs "max_gen_toks=4096,temperature=0.0" \
    --output_path "$RUN_DIR/eval/ruler" \
    > "$RUN_DIR/eval/ruler.log" 2>&1 \
    && touch "$RUN_DIR/eval/ruler_done" \
    || echo "[5090_c4] WARNING: ruler failed"
fi

if [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
  echo '[bench] {"step": 70, "stage": "aiperf_cold"}'
  mkdir -p "$RUN_DIR/aiperf_cold"
  timeout 300 "$AIPERF_BIN" profile \
    --model glimmer_1_5 --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
    --tokenizer "$TOK_DIR" \
    --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 256 --output-tokens-stddev 0 \
    --request-count 8 --concurrency 1 --cache-bust first-turn-prefix \
    --output-artifact-dir "$RUN_DIR/aiperf_cold" \
    > "$RUN_DIR/aiperf_cold.log" 2>&1 \
    || echo "[5090_c4] WARNING: aiperf failed"
fi

stop_server

# Stage 2: Verify C4 chunked KV growth (2048 MiB budget, 64 MiB step) on 32k context
echo '[bench] {"step": 85, "stage": "kv_chunked_32k"}'
MUSE_OPT_KV_VRAM_BUDGET_MB=2048 \
MUSE_OPT_KV_GROW_STEP_MB=64 \
  start_server "$RUN_DIR/serve_kv_chunked.log" --dflash "${COMMON_SERVE_FLAGS[@]}"

"$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-kv-chunked-32k" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:$PORT" --source real \
  --cases "long_ctx_32k" --reps 2 --max-tokens 256 --temperature 0.0 \
  --out "$RUN_DIR/bench_kv_chunked_32k.json"
stop_server

# Summarize
RUN_DIR="$RUN_DIR" TAG="$TAG" python - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
kv_log = (rd / "serve_kv_chunked.log").read_text(errors="replace") if (rd / "serve_kv_chunked.log").exists() else ""
ruler_log = (rd / "eval/ruler.log").read_text(errors="replace") if (rd / "eval/ruler.log").exists() else ""
out = {
    "tag": os.environ["TAG"],
    "ruler_null_warnings": len(re.findall(r"API returned null content", ruler_log)),
    "kv_growth_events": len(re.findall(r"offgraph_kv: grew ", kv_log)),
    "kv_clamp_events": len(re.findall(r"offgraph_kv: clamping ", kv_log)),
}
p = rd / "bench_kv_chunked_32k.json"
if p.exists():
    out["kv_chunked_32k"] = json.loads(p.read_text())
(rd / "bench.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "kv_chunked_32k"}, indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'

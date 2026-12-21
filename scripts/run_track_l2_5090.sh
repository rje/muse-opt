#!/usr/bin/env bash
# Wave 4 L2 (RTX 5090 32 GB, Blackwell sm_120, NVFP4):
# Same-host A/B comparing:
#   1. Control: stock bundled muse_glimmer_batching_worker
#   2. Candidate: stacked prebuilt local GLIBC_2.34 workers/c3 (default env = full VRAM +
#      B2 draft_forward CUDA graph + static_output_sizes resize fix + no 15->7->3 throttling)
# Plus temp=0.7, aiperf_cold, gsm8k (limit=50), full humaneval (164), and isolated nsys.
#
# Usage:
#   bash scripts/run_track_l2_5090.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx5090-l2-ab}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
AIPERF_BIN="$EVAL_VENV/bin/aiperf"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

if [ ! -f "$RUN_DIR/env_info.txt" ]; then
  {
    echo "=== TIMESTAMP ==="
    date -u +%FT%TZ
    echo "=== TAG ==="
    echo "$TAG"
    echo "=== GPU ==="
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
    nvidia-smi | grep -i "CUDA Version" || true
    echo "=== GLIBC ==="
    python -c "import os; print(os.confstr('CS_GNU_LIBC_VERSION'))" || true
    echo "=== TORCH/TRITON ==="
    python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)" || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
"$MUSE_BIN" pull glimmer_1_5

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
[ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  [ -f "$WORKER_DIR/$so" ] && [ ! -f "$WORKER_DIR/${so}.orig" ] && cp -p "$WORKER_DIR/$so" "$WORKER_DIR/${so}.orig" || true
done

install_c3_worker() {
  local src_dir="$1"
  [ -f "$src_dir/muse_glimmer_batching_worker" ] || { echo "[l2_5090] ERROR: missing $src_dir/muse_glimmer_batching_worker" >&2; exit 1; }
  chmod +x "$src_dir/muse_glimmer_batching_worker"
  cp -p "$src_dir/muse_glimmer_batching_worker" "$INSTALLED_BIN"
  chmod +x "$INSTALLED_BIN"
  for so in libaoti_cuda_shims.so libextension_cuda.so; do
    [ -f "$src_dir/$so" ] && cp -p "$src_dir/$so" "$WORKER_DIR/$so" || true
  done
  [ -f "$src_dir/executorch_c3.patch" ] && cp -p "$src_dir/executorch_c3.patch" "$RUN_DIR/" || true
  export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
  [ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
  if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
    [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
  fi
  ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_c3_ldd.txt" 2>&1 || true
}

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
      echo "[l2_5090] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[l2_5090] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[l2_5090] ERROR: server timed out waiting for /health" >&2
  stop_server
  return 1
}

# ==============================================================================
# Stage 1: Same-host control (stock bundled muse_glimmer_batching_worker)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_control_greedy.json" ]; then
  echo '[bench] {"step": 10, "stage": "l2_control_greedy"}'
  start_server "$RUN_DIR/serve_control.log" "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
    --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
    --tag "${TAG}-control" --out "$RUN_DIR/bench_control_greedy.json"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_32k" \
    --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-control-32k" --out "$RUN_DIR/bench_control_greedy_32k.json"
  stop_server
fi

# ==============================================================================
# Stage 2: Candidate (workers/c3, default env = full VRAM + B2 graph/fixes)
# ==============================================================================
install_c3_worker "${DATA:-/workspace/data}/worker"

NEED_S2=0
for f in bench_c3_greedy.json bench_c3_temp07.json aiperf_cold/profile_export_aiperf.json eval/gsm8k_done eval/humaneval/humaneval_summary.json; do
  [ -e "$RUN_DIR/$f" ] || NEED_S2=1
done

if [ "$NEED_S2" -eq 1 ]; then
  start_server "$RUN_DIR/serve_c3.log" "${COMMON_SERVE_FLAGS[@]}"

  if [ ! -f "$RUN_DIR/bench_c3_greedy.json" ]; then
    echo '[bench] {"step": 35, "stage": "l2_c3_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
      --tag "${TAG}-c3-greedy" --out "$RUN_DIR/bench_c3_greedy.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-c3-greedy-32k" --out "$RUN_DIR/bench_c3_greedy_32k.json"
  fi

  if [ ! -f "$RUN_DIR/bench_c3_temp07.json" ]; then
    echo '[bench] {"step": 55, "stage": "l2_c3_temp07"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-c3-temp07" --out "$RUN_DIR/bench_c3_temp07.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_16k,long_ctx_32k" \
      --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-c3-temp07-long" --out "$RUN_DIR/bench_c3_temp07_long.json"
  fi

  if [ -x "$AIPERF_BIN" ] && [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
    echo '[bench] {"step": 70, "stage": "l2_c3_aiperf_cold"}'
    mkdir -p "$RUN_DIR/aiperf_cold"
    timeout 300 "$AIPERF_BIN" profile \
      --model glimmer_1_5 --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
      --tokenizer "$TOK_DIR" \
      --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
      --output-tokens-mean 256 --output-tokens-stddev 0 \
      --request-count 8 --concurrency 1 --cache-bust first-turn-prefix \
      --output-artifact-dir "$RUN_DIR/aiperf_cold" \
      > "$RUN_DIR/aiperf_cold.log" 2>&1 \
      || echo "[l2_5090] WARNING: aiperf cold failed"
  fi

  if [ -x "$LMEVAL_BIN" ] && [ ! -e "$RUN_DIR/eval/gsm8k_done" ]; then
    echo '[bench] {"step": 85, "stage": "l2_c3_eval_gsm8k"}'
    mkdir -p "$RUN_DIR/eval/gsm8k"
    timeout 720 "$LMEVAL_BIN" \
      --model local-chat-completions --tasks gsm8k --limit 50 \
      --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
      --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
      --output_path "$RUN_DIR/eval/gsm8k" \
      > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
      && touch "$RUN_DIR/eval/gsm8k_done" \
      || echo "[l2_5090] WARNING: gsm8k failed (see eval/gsm8k.log)"
  fi

  if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
    echo '[bench] {"step": 100, "stage": "l2_c3_eval_humaneval"}'
    mkdir -p "$RUN_DIR/eval/humaneval"
    timeout 900 "$EVAL_VENV/bin/python" scripts/eval_humaneval.py \
      --base-url "http://127.0.0.1:$PORT" \
      --model glimmer_1_5 \
      --out-dir "$RUN_DIR/eval/humaneval" \
      > "$RUN_DIR/eval/humaneval.log" 2>&1 \
      || echo "[l2_5090] WARNING: humaneval failed (see eval/humaneval.log)"
  fi

  stop_server
fi

# ==============================================================================
# Stage 3: Isolated startup-free nsys decode (512 tok) on workers/c3
# ==============================================================================
echo '[bench] {"step": 115, "stage": "l2_5090_nsys"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" l2_5090_c3 512 "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[l2_5090] WARNING: nsys l2_5090_c3 failed"

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" python - <<'PY'
import json, os, time
run_dir = os.environ["RUN_DIR"]
def maybe_load(rel):
    p = os.path.join(run_dir, rel)
    if os.path.isfile(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            return {"load_error": repr(e)}
    return None

summary = {
    "tag": os.environ["TAG"],
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "control_greedy": maybe_load("bench_control_greedy.json"),
    "control_greedy_32k": maybe_load("bench_control_greedy_32k.json"),
    "c3_greedy": maybe_load("bench_c3_greedy.json"),
    "c3_greedy_32k": maybe_load("bench_c3_greedy_32k.json"),
    "c3_temp07": maybe_load("bench_c3_temp07.json"),
    "c3_temp07_long": maybe_load("bench_c3_temp07_long.json"),
    "humaneval": maybe_load("eval/humaneval/humaneval_summary.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[l2_5090] wrote", os.path.join(run_dir, "bench.json"))
PY

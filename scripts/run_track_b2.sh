#!/usr/bin/env bash
# Track B2 (RTX 3090): Clean prebuilt worker (GLIBC_2.34) with:
#   - Shape-gated `draft_forward` CUDA graph + static_output_sizes resize fix (eliminates B1 HTTP 500)
#   - No 15->7->3 throttling; optional per-session binary bypass (MUSE_OPT_SESSION_BYPASS=1, default OFF)
#   - `-DET_MIN_LOG_LEVEL=Error`
#
# Runs on ONE RTX 3090 host:
#   1. Deploy prebuilt worker/muse_glimmer_batching_worker + .so shims from B2 workers/b2
#   2. Sparse-fetch ExecuTorch Triton kernels + run fixed bench_drafter_kernels.py
#   3. Default (Graph ON, bypass OFF): greedy + temp=0.7 + 32k + aiperf_cold + gsm8k/ruler/humaneval
#   4. Same-host A/B toggles: MUSE_OPT_DISABLE_DRAFT_GRAPH=1 and MUSE_OPT_SESSION_BYPASS=1
#   5. Isolated startup-free nsys (dflash_on 512 tok)
#
# Usage:
#   bash scripts/run_track_b2.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-b2-clean}"
PORT="${MUSE_PORT:-8000}"

ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
ET_DIR="/opt/executorch"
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
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    nvidia-smi | grep -i "CUDA Version" || true
    echo "=== GLIBC ==="
    python -c "import os; print(os.confstr('CS_GNU_LIBC_VERSION'))" || true
    echo "=== TORCH/TRITON ==="
    python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)" || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

# ==============================================================================
# Stage 0: Deploy prebuilt worker binary from B2 ($DATA/worker/)
# ==============================================================================
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[track_b2] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_b2.patch" ] && cp -p "$PREBUILT_DIR/executorch_b2.patch" "$RUN_DIR/" || true
echo '[bench] {"step": 10, "stage": "deploy_prebuilt_b2"}'

INSTALLED_BIN=$("$MUSE_PY" - <<'PY'
import pathlib, muse_inference
root = pathlib.Path(muse_inference.__file__).resolve().parent
hits = list(root.rglob("muse_glimmer_batching_worker"))
if hits:
    print(hits[0])
PY
)
echo "[track_b2] installed worker: ${INSTALLED_BIN:-NOT_FOUND}"
if [ -z "${INSTALLED_BIN:-}" ]; then
  echo "[track_b2] ERROR: could not locate muse_glimmer_batching_worker in $MUSE_VENV" >&2
  exit 1
fi
[ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  if [ -f "$PREBUILT_DIR/$so" ]; then
    [ -f "$WORKER_DIR/$so" ] && [ ! -f "$WORKER_DIR/${so}.orig" ] && cp -p "$WORKER_DIR/$so" "$WORKER_DIR/${so}.orig" || true
    cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so"
  fi
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  echo "[track_b2] installing cuda-cudart-13-2 for libcudart.so.13..."
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_ldd.txt" 2>&1 || true
cat "$RUN_DIR/worker_ldd.txt"

# ==============================================================================
# Stage 0b: Fixed standalone Triton drafter kernel microbenchmark (M=16)
# ==============================================================================
if [ ! -f "$RUN_DIR/drafter_kernel_microbench.json" ]; then
  echo '[bench] {"step": 18, "stage": "drafter_microbench"}'
  if ! command -v gcc >/dev/null 2>&1; then
    echo "[track_b2] installing build-essential for Triton driver compilation..."
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends build-essential
  fi
  if [ ! -d "$ET_DIR/backends/cuda/triton" ]; then
    echo "[track_b2] sparse-fetching ExecuTorch Triton kernels ($ET_SHA)..."
    git init "$ET_DIR"
    git -C "$ET_DIR" remote add origin https://github.com/pytorch/executorch.git
    git -C "$ET_DIR" config core.sparseCheckout true
    git -C "$ET_DIR" sparse-checkout set backends/cuda/autotune backends/cuda/triton backends/cuda/utils
    git -C "$ET_DIR" fetch --depth 1 --filter=blob:none origin "$ET_SHA"
    git -C "$ET_DIR" checkout FETCH_HEAD
  fi
  python scripts/bench_drafter_kernels.py \
    --executorch-root "$ET_DIR" \
    --out "$RUN_DIR/drafter_kernel_microbench.json" \
    > "$RUN_DIR/drafter_kernel_microbench.log" 2>&1 \
    || echo "[track_b2] WARNING: drafter microbench exited nonzero (see drafter_kernel_microbench.log)"
  cat "$RUN_DIR/drafter_kernel_microbench.log" || true
fi

# ==============================================================================
# Stage 1: Pull model + Benchmark workers/b2 default (Graph ON, bypass OFF)
# ==============================================================================
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
"$MUSE_BIN" pull glimmer_1_5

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
      echo "[track_b2] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[track_b2] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[track_b2] ERROR: server timed out waiting for /health" >&2
  return 1
}

NEED_S1=0
for f in bench_dflash_on_greedy.json bench_dflash_on_temp07.json aiperf_cold/profile_export_aiperf.json eval/gsm8k_done eval/ruler_done eval/humaneval/humaneval_summary.json; do
  [ -e "$RUN_DIR/$f" ] || NEED_S1=1
done

if [ "$NEED_S1" -eq 1 ]; then
  start_server "$RUN_DIR/serve_dflash_on.log" "${COMMON_SERVE_FLAGS[@]}"

  if [ ! -f "$RUN_DIR/bench_dflash_on_greedy.json" ]; then
    echo '[bench] {"step": 35, "stage": "b2_dflash_on_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
      --tag "${TAG}-greedy" --out "$RUN_DIR/bench_dflash_on_greedy.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-greedy-32k" --out "$RUN_DIR/bench_dflash_on_greedy_32k.json"
  fi

  if [ ! -f "$RUN_DIR/bench_dflash_on_temp07.json" ]; then
    echo '[bench] {"step": 50, "stage": "b2_dflash_on_temp07"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-temp07" --out "$RUN_DIR/bench_dflash_on_temp07.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_16k,long_ctx_32k" \
      --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-temp07-long" --out "$RUN_DIR/bench_dflash_on_temp07_long.json"
  fi

  if [ -x "$AIPERF_BIN" ] && [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
    echo '[bench] {"step": 65, "stage": "b2_aiperf_cold"}'
    mkdir -p "$RUN_DIR/aiperf_cold"
    timeout 300 "$AIPERF_BIN" profile \
      --model glimmer_1_5 --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
      --tokenizer "$TOK_DIR" \
      --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
      --output-tokens-mean 256 --output-tokens-stddev 0 \
      --request-count 8 --concurrency 1 --cache-bust first-turn-prefix \
      --output-artifact-dir "$RUN_DIR/aiperf_cold" \
      > "$RUN_DIR/aiperf_cold.log" 2>&1 \
      || echo "[track_b2] WARNING: aiperf cold failed"
  fi

  if [ -x "$LMEVAL_BIN" ]; then
    if [ ! -e "$RUN_DIR/eval/gsm8k_done" ]; then
      echo '[bench] {"step": 80, "stage": "b2_eval_gsm8k"}'
      mkdir -p "$RUN_DIR/eval/gsm8k"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks gsm8k --limit 50 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
        --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
        --output_path "$RUN_DIR/eval/gsm8k" \
        > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
        && touch "$RUN_DIR/eval/gsm8k_done" \
        || echo "[track_b2] WARNING: gsm8k failed (see eval/gsm8k.log)"
    fi

    if [ ! -e "$RUN_DIR/eval/ruler_done" ]; then
      echo '[bench] {"step": 95, "stage": "b2_eval_ruler"}'
      mkdir -p "$RUN_DIR/eval/ruler"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks ruler --limit 5 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
        --apply_chat_template --metadata '{"max_seq_lengths":[4096,16384]}' \
        --gen_kwargs "max_gen_toks=256,temperature=0.0" \
        --output_path "$RUN_DIR/eval/ruler" \
        > "$RUN_DIR/eval/ruler.log" 2>&1 \
        && touch "$RUN_DIR/eval/ruler_done" \
        || echo "[track_b2] WARNING: ruler failed (see eval/ruler.log)"
    fi
  fi

  if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
    echo '[bench] {"step": 105, "stage": "b2_eval_humaneval"}'
    mkdir -p "$RUN_DIR/eval/humaneval"
    timeout 900 "$EVAL_VENV/bin/python" scripts/eval_humaneval.py \
      --base-url "http://127.0.0.1:$PORT" \
      --model glimmer_1_5 \
      --out-dir "$RUN_DIR/eval/humaneval" \
      > "$RUN_DIR/eval/humaneval.log" 2>&1 \
      || echo "[track_b2] WARNING: humaneval failed (see eval/humaneval.log)"
  fi

  stop_server
fi

# ==============================================================================
# Stage 2: Same-host A/B toggles (draft graph OFF, per-session bypass ON)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_ab_no_draft_graph.json" ]; then
  echo '[bench] {"step": 115, "stage": "b2_ab_no_draft_graph"}'
  MUSE_OPT_DISABLE_DRAFT_GRAPH=1 start_server "$RUN_DIR/serve_ab_no_graph.log" "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 3 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-ab-no-draft-graph" --out "$RUN_DIR/bench_ab_no_draft_graph.json"
  stop_server
fi

if [ ! -f "$RUN_DIR/bench_ab_session_bypass.json" ]; then
  echo '[bench] {"step": 122, "stage": "b2_ab_session_bypass"}'
  MUSE_OPT_SESSION_BYPASS=1 start_server "$RUN_DIR/serve_ab_session_bypass.log" "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,med_code" \
    --reps 3 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-ab-session-bypass" --out "$RUN_DIR/bench_ab_session_bypass.json"
  stop_server
fi

# ==============================================================================
# Stage 3: Isolated startup-free nsys (verify draft_forward graph & no regression)
# ==============================================================================
echo '[bench] {"step": 130, "stage": "b2_nsys_dflash_on"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" dflash_on 512 "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[track_b2] WARNING: nsys dflash_on failed"

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" python - <<'PY'
import json, os, time
run_dir = os.environ["RUN_DIR"]
tag = os.environ["TAG"]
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
    "tag": tag,
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "drafter_kernel_microbench": maybe_load("drafter_kernel_microbench.json"),
    "dflash_on_greedy": maybe_load("bench_dflash_on_greedy.json"),
    "dflash_on_greedy_32k": maybe_load("bench_dflash_on_greedy_32k.json"),
    "dflash_on_temp07": maybe_load("bench_dflash_on_temp07.json"),
    "dflash_on_temp07_long": maybe_load("bench_dflash_on_temp07_long.json"),
    "ab_no_draft_graph": maybe_load("bench_ab_no_draft_graph.json"),
    "ab_session_bypass": maybe_load("bench_ab_session_bypass.json"),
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
print("[track_b2] wrote", os.path.join(run_dir, "bench.json"))
PY

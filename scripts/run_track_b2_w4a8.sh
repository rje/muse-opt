#!/usr/bin/env bash
# Wave 2 B2-3 (RTX 3090): Same-host A/B comparison of:
#   1. Control: stock `cuda-int4-text` + workers/b2
#   2. Candidate: native sm_86 `glimmer15-b2-sm86` (W4A8 q4_zpf16_a8 drafter + q4_gs32_zpf16 KV) + workers/b2
#   3. VRAM-budgeted KV check: `glimmer15-b2-sm86` + workers/b2-kv (MUSE_OPT_KV_VRAM_BUDGET_MB=2048)
# Plus full capability evals (gsm8k, fixed ruler max_gen_toks=1024, humaneval), aiperf_cold, and isolated nsys.
#
# Usage:
#   bash scripts/run_track_b2_w4a8.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-b2-w4a8}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
AIPERF_BIN="$EVAL_VENV/bin/aiperf"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

B2_DIR="${DATA:-/workspace/data}/${B2_LOCAL_NAME:-glimmer15_b2_sm86}"
B2_MODEL="$B2_DIR/model.pte"
COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== TAG ==="
  echo "$TAG"
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
  nvidia-smi | grep -i "CUDA Version" || true
  echo "=== B2 ARTIFACT ==="
  ls -lh "$B2_DIR" || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

[ -f "$B2_MODEL" ] || { echo "[b2_w4a8] ERROR: missing $B2_MODEL" >&2; exit 1; }
[ -f "$B2_DIR/aoti_cuda_blob.ptd" ] || { echo "[b2_w4a8] ERROR: missing $B2_DIR/aoti_cuda_blob.ptd" >&2; exit 1; }

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
[ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  [ -f "$WORKER_DIR/$so" ] && [ ! -f "$WORKER_DIR/${so}.orig" ] && cp -p "$WORKER_DIR/$so" "$WORKER_DIR/${so}.orig" || true
done

install_worker() {
  local src_dir="$1"
  chmod +x "$src_dir/muse_glimmer_batching_worker"
  cp -p "$src_dir/muse_glimmer_batching_worker" "$INSTALLED_BIN"
  chmod +x "$INSTALLED_BIN"
  for so in libaoti_cuda_shims.so libextension_cuda.so; do
    [ -f "$src_dir/$so" ] && cp -p "$src_dir/$so" "$WORKER_DIR/$so" || true
  done
  export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
  [ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
  if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
    [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
  fi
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
      echo "[b2_w4a8] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[b2_w4a8] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[b2_w4a8] ERROR: server timed out" >&2
  return 1
}

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
"$MUSE_BIN" pull glimmer_1_5
install_worker "${DATA:-/workspace/data}/worker"

# ==============================================================================
# Stage 1: Same-host control (stock cuda-int4-text + workers/b2)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_control_greedy.json" ]; then
  echo '[bench] {"step": 10, "stage": "control_greedy"}'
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
# Stage 2: Candidate (glimmer15-b2-sm86 W4A8 drafter + q4_gs32_zpf16 KV + workers/b2)
# ==============================================================================
NEED_S2=0
for f in bench_w4a8_greedy.json bench_w4a8_temp07.json aiperf_cold/profile_export_aiperf.json eval/gsm8k_done eval/ruler_done eval/humaneval/humaneval_summary.json; do
  [ -e "$RUN_DIR/$f" ] || NEED_S2=1
done

if [ "$NEED_S2" -eq 1 ]; then
  start_server "$RUN_DIR/serve_w4a8.log" --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}"

  if [ ! -f "$RUN_DIR/bench_w4a8_greedy.json" ]; then
    echo '[bench] {"step": 30, "stage": "w4a8_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
      --tag "${TAG}-w4a8-greedy" --out "$RUN_DIR/bench_w4a8_greedy.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-w4a8-greedy-32k" --out "$RUN_DIR/bench_w4a8_greedy_32k.json"
  fi

  if [ ! -f "$RUN_DIR/bench_w4a8_temp07.json" ]; then
    echo '[bench] {"step": 45, "stage": "w4a8_temp07"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-w4a8-temp07" --out "$RUN_DIR/bench_w4a8_temp07.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_16k,long_ctx_32k" \
      --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-w4a8-temp07-long" --out "$RUN_DIR/bench_w4a8_temp07_long.json"
  fi

  if [ -x "$AIPERF_BIN" ] && [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
    echo '[bench] {"step": 60, "stage": "w4a8_aiperf_cold"}'
    mkdir -p "$RUN_DIR/aiperf_cold"
    timeout 300 "$AIPERF_BIN" profile \
      --model glimmer_1_5 --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
      --tokenizer "$TOK_DIR" \
      --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
      --output-tokens-mean 256 --output-tokens-stddev 0 \
      --request-count 8 --concurrency 1 --cache-bust first-turn-prefix \
      --output-artifact-dir "$RUN_DIR/aiperf_cold" \
      > "$RUN_DIR/aiperf_cold.log" 2>&1 \
      || echo "[b2_w4a8] WARNING: aiperf cold failed"
  fi

  if [ -x "$LMEVAL_BIN" ]; then
    if [ ! -e "$RUN_DIR/eval/gsm8k_done" ]; then
      echo '[bench] {"step": 75, "stage": "w4a8_eval_gsm8k"}'
      mkdir -p "$RUN_DIR/eval/gsm8k"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks gsm8k --limit 50 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
        --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
        --output_path "$RUN_DIR/eval/gsm8k" \
        > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
        && touch "$RUN_DIR/eval/gsm8k_done" \
        || echo "[b2_w4a8] WARNING: gsm8k failed"
    fi

    if [ ! -e "$RUN_DIR/eval/ruler_done" ]; then
      echo '[bench] {"step": 90, "stage": "w4a8_eval_ruler"}'
      mkdir -p "$RUN_DIR/eval/ruler"
      timeout 900 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks ruler --limit 5 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
        --apply_chat_template --metadata '{"max_seq_lengths":[4096]}' \
        --gen_kwargs "max_gen_toks=1024,temperature=0.0" \
        --output_path "$RUN_DIR/eval/ruler" \
        > "$RUN_DIR/eval/ruler.log" 2>&1 \
        && touch "$RUN_DIR/eval/ruler_done" \
        || echo "[b2_w4a8] WARNING: ruler failed"
    fi
  fi

  if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
    echo '[bench] {"step": 105, "stage": "w4a8_eval_humaneval"}'
    mkdir -p "$RUN_DIR/eval/humaneval"
    timeout 900 "$EVAL_VENV/bin/python" scripts/eval_humaneval.py \
      --base-url "http://127.0.0.1:$PORT" \
      --model glimmer_1_5 \
      --out-dir "$RUN_DIR/eval/humaneval" \
      > "$RUN_DIR/eval/humaneval.log" 2>&1 \
      || echo "[b2_w4a8] WARNING: humaneval failed"
  fi

  stop_server
fi

# ==============================================================================
# Stage 3: Isolated nsys on glimmer15-b2-sm86 (verify splitk gone & native sm_86 prefill!)
# ==============================================================================
echo '[bench] {"step": 120, "stage": "w4a8_nsys"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" w4a8_on 512 --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[b2_w4a8] WARNING: nsys w4a8_on failed"

# ==============================================================================
# Stage 4: VRAM-budgeted offgraph_kv check (workers/b2-kv, 2048 MiB clamp)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_b2_kv_budget.json" ] && [ -f "${DATA:-/workspace/data}/worker_kv/muse_glimmer_batching_worker" ]; then
  echo '[bench] {"step": 135, "stage": "w4a8_kv_budget"}'
  install_worker "${DATA:-/workspace/data}/worker_kv"
  MUSE_OPT_KV_VRAM_BUDGET_MB=2048 start_server "$RUN_DIR/serve_b2_kv.log" --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" \
    --cases "long_ctx_32k,agent_multiturn" --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-kv-budget-2g" --out "$RUN_DIR/bench_b2_kv_budget.json"
  stop_server
fi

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
    "w4a8_greedy": maybe_load("bench_w4a8_greedy.json"),
    "w4a8_greedy_32k": maybe_load("bench_w4a8_greedy_32k.json"),
    "w4a8_temp07": maybe_load("bench_w4a8_temp07.json"),
    "w4a8_temp07_long": maybe_load("bench_w4a8_temp07_long.json"),
    "b2_kv_budget": maybe_load("bench_b2_kv_budget.json"),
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
print("[b2_w4a8] wrote", os.path.join(run_dir, "bench.json"))
PY

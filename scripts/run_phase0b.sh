#!/usr/bin/env bash
# Phase-0b airtight RTX 3090 baseline runner:
#   - Uses scripts/serve_muse.py (evict_idle_sessions=True, queue_requests=True) to eliminate HTTP 429s.
#   - Measures steady-state decode (max_tokens=512, excluding first 128 prompt-echo chunks) at temp=0.0 & temp=0.7.
#   - Includes long_ctx_32k (filled-context decode test) and warm-vs-cold prefix invariance.
#   - Runs apples-to-apples DFlash ON vs OFF invariance with BOTH at --prefix-cache-entries 0 --concurrency 1.
#   - Captures 4 isolated, startup-free nsys reports via `nsys launch`/`start`/`stop`.
#   - Runs off-the-shelf capability baseline: lm-eval gsm8k (max_gen_toks=2048), ruler (4k,16k), evalplus humaneval.
#
# Usage:
#   bash scripts/run_phase0b.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-phase0b}"
PORT="${MUSE_PORT:-8000}"

COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)
COLD_SERVE_FLAGS=(--context 65536 --concurrency 1 --prefix-cache-entries 0)

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
AIPERF_BIN="$EVAL_VENV/bin/aiperf"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"
EVALPLUS_BIN="$EVAL_VENV/bin/evalplus.evaluate"

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

if [ ! -x "$MUSE_BIN" ]; then
  echo "[run_phase0b] ERROR: $MUSE_BIN not found; run scripts/setup_remote.sh first." >&2
  exit 1
fi

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[run_phase0b] stopping serve_muse.py (pid=$SERVER_PID)..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

start_server() {
  local log_file="$1"
  shift
  stop_server
  echo "[run_phase0b] starting: $MUSE_PY scripts/serve_muse.py --port $PORT $*"
  "$MUSE_PY" scripts/serve_muse.py --port "$PORT" "$@" > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[run_phase0b] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[run_phase0b] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[run_phase0b] ERROR: server did not become ready in time; tail of $log_file:" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
echo "[run_phase0b] tokenizer dir: $TOK_DIR"

# ==============================================================================
# Stage 0: Environment info & model pull
# ==============================================================================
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
    echo "=== MUSE-INFERENCE ==="
    "$MUSE_PY" -c "import importlib.metadata, muse_inference; print('muse_inference', importlib.metadata.version('muse-inference'), muse_inference.__file__)" || true
    echo "TOKENIZER_DIR=$TOK_DIR"
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

echo "[run_phase0b] pulling glimmer_1_5 (idempotent if cached)..."
"$MUSE_BIN" pull glimmer_1_5
"$MUSE_BIN" pull --list > "$RUN_DIR/model_cache.txt" 2>&1 || true

# ==============================================================================
# Stage 1: DFlash-2 ON (--context 65536 --concurrency 2 --prefix-cache-entries 2)
# ==============================================================================
NEED_S1=0
for f in bench_dflash_on_greedy.json bench_dflash_on_temp07.json prefix_invariance.json aiperf_cold/profile_export_aiperf.json; do
  [ -f "$RUN_DIR/$f" ] || NEED_S1=1
done

if [ "$NEED_S1" -eq 1 ]; then
  start_server "$RUN_DIR/serve_dflash_on.log" "${COMMON_SERVE_FLAGS[@]}"

  if [ ! -f "$RUN_DIR/bench_dflash_on_greedy.json" ]; then
    echo "[run_phase0b] Stage 1a: DFlash-2 ON greedy steady-state (temp=0.0, max_tokens=512, incl 32k)..."
    echo '[bench] {"step": 10, "stage": "dflash_on_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
      --tag "${TAG}-dflash-on-greedy" \
      --out "$RUN_DIR/bench_dflash_on_greedy.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --cases "long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-dflash-on-greedy-32k" \
      --out "$RUN_DIR/bench_dflash_on_greedy_32k.json"
  fi

  if [ ! -f "$RUN_DIR/bench_dflash_on_temp07.json" ]; then
    echo "[run_phase0b] Stage 1b: DFlash-2 ON real sampling (temp=0.7, top_p=0.95, seed=42)..."
    echo '[bench] {"step": 20, "stage": "dflash_on_temp07"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-dflash-on-temp07" \
      --out "$RUN_DIR/bench_dflash_on_temp07.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --cases "long_ctx_16k,long_ctx_32k" \
      --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-dflash-on-temp07-long" \
      --out "$RUN_DIR/bench_dflash_on_temp07_long.json"
  fi

  if [ ! -f "$RUN_DIR/prefix_invariance.json" ]; then
    echo "[run_phase0b] Stage 1c: warm-vs-cold prefix-cache invariance..."
    echo '[bench] {"step": 30, "stage": "prefix_invariance"}'
    python scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --tag "${TAG}-prefix-inv" \
      --prefix-invariance-out "$RUN_DIR/prefix_invariance.json"
  fi

  if [ -x "$AIPERF_BIN" ] && [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
    echo "[run_phase0b] Stage 1d: aiperf cold (2048 -> 256, 8 reqs, cache-bust, evict_idle_sessions=True)..."
    echo '[bench] {"step": 40, "stage": "aiperf_cold"}'
    mkdir -p "$RUN_DIR/aiperf_cold"
    timeout 300 "$AIPERF_BIN" profile \
      --model glimmer_1_5 \
      --url "http://127.0.0.1:$PORT" \
      --endpoint-type chat \
      --streaming \
      --tokenizer "$TOK_DIR" \
      --synthetic-input-tokens-mean 2048 \
      --synthetic-input-tokens-stddev 0 \
      --output-tokens-mean 256 \
      --output-tokens-stddev 0 \
      --request-count 8 \
      --concurrency 1 \
      --cache-bust first-turn-prefix \
      --output-artifact-dir "$RUN_DIR/aiperf_cold" \
      > "$RUN_DIR/aiperf_cold.log" 2>&1 \
      || echo "[run_phase0b] WARNING: aiperf cold failed (see aiperf_cold.log)"
  fi

  stop_server
fi

# ==============================================================================
# Stage 2: Apples-to-Apples DFlash ON vs OFF (BOTH cache=0, concurrency=1)
# ==============================================================================
if [ ! -f "$RUN_DIR/invariance_dflash_on_nocache.json" ]; then
  start_server "$RUN_DIR/serve_inv_on_nocache.log" "${COLD_SERVE_FLAGS[@]}"
  echo "[run_phase0b] Stage 2a: DFlash ON (cache=0) invariance snapshot..."
  echo '[bench] {"step": 50, "stage": "inv_dflash_on_nocache"}'
  python scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" \
    --tag "${TAG}-dflash-on-nocache" \
    --invariance-out "$RUN_DIR/invariance_dflash_on_nocache.json"
  stop_server
fi

if [ ! -f "$RUN_DIR/bench_dflash_off_greedy.json" ] || [ ! -f "$RUN_DIR/invariance_dflash_off_nocache.json" ]; then
  start_server "$RUN_DIR/serve_dflash_off.log" "${COLD_SERVE_FLAGS[@]}" --no-dflash

  if [ ! -f "$RUN_DIR/bench_dflash_off_greedy.json" ]; then
    echo "[run_phase0b] Stage 2b: DFlash OFF (cache=0) greedy steady-state..."
    echo '[bench] {"step": 60, "stage": "dflash_off_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k,agent_multiturn" \
      --reps 2 --warmup 1 --temperature 0.0 --send-timings-header \
      --tag "${TAG}-dflash-off-greedy" \
      --out "$RUN_DIR/bench_dflash_off_greedy.json"
  fi

  if [ ! -f "$RUN_DIR/invariance_dflash_off_nocache.json" ]; then
    echo "[run_phase0b] Stage 2c: DFlash OFF (cache=0) invariance snapshot..."
    python scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --tag "${TAG}-dflash-off-nocache" \
      --invariance-out "$RUN_DIR/invariance_dflash_off_nocache.json"
  fi

  stop_server
fi

if [ -f "$RUN_DIR/invariance_dflash_on_nocache.json" ] && [ -f "$RUN_DIR/invariance_dflash_off_nocache.json" ] && [ ! -f "$RUN_DIR/invariance_diff_nocache.json" ]; then
  python scripts/bench_muse.py \
    --diff-invariance "$RUN_DIR/invariance_dflash_off_nocache.json" "$RUN_DIR/invariance_dflash_on_nocache.json" \
    --out "$RUN_DIR/invariance_diff_nocache.json"
fi

# ==============================================================================
# Stage 3: 4 Isolated Startup-Free `nsys` Profiles + `ncu` Permission Probe
# ==============================================================================
echo "[run_phase0b] Stage 3a: nsys isolated (dflash_on decode 512 + prefill16k)..."
echo '[bench] {"step": 100, "stage": "nsys_dflash_on"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" dflash_on 512 "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[run_phase0b] WARNING: nsys dflash_on failed"

echo "[run_phase0b] Stage 3b: nsys isolated (dflash_off decode 256 + prefill16k)..."
echo '[bench] {"step": 110, "stage": "nsys_dflash_off"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" dflash_off 256 "${COLD_SERVE_FLAGS[@]}" --no-dflash \
  || echo "[run_phase0b] WARNING: nsys dflash_off failed"

echo "[run_phase0b] Stage 3c: ncu permission probe..."
bash scripts/profile_nsys.sh --ncu-probe "$RUN_DIR/profiles" \
  || echo "[run_phase0b] WARNING: ncu probe failed"

# ==============================================================================
# Stage 4: Off-the-Shelf Capability Baseline (evict_idle_sessions=True)
# ==============================================================================
NEED_EVAL=0
[ -d "$RUN_DIR/eval/gsm8k" ] || NEED_EVAL=1
[ -d "$RUN_DIR/eval/ruler" ] || NEED_EVAL=1
[ -d "$RUN_DIR/eval/evalplus" ] || NEED_EVAL=1

if [ "$NEED_EVAL" -eq 1 ]; then
  if start_server "$RUN_DIR/serve_eval.log" "${COMMON_SERVE_FLAGS[@]}"; then
    if [ -x "$LMEVAL_BIN" ]; then
      if [ ! -d "$RUN_DIR/eval/gsm8k" ]; then
        echo "[run_phase0b] Stage 4a: lm-eval gsm8k (--limit 50, max_gen_toks=2048)..."
        echo '[bench] {"step": 200, "stage": "eval_gsm8k"}'
        mkdir -p "$RUN_DIR/eval/gsm8k"
        timeout 720 "$LMEVAL_BIN" \
          --model local-chat-completions \
          --tasks gsm8k \
          --limit 50 \
          --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
          --apply_chat_template \
          --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
          --output_path "$RUN_DIR/eval/gsm8k" \
          > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
          || echo "[run_phase0b] WARNING: lm-eval gsm8k failed (see eval/gsm8k.log)"
      fi

      if [ ! -d "$RUN_DIR/eval/ruler" ]; then
        echo "[run_phase0b] Stage 4b: lm-eval ruler (4k,16k --limit 5, max_gen_toks=256)..."
        echo '[bench] {"step": 210, "stage": "eval_ruler"}'
        mkdir -p "$RUN_DIR/eval/ruler"
        timeout 720 "$LMEVAL_BIN" \
          --model local-chat-completions \
          --tasks ruler \
          --limit 5 \
          --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
          --apply_chat_template \
          --metadata '{"max_seq_lengths":[4096,16384]}' \
          --gen_kwargs "max_gen_toks=256,temperature=0.0" \
          --output_path "$RUN_DIR/eval/ruler" \
          > "$RUN_DIR/eval/ruler.log" 2>&1 \
          || echo "[run_phase0b] WARNING: lm-eval ruler failed (see eval/ruler.log)"
      fi
    fi

    if [ -x "$EVALPLUS_BIN" ] && [ ! -d "$RUN_DIR/eval/evalplus" ]; then
      echo "[run_phase0b] Stage 4c: evalplus humaneval (--greedy, timeout 900s)..."
      echo '[bench] {"step": 220, "stage": "eval_evalplus"}'
      mkdir -p "$RUN_DIR/eval/evalplus"
      OPENAI_API_KEY="local" timeout 900 "$EVALPLUS_BIN" \
        --model glimmer_1_5 \
        --backend openai \
        --base-url "http://127.0.0.1:$PORT/v1" \
        --dataset humaneval \
        --greedy \
        --root "$RUN_DIR/eval/evalplus" \
        > "$RUN_DIR/eval/evalplus.log" 2>&1 \
        || echo "[run_phase0b] WARNING: evalplus failed or timed out (see eval/evalplus.log)"
    fi

    stop_server
  fi
fi

# ==============================================================================
# Final: write combined bench.json summary index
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
    "dflash_on_greedy": maybe_load("bench_dflash_on_greedy.json"),
    "dflash_on_greedy_32k": maybe_load("bench_dflash_on_greedy_32k.json"),
    "dflash_on_temp07": maybe_load("bench_dflash_on_temp07.json"),
    "dflash_on_temp07_long": maybe_load("bench_dflash_on_temp07_long.json"),
    "dflash_off_greedy": maybe_load("bench_dflash_off_greedy.json"),
    "invariance_diff_nocache": maybe_load("invariance_diff_nocache.json"),
    "prefix_invariance": maybe_load("prefix_invariance.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[run_phase0b] wrote", os.path.join(run_dir, "bench.json"))
PY

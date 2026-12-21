#!/usr/bin/env bash
# Phase-0 idempotent baseline runner for muse-opt on Vast.ai CUDA hosts.
#
# Runs high-priority artifacts FIRST so cloudrun's background B2 sync preserves them early:
#   Stage 0: env_info.txt + pull glimmer_1_5 + record cache size/path
#   Stage 1: Default server (DFlash-2 ON n_draft=15, Helion ON, prefix cache ON)
#            -> bench_dflash_on.json + invariance_dflash_on.json + aiperf cold/multiturn
#   Stage 2: DFlash-2 OFF (--no-dflash --prefix-cache-entries 0) + quick probes (n_draft=7, --no-helion-kernels)
#            -> bench_dflash_off.json + invariance_dflash_off.json + invariance_diff.json
#   Stage 3: Nsight Systems traces (dflash_on, dflash_off) + ncu permission probe
#   Stage 4: Baseline capability slice (lm-eval gsm8k/ruler + evalplus humaneval)
#   Final:   bench.json summary index
#
# Usage:
#   bash scripts/run_baseline.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-baseline}"
PORT="${MUSE_PORT:-8000}"

# 24 GB-safe serving flags for consumer cards (e.g. RTX 3090).
# Finding from ep6: default muse-inference serve (--concurrency 4 --prefix-cache-entries 8
# --prefix-checkpoint-prompt-end every) caused offgraph_kv to grow to 89,352 tokens (5.38 GiB)
# and OOM on long_ctx_16k after 3x 2k cold prompts (plus 5x forward_16 CUDA graph re-captures).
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
  echo "[run_baseline] ERROR: $MUSE_BIN not found; run scripts/setup_remote.sh first." >&2
  exit 1
fi

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[run_baseline] stopping muse-inference serve (pid=$SERVER_PID)..."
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
  echo "[run_baseline] starting: $MUSE_BIN serve --port $PORT $*"
  "$MUSE_BIN" serve --port "$PORT" "$@" > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[run_baseline] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[run_baseline] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[run_baseline] ERROR: server did not become ready in time; tail of $log_file:" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

# Resolve bundled glimmer_1_5 tokenizer path for aiperf & lm-eval.
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
echo "[run_baseline] tokenizer dir: $TOK_DIR"

# ==============================================================================
# Stage 0: Environment inspection & model pull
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
    ldd --version | head -n1 || true
    echo "=== PYTHON / MUSE-INFERENCE ==="
    "$MUSE_PY" -c "import importlib.metadata, muse_inference; print('muse_inference', importlib.metadata.version('muse-inference'), muse_inference.__file__)" || true
    echo "TOKENIZER_DIR=$TOK_DIR"
    echo "=== MUSE-INFERENCE --HELP ==="
    "$MUSE_BIN" --help || true
    echo "=== MUSE-INFERENCE SERVE --HELP ==="
    "$MUSE_BIN" serve --help || true
    echo "=== MUSE-INFERENCE PULL --LIST (BEFORE) ==="
    "$MUSE_BIN" pull --list || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

echo "[run_baseline] pulling glimmer_1_5 (idempotent if cached)..."
"$MUSE_BIN" pull glimmer_1_5
"$MUSE_BIN" pull --list > "$RUN_DIR/model_cache.txt" 2>&1 || true
cat "$RUN_DIR/model_cache.txt"

# ==============================================================================
# Stage 1: Default Server (DFlash-2 ON, n_draft=15, Helion ON, prefix cache ON)
# ==============================================================================
NEED_STAGE1=0
for f in bench_dflash_on.json invariance_dflash_on.json aiperf_cold/profile_export_aiperf.json aiperf_multiturn/profile_export_aiperf.json; do
  [ -f "$RUN_DIR/$f" ] || NEED_STAGE1=1
done

if [ "$NEED_STAGE1" -eq 1 ]; then
  start_server "$RUN_DIR/serve_dflash_on.log" "${COMMON_SERVE_FLAGS[@]}"

  if [ ! -f "$RUN_DIR/bench_dflash_on.json" ]; then
    echo "[run_baseline] Stage 1a: bench_muse.py (DFlash-2 ON)..."
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 \
      --warmup 1 \
      --send-timings-header \
      --tag "${TAG}-dflash-on" \
      --out "$RUN_DIR/bench_dflash_on.json"
  fi

  if [ ! -f "$RUN_DIR/invariance_dflash_on.json" ]; then
    echo "[run_baseline] Stage 1b: invariance snapshot (DFlash-2 ON)..."
    python scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --tag "${TAG}-dflash-on" \
      --invariance-out "$RUN_DIR/invariance_dflash_on.json"
  fi

  if [ -x "$AIPERF_BIN" ]; then
    if [ ! -d "$RUN_DIR/aiperf_cold" ]; then
      echo "[run_baseline] Stage 1c: aiperf cold prefill (2048 -> 128, cache-bust)..."
      mkdir -p "$RUN_DIR/aiperf_cold"
      timeout 300 "$AIPERF_BIN" profile \
        --model glimmer_1_5 \
        --url "http://127.0.0.1:$PORT" \
        --endpoint-type chat \
        --streaming \
        --tokenizer "$TOK_DIR" \
        --synthetic-input-tokens-mean 2048 \
        --synthetic-input-tokens-stddev 0 \
        --output-tokens-mean 128 \
        --output-tokens-stddev 0 \
        --request-count 8 \
        --concurrency 1 \
        --cache-bust first-turn-prefix \
        --output-artifact-dir "$RUN_DIR/aiperf_cold" \
        > "$RUN_DIR/aiperf_cold.log" 2>&1 \
        || echo "[run_baseline] WARNING: aiperf cold failed (see aiperf_cold.log)"
    fi

    if [ ! -d "$RUN_DIR/aiperf_multiturn" ]; then
      echo "[run_baseline] Stage 1d: aiperf multi-turn shared prefix..."
      mkdir -p "$RUN_DIR/aiperf_multiturn"
      timeout 300 "$AIPERF_BIN" profile \
        --model glimmer_1_5 \
        --url "http://127.0.0.1:$PORT" \
        --endpoint-type chat \
        --streaming \
        --tokenizer "$TOK_DIR" \
        --num-users 1 \
        --concurrency 1 \
        --session-turns-mean 4 \
        --shared-system-prompt-length 4000 \
        --user-context-prompt-length 512 \
        --output-tokens-mean 128 \
        --output-tokens-stddev 0 \
        --output-artifact-dir "$RUN_DIR/aiperf_multiturn" \
        > "$RUN_DIR/aiperf_multiturn.log" 2>&1 \
        || echo "[run_baseline] WARNING: aiperf multiturn failed (see aiperf_multiturn.log)"
    fi
  else
    echo "[run_baseline] WARNING: aiperf not installed; skipping aiperf stages"
  fi

  stop_server
fi

# ==============================================================================
# Stage 2: DFlash-2 OFF + Quick Knobs Probes (n_draft=7, --no-helion-kernels)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_dflash_off.json" ] || [ ! -f "$RUN_DIR/invariance_dflash_off.json" ]; then
  start_server "$RUN_DIR/serve_dflash_off.log" "${COLD_SERVE_FLAGS[@]}" --no-dflash

  if [ ! -f "$RUN_DIR/bench_dflash_off.json" ]; then
    echo "[run_baseline] Stage 2a: bench_muse.py (DFlash-2 OFF, prefix cache OFF)..."
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 \
      --warmup 1 \
      --send-timings-header \
      --tag "${TAG}-dflash-off" \
      --out "$RUN_DIR/bench_dflash_off.json"
  fi

  if [ ! -f "$RUN_DIR/invariance_dflash_off.json" ]; then
    echo "[run_baseline] Stage 2b: invariance snapshot (DFlash-2 OFF)..."
    python scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --tag "${TAG}-dflash-off" \
      --invariance-out "$RUN_DIR/invariance_dflash_off.json"
  fi

  stop_server
fi

if [ -f "$RUN_DIR/invariance_dflash_on.json" ] && [ -f "$RUN_DIR/invariance_dflash_off.json" ] && [ ! -f "$RUN_DIR/invariance_diff.json" ]; then
  python scripts/bench_muse.py \
    --diff-invariance "$RUN_DIR/invariance_dflash_off.json" "$RUN_DIR/invariance_dflash_on.json" \
    --out "$RUN_DIR/invariance_diff.json"
fi

# Quick Phase-1 knob probe A: dflash_n_draft=7 vs default 15
if [ ! -f "$RUN_DIR/bench_dflash_n7.json" ]; then
  if start_server "$RUN_DIR/serve_dflash_n7.log" "${COMMON_SERVE_FLAGS[@]}" --dflash --dflash-n-draft 7; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 2 \
      --warmup 1 \
      --tag "${TAG}-dflash-n7" \
      --out "$RUN_DIR/bench_dflash_n7.json" || echo "[run_baseline] WARNING: dflash_n7 probe failed"
    stop_server
  fi
fi

# Quick Phase-1 knob probe B: Helion kernels OFF vs ON on long_ctx_16k prefill
if [ ! -f "$RUN_DIR/bench_no_helion.json" ]; then
  if start_server "$RUN_DIR/serve_no_helion.log" "${COLD_SERVE_FLAGS[@]}" --no-dflash --no-helion-kernels; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --cases "med_code,long_ctx_16k" \
      --reps 2 \
      --warmup 1 \
      --tag "${TAG}-no-helion" \
      --out "$RUN_DIR/bench_no_helion.json" || echo "[run_baseline] WARNING: no_helion probe failed"
    stop_server
  fi
fi

# ==============================================================================
# Stage 3: Nsight Systems traces + Nsight Compute permission probe
# ==============================================================================
echo "[run_baseline] Stage 3a: nsys trace (dflash_on)..."
echo '[bench] {"step": 901, "stage": "nsys_dflash_on"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" dflash_on "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[run_baseline] WARNING: nsys dflash_on failed"

echo "[run_baseline] Stage 3b: nsys trace (dflash_off)..."
echo '[bench] {"step": 902, "stage": "nsys_dflash_off"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" dflash_off "${COLD_SERVE_FLAGS[@]}" --no-dflash \
  || echo "[run_baseline] WARNING: nsys dflash_off failed"

echo "[run_baseline] Stage 3c: ncu permission probe..."
bash scripts/profile_nsys.sh --ncu-probe "$RUN_DIR/profiles" \
  || echo "[run_baseline] WARNING: ncu probe failed"

# ==============================================================================
# Stage 4: Baseline Capability Slice (lm-eval gsm8k/ruler + evalplus humaneval)
# ==============================================================================
NEED_EVAL=0
[ -d "$RUN_DIR/eval/gsm8k" ] || NEED_EVAL=1
[ -d "$RUN_DIR/eval/ruler" ] || NEED_EVAL=1
[ -d "$RUN_DIR/eval/evalplus" ] || NEED_EVAL=1

if [ "$NEED_EVAL" -eq 1 ]; then
  if start_server "$RUN_DIR/serve_eval.log" "${COMMON_SERVE_FLAGS[@]}"; then
    if [ -x "$LMEVAL_BIN" ]; then
      if [ ! -d "$RUN_DIR/eval/gsm8k" ]; then
        echo "[run_baseline] Stage 4a: lm-eval gsm8k (--limit 50)..."
        echo '[bench] {"step": 903, "stage": "eval_gsm8k"}'
        mkdir -p "$RUN_DIR/eval/gsm8k"
        timeout 600 "$LMEVAL_BIN" \
          --model local-chat-completions \
          --tasks gsm8k \
          --limit 50 \
          --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
          --apply_chat_template \
          --gen_kwargs "max_gen_toks=1024,temperature=0.0" \
          --output_path "$RUN_DIR/eval/gsm8k" \
          > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
          || echo "[run_baseline] WARNING: lm-eval gsm8k failed (see eval/gsm8k.log)"
      fi

      if [ ! -d "$RUN_DIR/eval/ruler" ]; then
        echo "[run_baseline] Stage 4b: lm-eval ruler (4k,16k --limit 5)..."
        echo '[bench] {"step": 904, "stage": "eval_ruler"}'
        mkdir -p "$RUN_DIR/eval/ruler"
        timeout 600 "$LMEVAL_BIN" \
          --model local-chat-completions \
          --tasks ruler \
          --limit 5 \
          --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
          --apply_chat_template \
          --metadata '{"max_seq_lengths":[4096,16384]}' \
          --gen_kwargs "max_gen_toks=128,temperature=0.0" \
          --output_path "$RUN_DIR/eval/ruler" \
          > "$RUN_DIR/eval/ruler.log" 2>&1 \
          || echo "[run_baseline] WARNING: lm-eval ruler failed (see eval/ruler.log)"
      fi
    else
      echo "[run_baseline] WARNING: lm-eval not installed; skipping gsm8k/ruler"
    fi

    if [ -x "$EVALPLUS_BIN" ] && [ ! -d "$RUN_DIR/eval/evalplus" ]; then
      echo "[run_baseline] Stage 4c: evalplus humaneval (timeout 900s)..."
      echo '[bench] {"step": 905, "stage": "eval_evalplus"}'
      mkdir -p "$RUN_DIR/eval/evalplus"
      OPENAI_API_KEY="local" timeout 900 "$EVALPLUS_BIN" \
        --model glimmer_1_5 \
        --backend openai \
        --base-url "http://127.0.0.1:$PORT/v1" \
        --dataset humaneval \
        --greedy \
        --root "$RUN_DIR/eval/evalplus" \
        > "$RUN_DIR/eval/evalplus.log" 2>&1 \
        || echo "[run_baseline] WARNING: evalplus failed or timed out (see eval/evalplus.log)"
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
    "dflash_on": maybe_load("bench_dflash_on.json"),
    "dflash_off": maybe_load("bench_dflash_off.json"),
    "dflash_n7": maybe_load("bench_dflash_n7.json"),
    "no_helion": maybe_load("bench_no_helion.json"),
    "invariance_diff": maybe_load("invariance_diff.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[run_baseline] wrote", os.path.join(run_dir, "bench.json"))
PY

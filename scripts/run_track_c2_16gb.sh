#!/usr/bin/env bash
# Track C2 (16 GB consumer GPUs: RTX 5080 / RTX 4080 / RTX 4080S):
#   Deploys prebuilt local GLIBC_2.34 workers/c2 (extends b2-kv with
#   MUSE_OPT_HOST_MAPPED_PATTERNS, MUSE_OPT_MANAGED_PATTERNS, MUSE_OPT_VRAM_RESERVE_MB).
#
# Runs on ONE 16 GB GPU host (--context 32768 --concurrency 1 --prefix-cache-entries 1):
#   - C2-a: host-mapped embed_tokens,lm_head + reserve=1600 MB + KV budget=1536 MB
#           (greedy + 32k + temp=0.7 + gsm8k limit=50 + humaneval limit=50)
#   - C2-b: tighter reserve=1024 MB A/B (short_cold,med_code)
#   - C2-c: managed embed_tokens,lm_head + reserve=1600 MB A/B (short_cold,med_code)
#   - Isolated startup-free nsys decode (256 tok) on best config
#
# Usage:
#   bash scripts/run_track_c2_16gb.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c2-zerocopy}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

COMMON_SERVE_FLAGS=(--context 32768 --concurrency 1 --prefix-cache-entries 1)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

if [ ! -f "$RUN_DIR/env_info.txt" ]; then
  {
    echo "=== TIMESTAMP ==="
    date -u +%FT%TZ
    echo "=== TAG ==="
    echo "$TAG"
    echo "=== GPU ==="
    nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader || true
    nvidia-smi | grep -i "CUDA Version" || true
    echo "=== CPU/RAM ==="
    lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
    free -h || true
    echo "=== GLIBC ==="
    python -c "import os; print(os.confstr('CS_GNU_LIBC_VERSION'))" || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

# ==============================================================================
# Stage 0: Deploy prebuilt workers/c2 binary from B2 ($DATA/worker/)
# ==============================================================================
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[c2_16gb] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c2.patch" ] && cp -p "$PREBUILT_DIR/executorch_c2.patch" "$RUN_DIR/" || true
echo '[bench] {"step": 10, "stage": "deploy_prebuilt_c2"}'

INSTALLED_BIN=$("$MUSE_PY" - <<'PY'
import pathlib, muse_inference
root = pathlib.Path(muse_inference.__file__).resolve().parent
hits = list(root.rglob("muse_glimmer_batching_worker"))
if hits:
    print(hits[0])
PY
)
echo "[c2_16gb] installed worker: ${INSTALLED_BIN:-NOT_FOUND}"
if [ -z "${INSTALLED_BIN:-}" ]; then
  echo "[c2_16gb] ERROR: could not locate muse_glimmer_batching_worker in $MUSE_VENV" >&2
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
  echo "[c2_16gb] installing cuda-cudart-13-2 for libcudart.so.13..."
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_ldd.txt" 2>&1 || true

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
      echo "[c2_16gb] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[c2_16gb] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[c2_16gb] ERROR: server timed out waiting for /health" >&2
  stop_server
  return 1
}

read_short_toks() {
  python - "$1" <<'PY'
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print("0"); raise SystemExit(0)
d = json.load(open(p))
c = (d.get("results") or {}).get("short_cold") or {}
v = c.get("steady_decode_tok_s_p50") or c.get("decode_tok_s_p50") or 0
print(float(v))
PY
}

# ==============================================================================
# Stage 1: C2-a (host-mapped embed_tokens,lm_head + reserve=1600 + KV=1536)
# ==============================================================================
NEED_A=0
for f in bench_c2a_greedy.json bench_c2a_temp07.json eval/gsm8k_done eval/humaneval/humaneval_summary.json; do
  [ -e "$RUN_DIR/$f" ] || NEED_A=1
done

if [ "$NEED_A" -eq 1 ]; then
  echo '[bench] {"step": 25, "stage": "c2a_start"}'
  if MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,lm_head" \
     MUSE_OPT_VRAM_RESERVE_MB=1600 \
     MUSE_OPT_KV_VRAM_BUDGET_MB=1536 \
     start_server "$RUN_DIR/serve_c2a.log" "${COMMON_SERVE_FLAGS[@]}"; then
    grep "\[muse-opt C2\]\|offgraph_kv:" "$RUN_DIR/serve_c2a.log" > "$RUN_DIR/c2_offload_summary_a.txt" || true
    cat "$RUN_DIR/c2_offload_summary_a.txt" | head -n 40 || true

    if [ ! -f "$RUN_DIR/bench_c2a_greedy.json" ]; then
      echo '[bench] {"step": 35, "stage": "c2a_greedy"}'
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --source real \
        --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
        --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
        --tag "${TAG}-c2a-greedy" --out "$RUN_DIR/bench_c2a_greedy.json" || true
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_32k" \
        --reps 1 --warmup 0 --temperature 0.0 \
        --tag "${TAG}-c2a-greedy-32k" --out "$RUN_DIR/bench_c2a_greedy_32k.json" || true
    fi

    if [ ! -f "$RUN_DIR/bench_c2a_temp07.json" ]; then
      echo '[bench] {"step": 50, "stage": "c2a_temp07"}'
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --source real \
        --cases "short_cold,reasoning_cold,med_code" \
        --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
        --tag "${TAG}-c2a-temp07" --out "$RUN_DIR/bench_c2a_temp07.json" || true
    fi

    if [ -x "$LMEVAL_BIN" ] && [ ! -e "$RUN_DIR/eval/gsm8k_done" ]; then
      echo '[bench] {"step": 65, "stage": "c2a_eval_gsm8k"}'
      mkdir -p "$RUN_DIR/eval/gsm8k"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks gsm8k --limit 50 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
        --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
        --output_path "$RUN_DIR/eval/gsm8k" \
        > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
        && touch "$RUN_DIR/eval/gsm8k_done" \
        || echo "[c2_16gb] WARNING: gsm8k failed (see eval/gsm8k.log)"
    fi

    if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
      echo '[bench] {"step": 80, "stage": "c2a_eval_humaneval"}'
      mkdir -p "$RUN_DIR/eval/humaneval"
      timeout 720 "$EVAL_VENV/bin/python" scripts/eval_humaneval.py \
        --base-url "http://127.0.0.1:$PORT" \
        --model glimmer_1_5 --limit 50 \
        --out-dir "$RUN_DIR/eval/humaneval" \
        > "$RUN_DIR/eval/humaneval.log" 2>&1 \
        || echo "[c2_16gb] WARNING: humaneval failed (see eval/humaneval.log)"
    fi

    grep "\[muse-opt C2\]\|offgraph_kv:" "$RUN_DIR/serve_c2a.log" > "$RUN_DIR/c2_offload_summary_a.txt" || true
    stop_server
  else
    echo "[c2_16gb] WARNING: C2-a failed to start (see serve_c2a.log)"
  fi
fi

# ==============================================================================
# Stage 2: C2-b (tighter VRAM reserve=1024 MB A/B)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_c2b_reserve1024.json" ]; then
  echo '[bench] {"step": 95, "stage": "c2b_reserve1024"}'
  if MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,lm_head" \
     MUSE_OPT_VRAM_RESERVE_MB=1024 \
     MUSE_OPT_KV_VRAM_BUDGET_MB=1536 \
     start_server "$RUN_DIR/serve_c2b.log" "${COMMON_SERVE_FLAGS[@]}"; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-c2b-reserve1024" --out "$RUN_DIR/bench_c2b_reserve1024.json" || true
    grep "\[muse-opt C2\]\|offgraph_kv:" "$RUN_DIR/serve_c2b.log" > "$RUN_DIR/c2_offload_summary_b.txt" || true
    stop_server
  else
    echo "[c2_16gb] WARNING: C2-b failed to start (see serve_c2b.log)"
  fi
fi

# ==============================================================================
# Stage 3: C2-c (managed memory embed_tokens,lm_head + reserve=1600 MB A/B)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_c2c_managed.json" ]; then
  echo '[bench] {"step": 105, "stage": "c2c_managed"}'
  if MUSE_OPT_MANAGED_PATTERNS="embed_tokens,lm_head" \
     MUSE_OPT_VRAM_RESERVE_MB=1600 \
     MUSE_OPT_KV_VRAM_BUDGET_MB=1536 \
     start_server "$RUN_DIR/serve_c2c.log" "${COMMON_SERVE_FLAGS[@]}"; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-c2c-managed" --out "$RUN_DIR/bench_c2c_managed.json" || true
    grep "\[muse-opt C2\]\|offgraph_kv:" "$RUN_DIR/serve_c2c.log" > "$RUN_DIR/c2_offload_summary_c.txt" || true
    stop_server
  else
    echo "[c2_16gb] WARNING: C2-c failed to start (see serve_c2c.log)"
  fi
fi

# ==============================================================================
# Stage 4: Isolated startup-free nsys decode (256 tok) on best config
# ==============================================================================
BEST_CFG="none"
BEST_TOKS="0"
for pair in "c2a:$RUN_DIR/bench_c2a_greedy.json" "c2b:$RUN_DIR/bench_c2b_reserve1024.json" "c2c:$RUN_DIR/bench_c2c_managed.json"; do
  name="${pair%%:*}"
  path="${pair#*:}"
  toks="$(read_short_toks "$path")"
  better=$(python -c "print(1 if float('$toks') > float('$BEST_TOKS') else 0)")
  if [ "$better" = "1" ]; then
    BEST_TOKS="$toks"
    BEST_CFG="$name"
  fi
done
echo "[c2_16gb] best config: $BEST_CFG (short_cold=$BEST_TOKS tok/s)"

if [ "$BEST_CFG" != "none" ]; then
  echo '[bench] {"step": 115, "stage": "c2_nsys_best"}'
  case "$BEST_CFG" in
    c2a)
      MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,lm_head" \
      MUSE_OPT_VRAM_RESERVE_MB=1600 \
      MUSE_OPT_KV_VRAM_BUDGET_MB=1536 \
      bash scripts/profile_nsys.sh "$RUN_DIR/profiles" c2_best 256 "${COMMON_SERVE_FLAGS[@]}" \
        || echo "[c2_16gb] WARNING: nsys c2_best failed"
      ;;
    c2b)
      MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,lm_head" \
      MUSE_OPT_VRAM_RESERVE_MB=1024 \
      MUSE_OPT_KV_VRAM_BUDGET_MB=1536 \
      bash scripts/profile_nsys.sh "$RUN_DIR/profiles" c2_best 256 "${COMMON_SERVE_FLAGS[@]}" \
        || echo "[c2_16gb] WARNING: nsys c2_best failed"
      ;;
    c2c)
      MUSE_OPT_MANAGED_PATTERNS="embed_tokens,lm_head" \
      MUSE_OPT_VRAM_RESERVE_MB=1600 \
      MUSE_OPT_KV_VRAM_BUDGET_MB=1536 \
      bash scripts/profile_nsys.sh "$RUN_DIR/profiles" c2_best 256 "${COMMON_SERVE_FLAGS[@]}" \
        || echo "[c2_16gb] WARNING: nsys c2_best failed"
      ;;
  esac
fi

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" BEST_CFG="$BEST_CFG" BEST_TOKS="$BEST_TOKS" python - <<'PY'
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
    "best_config": {
        "name": os.environ["BEST_CFG"],
        "short_cold_tok_s": float(os.environ["BEST_TOKS"]),
    },
    "c2a_greedy": maybe_load("bench_c2a_greedy.json"),
    "c2a_greedy_32k": maybe_load("bench_c2a_greedy_32k.json"),
    "c2a_temp07": maybe_load("bench_c2a_temp07.json"),
    "c2b_reserve1024": maybe_load("bench_c2b_reserve1024.json"),
    "c2c_managed": maybe_load("bench_c2c_managed.json"),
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
print("[c2_16gb] wrote", os.path.join(run_dir, "bench.json"))
PY

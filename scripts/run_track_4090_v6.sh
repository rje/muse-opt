#!/usr/bin/env bash
# Track B (RTX 4090 24 GB, Ada sm_89):
#   Same-host A/B comparing:
#     1. Control: stock cuda-int4-text (compute_80 PTX) + workers/c4
#     2. Candidate: native sm_89 glimmer15-b2-sm89-v6 (QAT 8da4w target + bit-exact BF16 W4A16 drafter) + workers/c4
#   Plus temp=0.7, aiperf_cold, gsm8k(50), fixed RULER-4096 (max_gen_toks=4096), full humaneval(164),
#   and isolated nsys decode/prefill16k profiles.
#
# Usage:
#   bash scripts/run_track_4090_v6.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx4090-b2-v6}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
AIPERF_BIN="$EVAL_VENV/bin/aiperf"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

B2_DIR="${DATA:-/workspace/data}/model"
B2_MODEL="$B2_DIR/model.pte"
COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
} > "$RUN_DIR/env_info.txt" 2>&1

[ -f "$B2_MODEL" ] || { echo "[4090_v6] ERROR: missing $B2_MODEL" >&2; exit 1; }
[ -f "$B2_DIR/aoti_cuda_blob.ptd" ] || { echo "[4090_v6] ERROR: missing $B2_DIR/aoti_cuda_blob.ptd" >&2; exit 1; }

"$MUSE_BIN" pull glimmer_1_5
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")

# Deploy prebuilt workers/c4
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
      echo "[4090_v6] server ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  return 1
}

# 1. Control: stock cuda-int4-text (sm_80 PTX) + workers/c4
echo '[bench] {"step": 15, "stage": "4090_control"}'
start_server "$RUN_DIR/serve_control.log" --dflash "${COMMON_SERVE_FLAGS[@]}"
if [ ! -f "$RUN_DIR/bench_control_greedy.json" ]; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-control-greedy" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
    --reps 3 --max-tokens 512 --temperature 0.0 --out "$RUN_DIR/bench_control_greedy.json"
fi
if [ ! -f "$RUN_DIR/bench_control_greedy_32k.json" ]; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-control-32k" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "long_ctx_32k" --reps 2 --max-tokens 256 --temperature 0.0 \
    --out "$RUN_DIR/bench_control_greedy_32k.json"
fi
stop_server

# 2. Candidate: native sm_89 glimmer15-b2-sm89-v6 + workers/c4
echo '[bench] {"step": 35, "stage": "4090_sm89_v6"}'
start_server "$RUN_DIR/serve_sm89.log" --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}"
if [ ! -f "$RUN_DIR/bench_sm89_greedy.json" ]; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-sm89-greedy" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
    --reps 3 --max-tokens 512 --temperature 0.0 --out "$RUN_DIR/bench_sm89_greedy.json"
fi
if [ ! -f "$RUN_DIR/bench_sm89_greedy_32k.json" ]; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-sm89-32k" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "long_ctx_32k" --reps 2 --max-tokens 256 --temperature 0.0 \
    --out "$RUN_DIR/bench_sm89_greedy_32k.json"
fi
if [ ! -f "$RUN_DIR/bench_sm89_temp07.json" ]; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-sm89-temp07" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 3 --max-tokens 512 --temperature 0.7 --top-p 0.95 --seed 42 \
    --out "$RUN_DIR/bench_sm89_temp07.json"
fi
if [ -x "$AIPERF_BIN" ] && [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
  echo '[bench] {"step": 55, "stage": "4090_aiperf_cold"}'
  mkdir -p "$RUN_DIR/aiperf_cold"
  timeout 300 "$AIPERF_BIN" profile \
    --model glimmer_1_5 --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
    --tokenizer "$TOK_DIR" \
    --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 256 --output-tokens-stddev 0 \
    --request-count 8 --concurrency 1 --cache-bust first-turn-prefix \
    --output-artifact-dir "$RUN_DIR/aiperf_cold" \
    > "$RUN_DIR/aiperf_cold.log" 2>&1 || echo "[4090_v6] WARNING: aiperf failed"
fi
if [ ! -f "$RUN_DIR/eval/gsm8k_done" ]; then
  echo '[bench] {"step": 65, "stage": "4090_gsm8k"}'
  mkdir -p "$RUN_DIR/eval/gsm8k"
  "$LMEVAL_BIN" \
    --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
    && touch "$RUN_DIR/eval/gsm8k_done" || echo "[4090_v6] WARNING: gsm8k failed"
fi
if [ ! -f "$RUN_DIR/eval/ruler_done" ]; then
  echo '[bench] {"step": 75, "stage": "4090_ruler_4096"}'
  mkdir -p "$RUN_DIR/eval/ruler"
  "$LMEVAL_BIN" \
    --model local-chat-completions --tasks ruler --limit 5 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
    --apply_chat_template --metadata '{"max_seq_lengths":[4096]}' \
    --gen_kwargs "max_gen_toks=4096,temperature=0.0" \
    --output_path "$RUN_DIR/eval/ruler" > "$RUN_DIR/eval/ruler.log" 2>&1 \
    && touch "$RUN_DIR/eval/ruler_done" || echo "[4090_v6] WARNING: ruler failed"
fi
if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
  echo '[bench] {"step": 85, "stage": "4090_humaneval"}'
  mkdir -p "$RUN_DIR/eval/humaneval"
  "$EVAL_VENV/bin/python" scripts/eval_humaneval.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --limit 164 --out-dir "$RUN_DIR/eval/humaneval" > "$RUN_DIR/eval/humaneval.log" 2>&1 \
    || echo "[4090_v6] WARNING: humaneval failed"
fi
stop_server

# Isolated nsys profile
echo '[bench] {"step": 92, "stage": "4090_nsys"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" sm89_on 512 --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}" \
  > "$RUN_DIR/profiles/nsys_sm89_on.log" 2>&1 || echo "[4090_v6] WARNING: nsys failed"

# Summary
RUN_DIR="$RUN_DIR" TAG="$TAG" python - <<'PY'
import json, os
from pathlib import Path
rd = Path(os.environ["RUN_DIR"])
out = {"tag": os.environ["TAG"]}
for nm in ("control_greedy", "control_greedy_32k", "sm89_greedy", "sm89_greedy_32k", "sm89_temp07"):
    p = rd / f"bench_{nm}.json"
    if p.exists():
        out[nm] = json.loads(p.read_text())
(rd / "bench.json").write_text(json.dumps(out, indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'

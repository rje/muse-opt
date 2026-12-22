#!/usr/bin/env bash
# Wave 5C same-host A/B on RTX 4090:
#   Control:   glimmer15-d1-sm89-v7 + workers/c9 (ASYNC=1)
#   Candidate: glimmer15-f1-sm89-v8 + workers/c9 (ASYNC=1) [F1 + F1b + W4-conv]
# Runs greedy bench + 6-turn coding-agent A/B + GSM8K (n=50) + nsys decode trace on f1-v8!
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

PREBUILT_CAND="${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
CTRL_PTE=$(ls "${DATA:-/workspace/data}/ctrl"/*.pte | head -n1)
CAND_PTE=$(ls "${DATA:-/workspace/data}/cand"/*.pte | head -n1)
[ -f "$CTRL_PTE" ] && [ -f "$CAND_PTE" ] || { echo "ERROR: missing ctrl/cand .pte" >&2; exit 1; }

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))" 2>/dev/null || true)
if [ -z "${TOK_DIR:-}" ] || [ ! -d "${TOK_DIR:-}" ]; then
  for attempt in 1 2 3; do
    HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5 && break
    sleep 10
  done
  TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
fi
echo "[w5] using TOK_DIR=$TOK_DIR"
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN" && chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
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
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

start_server() {
  local label="$1" pte="$2"
  stop_server
  local log="$RUN_DIR/serve_${label}.log"
  env MUSE_OPT_ASYNC_GRAPH_EXEC=1 "$MUSE_PY" scripts/serve_muse.py \
    --model "$pte" --dflash --port "$PORT" \
    --context 65536 --concurrency 1 --prefix-cache-entries 1 \
    > "$log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { echo "[w5] $label ready (${i}s)"; return 0; }
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 40 "$log" >&2 || true; return 1; }
    sleep 1
  done
  return 1
}

CTRL_LABEL="${MUSE_CTRL_LABEL:-v7_c9}"
CAND_LABEL="${MUSE_CAND_LABEL:-f1_v8_c9}"

echo '[bench] {"step": 15, "stage": "ctrl_bench"}'
start_server "$CTRL_LABEL" "$CTRL_PTE"
"$MUSE_PY" scripts/bench_muse.py --tag "w5-${CTRL_LABEL}" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --source real \
  --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k" \
  --reps 3 --max-tokens-override 512 --temperature 0.0 --out "$RUN_DIR/bench_${CTRL_LABEL}.json"
"$MUSE_PY" scripts/bench_coding_agent.py --tag "$CTRL_LABEL" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 16000 \
  --out "$RUN_DIR/agent_${CTRL_LABEL}.json" || true
stop_server

echo '[bench] {"step": 45, "stage": "cand_nsys_and_bench"}'
env MUSE_OPT_ASYNC_GRAPH_EXEC=1 bash scripts/profile_nsys.sh "$RUN_DIR/profiles" "$CAND_LABEL" 512 \
  --model "$CAND_PTE" --dflash --context 65536 --concurrency 1 --prefix-cache-entries 0 \
  > "$RUN_DIR/profiles/nsys_${CAND_LABEL}.log" 2>&1 || echo "[w5] WARNING: nsys failed"
if [ -f "$RUN_DIR/profiles/${CAND_LABEL}_decode.nsys-rep" ] && command -v nsys >/dev/null 2>&1; then
  nsys export --type sqlite --force-overwrite true -o "$RUN_DIR/profiles/${CAND_LABEL}_decode.sqlite" "$RUN_DIR/profiles/${CAND_LABEL}_decode.nsys-rep" 2>/dev/null || true
fi

start_server "$CAND_LABEL" "$CAND_PTE"
"$MUSE_PY" scripts/bench_muse.py --tag "w5-${CAND_LABEL}" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --source real \
  --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k" \
  --reps 3 --max-tokens-override 512 --temperature 0.0 --out "$RUN_DIR/bench_${CAND_LABEL}.json"
"$MUSE_PY" scripts/bench_coding_agent.py --tag "$CAND_LABEL" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 16000 \
  --out "$RUN_DIR/agent_${CAND_LABEL}.json" || true
if [ -f "$RUN_DIR/agent_${CTRL_LABEL}.json" ] && [ -f "$RUN_DIR/agent_${CAND_LABEL}.json" ]; then
  "$MUSE_PY" scripts/bench_coding_agent.py --compare "$RUN_DIR/agent_${CTRL_LABEL}.json" "$RUN_DIR/agent_${CAND_LABEL}.json" --out "$RUN_DIR/agent_compare.md" || true
fi

echo '[bench] {"step": 75, "stage": "cand_gsm8k"}'
if [ -x "$LMEVAL_BIN" ]; then
  mkdir -p "$RUN_DIR/eval/gsm8k_${CAND_LABEL}"
  "$LMEVAL_BIN" --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:${PORT}/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k_${CAND_LABEL}" > "$RUN_DIR/eval/gsm8k_${CAND_LABEL}.log" 2>&1 || true
fi
stop_server

echo '[bench] {"step": 95, "stage": "summarize"}'
python3 - <<PY > "$RUN_DIR/summary.json"
import json
out = {}
for lbl in ("$CTRL_LABEL", "$CAND_LABEL"):
    d = json.load(open(f"$RUN_DIR/bench_{lbl}.json"))
    out[lbl] = {}
    for c, info in d.get("results", {}).items():
        s = info.get("summary", info)
        out[lbl][c] = {k: s.get(k) for k in ("decode_tok_s_p50", "steady_decode_tok_s_p50", "chunk_tok_s_p50", "verify_step_ms_p50", "est_accepted_per_step_p50", "ttft_p50_ms", "itl_p50_ms")}
print(json.dumps(out, indent=2))
PY
cat "$RUN_DIR/summary.json"
echo '[bench] {"step": 100, "stage": "done"}'

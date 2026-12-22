#!/usr/bin/env bash
# Wave 3A same-host A/B on RTX 4090:
#   Control:   glimmer15-b2-sm89-v6 (current champion)
#   Candidate: glimmer15-d1-sm89-v7 (fq4_w4a16 + fused gate_up + draft.fc fix)
# Also runs GSM8K (n=50) parity check and nsys decode trace on v7!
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
V6_PTE=$(ls "${DATA:-/workspace/data}/v6"/*.pte | head -n1)
V7_PTE=$(ls "${DATA:-/workspace/data}/v7"/*.pte | head -n1)
[ -f "$V6_PTE" ] && [ -f "$V7_PTE" ] || { echo "ERROR: missing v6/v7 .pte" >&2; exit 1; }

for attempt in 1 2 3; do
  HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5 && break
  sleep 10
done
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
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
  shift 2
  stop_server
  local log="$RUN_DIR/serve_${label}.log"
  env "$@" "$MUSE_PY" scripts/serve_muse.py \
    --model "$pte" --dflash --port "$PORT" \
    --context 65536 --concurrency 1 --prefix-cache-entries 0 \
    > "$log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { echo "[w3a] $label ready (${i}s)"; return 0; }
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 40 "$log" >&2 || true; return 1; }
    sleep 1
  done
  return 1
}

EXTRA_ENV="${MUSE_OPT_EXTRA_ENV:-}"

echo '[bench] {"step": 15, "stage": "v6_control"}'
start_server v6 "$V6_PTE" $EXTRA_ENV
"$MUSE_PY" scripts/bench_muse.py --tag w3a-v6 --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --source real \
  --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k" \
  --reps 3 --max-tokens-override 512 --temperature 0.0 --out "$RUN_DIR/bench_v6.json"
stop_server

echo '[bench] {"step": 45, "stage": "v7_d1_candidate"}'
if command -v nsys >/dev/null 2>&1; then
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$RUN_DIR/profiles/v7_decode" \
    bash -c "
      source <(echo '')
      env $EXTRA_ENV '$MUSE_PY' scripts/serve_muse.py --model '$V7_PTE' --dflash --port '$PORT' --context 65536 --concurrency 1 --prefix-cache-entries 0 > '$RUN_DIR/serve_v7_nsys.log' 2>&1 &
      SP=\$!
      trap 'kill -TERM \$SP 2>/dev/null || true; wait \$SP 2>/dev/null || true' EXIT
      for i in \$(seq 1 180); do curl -fsS 'http://127.0.0.1:${PORT}/v1/models' >/dev/null 2>&1 && break; sleep 1; done
      '$MUSE_PY' scripts/bench_muse.py --tag w3a-v7-nsys --model glimmer_1_5 --base-url 'http://127.0.0.1:${PORT}' --source real --cases 'short_cold' --reps 1 --max-tokens-override 256 --temperature 0.0 --out '$RUN_DIR/profiles/v7_nsys_bench.json'
    " || true
  nsys export --type sqlite --force-overwrite true -o "$RUN_DIR/profiles/v7_decode.sqlite" "$RUN_DIR/profiles/v7_decode.nsys-rep" 2>/dev/null || true
fi

start_server v7 "$V7_PTE" $EXTRA_ENV
"$MUSE_PY" scripts/bench_muse.py --tag w3a-v7 --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --source real \
  --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k" \
  --reps 3 --max-tokens-override 512 --temperature 0.0 --out "$RUN_DIR/bench_v7.json"

echo '[bench] {"step": 75, "stage": "v7_gsm8k"}'
if [ -x "$LMEVAL_BIN" ]; then
  mkdir -p "$RUN_DIR/eval/gsm8k_v7"
  "$LMEVAL_BIN" --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:${PORT}/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k_v7" > "$RUN_DIR/eval/gsm8k_v7.log" 2>&1 || true
fi
stop_server

echo '[bench] {"step": 95, "stage": "summarize"}'
python3 - <<PY > "$RUN_DIR/summary.json"
import json
out = {}
for lbl in ("v6", "v7"):
    d = json.load(open(f"$RUN_DIR/bench_{lbl}.json"))
    out[lbl] = {}
    for c, info in d.get("results", {}).items():
        s = info.get("summary", info)
        out[lbl][c] = {k: s.get(k) for k in ("decode_tok_s_p50", "steady_decode_tok_s_p50", "chunk_tok_s_p50", "verify_step_ms_p50", "est_accepted_per_step_p50", "ttft_p50_ms", "itl_p50_ms")}
print(json.dumps(out, indent=2))
PY
cat "$RUN_DIR/summary.json"
echo '[bench] {"step": 100, "stage": "done"}'

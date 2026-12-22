#!/usr/bin/env bash
# Wave 3B (16 GB RTX 5080, PCIe Gen5 x16):
# Same-host A/B comparing stock Meta cuda-nvfp4-text vs glimmer15-d1-sm120-v1
# stacked with workers/c8 + libmuse_dma_stage.so + 12 interleaved MLPs!
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

PREBUILT_CAND="${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
D1_PTE=$(ls "${DATA:-/workspace/data}/d1"/*.pte | head -n1)
[ -f "$D1_PTE" ] || { echo "ERROR: missing d1 .pte" >&2; exit 1; }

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
DMA_SO="$WORKER_DIR/libmuse_dma_stage.so"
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

PAT_INTERLEAVED="embed_tokens,lm_head,layers.3.mlp.,layers.7.mlp.,layers.11.mlp.,layers.15.mlp.,layers.19.mlp.,layers.23.mlp.,layers.27.mlp.,layers.31.mlp.,layers.35.mlp.,layers.39.mlp.,layers.43.mlp.,layers.47.mlp."

launch_5080() {
  local label="$1"
  shift
  stop_server
  local log="$RUN_DIR/serve_${label}.log"
  LD_PRELOAD="$DMA_SO" \
  MUSE_OPT_DMA_STAGE=1 \
  MUSE_OPT_DMA_STAGE_PREFETCH=1 \
  MUSE_OPT_DMA_STAGE_GRAPH=1 \
  MUSE_OPT_PROMPT_LOOKUP=1 \
  MUSE_OPT_LOOKUP_PROPOSALS="${MUSE_OPT_LOOKUP_PROPOSALS:-15}" \
  MUSE_OPT_ASYNC_GRAPH_EXEC="${MUSE_OPT_ASYNC_GRAPH_EXEC:-0}" \
  MUSE_OPT_KV_MAX_COLUMNS=3 \
  MUSE_OPT_KV_GROW_STEP_MB=256 \
  MUSE_OPT_MAX_PREFILL_CHUNK=512 \
  MUSE_OPT_MAX_DRAFT_CHUNK=512 \
  MUSE_OPT_HOST_MAPPED_PATTERNS="$PAT_INTERLEAVED" \
  MUSE_OPT_VRAM_RESERVE_MB=2800 \
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    "$MUSE_PY" scripts/serve_muse.py "$@" --dflash --port "$PORT" \
      --context 327680 --concurrency 1 --prefix-cache-entries 1 \
      > "$log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 240); do
    curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { echo "[w3b-5080] $label ready (${i}s)"; return 0; }
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 40 "$log" >&2 || true; return 1; }
    sleep 1
  done
  return 1
}

echo '[bench] {"step": 15, "stage": "5080_stock_c7b"}'
launch_5080 stock
"$MUSE_PY" scripts/bench_muse.py --tag 5080-stock --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --source real \
  --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
  --reps 2 --max-tokens-override 512 --temperature 0.0 --out "$RUN_DIR/bench_stock.json" || true
"$MUSE_PY" scripts/bench_code_edit_lookup.py \
  --base-url "http://127.0.0.1:${PORT}" --model glimmer_1_5 --reps 2 \
  --out "$RUN_DIR/code_edit_stock.json" || true
"$MUSE_PY" scripts/bench_coding_agent.py --tag stock-5080 --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 16000 \
  --out "$RUN_DIR/agent_stock.json" || true
stop_server

echo '[bench] {"step": 50, "stage": "5080_d1_c7b"}'
MUSE_OPT_ASYNC_GRAPH_EXEC="${MUSE_OPT_CAND_ASYNC:-0}" launch_5080 d1 --model "$D1_PTE"
"$MUSE_PY" scripts/bench_muse.py --tag 5080-d1 --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --source real \
  --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
  --reps 2 --max-tokens-override 512 --temperature 0.0 --out "$RUN_DIR/bench_d1.json" || true
"$MUSE_PY" scripts/bench_code_edit_lookup.py \
  --base-url "http://127.0.0.1:${PORT}" --model glimmer_1_5 --reps 2 \
  --out "$RUN_DIR/code_edit_d1.json" || true
"$MUSE_PY" scripts/bench_coding_agent.py --tag d2-c9-5080 --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 16000 \
  --out "$RUN_DIR/agent_d1.json" || true
if [ -f "$RUN_DIR/agent_stock.json" ] && [ -f "$RUN_DIR/agent_d1.json" ]; then
  "$MUSE_PY" scripts/bench_coding_agent.py --compare "$RUN_DIR/agent_stock.json" "$RUN_DIR/agent_d1.json" --out "$RUN_DIR/agent_compare.md" || true
fi

echo '[bench] {"step": 80, "stage": "5080_d1_gsm8k"}'
if [ -x "$LMEVAL_BIN" ]; then
  mkdir -p "$RUN_DIR/eval/gsm8k_d1"
  "$LMEVAL_BIN" --model local-chat-completions --tasks gsm8k --limit 25 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:${PORT}/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k_d1" > "$RUN_DIR/eval/gsm8k.log" 2>&1 || true
fi
stop_server

echo '[bench] {"step": 88, "stage": "5080_d1_lookup_p31"}'
MUSE_OPT_ASYNC_GRAPH_EXEC="${MUSE_OPT_CAND_ASYNC:-0}" MUSE_OPT_LOOKUP_PROPOSALS=31 launch_5080 d1_p31 --model "$D1_PTE" || true
if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
  "$MUSE_PY" scripts/bench_code_edit_lookup.py \
    --base-url "http://127.0.0.1:${PORT}" --model glimmer_1_5 --reps 2 \
    --out "$RUN_DIR/code_edit_d1_p31.json" || true
  stop_server
fi

echo '[bench] {"step": 95, "stage": "summarize"}'
python3 - <<PY > "$RUN_DIR/summary.json"
import json, os
out = {}
for lbl in ("stock", "d1"):
    p = f"$RUN_DIR/bench_{lbl}.json"
    if os.path.exists(p):
        d = json.load(open(p))
        out[lbl] = {c: {k: info.get("summary", info).get(k) for k in ("decode_tok_s_p50", "steady_decode_tok_s_p50", "chunk_tok_s_p50", "verify_step_ms_p50", "est_accepted_per_step_p50", "ttft_p50_ms", "itl_p50_ms")} for c, info in d.get("results", {}).items()}
print(json.dumps(out, indent=2))
PY
cat "$RUN_DIR/summary.json"
echo '[bench] {"step": 100, "stage": "done"}'

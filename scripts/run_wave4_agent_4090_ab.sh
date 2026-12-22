#!/usr/bin/env bash
# End-to-end multi-turn prefix-cached coding-agent A/B on RTX 4090:
#   Baseline:  stock cuda-int4-text + workers/c9 (ASYNC=0)
#   Candidate: glimmer15-d1-sm89-v7 + workers/c9 (MUSE_OPT_ASYNC_GRAPH_EXEC=1)
# Runs 6-turn coding-agent sessions at BOTH 16k and 32k initial repo context.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

PREBUILT_CAND="${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
V7_PTE=$(ls "${DATA:-/workspace/data}/v7"/*.pte | head -n1)
[ -f "$V7_PTE" ] || { echo "ERROR: missing v7 .pte" >&2; exit 1; }

for attempt in 1 2 3; do
  HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5 && break
  sleep 10
done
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
  local label="$1" async="$2"
  shift 2
  stop_server
  local log="$RUN_DIR/serve_${label}.log"
  MUSE_OPT_ASYNC_GRAPH_EXEC="$async" "$MUSE_PY" scripts/serve_muse.py "$@" \
    --dflash --port "$PORT" --context 65536 --concurrency 1 --prefix-cache-entries 2 \
    > "$log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { echo "[agent-4090] $label ready (${i}s)"; return 0; }
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 40 "$log" >&2 || true; return 1; }
    sleep 1
  done
  return 1
}

echo '[bench] {"step": 15, "stage": "stock_4090_agent"}'
start_server stock 0
"$MUSE_PY" scripts/bench_coding_agent.py --tag stock-4090-16k --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 16000 \
  --out "$RUN_DIR/agent_stock_16k.json"
"$MUSE_PY" scripts/bench_coding_agent.py --tag stock-4090-32k --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 32000 \
  --out "$RUN_DIR/agent_stock_32k.json"
stop_server

echo '[bench] {"step": 55, "stage": "v7_c9_4090_agent"}'
start_server v7_c9 1 --model "$V7_PTE"
"$MUSE_PY" scripts/bench_coding_agent.py --tag v7-c9-4090-16k --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 16000 \
  --out "$RUN_DIR/agent_v7c9_16k.json"
"$MUSE_PY" scripts/bench_coding_agent.py --tag v7-c9-4090-32k --model glimmer_1_5 \
  --base-url "http://127.0.0.1:${PORT}" --repo-dir "$PWD" --initial-tokens 32000 \
  --out "$RUN_DIR/agent_v7c9_32k.json"
stop_server

echo '[bench] {"step": 92, "stage": "compare"}'
{
  "$MUSE_PY" scripts/bench_coding_agent.py --compare "$RUN_DIR/agent_stock_16k.json" "$RUN_DIR/agent_v7c9_16k.json"
  echo ""
  "$MUSE_PY" scripts/bench_coding_agent.py --compare "$RUN_DIR/agent_stock_32k.json" "$RUN_DIR/agent_v7c9_32k.json"
} | tee "$RUN_DIR/agent_compare.md"

python3 - <<PY > "$RUN_DIR/summary.json"
import json
out = {}
for k in ("stock_16k", "v7c9_16k", "stock_32k", "v7c9_32k"):
    out[k] = json.load(open(f"$RUN_DIR/agent_{k}.json"))["summary"]
print(json.dumps(out, indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'

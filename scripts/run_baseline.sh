#!/usr/bin/env bash
# Baseline runner for cloudrun jobs: inspects muse-inference, pulls glimmer_1_5, starts the server,
# runs scripts/bench_muse.py, and guarantees clean server teardown.
set -euo pipefail

RUN_DIR="${RUN_DIR:?RUN_DIR must be set}"
OUT_JSON="${1:-$RUN_DIR/bench.json}"
TAG="${2:-baseline}"
PORT="${MUSE_PORT:-8000}"

if [ -f "$OUT_JSON" ]; then
  echo "[run_baseline] $OUT_JSON already exists; skipping."
  exit 0
fi

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  echo "=== PYTHON / MUSE-INFERENCE ==="
  python -c "import importlib.metadata, muse_inference; print('muse_inference', importlib.metadata.version('muse-inference'), muse_inference.__file__)" || true
  echo "=== MUSE-INFERENCE --HELP ==="
  muse-inference --help || true
  echo "=== MUSE-INFERENCE SERVE --HELP ==="
  muse-inference serve --help || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

echo "[run_baseline] pulling glimmer_1_5..."
muse-inference pull glimmer_1_5

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[run_baseline] stopping muse-inference serve (pid=$SERVER_PID)..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[run_baseline] starting muse-inference serve on port $PORT..."
muse-inference serve > "$RUN_DIR/serve.log" 2>&1 &
SERVER_PID=$!

echo "[run_baseline] waiting for http://127.0.0.1:$PORT/v1/models ..."
for i in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[run_baseline] ERROR: server exited early; tail of serve.log:"
    tail -n 60 "$RUN_DIR/serve.log" || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "[run_baseline] server ready after ${i}s"
    break
  fi
  sleep 2
done

if ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "[run_baseline] ERROR: server did not become ready in time; tail of serve.log:"
  tail -n 60 "$RUN_DIR/serve.log" || true
  exit 1
fi

python scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --tag "$TAG" \
  --out "$OUT_JSON"

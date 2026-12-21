#!/usr/bin/env bash
# Surgical RTX 3090 diagnostic + same-host A/B on artifacts/glimmer15-b2-sm86:
#   1. Control: stock cuda-int4-text + workers/c3 (short/reasoning/med_code + 16k)
#   2. Candidate: glimmer15-b2-sm86 (--dflash) + workers/c3 (short/reasoning/med_code + 16k + nsys)
#   3. Numerical diagnostic: scripts/diag_drafter_w4a8.py against all 36 INT4-assistant matrices
#
# Usage:
#   bash scripts/run_track_b2_w4a8_diag.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-b2-w4a8-diag}"
PORT="${MUSE_PORT:-8000}"

ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
ET_DIR="/opt/executorch"
SRC_DRAFT="/opt/models/Muse-Glimmer-1.5-30B-INT4-assistant"
MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"

B2_DIR="${DATA:-/workspace/data}/glimmer15_b2_sm86"
B2_MODEL="$B2_DIR/model.pte"
COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)

mkdir -p "$RUN_DIR/profiles" /opt/models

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

[ -f "$B2_MODEL" ] || { echo "[b2_diag] ERROR: missing $B2_MODEL" >&2; exit 1; }
[ -f "$B2_DIR/aoti_cuda_blob.ptd" ] || { echo "[b2_diag] ERROR: missing $B2_DIR/aoti_cuda_blob.ptd" >&2; exit 1; }

# Install workers/c3
PREBUILT_DIR="${DATA:-/workspace/data}/worker"
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
[ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
chmod +x "$PREBUILT_DIR/muse_glimmer_batching_worker"
cp -p "$PREBUILT_DIR/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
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
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi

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
      echo "[b2_diag] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[b2_diag] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[b2_diag] ERROR: server timed out" >&2
  stop_server
  return 1
}

# ==============================================================================
# Stage 1: Same-host control (stock cuda-int4-text + workers/c3)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_control.json" ]; then
  echo '[bench] {"step": 10, "stage": "diag_control"}'
  start_server "$RUN_DIR/serve_control.log" "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 2 --warmup 1 --temperature 0.0 --max-tokens-override 256 \
    --tag "${TAG}-control" --out "$RUN_DIR/bench_control.json"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" \
    --cases "long_ctx_16k" \
    --reps 1 --warmup 0 --temperature 0.0 --max-tokens-override 128 \
    --tag "${TAG}-control-16k" --out "$RUN_DIR/bench_control_16k.json"
  stop_server
fi

# ==============================================================================
# Stage 2: Candidate glimmer15-b2-sm86 (--dflash) + workers/c3 + isolated nsys
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_w4a8.json" ]; then
  echo '[bench] {"step": 35, "stage": "diag_w4a8_sm86"}'
  start_server "$RUN_DIR/serve_w4a8.log" --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 2 --warmup 1 --temperature 0.0 --max-tokens-override 256 \
    --tag "${TAG}-w4a8" --out "$RUN_DIR/bench_w4a8.json"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" \
    --cases "long_ctx_16k" \
    --reps 1 --warmup 0 --temperature 0.0 --max-tokens-override 128 \
    --tag "${TAG}-w4a8-16k" --out "$RUN_DIR/bench_w4a8_16k.json"
  stop_server
fi

echo '[bench] {"step": 60, "stage": "diag_nsys_w4a8"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" w4a8_sm86 256 --model "$B2_MODEL" --dflash "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[b2_diag] WARNING: nsys w4a8_sm86 failed"

# ==============================================================================
# Stage 3: Numerical diagnostic against all 36 INT4-assistant matrices
# ==============================================================================
if [ ! -f "$RUN_DIR/diag_w4a8.json" ]; then
  echo '[bench] {"step": 80, "stage": "diag_python_numerics"}'
  if ! command -v gcc >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends build-essential
  fi
  python -m pip install -q --break-system-packages safetensors huggingface_hub || python -m pip install -q safetensors huggingface_hub
  if [ ! -d "$ET_DIR/backends/cuda/triton" ]; then
    git init "$ET_DIR"
    git -C "$ET_DIR" remote add origin https://github.com/pytorch/executorch.git
    git -C "$ET_DIR" config core.sparseCheckout true
    git -C "$ET_DIR" sparse-checkout set backends/cuda/autotune backends/cuda/triton backends/cuda/utils backends/cuda/q4_zpf16_a8_linear.py
    git -C "$ET_DIR" fetch --depth 1 --filter=blob:none origin "$ET_SHA"
    git -C "$ET_DIR" checkout FETCH_HEAD
  fi
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", local_dir="${SRC_DRAFT}")
PY
  python scripts/diag_drafter_w4a8.py \
    --assistant-dir "$SRC_DRAFT" \
    --executorch-root "$ET_DIR" \
    --out "$RUN_DIR/diag_w4a8.json" \
    2>&1 | tee "$RUN_DIR/diag_w4a8.log"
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
    "control": maybe_load("bench_control.json"),
    "control_16k": maybe_load("bench_control_16k.json"),
    "w4a8": maybe_load("bench_w4a8.json"),
    "w4a8_16k": maybe_load("bench_w4a8_16k.json"),
    "diag_w4a8": maybe_load("diag_w4a8.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[b2_diag] wrote", os.path.join(run_dir, "bench.json"))
PY

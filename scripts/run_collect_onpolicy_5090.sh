#!/usr/bin/env bash
# Phase 6C Job 1: Collect true ON-POLICY Muse-Glimmer-1.5 trajectories on RTX 5090
# using champion glimmer15-f2-sm120-v4 + workers/c9 (ASYNC=1), then upload to B2.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"
B2_DATASET_PREFIX="${B2_DATASET_PREFIX:-datasets/onpolicy-6c-v1}"

MUSE_VENV="/opt/venvs/muse"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

PREBUILT_CAND="${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
CAND_PTE=$(ls "${DATA:-/workspace/data}/cand"/*.pte | head -n1)
[ -f "$CAND_PTE" ] || { echo "ERROR: missing cand .pte" >&2; exit 1; }

# Use /opt/venvs/eval/bin/python (already has datasets via lm-eval) for the collector,
# falling back to system python3 if needed (/opt/venvs/muse uses uv without pip).
COL_PY="/opt/venvs/eval/bin/python"
if [ ! -x "$COL_PY" ] || ! "$COL_PY" -c "import datasets" >/dev/null 2>&1; then
  COL_PY="python3"
  "$COL_PY" -c "import datasets" >/dev/null 2>&1 \
    || "$COL_PY" -m pip install -q --break-system-packages datasets 2>/dev/null \
    || "$COL_PY" -m pip install -q datasets
fi
echo "[6c-collect] using COL_PY=$COL_PY"

# Ensure tokenizer present (bundled in muse_inference wheel)
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))" 2>/dev/null || true)
if [ -z "${TOK_DIR:-}" ] || [ ! -d "${TOK_DIR:-}" ]; then
  HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5
  TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
fi
echo "[6c-collect] using TOK_DIR=$TOK_DIR"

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

echo '[bench] {"step": 5, "stage": "start_server"}'
env MUSE_OPT_ASYNC_GRAPH_EXEC=1 "$MUSE_PY" scripts/serve_muse.py \
  --model "$CAND_PTE" --dflash --port "$PORT" \
  --context 16384 --concurrency 2 --prefix-cache-entries 2 \
  > "$RUN_DIR/serve_collect.log" 2>&1 &
SERVER_PID=$!
READY=0
for i in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[6c-collect] server ready (${i}s)"
    READY=1
    break
  fi
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 40 "$RUN_DIR/serve_collect.log" >&2 || true; exit 1; }
  sleep 1
done
[ "$READY" -eq 1 ] || { echo "ERROR: server did not start" >&2; tail -n 40 "$RUN_DIR/serve_collect.log" >&2 || true; exit 1; }

"$COL_PY" scripts/collect_onpolicy_trajectories.py \
  --base-url "http://127.0.0.1:${PORT}" \
  --out-dir "$RUN_DIR" \
  --concurrency 2 \
  --max-collect-minutes 22 \
  2>&1 | tee "$RUN_DIR/collect.log"

stop_server

echo '[bench] {"step": 95, "stage": "upload_dataset_b2"}'
RUN_DIR="$RUN_DIR" B2_DATASET_PREFIX="$B2_DATASET_PREFIX" PYTHONPATH="/workspace/code/src" python3 - <<'PY'
import os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds

run_dir = pathlib.Path(os.environ["RUN_DIR"])
root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
rel = os.environ["B2_DATASET_PREFIX"].strip("/")
prefix = f"{root}/{rel}" if root else rel
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)
for name in ("onpolicy_trajectories.jsonl", "collect_summary.json"):
    p = run_dir / name
    assert p.is_file(), f"missing {p}"
    key = f"{prefix}/{name}"
    print(f"Uploading {p.name} ({p.stat().st_size / 1e6:.2f} MB) -> s3://{bucket}/{key}", flush=True)
    s3.upload_file(str(p), bucket, key, Config=b2._transfer_config())
sizes = b2.remote_sizes(s3, bucket, prefix + "/")
print("Verified B2 dataset objects:", sizes, flush=True)
assert f"{prefix}/onpolicy_trajectories.jsonl" in sizes
assert f"{prefix}/collect_summary.json" in sizes
PY

echo '[bench] {"step": 100, "stage": "done"}'

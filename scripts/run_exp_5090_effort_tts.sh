#!/usr/bin/env bash
# Track 2: Full-VRAM RTX 5090 (32 GB) Effort Sweep + Test-Time Scaling on f3-frontier + c16:
#   step 15: LCB-Hard20 fresh (n=20, high,   32K, temp=0.0, --no-docker)
#   step 30: LCB-Hard20 fresh (n=20, medium, 32K, temp=0.0, --no-docker)
#   step 45: AIME 2024+2025 Maj@3 (n=60, medium, 16K, temp=0.6, K=3)
#   step 70: LCB-Hard20 fresh Best-of-3 (n=20, medium, 32K, temp=0.6, seeds 1001..1003, --no-docker)
# All LCB sample JSONLs are synced to B2 for local CPU Docker public-test reranking & full grading.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
DATA_DIR="${DATA:-/workspace/data}"
PORT=8000
MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR/datasets" "$RUN_DIR/lcb_high_t0" "$RUN_DIR/lcb_medium_t0" "$RUN_DIR/aime_medium_maj3"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[tts_5090] {"step": 5, "stage": "deploy_c16_worker"}'
MODEL_PATH="$DATA_DIR/model/model.pte"
PREBUILT_CAND="$DATA_DIR/worker/muse_glimmer_batching_worker"
LCB_DS="$DATA_DIR/datasets/livecodebench_hard20_fresh.jsonl"
test -f "$MODEL_PATH"
test -f "$PREBUILT_CAND"
test -f "$LCB_DS"
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
sha256sum "$INSTALLED_BIN" | tee "$RUN_DIR/worker_sha256.txt"

echo '[tts_5090] {"step": 10, "stage": "prepare_aime_dataset"}'
python3 -m pip install -q --no-cache-dir --break-system-packages datasets sympy || \
  pip install -q --no-cache-dir datasets sympy
python3 - <<PY
import json, pathlib
from datasets import load_dataset

ds_dir = pathlib.Path("$RUN_DIR/datasets")
ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
aime_rows = [
    {"id": f"aime2024_{r.get('id', i)}", "year": 2024, "problem": r["problem"].strip(), "answer": str(int(str(r["answer"]).strip()))}
    for i, r in enumerate(ds24)
]
ds25 = load_dataset("math-ai/aime25", split="test")
for i, r in enumerate(ds25):
    aime_rows.append({"id": f"aime2025_{r.get('id', i)}", "year": 2025, "problem": r["problem"].strip(), "answer": str(int(str(r["answer"]).strip()))})
with (ds_dir / "aime_24_25.jsonl").open("w") as f:
    for r in aime_rows:
        f.write(json.dumps(r) + "\n")
print(f"Prepared aime_24_25.jsonl: {len(aime_rows)} problems")
PY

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
  pkill -TERM -x muse_glimmer_batching_worker 2>/dev/null || true
  SERVER_PID=""
  sleep 2
}
trap stop_server EXIT INT TERM

env \
  MUSE_OPT_TREE_VERIFY=64 \
  MUSE_OPT_TREE_TEMP=1.0 \
  MUSE_OPT_TREE_MAX_FRONTIER=0 \
  MUSE_OPT_SAM_DECODING=0 \
  MUSE_OPT_SAM_IN_TREE=1 \
  MUSE_OPT_SAM_TREE_BRANCH=15 \
  MUSE_OPT_SAM_MIN_MATCH=6 \
  MUSE_OPT_SAM_SHARED_POOL=1 \
  MUSE_OPT_SAM_MAX_PROPOSALS=31 \
  MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
  MUSE_OPT_INPLACE_REWIND=1 \
  MUSE_OPT_PROMPT_LOOKUP=1 \
  MUSE_OPT_LOOKUP_PROPOSALS=15 \
  MUSE_OPT_KV_SINGLE_COL=1 \
  MUSE_OPT_KV_SINGLE_COL_PAD=1 \
  MUSE_OPT_MAX_PREFILL_CHUNK=512 \
  MUSE_OPT_MAX_DRAFT_CHUNK=512 \
  GLIBC_TUNABLES="glibc.rtld.execstack=2" \
  "$MUSE_PY" scripts/serve_muse.py \
    --model "$MODEL_PATH" \
    --port "$PORT" \
    --dflash \
    --context 262144 \
    --concurrency 1 \
    --prefix-cache-entries 0 \
  > "$RUN_DIR/serve.log" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: server exited early" >&2
    tail -n 60 "$RUN_DIR/serve.log" >&2 || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "[tts_5090] Server ready in ${i}s"
    break
  fi
  sleep 1
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null

echo '[tts_5090] {"step": 15, "stage": "lcb_high_t0"}'
python3 scripts/eval_livecodebench.py \
  --dataset "$LCB_DS" \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --out-dir "$RUN_DIR/lcb_high_t0" \
  --reasoning-effort high \
  --temperature 0.0 \
  --max-tokens 32768 \
  --request-timeout 600 \
  --log-every 5 \
  --no-docker \
  --resume || echo "[tts_5090] WARNING: lcb_high_t0 exited non-zero"

echo '[tts_5090] {"step": 30, "stage": "lcb_medium_t0"}'
python3 scripts/eval_livecodebench.py \
  --dataset "$LCB_DS" \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --out-dir "$RUN_DIR/lcb_medium_t0" \
  --reasoning-effort medium \
  --temperature 0.0 \
  --max-tokens 32768 \
  --request-timeout 600 \
  --log-every 5 \
  --no-docker \
  --resume || echo "[tts_5090] WARNING: lcb_medium_t0 exited non-zero"

echo '[tts_5090] {"step": 45, "stage": "aime_medium_maj3"}'
python3 scripts/eval_tts_suite.py \
  --mode math \
  --dataset "$RUN_DIR/datasets/aime_24_25.jsonl" \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --out-dir "$RUN_DIR/aime_medium_maj3" \
  --reasoning-effort medium \
  --max-tokens 16384 \
  --temperature 0.6 \
  --k 3 \
  --seed-base 1001 \
  --timeout-s 600 \
  --resume

echo '[tts_5090] {"step": 70, "stage": "lcb_medium_bo3"}'
for s in 1 2 3; do
  seed=$((1000 + s))
  out_s="$RUN_DIR/lcb_medium_bo3_s${s}"
  mkdir -p "$out_s"
  echo "[tts_5090] {\"step\": $((70 + (s - 1) * 8)), \"stage\": \"lcb_medium_bo3_s${s}\"}"
  python3 scripts/eval_livecodebench.py \
    --dataset "$LCB_DS" \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --out-dir "$out_s" \
    --reasoning-effort medium \
    --temperature 0.6 \
    --seed "$seed" \
    --max-tokens 32768 \
    --request-timeout 600 \
    --log-every 5 \
    --no-docker \
    --resume || echo "[tts_5090] WARNING: lcb_medium_bo3_s${s} exited non-zero"
done

stop_server

echo '[tts_5090] {"step": 95, "stage": "summarize"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
summary = {}
for name, fn in [
    ("lcb_high_t0", "livecodebench_summary.json"),
    ("lcb_medium_t0", "livecodebench_summary.json"),
    ("aime_medium_maj3", "summary.json"),
    ("lcb_medium_bo3_s1", "livecodebench_summary.json"),
    ("lcb_medium_bo3_s2", "livecodebench_summary.json"),
    ("lcb_medium_bo3_s3", "livecodebench_summary.json"),
]:
    p = rd / name / fn
    if p.exists():
        summary[name] = json.loads(p.read_text())
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Wrote summary.json OK")
PY
echo '[tts_5090] {"step": 100, "stage": "done"}'

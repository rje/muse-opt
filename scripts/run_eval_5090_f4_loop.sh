#!/usr/bin/env bash
# Track B: Vast RTX 5090 (32 GB, full-VRAM, zero offload) f4-loop + c17 eval suite.
# Runs:
#   1. 32K coding agent speed matrix (L = 0, 1, 2, 3) + parity check
#   2. AIME 2024+2025 (n=60, high, 16K) for L = 1, 2, 3
#   3. MATH-500 L5 (n=48, high, 8K) for L = 1, 2, 3
#   4. LiveCodeBench-Hard20 fresh (n=20, xhigh, 32K, --no-docker; re-graded locally in Docker) for L = 1, 2, 3
#   5. Effort-vs-Loop probe: AIME 2025 (n=30) at medium + L=1
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
DATA_DIR="${DATA:-/workspace/data}"
PORT=8000
MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR/matrix" "$RUN_DIR/datasets" "$RUN_DIR/evals"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[f4_5090] {"step": 5, "stage": "deploy_c17_worker"}'
MODEL_PATH="$DATA_DIR/model/model.pte"
PREBUILT_CAND="$DATA_DIR/worker/muse_glimmer_batching_worker"
test -f "$MODEL_PATH"
test -f "$PREBUILT_CAND"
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

echo '[f4_5090] {"step": 10, "stage": "prepare_datasets"}'
python3 -m pip install -q --no-cache-dir --break-system-packages datasets sympy || \
  pip install -q --no-cache-dir datasets sympy
python3 - <<PY
import json, pathlib, random
from datasets import load_dataset

ds_dir = pathlib.Path("$RUN_DIR/datasets")
# Exact same frozen AIME 24/25 & MATH-500 L5 ordering as local /mnt/data/muse-opt/datasets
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

dsm = load_dataset("HuggingFaceH4/MATH-500", split="test")
l5 = sorted([r for r in dsm if int(r["level"]) == 5], key=lambda r: r.get("unique_id", r["problem"]))
rng = random.Random(42)
rng.shuffle(l5)
l5_100 = sorted(l5[:100], key=lambda r: r.get("unique_id", r["problem"]))
with (ds_dir / "math500_l5.jsonl").open("w") as f:
    for i, r in enumerate(l5_100):
        f.write(json.dumps({"id": r.get("unique_id") or f"math500_l5_{i}", "problem": r["problem"].strip(), "answer": str(r["answer"]).strip()}) + "\n")
print(f"Prepared aime={len(aime_rows)}, math500_l5={len(l5_100)}")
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

start_server() {
  local loop_n="$1"
  local tag="$2"
  stop_server
  env \
    MUSE_OPT_LOOP_COUNT="$loop_n" \
    MUSE_OPT_TREE_VERIFY=64 \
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
    > "$RUN_DIR/serve_${tag}.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "ERROR: server exited early for $tag"
      tail -n 60 "$RUN_DIR/serve_${tag}.log"
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[f4_5090] Server ready for $tag in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: server timeout for $tag"
  exit 1
}

echo '[f4_5090] {"step": 15, "stage": "matrix_L0_to_L3"}'
for L in 0 1 2 3; do
  if [ -f "$RUN_DIR/matrix/agent_32k_L${L}.json" ]; then
    echo "[f4_5090] matrix L${L} already done, skipping"
    continue
  fi
  start_server "$L" "matrix_L${L}"
  python3 scripts/bench_coding_agent.py \
    --base-url "http://127.0.0.1:$PORT" \
    --tag "5090_f4_L${L}" \
    --initial-tokens 32000 \
    --turns 6 \
    --out "$RUN_DIR/matrix/agent_32k_L${L}.json" | tail -n 8
  grep -E "C17\] discovered|tree_verify" "$RUN_DIR/serve_matrix_L${L}.log" | tail -n 3 || true
done

echo '[f4_5090] {"step": 30, "stage": "evals_L1_L2_L3"}'
STEP=30
for L in 1 2 3; do
  start_server "$L" "eval_L${L}"

  echo "[f4_5090] {\"step\": $STEP, \"stage\": \"aime_L${L}\"}"
  python3 scripts/eval_reasoning_suite.py \
    --dataset "$RUN_DIR/datasets/aime_24_25.jsonl" \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --out-dir "$RUN_DIR/evals/aime_L${L}" \
    --reasoning-effort high \
    --max-tokens 16384 \
    --temperature 0.0 \
    --resume
  STEP=$((STEP + 8))

  echo "[f4_5090] {\"step\": $STEP, \"stage\": \"math500_L${L}\"}"
  python3 scripts/eval_reasoning_suite.py \
    --dataset "$RUN_DIR/datasets/math500_l5.jsonl" \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --out-dir "$RUN_DIR/evals/math500_L${L}" \
    --limit 48 \
    --reasoning-effort high \
    --max-tokens 8192 \
    --temperature 0.0 \
    --resume
  STEP=$((STEP + 6))

  if [ -f "$DATA_DIR/datasets/livecodebench_hard20_fresh.jsonl" ]; then
    echo "[f4_5090] {\"step\": $STEP, \"stage\": \"lcb_L${L}\"}"
    python3 scripts/eval_livecodebench.py \
      --dataset "$DATA_DIR/datasets/livecodebench_hard20_fresh.jsonl" \
      --base-url "http://127.0.0.1:$PORT/v1" \
      --out-dir "$RUN_DIR/evals/lcb_L${L}" \
      --reasoning-effort xhigh \
      --max-tokens 32768 \
      --request-timeout 600 \
      --no-docker \
      --resume || true
  fi
  STEP=$((STEP + 6))
done

# Effort-vs-Loop probe: AIME 2025 (n=30) at medium + L=1
echo '[f4_5090] {"step": 92, "stage": "aime25_medium_L1"}'
start_server 1 "eval_med_L1"
python3 scripts/eval_reasoning_suite.py \
  --dataset "$RUN_DIR/datasets/aime_24_25.jsonl" \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --out-dir "$RUN_DIR/evals/aime25_medium_L1" \
  --offset 30 \
  --limit 30 \
  --reasoning-effort medium \
  --max-tokens 16384 \
  --temperature 0.0 \
  --resume

stop_server

python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
summary = {"matrix": {}, "evals": {}}
for L in (0, 1, 2, 3):
    p = rd / "matrix" / f"agent_32k_L{L}.json"
    if p.exists():
        j = json.loads(p.read_text())
        summary["matrix"][f"L{L}"] = j.get("summary", j)
for d in sorted((rd / "evals").iterdir()):
    for sf in ("summary.json", "livecodebench_summary.json"):
        sp = d / sf
        if sp.exists():
            summary["evals"][d.name] = json.loads(sp.read_text())
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Wrote summary.json OK")
PY
echo '[f4_5090] {"step": 100, "stage": "done"}'

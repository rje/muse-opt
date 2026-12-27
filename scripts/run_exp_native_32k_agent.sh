#!/usr/bin/env bash
# Zero-Python native engine (`glimmer-serve --backend native`) 32K 6-turn coding-agent shootout
# on RTX 5090, matching scripts/run_exp_basalt_vs_opt_5090.sh args identically.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
mkdir -p "$RUN_DIR"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo '[bench] {"step": 5, "stage": "env_info"}'
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.graphics,clocks.max.mem,power.limit,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 10, "stage": "locate_artifacts"}'
ENGINE_DIR=""
for cand in "${DATA_DIR:-/workspace/data}/engine" "$REPO_ROOT/data/engine" "/root/data/engine" "/workspace/engine"; do
  if [ -f "$cand/libglimmer_engine.so" ] && [ -f "$cand/glimmer-serve" ]; then
    ENGINE_DIR="$cand"
    break
  fi
done
if [ -z "$ENGINE_DIR" ]; then
  echo "ERROR: could not find libglimmer_engine.so + glimmer-serve" >&2
  exit 1
fi
chmod +x "$ENGINE_DIR/glimmer-serve"
ls -lh "$ENGINE_DIR"

echo '[bench] {"step": 20, "stage": "download_hf_sm120_f7"}'
export DEBIAN_FRONTEND=noninteractive
python3 -m pip install -q --break-system-packages huggingface_hub hf_xet || python3 -m pip install -q huggingface_hub hf_xet || true
PTD_PATH="/opt/models/hf-sm120/sm120/aoti_cuda_blob.ptd"
TOK_PATH="/opt/models/hf-sm120/tokenizer.json"
if [ ! -f "$PTD_PATH" ] || [ ! -f "$TOK_PATH" ]; then
  mkdir -p /opt/models/hf-sm120
  python3 - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA", filename="sm120/aoti_cuda_blob.ptd", local_dir="/opt/models/hf-sm120")
hf_hub_download(repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4", filename="tokenizer.json", local_dir="/opt/models/hf-sm120")
PY
fi

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

echo '[bench] {"step": 45, "stage": "start_glimmer_serve_native"}'
"$ENGINE_DIR/glimmer-serve" serve \
  --backend native \
  --engine-lib "$ENGINE_DIR/libglimmer_engine.so" \
  --data-path "$PTD_PATH" \
  --tokenizer "$TOK_PATH" \
  --no-auto-pull \
  --context 262144 \
  --host 127.0.0.1 \
  --port "$PORT" \
  > "$RUN_DIR/serve_native.log" 2>&1 &
SERVER_PID=$!

for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: glimmer-serve exited early" >&2
    cat "$RUN_DIR/serve_native.log" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "Server ready in ${i}s"
    break
  fi
  sleep 1
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" | tee "$RUN_DIR/models.json"
echo ""

echo '[bench] {"step": 65, "stage": "bench_coding_agent_32k"}'
python3 "$REPO_ROOT/scripts/bench_coding_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "${NATIVE_TAG:-native_v14}_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/agent_32k.json"

echo '[bench] {"step": 80, "stage": "bench_muse_short"}'
python3 "$REPO_ROOT/scripts/bench_muse.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
  --tag "${NATIVE_TAG:-native_v14}_tree32_bench" --out "$RUN_DIR/bench_muse.json"

echo '[bench] {"step": 88, "stage": "start_glimmer_serve_native_lin16"}'
stop_server
"$ENGINE_DIR/glimmer-serve" serve \
  --backend native \
  --engine-lib "$ENGINE_DIR/libglimmer_engine.so" \
  --data-path "$PTD_PATH" \
  --tokenizer "$TOK_PATH" \
  --no-auto-pull \
  --context 262144 \
  --tree-verify 16 \
  --host 127.0.0.1 \
  --port "$PORT" \
  > "$RUN_DIR/serve_native_lin16.log" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then cat "$RUN_DIR/serve_native_lin16.log" >&2; exit 1; fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then echo "lin16 ready in ${i}s"; break; fi
  sleep 1
done
python3 "$REPO_ROOT/scripts/bench_coding_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "${NATIVE_TAG:-native_v14}_lin16_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/agent_32k_lin16.json"

echo '[bench] {"step": 95, "stage": "done_summary"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
ag = json.loads((rd / "agent_32k.json").read_text())
bm = json.loads((rd / "bench_muse.json").read_text())
print("AGENT 32K SUMMARY:", json.dumps(ag.get("summary", {}), indent=2))
print("BENCH MUSE SUMMARY:", json.dumps({k: v.get("summary", v) for k, v in (bm.get("cases") or {}).items()}, indent=2)[:800])
PY
echo '[bench] {"step": 100, "stage": "done"}'

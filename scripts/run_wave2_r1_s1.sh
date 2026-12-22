#!/usr/bin/env bash
# Wave 2: Same-host A/B on RTX 4090 (glimmer15-b2-sm89-v6 champion + workers/c8)
# Tests:
#   - c8_control: all c8 flags OFF (= c7-v3 baseline), greedy bench + code_edit + nsys
#   - c8_r1:      MUSE_OPT_NO_GRAPH_AUTOFREE=1 MUSE_OPT_SKIP_PTR_ATTR_CHECK=1
#                 MUSE_OPT_NO_PER_STEP_SHRINK=1 MUSE_OPT_PINNED_IO=1 + nsys
#   - c8_s1:      (best R1 flags) + MUSE_OPT_PROMPT_LOOKUP=1 MUSE_OPT_LOOKUP_PROPOSALS=31
#                 vs 15 on bench_code_edit_lookup.py (MUST be bit-exact SHA-256!)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR/profiles"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  echo "=== CPU/RAM ==="
  lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

# Deploy workers/c8
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
[ -f "$PREBUILT_CAND" ] || { echo "ERROR: missing $PREBUILT_CAND" >&2; exit 1; }
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"

MODEL_SRC="${DATA:-/workspace/data}/model"
MODEL_PTE=$(ls "$MODEL_SRC"/*.pte 2>/dev/null | head -n1 || true)
[ -f "${MODEL_PTE:-}" ] || { echo "ERROR: missing .pte in $MODEL_SRC" >&2; exit 1; }
echo "[wave2] Using custom sm89-v6 model: $MODEL_PTE"

PULL_OK=0
for attempt in 1 2 3; do
  if HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5; then
    PULL_OK=1; break
  fi
  sleep 10
done
[ "$PULL_OK" = "1" ] || { echo "ERROR: pull failed" >&2; exit 1; }

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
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
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

start_server() {
  local label="$1"
  shift
  stop_server
  local log="$RUN_DIR/serve_${label}.log"
  echo "[wave2] Starting server ($label)..."
  env "$@" "$MUSE_PY" scripts/serve_muse.py \
    --model "$MODEL_PTE" \
    --dflash \
    --port "$PORT" \
    --context 65536 \
    --concurrency 1 \
    --prefix-cache-entries 0 \
    > "$log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "[wave2] Server ready ($label) after ${i}s"
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[wave2] ERROR: server ($label) died; tail:" >&2
      tail -n 40 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "[wave2] ERROR: server ($label) health timeout" >&2
  return 1
}

run_one_variant() {
  local label="$1"
  shift
  local do_nsys="$1"
  shift
  if ! start_server "$label" "$@"; then
    echo "[wave2] $label FAILED to start" >&2
    return 1
  fi
  # Warmup + greedy bench
  "$MUSE_PY" scripts/bench_muse.py \
    --tag "wave2-${label}" \
    --model glimmer_1_5 \
    --base-url "http://127.0.0.1:${PORT}" \
    --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
    --temperature 0.0 \
    --reps 2 \
    --max-tokens-override 512 \
    --out "$RUN_DIR/bench_${label}.json"
  # Code-edit prompt-lookup bench
  "$MUSE_PY" scripts/bench_code_edit_lookup.py \
    --base-url "http://127.0.0.1:${PORT}" \
    --model glimmer_1_5 \
    --reps 2 \
    --out "$RUN_DIR/code_edit_${label}.json" || true
  if [ "$do_nsys" = "1" ] && command -v nsys >/dev/null 2>&1; then
    echo "[wave2] Capturing nsys trace for $label..."
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      -o "$RUN_DIR/profiles/${label}_decode" \
      "$MUSE_PY" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:${PORT}" \
        --model glimmer_1_5 \
        --source real \
        --cases "short_cold" \
        --temperature 0.0 --reps 1 --max-tokens-override 256 \
        --out "$RUN_DIR/profiles/${label}_nsys_bench.json" || true
  fi
  stop_server
}

echo '[bench] {"step": 10, "stage": "c8_control"}'
run_one_variant "c8_control" 0

echo '[bench] {"step": 35, "stage": "c8_r1_handoff"}'
run_one_variant "c8_r1" 0 \
  MUSE_OPT_NO_GRAPH_AUTOFREE=1 \
  MUSE_OPT_SKIP_PTR_ATTR_CHECK=1 \
  MUSE_OPT_NO_PER_STEP_SHRINK=1 \
  MUSE_OPT_PINNED_IO=1

echo '[bench] {"step": 60, "stage": "c8_s1_lookup15"}'
run_one_variant "c8_s1_p15" 0 \
  MUSE_OPT_NO_GRAPH_AUTOFREE=1 \
  MUSE_OPT_SKIP_PTR_ATTR_CHECK=1 \
  MUSE_OPT_NO_PER_STEP_SHRINK=1 \
  MUSE_OPT_PINNED_IO=1 \
  MUSE_OPT_PROMPT_LOOKUP=1

echo '[bench] {"step": 80, "stage": "c8_s1_lookup31"}'
run_one_variant "c8_s1_p31" 0 \
  MUSE_OPT_NO_GRAPH_AUTOFREE=1 \
  MUSE_OPT_SKIP_PTR_ATTR_CHECK=1 \
  MUSE_OPT_NO_PER_STEP_SHRINK=1 \
  MUSE_OPT_PINNED_IO=1 \
  MUSE_OPT_PROMPT_LOOKUP=1 \
  MUSE_OPT_LOOKUP_PROPOSALS=31 || echo "[wave2] p31 failed (likely M=32 unsupported)"

echo '[bench] {"step": 95, "stage": "summarize"}'
python3 - <<PY > "$RUN_DIR/summary.json"
import json, glob, os
out = {}
for p in sorted(glob.glob("$RUN_DIR/bench_*.json")):
    k = os.path.basename(p).replace("bench_", "").replace(".json", "")
    d = json.load(open(p))
    out[k] = {"workloads": {}}
    for w, info in d.get("workloads", {}).items():
        if isinstance(info, dict):
            s = info.get("summary", info)
            out[k]["workloads"][w] = {
                "tok_s": s.get("decode_tok_s_p50") or s.get("tok_s_p50"),
                "vstep_ms": s.get("verify_step_ms_p50"),
                "acc": s.get("accepted_per_step_p50"),
                "ttft_ms": s.get("ttft_ms_p50"),
            }
for p in sorted(glob.glob("$RUN_DIR/code_edit_*.json")):
    k = os.path.basename(p).replace("code_edit_", "").replace(".json", "")
    out.setdefault(k, {})["code_edit"] = json.load(open(p))
print(json.dumps(out, indent=2))
PY
cat "$RUN_DIR/summary.json"
echo '[bench] {"step": 100, "stage": "done"}'

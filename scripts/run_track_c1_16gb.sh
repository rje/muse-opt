#!/usr/bin/env bash
# Track C1 (16 GB consumer GPUs: RTX 5080 / RTX 4080 / RTX 4080S):
#   1. Build llama-server for native GPU compute cap
#   2. Download Muse-Glimmer-1.5-30B-GGUF (Q4_K + DFlash-2)
#   3. Run scripts/bench_pcie_roofline.py (H2D/D2H pinned vs pageable, DMA/compute overlap, VRAM deficit)
#   4. Run llama-server partial-offload sweep (-ngl 46,42,38 x -ngld 99,0, -ctk/-ctv q4_1)
#   5. Non-fatal muse-inference 16 GB startup/OOM probe
#
# Usage:
#   bash scripts/run_track_c1_16gb.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c1-roofline}"
PORT="${LLAMA_PORT:-8080}"

EVAL_VENV="/opt/venvs/eval"
MUSE_VENV="/opt/venvs/muse"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LLAMA_DIR="${LLAMA_DIR:-/opt/llama.cpp}"
LLAMA_BIN="$LLAMA_DIR/build/bin/llama-server"
MODEL_DIR="${MODEL_DIR:-/opt/models/glimmer-1.5-gguf}"
MODEL_GGUF="$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT_GGUF="$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

mkdir -p "$RUN_DIR/sweeps" "$MODEL_DIR"

GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
echo "[c1_16gb] GPU: $GPU_NAME (CUDA arch=$GPU_CC)"

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== TAG ==="
  echo "$TAG"
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader || true
  nvidia-smi | grep -i "CUDA Version" || true
  echo "=== CPU/RAM ==="
  lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
  free -h || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

# ==============================================================================
# Stage 0: Build llama-server for native arch + download GGUFs
# ==============================================================================
if [ ! -x "$LLAMA_BIN" ]; then
  echo '[bench] {"step": 5, "stage": "install_build_deps"}'
  export DEBIAN_FRONTEND=noninteractive
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
    [ -f "$f" ] && sed -i 's|http://mirror\.rabisu\.com/ubuntu|http://archive.ubuntu.com/ubuntu|g' "$f" || true
  done
  UBU_VER=$(. /etc/os-release && echo "${VERSION_ID:-24.04}" | tr -d '.')
  if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    python -c "import urllib.request; urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBU_VER}/x86_64/cuda-keyring_1.1-1_all.deb', '/tmp/cuda-keyring.deb')" \
      && dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 \
      && rm -f /tmp/cuda-keyring.deb
  fi
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends git cmake ninja-build build-essential pkg-config
  if apt-cache show cuda-nvcc-13-0 >/dev/null 2>&1; then
    apt-get install -y -qq --no-install-recommends \
      cuda-nvcc-13-0 cuda-cudart-dev-13-0 libcublas-dev-13-0 cuda-cccl-13-0 cuda-nvml-dev-13-0
    NVCC_BIN="/usr/local/cuda-13.0/bin/nvcc"
  elif apt-cache show cuda-nvcc-12-8 >/dev/null 2>&1; then
    apt-get install -y -qq --no-install-recommends \
      cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-cccl-12-8 cuda-nvml-dev-12-8
    NVCC_BIN="/usr/local/cuda-12.8/bin/nvcc"
  else
    NVCC_BIN="$(command -v nvcc)"
  fi
  if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" rev-parse HEAD > "$RUN_DIR/llama_cpp_sha.txt"
  echo '[bench] {"step": 15, "stage": "build_llamacpp"}'
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$GPU_CC" \
    -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1" \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON
  cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"
fi

if [ ! -s "$MODEL_GGUF" ] || [ ! -s "$DRAFT_GGUF" ]; then
  echo '[bench] {"step": 25, "stage": "download_gguf"}'
  "$EVAL_VENV/bin/python" - <<PY
from huggingface_hub import hf_hub_download
for fn in ["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"]:
    p = hf_hub_download(
        repo_id="meta-models/Muse-Glimmer-1.5-30B-GGUF",
        filename=fn,
        local_dir="${MODEL_DIR}",
    )
    print("downloaded:", p)
PY
fi

# ==============================================================================
# Stage 1: PCIe roofline, DMA/compute overlap, and GGUF VRAM deficit
# ==============================================================================
if [ ! -f "$RUN_DIR/c1_roofline.json" ]; then
  echo '[bench] {"step": 35, "stage": "pcie_roofline"}'
  python scripts/bench_pcie_roofline.py \
    --model-gguf "$MODEL_GGUF" \
    --draft-gguf "$DRAFT_GGUF" \
    --out "$RUN_DIR/c1_roofline.json"
fi

# ==============================================================================
# Stage 2: llama-server partial-offload sweep (-ngl x -ngld, Q4_1 KV, -c 16384)
# ==============================================================================
SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

start_llama() {
  local log_file="$1"
  shift
  stop_server
  "$LLAMA_BIN" --host 127.0.0.1 --port "$PORT" "$@" > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 60); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[c1_16gb] llama-server exited early (likely OOM); tail:"
      tail -n 20 "$log_file" || true
      return 1
    fi
    if python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2); assert r.status == 200" >/dev/null 2>&1; then
      echo "[c1_16gb] llama-server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  stop_server
  return 1
}

BEST_NGL=""
BEST_NGLD=""
BEST_TOKS="0"
STEP=45

for NGL in 46 42 38; do
  for NGLD in 99 0; do
    STEP=$((STEP + 8))
    NAME="ngl${NGL}_ngld${NGLD}"
    OUT_JSON="$RUN_DIR/sweeps/${NAME}.json"
    LOG_FILE="$RUN_DIR/sweeps/${NAME}.log"
    if [ -f "$OUT_JSON" ]; then
      continue
    fi
    echo "[c1_16gb] testing -ngl $NGL -ngld $NGLD..."
    echo "[bench] {\"step\": $STEP, \"stage\": \"$NAME\"}"
    if start_llama "$LOG_FILE" \
      -m "$MODEL_GGUF" -ngl "$NGL" \
      --model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld "$NGLD" \
      -c 16384 -fa on -ctk q4_1 -ctv q4_1 -np 1 --alias glimmer_1_5; then
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id --health-path /health \
        --source real --cases "short_cold,med_code" \
        --reps 2 --warmup 1 --temperature 0.0 \
        --tag "${TAG}-${NAME}" --out "$OUT_JSON" || true
      CAND_TOKS=$(python - "$OUT_JSON" <<'PY'
import json, sys, os
p = sys.argv[1]
if not os.path.isfile(p):
    print("0"); raise SystemExit(0)
d = json.load(open(p))
vals = []
for c in d.get("cases", []):
    if c.get("name") == "short_cold":
        s = c.get("summary", {})
        v = s.get("steady_decode_tok_s_p50") or s.get("decode_tok_s_p50") or 0
        vals.append(float(v))
print(vals[0] if vals else 0)
PY
)
      BETTER=$(python -c "print(1 if float('$CAND_TOKS') > float('$BEST_TOKS') else 0)")
      if [ "$BETTER" = "1" ]; then
        BEST_TOKS="$CAND_TOKS"
        BEST_NGL="$NGL"
        BEST_NGLD="$NGLD"
      fi
      stop_server
    fi
  done
done

# Run long_ctx_16k on the fastest fitting config
if [ -n "$BEST_NGL" ]; then
  echo "[c1_16gb] best config: -ngl $BEST_NGL -ngld $BEST_NGLD (short_cold=$BEST_TOKS tok/s); running long_ctx_16k..."
  echo '[bench] {"step": 100, "stage": "best_long_ctx_16k"}'
  if start_llama "$RUN_DIR/sweeps/best_long16k.log" \
    -m "$MODEL_GGUF" -ngl "$BEST_NGL" \
    --model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld "$BEST_NGLD" \
    -c 20480 -fa on -ctk q4_1 -ctv q4_1 -np 1 --alias glimmer_1_5; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id --health-path /health \
      --cases "long_ctx_16k" --reps 1 --warmup 0 --temperature 0.0 \
      --tag "${TAG}-best-16k" --out "$RUN_DIR/sweeps/best_long16k.json" || true
    stop_server
  fi
fi

# ==============================================================================
# Stage 3: Quick non-fatal muse-inference 16 GB startup/OOM probe
# ==============================================================================
echo '[bench] {"step": 110, "stage": "muse_16gb_probe"}'
if [ -x "$MUSE_BIN" ]; then
  {
    echo "=== muse-inference 16 GB probe ==="
    timeout 180 "$MUSE_BIN" pull glimmer_1_5 || echo "pull exited nonzero"
    timeout 120 "$MUSE_PY" scripts/serve_muse.py --port 8001 --context 8192 --concurrency 1 --prefix-cache-entries 0 || echo "serve exited nonzero (rc=$?)"
  } > "$RUN_DIR/muse_16gb_probe.log" 2>&1 || true
fi

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" BEST_NGL="$BEST_NGL" BEST_NGLD="$BEST_NGLD" BEST_TOKS="$BEST_TOKS" python - <<'PY'
import glob, json, os, time
run_dir = os.environ["RUN_DIR"]
def maybe_load(p):
    if os.path.isfile(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            return {"load_error": repr(e)}
    return None

sweeps = {}
for p in sorted(glob.glob(os.path.join(run_dir, "sweeps", "*.json"))):
    sweeps[os.path.basename(p).replace(".json", "")] = maybe_load(p)

summary = {
    "tag": os.environ["TAG"],
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "roofline": maybe_load(os.path.join(run_dir, "c1_roofline.json")),
    "best_config": {
        "ngl": os.environ.get("BEST_NGL") or None,
        "ngld": os.environ.get("BEST_NGLD") or None,
        "short_cold_tok_s": os.environ.get("BEST_TOKS") or None,
    },
    "sweeps": sweeps,
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[c1_16gb] wrote", os.path.join(run_dir, "bench.json"))
PY

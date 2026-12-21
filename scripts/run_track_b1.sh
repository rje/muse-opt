#!/usr/bin/env bash
# Track B1-fast (RTX 3090):
#   1. Rebuild ONLY `muse_glimmer_batching_worker` with patched ExecuTorch (3c0b0e2a):
#      - Shape-gated CUDA graph capture of `draft_forward` (DFlash-2, NO .pte/.ptd re-export)
#      - Adaptive `active_proposals_` EMA gating snapped to graphed {forward_4, forward_8, forward_16}
#   2. Run standalone Triton drafter kernel microbenchmark (w4a16_splitk vs q4_zpf16_a8_small_m_16 vs fused gate_up).
#   3. Benchmark patched worker on exact Phase-0b suite (temp=0.0, 0.7, 32k, aiperf_cold, isolated nsys, gsm8k/ruler).
#
# Usage:
#   bash scripts/run_track_b1.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-b1-drafter}"
PORT="${MUSE_PORT:-8000}"

ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
ET_DIR="/opt/executorch"
MUSE_SRC_DIR="/opt/muse-inference-src"
BUILD_DIR="/opt/muse-b1-build"
MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
AIPERF_BIN="$EVAL_VENV/bin/aiperf"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

COMMON_SERVE_FLAGS=(--context 65536 --concurrency 2 --prefix-cache-entries 2)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

if [ ! -f "$RUN_DIR/env_info.txt" ]; then
  {
    echo "=== TIMESTAMP ==="
    date -u +%FT%TZ
    echo "=== TAG ==="
    echo "$TAG"
    echo "=== GPU ==="
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    nvidia-smi | grep -i "CUDA Version" || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

# ==============================================================================
# Stage 0: Use prebuilt worker binary from B2 ($DATA/worker/ or $PREBUILT_WORKER) if supplied;
#          otherwise fall back to remote build.
# ==============================================================================
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
PATCHED_BIN="$BUILD_DIR/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"

if [ -f "$PREBUILT_CAND" ]; then
  chmod +x "$PREBUILT_CAND"
  echo "[track_b1] FAST PATH: using prebuilt worker binary: $PREBUILT_CAND"
  echo '[bench] {"step": 25, "stage": "use_prebuilt_worker"}'
  PATCHED_BIN="$PREBUILT_CAND"
  [ -f "$(dirname "$PREBUILT_CAND")/executorch_b1.patch" ] && cp -p "$(dirname "$PREBUILT_CAND")/executorch_b1.patch" "$RUN_DIR/" || true
  if [ "${SKIP_MICROBENCH:-0}" != "1" ]; then
    if [ ! -f "$RUN_DIR/drafter_kernel_microbench.json" ] && [ ! -d "$ET_DIR/backends/cuda/triton" ]; then
      echo "[track_b1] sparse-fetching ExecuTorch Triton kernels for microbenchmark..."
      git clone --depth 1 --filter=blob:none --sparse https://github.com/pytorch/executorch.git "$ET_DIR"
      git -C "$ET_DIR" fetch --depth 1 origin "$ET_SHA" && git -C "$ET_DIR" checkout FETCH_HEAD
      git -C "$ET_DIR" sparse-checkout set backends/cuda/autotune backends/cuda/triton
    fi
    if [ ! -f "$RUN_DIR/drafter_kernel_microbench.json" ] && ! command -v gcc >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
      DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends build-essential
    fi
    if [ ! -f "$RUN_DIR/drafter_kernel_microbench.json" ] && command -v gcc >/dev/null 2>&1; then
      echo '[bench] {"step": 17, "stage": "drafter_microbench"}'
      python scripts/bench_drafter_kernels.py --executorch-root "$ET_DIR" --out "$RUN_DIR/drafter_kernel_microbench.json" \
        > "$RUN_DIR/drafter_kernel_microbench.log" 2>&1 || true
    fi
  else
    echo "[track_b1] SKIP_MICROBENCH=1; going straight to prebuilt worker benchmark."
  fi
else
  if [ ! -d "$ET_DIR/.git" ]; then
    echo "[track_b1] cloning pytorch/executorch @ $ET_SHA..."
    echo '[bench] {"step": 5, "stage": "clone_executorch"}'
    git init "$ET_DIR"
    git -C "$ET_DIR" remote add origin https://github.com/pytorch/executorch.git
    git -C "$ET_DIR" fetch --depth 1 origin "$ET_SHA"
    git -C "$ET_DIR" checkout FETCH_HEAD
  fi

  # ==============================================================================
  # Stage 0b: Build patched muse_glimmer_batching_worker (CUDA 13.2 preferred, fallback 12.8)
  # ==============================================================================
fi
if [ ! -x "$PATCHED_BIN" ]; then
  echo "[track_b1] Stage 0b: installing build deps & CUDA toolkit..."
  echo '[bench] {"step": 15, "stage": "install_build_deps"}'
  export DEBIAN_FRONTEND=noninteractive
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
    [ -f "$f" ] && sed -i 's|http://mirror\.rabisu\.com/ubuntu|http://archive.ubuntu.com/ubuntu|g' "$f" || true
  done
  if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    python -c "import urllib.request; urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb', '/tmp/cuda-keyring.deb')" \
      && dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 \
      && rm -f /tmp/cuda-keyring.deb
  fi
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    git ninja-build build-essential pkg-config python3-dev

  # Run Triton drafter kernel microbenchmark AFTER build-essential (gcc) is installed!
  if [ ! -f "$RUN_DIR/drafter_kernel_microbench.json" ]; then
    echo "[track_b1] Stage 0a: running standalone Triton drafter kernel microbenchmark..."
    echo '[bench] {"step": 17, "stage": "drafter_microbench"}'
    python scripts/bench_drafter_kernels.py \
      --executorch-root "$ET_DIR" \
      --out "$RUN_DIR/drafter_kernel_microbench.json" \
      > "$RUN_DIR/drafter_kernel_microbench.log" 2>&1 \
      || echo "[track_b1] WARNING: microbench exited nonzero (see drafter_kernel_microbench.log)"
    cat "$RUN_DIR/drafter_kernel_microbench.log" | tail -n 30 || true
  fi

  # Ubuntu 22.04 apt ships cmake 3.22.1, but muse-inference/packaging/native requires cmake >= 3.26.
  if [ ! -x /opt/venvs/build/bin/cmake ]; then
    uv venv --python ">=3.11" /opt/venvs/build
    uv pip install --python /opt/venvs/build/bin/python "cmake>=3.28" ninja
  fi
  export PATH="/opt/venvs/build/bin:$PATH"
  cmake --version | head -n1

  if apt-cache show cuda-nvcc-13-2 >/dev/null 2>&1; then
    echo "[track_b1] installing CUDA 13.2 compiler packages..."
    apt-get install -y -qq --no-install-recommends \
      cuda-nvcc-13-2 cuda-cudart-dev-13-2 libcublas-dev-13-2 cuda-cccl-13-2 cuda-nvml-dev-13-2
    NVCC_BIN="/usr/local/cuda-13.2/bin/nvcc"
    CUDA_ROOT="/usr/local/cuda-13.2"
  else
    echo "[track_b1] WARNING: cuda-nvcc-13-2 not in apt repo; falling back to cuda-nvcc-12-8..."
    apt-get install -y -qq --no-install-recommends \
      cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-cccl-12-8 cuda-nvml-dev-12-8
    NVCC_BIN="/usr/local/cuda-12.8/bin/nvcc"
    CUDA_ROOT="/usr/local/cuda-12.8"
  fi
  "$NVCC_BIN" --version > "$RUN_DIR/nvcc_version.txt" 2>&1 || true
  cat "$RUN_DIR/nvcc_version.txt"

  echo "[track_b1] initializing required ExecuTorch submodules (targeted, parallel)..."
  echo '[bench] {"step": 20, "stage": "init_submodules"}'
  REQ_SUBMODULES=(
    third-party/flatbuffers
    third-party/flatcc
    third-party/gflags
    third-party/json
    extension/llm/tokenizers
    kernels/optimized/third-party/eigen
    backends/xnnpack/third-party/FP16
    backends/xnnpack/third-party/FXdiv
    backends/xnnpack/third-party/cpuinfo
    backends/xnnpack/third-party/pthreadpool
  )
  timeout 240 git -C "$ET_DIR" submodule update --init --depth 1 --jobs 8 "${REQ_SUBMODULES[@]}" \
    > "$RUN_DIR/submodule_init.log" 2>&1 \
    || { echo "[track_b1] WARNING: targeted submodule init returned nonzero; tail:"; tail -n 30 "$RUN_DIR/submodule_init.log"; }
  timeout 240 git -C "$ET_DIR/extension/llm/tokenizers" submodule update --init --depth 1 --recursive --jobs 8 \
    >> "$RUN_DIR/submodule_init.log" 2>&1 \
    || { echo "[track_b1] WARNING: tokenizers nested submodule init returned nonzero; tail:"; tail -n 30 "$RUN_DIR/submodule_init.log"; }

  echo "[track_b1] applying Track B1-fast patches..."
  python scripts/patch_executorch_b1.py "$ET_DIR"
  git -C "$ET_DIR" diff > "$RUN_DIR/executorch_b1.patch"

  if [ ! -d "$MUSE_SRC_DIR/.git" ]; then
    git clone --depth 1 https://github.com/meta-models/muse-inference.git "$MUSE_SRC_DIR"
  fi

  echo "[track_b1] configuring & building muse_glimmer_batching_worker..."
  echo '[bench] {"step": 25, "stage": "build_worker"}'
  export PATH="$CUDA_ROOT/bin:$PATH"
  export CUDACXX="$NVCC_BIN"
  export CUDA_HOME="$CUDA_ROOT"
  cmake -S "$MUSE_SRC_DIR/packaging/native" -B "$BUILD_DIR" -G Ninja \
    -DEXECUTORCH_SOURCE_DIR="$ET_DIR" \
    -DEXECUTORCH_BUILD_PRESET_FILE="$ET_DIR/tools/cmake/preset/linux.cmake" \
    -DEXECUTORCH_BUILD_CUDA=ON \
    -DEXECUTORCH_BUILD_MLX=OFF \
    -DEXECUTORCH_BUILD_XNNPACK=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
    -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DEXECUTORCH_BUILD_PYBIND=OFF \
    -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF \
    -DEXECUTORCH_BUILD_KERNELS_LLM=ON \
    -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
    -DEXECUTORCH_ENABLE_LOGGING=ON \
    -DET_MLX_ENABLE_OP_LOGGING=OFF \
    -DET_MIN_LOG_LEVEL=Info \
    -DBUILD_TESTING=OFF \
    -DMUSE_GLIMMER_BUILD_BATCHING=ON \
    -DMUSE_GLIMMER_BUILD_BATCHING_TESTS=OFF \
    -DPython3_EXECUTABLE="$(command -v python)" \
    > "$RUN_DIR/cmake_configure.log" 2>&1 \
    || { echo "[track_b1] ERROR: cmake configure failed; tail:"; tail -n 80 "$RUN_DIR/cmake_configure.log"; exit 1; }

  cmake --build "$BUILD_DIR" --target muse_glimmer_batching_worker --parallel "$(nproc)" \
    > "$RUN_DIR/cmake_build.log" 2>&1 \
    || { echo "[track_b1] ERROR: cmake build failed; tail:"; tail -n 80 "$RUN_DIR/cmake_build.log"; exit 1; }
  echo "[track_b1] build succeeded: $PATCHED_BIN"
fi

# Locate & swap installed worker binary inside /opt/venvs/muse
INSTALLED_BIN=$("$MUSE_PY" - <<'PY'
import pathlib, muse_inference
root = pathlib.Path(muse_inference.__file__).resolve().parent
hits = list(root.rglob("muse_glimmer_batching_worker"))
if hits:
    print(hits[0])
PY
)
echo "[track_b1] installed worker: ${INSTALLED_BIN:-NOT_FOUND}"
if [ -z "${INSTALLED_BIN:-}" ]; then
  echo "[track_b1] ERROR: could not locate muse_glimmer_batching_worker in $MUSE_VENV" >&2
  exit 1
fi
if [ ! -f "${INSTALLED_BIN}.orig" ]; then
  cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
fi
cp -p "$PATCHED_BIN" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
PREBUILT_DIR="$(dirname "$PATCHED_BIN")"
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
  echo "[track_b1] installing cuda-cudart-13-2 for libcudart.so.13..."
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_ldd.txt" 2>&1 || true
cat "$RUN_DIR/worker_ldd.txt"

# ==============================================================================
# Stage 1: Benchmark patched worker (DFlash-2 CUDA Graph + Adaptive n_draft)
# ==============================================================================
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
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
      echo "[track_b1] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[track_b1] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  return 1
}

if [ ! -f "$RUN_DIR/bench_dflash_on_greedy.json" ]; then
  start_server "$RUN_DIR/serve_dflash_on.log" "${COMMON_SERVE_FLAGS[@]}"
  echo '[bench] {"step": 40, "stage": "b1_dflash_on_greedy"}'
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
    --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
    --tag "${TAG}-greedy" --out "$RUN_DIR/bench_dflash_on_greedy.json"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_32k" \
    --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-greedy-32k" --out "$RUN_DIR/bench_dflash_on_greedy_32k.json"

  echo '[bench] {"step": 55, "stage": "b1_dflash_on_temp07"}'
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
    --tag "${TAG}-temp07" --out "$RUN_DIR/bench_dflash_on_temp07.json"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --cases "long_ctx_16k,long_ctx_32k" \
    --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
    --tag "${TAG}-temp07-long" --out "$RUN_DIR/bench_dflash_on_temp07_long.json"

  if [ -x "$AIPERF_BIN" ] && [ ! -f "$RUN_DIR/aiperf_cold/profile_export_aiperf.json" ]; then
    echo '[bench] {"step": 70, "stage": "b1_aiperf_cold"}'
    mkdir -p "$RUN_DIR/aiperf_cold"
    timeout 300 "$AIPERF_BIN" profile \
      --model glimmer_1_5 --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
      --tokenizer "$TOK_DIR" \
      --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
      --output-tokens-mean 256 --output-tokens-stddev 0 \
      --request-count 8 --concurrency 1 --cache-bust first-turn-prefix \
      --output-artifact-dir "$RUN_DIR/aiperf_cold" \
      > "$RUN_DIR/aiperf_cold.log" 2>&1 \
      || echo "[track_b1] WARNING: aiperf cold failed"
  fi

  if [ -x "$LMEVAL_BIN" ]; then
    if [ ! -d "$RUN_DIR/eval/gsm8k" ]; then
      echo '[bench] {"step": 85, "stage": "b1_eval_gsm8k"}'
      mkdir -p "$RUN_DIR/eval/gsm8k"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks gsm8k --limit 50 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
        --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
        --output_path "$RUN_DIR/eval/gsm8k" \
        > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
        || echo "[track_b1] WARNING: gsm8k failed"
    fi
    if [ ! -d "$RUN_DIR/eval/ruler" ]; then
      echo '[bench] {"step": 95, "stage": "b1_eval_ruler"}'
      mkdir -p "$RUN_DIR/eval/ruler"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks ruler --limit 5 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
        --apply_chat_template --metadata '{"max_seq_lengths":[4096,16384]}' \
        --gen_kwargs "max_gen_toks=256,temperature=0.0" \
        --output_path "$RUN_DIR/eval/ruler" \
        > "$RUN_DIR/eval/ruler.log" 2>&1 \
        || echo "[track_b1] WARNING: ruler failed"
    fi
  fi
  stop_server
fi

# ==============================================================================
# Stage 2: Isolated startup-free nsys (verify draft_forward CUDA graph & cuLaunchKernel drop)
# ==============================================================================
echo '[bench] {"step": 110, "stage": "b1_nsys_dflash_on"}'
bash scripts/profile_nsys.sh "$RUN_DIR/profiles" dflash_on 512 "${COMMON_SERVE_FLAGS[@]}" \
  || echo "[track_b1] WARNING: nsys dflash_on failed"

# A/B sanity check: disable draft graph via env var on med_code
if [ ! -f "$RUN_DIR/bench_ab_no_draft_graph.json" ]; then
  echo '[bench] {"step": 120, "stage": "b1_ab_no_draft_graph"}'
  MUSE_OPT_DISABLE_DRAFT_GRAPH=1 start_server "$RUN_DIR/serve_ab_no_graph.log" "${COMMON_SERVE_FLAGS[@]}"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --cases "short_cold,med_code" \
    --reps 3 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-ab-no-draft-graph" --out "$RUN_DIR/bench_ab_no_draft_graph.json"
  stop_server
fi

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" python - <<'PY'
import json, os, time
run_dir = os.environ["RUN_DIR"]
tag = os.environ["TAG"]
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
    "tag": tag,
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "drafter_kernel_microbench": maybe_load("drafter_kernel_microbench.json"),
    "dflash_on_greedy": maybe_load("bench_dflash_on_greedy.json"),
    "dflash_on_greedy_32k": maybe_load("bench_dflash_on_greedy_32k.json"),
    "dflash_on_temp07": maybe_load("bench_dflash_on_temp07.json"),
    "dflash_on_temp07_long": maybe_load("bench_dflash_on_temp07_long.json"),
    "ab_no_draft_graph": maybe_load("bench_ab_no_draft_graph.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[track_b1] wrote", os.path.join(run_dir, "bench.json"))
PY

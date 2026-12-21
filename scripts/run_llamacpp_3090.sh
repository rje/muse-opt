#!/usr/bin/env bash
# Track A1 (RTX 3090): Head-to-head llama.cpp (lossless Q4_K + DFlash-2) benchmark vs muse-inference Phase-0b,
# plus a quick non-fatal SGLang sm_86 FP4 probe.
#
# Usage:
#   bash scripts/run_llamacpp_3090.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-llamacpp}"
PORT="${LLAMA_PORT:-8080}"

EVAL_VENV="/opt/venvs/eval"
MUSE_VENV="/opt/venvs/muse"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"
LLAMA_DIR="${LLAMA_DIR:-/opt/llama.cpp}"
LLAMA_BIN="$LLAMA_DIR/build/bin/llama-server"
MODEL_DIR="${MODEL_DIR:-/opt/models/glimmer-1.5-gguf}"
MODEL_GGUF="$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT_GGUF="$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval" "$MODEL_DIR"

find_nsys() {
  if command -v nsys >/dev/null 2>&1; then
    command -v nsys
    return 0
  fi
  for cand in /usr/local/cuda*/bin/nsys /opt/nvidia/nsight-systems*/*/nsys /opt/nvidia/nsight-systems*/bin/nsys; do
    if [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

# ==============================================================================
# Stage 0: Build toolchain + llama.cpp (sm_86, FA q4_1) + download GGUF weights
# ==============================================================================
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

if [ ! -x "$LLAMA_BIN" ]; then
  echo "[llamacpp_3090] installing build toolchain & CUDA 12.8 nvcc..."
  echo '[bench] {"step": 5, "stage": "install_build_deps"}'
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
    git cmake ninja-build build-essential pkg-config \
    cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-cccl-12-8 cuda-nvml-dev-12-8

  if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo "[llamacpp_3090] cloning ggml-org/llama.cpp..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" rev-parse HEAD > "$RUN_DIR/llama_cpp_sha.txt"
  echo "[llamacpp_3090] llama.cpp HEAD: $(cat "$RUN_DIR/llama_cpp_sha.txt")"

  NVCC_BIN="/usr/local/cuda-12.8/bin/nvcc"
  [ -x "$NVCC_BIN" ] || NVCC_BIN="$(command -v nvcc)"
  echo "[llamacpp_3090] building llama-server with $NVCC_BIN (sm_86)..."
  echo '[bench] {"step": 10, "stage": "build_llamacpp"}'
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1" \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON
  cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"
fi

if [ ! -s "$MODEL_GGUF" ] || [ ! -s "$DRAFT_GGUF" ]; then
  echo "[llamacpp_3090] downloading Muse-Glimmer-1.5-30B-GGUF (Q4_K + DFlash-2, skipping mmproj)..."
  echo '[bench] {"step": 15, "stage": "download_gguf"}'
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

# Capture tokenizer path (bundled with muse-inference if installed, else HF fallback via llama.cpp).
TOK_DIR=""
if [ -x "$MUSE_VENV/bin/python" ]; then
  TOK_DIR=$("$MUSE_VENV/bin/python" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))" 2>/dev/null || true)
fi

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[llamacpp_3090] stopping llama-server (pid=$SERVER_PID)..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

start_server() {
  local log_file="$1"
  shift
  stop_server
  echo "[llamacpp_3090] starting: $LLAMA_BIN --host 127.0.0.1 --port $PORT $*"
  "$LLAMA_BIN" --host 127.0.0.1 --port "$PORT" "$@" > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 150); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[llamacpp_3090] ERROR: llama-server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2); assert r.status == 200" >/dev/null 2>&1; then
      echo "[llamacpp_3090] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[llamacpp_3090] ERROR: llama-server did not become ready; tail of $log_file:" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

BASE_FLAGS=(-m "$MODEL_GGUF" -ngl 999 -fa on -np 1 --alias glimmer_1_5)
DFLASH_FLAGS=(--model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999)

# ==============================================================================
# Stage 1: DFlash-2 ON with FP16 KV (try 65536, fallback to 49152/32768 if tight)
# ==============================================================================
CTX_SIZE=65536
if ! start_server "$RUN_DIR/serve_dflash_on_f16.log" "${BASE_FLAGS[@]}" "${DFLASH_FLAGS[@]}" -c "$CTX_SIZE"; then
  echo "[llamacpp_3090] WARNING: -c 65536 FP16 KV failed to start; trying -c 49152..."
  CTX_SIZE=49152
  if ! start_server "$RUN_DIR/serve_dflash_on_f16.log" "${BASE_FLAGS[@]}" "${DFLASH_FLAGS[@]}" -c "$CTX_SIZE"; then
    echo "[llamacpp_3090] WARNING: -c 49152 FP16 KV failed to start; trying -c 32768..."
    CTX_SIZE=32768
    start_server "$RUN_DIR/serve_dflash_on_f16.log" "${BASE_FLAGS[@]}" "${DFLASH_FLAGS[@]}" -c "$CTX_SIZE"
  fi
fi
echo "F16_CTX_SIZE=$CTX_SIZE" > "$RUN_DIR/ctx_config.txt"

if [ ! -f "$RUN_DIR/bench_dflash_on_greedy.json" ]; then
  echo "[llamacpp_3090] Stage 1a: DFlash-2 ON FP16-KV greedy..."
  echo '[bench] {"step": 25, "stage": "dflash_on_f16_greedy"}'
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
    --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
    --reps 3 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-dflash-on-f16-greedy" \
    --out "$RUN_DIR/bench_dflash_on_greedy.json"
  if [ "$CTX_SIZE" -ge 49152 ]; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-dflash-on-f16-greedy-32k" \
      --out "$RUN_DIR/bench_dflash_on_greedy_32k.json"
  fi
fi

if [ ! -f "$RUN_DIR/bench_dflash_on_temp07.json" ]; then
  echo "[llamacpp_3090] Stage 1b: DFlash-2 ON FP16-KV temp=0.7..."
  echo '[bench] {"step": 35, "stage": "dflash_on_f16_temp07"}'
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
    --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
    --tag "${TAG}-dflash-on-f16-temp07" \
    --out "$RUN_DIR/bench_dflash_on_temp07.json"
  LONG_CASES="long_ctx_16k"
  [ "$CTX_SIZE" -ge 49152 ] && LONG_CASES="long_ctx_16k,long_ctx_32k"
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
    --cases "$LONG_CASES" \
    --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
    --tag "${TAG}-dflash-on-f16-temp07-long" \
    --out "$RUN_DIR/bench_dflash_on_temp07_long.json"
fi

# Stage 4 (evals) while FP16 server is already warm!
if [ -x "$LMEVAL_BIN" ] && [ -n "$TOK_DIR" ]; then
  if [ ! -d "$RUN_DIR/eval/gsm8k" ]; then
    echo "[llamacpp_3090] Stage 4a: lm-eval gsm8k (--limit 50, max_gen_toks=2048)..."
    echo '[bench] {"step": 50, "stage": "eval_gsm8k"}'
    mkdir -p "$RUN_DIR/eval/gsm8k"
    timeout 720 "$LMEVAL_BIN" \
      --model local-chat-completions \
      --tasks gsm8k \
      --limit 50 \
      --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
      --apply_chat_template \
      --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
      --output_path "$RUN_DIR/eval/gsm8k" \
      > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
      || echo "[llamacpp_3090] WARNING: lm-eval gsm8k failed (see eval/gsm8k.log)"
  fi
  if [ ! -d "$RUN_DIR/eval/ruler" ]; then
    echo "[llamacpp_3090] Stage 4b: lm-eval ruler (4k,16k --limit 5)..."
    echo '[bench] {"step": 60, "stage": "eval_ruler"}'
    mkdir -p "$RUN_DIR/eval/ruler"
    timeout 720 "$LMEVAL_BIN" \
      --model local-chat-completions \
      --tasks ruler \
      --limit 5 \
      --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
      --apply_chat_template \
      --metadata '{"max_seq_lengths":[4096,16384]}' \
      --gen_kwargs "max_gen_toks=256,temperature=0.0" \
      --output_path "$RUN_DIR/eval/ruler" \
      > "$RUN_DIR/eval/ruler.log" 2>&1 \
      || echo "[llamacpp_3090] WARNING: lm-eval ruler failed (see eval/ruler.log)"
  fi
fi

stop_server

# ==============================================================================
# Stage 1c: DFlash-2 ON with uniform Q4_1 KV (-ctk q4_1 -ctv q4_1 -c 65536)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_dflash_on_q4_1.json" ]; then
  if start_server "$RUN_DIR/serve_dflash_on_q4_1.log" "${BASE_FLAGS[@]}" "${DFLASH_FLAGS[@]}" -ctk q4_1 -ctv q4_1 -c 65536; then
    echo "[llamacpp_3090] Stage 1c: DFlash-2 ON Q4_1-KV greedy..."
    echo '[bench] {"step": 70, "stage": "dflash_on_q4_1_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "short_cold,med_code,long_ctx_16k,long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-dflash-on-q4_1-greedy" \
      --out "$RUN_DIR/bench_dflash_on_q4_1.json"
    stop_server
  else
    echo "[llamacpp_3090] WARNING: Q4_1 KV failed to start (see serve_dflash_on_q4_1.log)"
  fi
fi

# ==============================================================================
# Stage 2: DFlash-2 OFF (baseline decode roofline on llama.cpp)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_dflash_off_greedy.json" ]; then
  start_server "$RUN_DIR/serve_dflash_off.log" "${BASE_FLAGS[@]}" -c "$CTX_SIZE"
  echo "[llamacpp_3090] Stage 2: DFlash-2 OFF greedy..."
  echo '[bench] {"step": 80, "stage": "dflash_off_greedy"}'
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
    --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
    --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-dflash-off-greedy" \
    --out "$RUN_DIR/bench_dflash_off_greedy.json"
  stop_server
fi

# ==============================================================================
# Stage 3: Isolated startup-free nsys profile (DFlash-2 ON, decode 512 + prefill16k)
# ==============================================================================
DEC_BASE="$RUN_DIR/profiles/llamacpp_dflash_on_decode"
PRE_BASE="$RUN_DIR/profiles/llamacpp_dflash_on_prefill16k"
if [ ! -f "${DEC_BASE}_cuda_gpu_kern_sum.csv" ] && NSYS_BIN=$(find_nsys); then
  echo "[llamacpp_3090] Stage 3: nsys isolated profile..."
  echo '[bench] {"step": 100, "stage": "nsys_llamacpp"}'
  SESSION="llamacpp_dflash_$$"
  "$NSYS_BIN" launch \
    --session-new="$SESSION" \
    --trace=cuda,nvtx,osrt \
    --trace-fork-before-exec=true \
    --cuda-graph-trace=node \
    "$LLAMA_BIN" --host 127.0.0.1 --port "$PORT" "${BASE_FLAGS[@]}" "${DFLASH_FLAGS[@]}" -c "$CTX_SIZE" \
    > "$RUN_DIR/profiles/llamacpp_nsys_serve.log" 2>&1 &
  NSYS_PID=$!
  READY=0
  for i in $(seq 1 120); do
    kill -0 "$NSYS_PID" 2>/dev/null || break
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 2
  done
  if [ "$READY" -eq 1 ]; then
    python scripts/bench_muse.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 64 \
      --tag "nsys-warmup-llama" --out "$RUN_DIR/profiles/warmup_med.json" || true
    timeout 60 "$NSYS_BIN" start --session="$SESSION" --sample=none --cpuctxsw=none -o "$DEC_BASE" --force-overwrite=true
    python scripts/bench_muse.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 512 \
      --tag "nsys-llama-decode" --out "$RUN_DIR/profiles/decode_bench.json" || true
    timeout 180 "$NSYS_BIN" stop --session="$SESSION" || true

    timeout 60 "$NSYS_BIN" start --session="$SESSION" --sample=none --cpuctxsw=none -o "$PRE_BASE" --force-overwrite=true
    python scripts/bench_muse.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "long_ctx_16k" --reps 1 --warmup 0 --max-tokens-override 8 \
      --tag "nsys-llama-prefill16k" --out "$RUN_DIR/profiles/prefill16k_bench.json" || true
    timeout 180 "$NSYS_BIN" stop --session="$SESSION" || true
  fi
  timeout 30 "$NSYS_BIN" shutdown --session="$SESSION" >/dev/null 2>&1 || true
  kill -TERM "$NSYS_PID" 2>/dev/null || true
  wait "$NSYS_PID" 2>/dev/null || true

  for BASE in "$DEC_BASE" "$PRE_BASE"; do
    REP="${BASE}.nsys-rep"
    if [ -f "$REP" ]; then
      for rpt in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
        timeout 180 "$NSYS_BIN" stats --report "$rpt" --format csv "$REP" \
          > "${BASE}_${rpt}.csv" 2>"${BASE}_${rpt}.err" || true
        [ -s "${BASE}_${rpt}.err" ] || rm -f "${BASE}_${rpt}.err"
      done
    fi
  done
fi

# ==============================================================================
# Stage 5: Quick non-fatal SGLang sm_86 FP4 probe (max 4 min)
# ==============================================================================
if [ ! -f "$RUN_DIR/sglang_sm86_probe.log" ]; then
  echo "[llamacpp_3090] Stage 5: quick SGLang sm_86 NVFP4 probe (non-fatal)..."
  echo '[bench] {"step": 120, "stage": "sglang_sm86_probe"}'
  {
    echo "=== SGLANG SM_86 PROBE $(date -u +%FT%TZ) ==="
    if [ ! -x /opt/venvs/sglang/bin/python ]; then
      uv venv --python ">=3.11" /opt/venvs/sglang
      timeout 180 uv pip install --python /opt/venvs/sglang/bin/python sglang || echo "pip install sglang failed"
    fi
    timeout 60 /opt/venvs/sglang/bin/python - <<'PY' || true
import torch
print("torch:", torch.__version__, "cuda_cap:", torch.cuda.get_device_capability())
try:
    import sglang
    print("sglang:", getattr(sglang, "__version__", "unknown"))
    from sglang.srt.layers.quantization import modelopt_quant
    print("modelopt_quant imported OK")
    if hasattr(modelopt_quant, "ModelOptFp4Config"):
        print("ModelOptFp4Config found")
except Exception as e:
    print("SGLang import/check error:", repr(e))
try:
    import flashinfer
    print("flashinfer:", getattr(flashinfer, "__version__", "unknown"))
except Exception as e:
    print("flashinfer check:", repr(e))
PY
  } > "$RUN_DIR/sglang_sm86_probe.log" 2>&1 || true
fi

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" CTX_SIZE="$CTX_SIZE" python - <<'PY'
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
    "engine": "llama.cpp",
    "f16_ctx_size": int(os.environ.get("CTX_SIZE", "0")),
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "dflash_on_greedy": maybe_load("bench_dflash_on_greedy.json"),
    "dflash_on_greedy_32k": maybe_load("bench_dflash_on_greedy_32k.json"),
    "dflash_on_temp07": maybe_load("bench_dflash_on_temp07.json"),
    "dflash_on_temp07_long": maybe_load("bench_dflash_on_temp07_long.json"),
    "dflash_on_q4_1": maybe_load("bench_dflash_on_q4_1.json"),
    "dflash_off_greedy": maybe_load("bench_dflash_off_greedy.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[llamacpp_3090] wrote", os.path.join(run_dir, "bench.json"))
PY

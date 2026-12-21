#!/usr/bin/env bash
# Track A2 (RTX 5090): Back-to-back head-to-head on identical Blackwell host:
#   Part 1: muse-inference (NVFP4 + DFlash-2)
#   Part 2: SGLang (NVFP4 + DFlash-2, bf16 KV and optional nvfp4 KV)
#
# Usage:
#   bash scripts/run_sglang_5090.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx5090-sglang}"
PORT="${SERVE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
SGLANG_VENV="/opt/venvs/sglang"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval/muse" "$RUN_DIR/eval/sglang"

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

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[sglang_5090] stopping server (pid=$SERVER_PID)..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
  # Ensure stray sglang scheduler/detokenizer subprocesses release GPU memory.
  python - <<'PY'
import os, signal, time
me = os.getpid()
def pids():
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit() or int(e) == me:
            continue
        try:
            cmd = open(f"/proc/{e}/cmdline", "rb").read().decode("utf-8", errors="ignore")
        except OSError:
            continue
        if any(k in cmd for k in ("sglang.launch_server", "sglang::scheduler", "sglang::detokenizer", "serve_muse.py", "muse_glimmer_batching_worker")):
            out.append(int(e))
    return out
for sig in (signal.SIGTERM, signal.SIGKILL):
    ps = pids()
    if not ps:
        break
    for p in ps:
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass
    t0 = time.time() + (10 if sig == signal.SIGTERM else 3)
    while time.time() < t0 and pids():
        time.sleep(0.5)
PY
}
trap stop_server EXIT INT TERM

wait_ready() {
  local log_file="$1"
  local max_iters="${2:-240}"
  for i in $(seq 1 "$max_iters"); do
    if [ -n "$SERVER_PID" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[sglang_5090] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 80 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2); assert r.status == 200" >/dev/null 2>&1; then
      echo "[sglang_5090] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[sglang_5090] ERROR: server did not become ready; tail of $log_file:" >&2
  tail -n 80 "$log_file" >&2 || true
  return 1
}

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

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
echo "[sglang_5090] tokenizer dir: $TOK_DIR"

# ==============================================================================
# Part 1: muse-inference (NVFP4 + DFlash-2 on RTX 5090)
# ==============================================================================
NEED_MUSE_PART1=0
if [ "${SKIP_MUSE_PART1:-0}" != "1" ]; then
  for p in \
    "$RUN_DIR/muse_dflash_on_greedy.json" \
    "$RUN_DIR/muse_dflash_on_temp07.json" \
    "$RUN_DIR/muse_dflash_off_greedy.json" \
    "$RUN_DIR/profiles/muse_dflash_on_decode_cuda_gpu_kern_sum.csv"; do
    [ -f "$p" ] || NEED_MUSE_PART1=1
  done
  [ -d "$RUN_DIR/eval/muse/gsm8k" ] || NEED_MUSE_PART1=1
fi

if [ "$NEED_MUSE_PART1" -eq 1 ]; then
  echo '[bench] {"step": 5, "stage": "muse_pull"}'
  "$MUSE_BIN" pull glimmer_1_5
  "$MUSE_BIN" pull --list > "$RUN_DIR/muse_model_cache.txt" 2>&1 || true
else
  echo "[sglang_5090] Part 1 (muse-inference NVFP4) already complete in $RUN_DIR; skipping pull & Part 1."
fi

MUSE_COMMON=(--context 65536 --concurrency 2 --prefix-cache-entries 2)
MUSE_COLD=(--context 65536 --concurrency 1 --prefix-cache-entries 0)

if [ "${SKIP_MUSE_PART1:-0}" != "1" ] && { [ ! -f "$RUN_DIR/muse_dflash_on_greedy.json" ] || [ ! -f "$RUN_DIR/muse_dflash_on_temp07.json" ]; }; then
  stop_server
  "$MUSE_PY" scripts/serve_muse.py --port "$PORT" "${MUSE_COMMON[@]}" > "$RUN_DIR/muse_serve_on.log" 2>&1 &
  SERVER_PID=$!
  wait_ready "$RUN_DIR/muse_serve_on.log" 180

  if [ ! -f "$RUN_DIR/muse_dflash_on_greedy.json" ]; then
    echo '[bench] {"step": 15, "stage": "muse_dflash_on_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
      --tag "${TAG}-muse-dflash-on-greedy" \
      --out "$RUN_DIR/muse_dflash_on_greedy.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --cases "long_ctx_32k" --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-muse-dflash-on-greedy-32k" \
      --out "$RUN_DIR/muse_dflash_on_greedy_32k.json"
  fi

  if [ ! -f "$RUN_DIR/muse_dflash_on_temp07.json" ]; then
    echo '[bench] {"step": 25, "stage": "muse_dflash_on_temp07"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-muse-dflash-on-temp07" \
      --out "$RUN_DIR/muse_dflash_on_temp07.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" \
      --cases "long_ctx_16k,long_ctx_32k" --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-muse-dflash-on-temp07-long" \
      --out "$RUN_DIR/muse_dflash_on_temp07_long.json"
  fi

  if [ -x "$LMEVAL_BIN" ] && [ ! -d "$RUN_DIR/eval/muse/gsm8k" ]; then
    echo '[bench] {"step": 35, "stage": "muse_eval_gsm8k"}'
    mkdir -p "$RUN_DIR/eval/muse/gsm8k"
    timeout 600 "$LMEVAL_BIN" \
      --model local-chat-completions --tasks gsm8k --limit 50 \
      --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
      --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
      --output_path "$RUN_DIR/eval/muse/gsm8k" \
      > "$RUN_DIR/eval/muse/gsm8k.log" 2>&1 \
      || echo "[sglang_5090] WARNING: muse gsm8k failed"
  fi

  stop_server
fi

if [ "${SKIP_MUSE_PART1:-0}" != "1" ] && [ ! -f "$RUN_DIR/muse_dflash_off_greedy.json" ]; then
  "$MUSE_PY" scripts/serve_muse.py --port "$PORT" "${MUSE_COLD[@]}" --no-dflash > "$RUN_DIR/muse_serve_off.log" 2>&1 &
  SERVER_PID=$!
  wait_ready "$RUN_DIR/muse_serve_off.log" 180
  echo '[bench] {"step": 45, "stage": "muse_dflash_off_greedy"}'
  "$EVAL_VENV/bin/python" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
    --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${TAG}-muse-dflash-off-greedy" \
    --out "$RUN_DIR/muse_dflash_off_greedy.json"
  stop_server
fi

if [ "${SKIP_MUSE_PART1:-0}" != "1" ]; then
  echo '[bench] {"step": 55, "stage": "nsys_muse_dflash_on"}'
  bash scripts/profile_nsys.sh "$RUN_DIR/profiles" muse_dflash_on 512 "${MUSE_COMMON[@]}" \
    || echo "[sglang_5090] WARNING: nsys muse_dflash_on failed"
fi

# ==============================================================================
# Part 2: Install SGLang (must include PR #59492 merged 2026-12-19) in /opt/venvs/sglang
# ==============================================================================
if [ ! -x "$SGLANG_VENV/bin/python" ]; then
  echo "[sglang_5090] creating $SGLANG_VENV and installing sglang..."
  echo '[bench] {"step": 65, "stage": "install_sglang"}'
  uv venv --python ">=3.11" "$SGLANG_VENV"
  # PR #59492 merged 2026-12-19 (after v1.0.0); try PyPI first, verify muse_glimmer support, else install git main.
  uv pip install --python "$SGLANG_VENV/bin/python" sglang || true
fi

HAS_MUSE_GLIMMER=$("$SGLANG_VENV/bin/python" - <<'PY'
import inspect, pathlib
try:
    import sglang
    root = pathlib.Path(sglang.__file__).resolve().parent
    hits = [str(p) for p in root.rglob("*.py") if "use_ij_pos_encoding" in p.read_text(errors="ignore")]
    print("YES" if hits else "NO")
except Exception:
    print("NO")
PY
)
echo "[sglang_5090] sglang has use_ij_pos_encoding (PR #59492): $HAS_MUSE_GLIMMER"

if [ "$HAS_MUSE_GLIMMER" != "YES" ]; then
  if ! command -v git >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends git
  fi
  echo "[sglang_5090] installing sglang from git main (PR #59492) with SGLANG_BUILD_RUST_EXTS=none..."
  SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$SGLANG_VENV/bin/python" --no-deps --force-reinstall \
    "git+https://github.com/sgl-project/sglang.git@main#subdirectory=python" \
    || SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$SGLANG_VENV/bin/python" \
      "git+https://github.com/sgl-project/sglang.git@main#subdirectory=python"
  echo "[sglang_5090] upgrading flashinfer-python>=0.7.8 & flashinfer-cubin..."
  uv pip install --python "$SGLANG_VENV/bin/python" --upgrade "flashinfer-python>=0.7.8" || true
  uv pip install --python "$SGLANG_VENV/bin/python" --upgrade flashinfer-cubin || true
fi

"$SGLANG_VENV/bin/python" -c "import sglang, torch; print('sglang:', getattr(sglang,'__version__','?'), 'torch:', torch.__version__, 'cap:', torch.cuda.get_device_capability())" > "$RUN_DIR/sglang_version.txt" 2>&1 || true
cat "$RUN_DIR/sglang_version.txt"

export SGLANG_ENABLE_JIT_DEEPGEMM=0
# Also check for `cuda-nvcc-13-*` so SGLang deep_gemm always has a valid CUDA_HOME even if JIT enabled.
export CUDA_HOME="${CUDA_HOME:-}"
export SGLANG_ENABLE_JIT_DEEPGEMM=0
if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  CUDA_HOME=""
  for cand in /usr/local/cuda /usr/local/cuda-13.2 /usr/local/cuda-13.0 /usr/local/cuda-12.8; do
    if [ -x "$cand/bin/nvcc" ]; then
      export CUDA_HOME="$cand"
      break
    fi
  done
  if [ -z "${CUDA_HOME:-}" ] && command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq || true
    NVCC_PKG=$(apt-cache search '^cuda-nvcc-13-' 2>/dev/null | sort -V | tail -n1 | awk '{print $1}' || true)
    if [ -n "${NVCC_PKG:-}" ]; then
      CUDART_PKG="${NVCC_PKG/cuda-nvcc-/cuda-cudart-dev-}"
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$NVCC_PKG" "$CUDART_PKG" \
        || DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$NVCC_PKG" || true
      export CUDA_HOME="$(ls -d /usr/local/cuda-13.* 2>/dev/null | sort -V | tail -n1 || true)"
    fi
  fi
fi
[ -n "${CUDA_HOME:-}" ] && export PATH="$CUDA_HOME/bin:$PATH"
echo "[sglang_5090] CUDA_HOME=${CUDA_HOME:-UNSET} SGLANG_ENABLE_JIT_DEEPGEMM=$SGLANG_ENABLE_JIT_DEEPGEMM"

SGL_MODEL="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
SGL_DRAFT="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
SGL_BASE=(
  -m sglang.launch_server
  --model-path "$SGL_MODEL"
  --served-model-name glimmer_1_5
  --host 127.0.0.1 --port "$PORT"
  --context-length 65536
  --mem-fraction-static 0.85
)
SGL_DFLASH=(
  --speculative-algorithm DFLASH
  --speculative-draft-model-path "$SGL_DRAFT"
  --speculative-draft-model-quantization modelopt_fp4
  --speculative-draft-kv-cache-dtype bf16
  --speculative-num-draft-tokens 16
)

# Pre-warm HF cache cleanly so server startup timeout is purely model load + JIT.
echo '[bench] {"step": 75, "stage": "download_nvfp4"}'
"$EVAL_VENV/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["meta-models/Muse-Glimmer-1.5-30B-NVFP4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"]:
    p = snapshot_download(repo_id=repo)
    print("cached:", repo, "->", p)
PY

# Part 2a: SGLang DFlash-2 ON, BF16 KV
if [ ! -f "$RUN_DIR/sglang_bf16_dflash_on_greedy.json" ]; then
  stop_server
  "$SGLANG_VENV/bin/python" "${SGL_BASE[@]}" "${SGL_DFLASH[@]}" --kv-cache-dtype bf16 \
    > "$RUN_DIR/sglang_serve_bf16_on.log" 2>&1 &
  SERVER_PID=$!
  if wait_ready "$RUN_DIR/sglang_serve_bf16_on.log" 300; then
    echo '[bench] {"step": 85, "stage": "sglang_bf16_on_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k,agent_multiturn" \
      --reps 3 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-sglang-bf16-dflash-on-greedy" \
      --out "$RUN_DIR/sglang_bf16_dflash_on_greedy.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "long_ctx_32k" --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-sglang-bf16-dflash-on-greedy-32k" \
      --out "$RUN_DIR/sglang_bf16_dflash_on_greedy_32k.json"

    echo '[bench] {"step": 95, "stage": "sglang_bf16_on_temp07"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-sglang-bf16-dflash-on-temp07" \
      --out "$RUN_DIR/sglang_bf16_dflash_on_temp07.json"
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "long_ctx_16k,long_ctx_32k" --reps 2 --warmup 0 --temperature 0.7 --top-p 0.95 --seed 42 \
      --tag "${TAG}-sglang-bf16-dflash-on-temp07-long" \
      --out "$RUN_DIR/sglang_bf16_dflash_on_temp07_long.json"

    if [ -x "$LMEVAL_BIN" ]; then
      if [ ! -d "$RUN_DIR/eval/sglang/gsm8k" ]; then
        echo '[bench] {"step": 105, "stage": "sglang_eval_gsm8k"}'
        mkdir -p "$RUN_DIR/eval/sglang/gsm8k"
        timeout 600 "$LMEVAL_BIN" \
          --model local-chat-completions --tasks gsm8k --limit 50 \
          --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
          --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
          --output_path "$RUN_DIR/eval/sglang/gsm8k" \
          > "$RUN_DIR/eval/sglang/gsm8k.log" 2>&1 \
          || echo "[sglang_5090] WARNING: sglang gsm8k failed"
      fi
      if [ ! -d "$RUN_DIR/eval/sglang/ruler" ]; then
        echo '[bench] {"step": 110, "stage": "sglang_eval_ruler"}'
        mkdir -p "$RUN_DIR/eval/sglang/ruler"
        timeout 600 "$LMEVAL_BIN" \
          --model local-chat-completions --tasks ruler --limit 5 \
          --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,max_length=20480,num_concurrent=1,max_retries=2" \
          --apply_chat_template --metadata '{"max_seq_lengths":[4096,16384]}' \
          --gen_kwargs "max_gen_toks=256,temperature=0.0" \
          --output_path "$RUN_DIR/eval/sglang/ruler" \
          > "$RUN_DIR/eval/sglang/ruler.log" 2>&1 \
          || echo "[sglang_5090] WARNING: sglang ruler failed"
      fi
    fi
    stop_server
  else
    echo "[sglang_5090] WARNING: SGLang bf16 DFlash failed to start (see sglang_serve_bf16_on.log)"
    stop_server
  fi
fi

# Part 2b: SGLang DFlash-2 ON, NVFP4 KV (optional, depends on flashinfer-cubin)
if [ ! -f "$RUN_DIR/sglang_nvfp4_dflash_on_greedy.json" ]; then
  stop_server
  "$SGLANG_VENV/bin/python" "${SGL_BASE[@]}" "${SGL_DFLASH[@]}" --kv-cache-dtype nvfp4 \
    > "$RUN_DIR/sglang_serve_nvfp4_on.log" 2>&1 &
  SERVER_PID=$!
  if wait_ready "$RUN_DIR/sglang_serve_nvfp4_on.log" 240; then
    echo '[bench] {"step": 120, "stage": "sglang_nvfp4_on_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "short_cold,med_code,long_ctx_16k,long_ctx_32k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-sglang-nvfp4-dflash-on-greedy" \
      --out "$RUN_DIR/sglang_nvfp4_dflash_on_greedy.json"
    stop_server
  else
    echo "[sglang_5090] WARNING: SGLang nvfp4 KV failed to start (see sglang_serve_nvfp4_on.log)"
    stop_server
  fi
fi

# Part 2c: SGLang DFlash-2 OFF
if [ ! -f "$RUN_DIR/sglang_dflash_off_greedy.json" ]; then
  stop_server
  "$SGLANG_VENV/bin/python" "${SGL_BASE[@]}" --kv-cache-dtype bf16 \
    > "$RUN_DIR/sglang_serve_off.log" 2>&1 &
  SERVER_PID=$!
  if wait_ready "$RUN_DIR/sglang_serve_off.log" 240; then
    echo '[bench] {"step": 130, "stage": "sglang_dflash_off_greedy"}'
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --source real \
      --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
      --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-sglang-dflash-off-greedy" \
      --out "$RUN_DIR/sglang_dflash_off_greedy.json"
    stop_server
  else
    echo "[sglang_5090] WARNING: SGLang DFlash OFF failed to start"
    stop_server
  fi
fi

# Part 2d: Isolated nsys profile for SGLang DFlash-2 ON (bf16 KV)
DEC_BASE="$RUN_DIR/profiles/sglang_dflash_on_decode"
PRE_BASE="$RUN_DIR/profiles/sglang_dflash_on_prefill16k"
if [ ! -f "${DEC_BASE}_cuda_gpu_kern_sum.csv" ] && NSYS_BIN=$(find_nsys); then
  echo '[bench] {"step": 140, "stage": "nsys_sglang_dflash_on"}'
  SESSION="sglang_dflash_$$"
  "$NSYS_BIN" launch \
    --session-new="$SESSION" \
    --trace=cuda,nvtx,osrt \
    --trace-fork-before-exec=true \
    --cuda-graph-trace=node \
    "$SGLANG_VENV/bin/python" "${SGL_BASE[@]}" "${SGL_DFLASH[@]}" --kv-cache-dtype bf16 \
    > "$RUN_DIR/profiles/sglang_nsys_serve.log" 2>&1 &
  NSYS_PID=$!
  READY=0
  for i in $(seq 1 240); do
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
      --tag "nsys-warmup-sglang" --out "$RUN_DIR/profiles/sglang_warmup_med.json" || true
    timeout 60 "$NSYS_BIN" start --session="$SESSION" --sample=none --cpuctxsw=none -o "$DEC_BASE" --force-overwrite=true
    python scripts/bench_muse.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 512 \
      --tag "nsys-sglang-decode" --out "$RUN_DIR/profiles/sglang_decode_bench.json" || true
    timeout 180 "$NSYS_BIN" stop --session="$SESSION" || true

    timeout 60 "$NSYS_BIN" start --session="$SESSION" --sample=none --cpuctxsw=none -o "$PRE_BASE" --force-overwrite=true
    python scripts/bench_muse.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --no-session-id \
      --cases "long_ctx_16k" --reps 1 --warmup 0 --max-tokens-override 8 \
      --tag "nsys-sglang-prefill16k" --out "$RUN_DIR/profiles/sglang_prefill16k_bench.json" || true
    timeout 180 "$NSYS_BIN" stop --session="$SESSION" || true
  fi
  timeout 30 "$NSYS_BIN" shutdown --session="$SESSION" >/dev/null 2>&1 || true
  kill -TERM "$NSYS_PID" 2>/dev/null || true
  wait "$NSYS_PID" 2>/dev/null || true
  stop_server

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
    "muse_dflash_on_greedy": maybe_load("muse_dflash_on_greedy.json"),
    "muse_dflash_on_greedy_32k": maybe_load("muse_dflash_on_greedy_32k.json"),
    "muse_dflash_on_temp07": maybe_load("muse_dflash_on_temp07.json"),
    "muse_dflash_on_temp07_long": maybe_load("muse_dflash_on_temp07_long.json"),
    "muse_dflash_off_greedy": maybe_load("muse_dflash_off_greedy.json"),
    "sglang_bf16_dflash_on_greedy": maybe_load("sglang_bf16_dflash_on_greedy.json"),
    "sglang_bf16_dflash_on_greedy_32k": maybe_load("sglang_bf16_dflash_on_greedy_32k.json"),
    "sglang_bf16_dflash_on_temp07": maybe_load("sglang_bf16_dflash_on_temp07.json"),
    "sglang_bf16_dflash_on_temp07_long": maybe_load("sglang_bf16_dflash_on_temp07_long.json"),
    "sglang_nvfp4_dflash_on_greedy": maybe_load("sglang_nvfp4_dflash_on_greedy.json"),
    "sglang_dflash_off_greedy": maybe_load("sglang_dflash_off_greedy.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[sglang_5090] wrote", os.path.join(run_dir, "bench.json"))
PY

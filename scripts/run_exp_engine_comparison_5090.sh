#!/usr/bin/env bash
# Same-host 4-engine comparison on a single RTX 5090 (32 GB, sm_120):
#   1. opt_et   -- Our optimized ExecuTorch CUDA build (installed via public scripts/install.sh)
#   2. stock_et -- Unmodified Meta muse-inference (cuda-nvfp4-text)
#   3. basalt   -- Basalt v0.11.0 (jesdga/Muse-Glimmer-1.5-Basalt NVFP4 + DFlash-2, --kv int8 --spec 16)
#   4. llamacpp -- llama.cpp b13714 (meta-models/Muse-Glimmer-1.5-30B-GGUF Q4_K + DFlash-2, hybrid q4_1/f16 KV)
#
# Every engine runs the exact same 3 workloads sequentially with peak VRAM logging:
#   A. bench_muse.py         --cases short_cold,reasoning_cold,med_code --reps 2 --warmup 1 --temperature 0.0
#   B. bench_coding_agent.py --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600
#   C. bench_256k_agent.py   --tiers 128k,240k (and non-fatal 480k pass!) --max-tokens 256 --reasoning-effort low
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
mkdir -p "$RUN_DIR" /opt/models/basalt /opt/models/llamacpp

# Keep public downloads strictly anonymous (no private tokens).
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
unset CLOUDRUN_B2_KEY_ID CLOUDRUN_B2_APPLICATION_KEY CLOUDRUN_B2_ENDPOINT

export DEBIAN_FRONTEND=noninteractive
if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader || true
  lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
  free -h | head -n 2 || true
  df -h / /opt /tmp || true
  ldd --version | head -n 1 || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

SERVER_PID=""
VRAM_PID=""
stop_server() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -TERM -x muse_glimmer_batching_worker 2>/dev/null || true
  pkill -TERM -x basalt 2>/dev/null || true
  pkill -TERM -x llama-server 2>/dev/null || true
  SERVER_PID=""
  VRAM_PID=""
  sleep 3
}
trap stop_server EXIT INT TERM

start_vram_logger() {
  local csv="$1"
  (
    echo "ts,mem_used_mib,mem_free_mib"
    while true; do
      nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null || echo ",,"
      sleep 1
    done
  ) > "$csv" 2>/dev/null &
  VRAM_PID=$!
}

wait_ready_and_model() {
  local name="$1" log_file="$2" max_wait="${3:-300}"
  for i in $(seq 1 "$max_wait"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[cmp] ERROR: $name exited early during startup!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      local mid
      mid=$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=5) as r:
        d = json.loads(r.read().decode())
    items = d.get("data") or []
    print(items[0]["id"] if items else "")
except Exception:
    print("")
PY
)
      if [ -n "$mid" ]; then
        # Check /health if present and wait until not loading (Basalt returns {"loaded": ...} or 503 while loading)
        local hcode
        hcode=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || echo "000")
        if [ "$hcode" = "200" ] || [ "$hcode" = "404" ]; then
          echo "[cmp] $name ready in ${i}s (model_id=$mid)" >&2
          echo "$mid"
          return 0
        fi
      fi
    fi
    sleep 1
  done
  echo "[cmp] ERROR: $name timed out waiting for readiness" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

warmup_model() {
  local model_id="$1"
  python3 - "$PORT" "$model_id" <<'PY'
import json, sys, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
body = json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0.0}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    r.read()
PY
}

run_suite() {
  local eng="$1" model_id="$2" no_sess="$3" do_480k="$4"
  local out_dir="$RUN_DIR/$eng"
  local py_bin="$HOME/.cache/glimmer-opt/venv/bin/python"
  local tok_dir
  tok_dir=$("$py_bin" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
  mkdir -p "$out_dir"
  local sess_flag=()
  local agent256_sess_flag=()
  if [ "$no_sess" = "1" ]; then
    sess_flag=(--no-session-id)
  else
    agent256_sess_flag=(--use-sessions)
  fi

  warmup_model "$model_id" || echo "[cmp] WARNING: $eng warmup failed"

  if [ "$do_480k" = "0" ]; then
    echo "[cmp] [$eng] Workload A: bench_muse..."
    "$py_bin" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" \
      "${sess_flag[@]}" \
      --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${eng}_bench" --out "$out_dir/bench_muse.json" \
      || echo "[cmp] WARNING: $eng bench_muse failed"

    echo "[cmp] [$eng] Workload B: bench_coding_agent 32K..."
    "$py_bin" scripts/bench_coding_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" \
      "${sess_flag[@]}" \
      --tag "${eng}_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
      --out "$out_dir/agent_32k.json" \
      || echo "[cmp] WARNING: $eng agent_32k failed"

    echo "[cmp] [$eng] Workload C: bench_256k_agent 128k,240k..."
    "$py_bin" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" \
      "${agent256_sess_flag[@]}" \
      --tiers "128k,240k" --tokenizer "$tok_dir" \
      --max-tokens 256 --reasoning-effort low --timeout 1200 \
      --out "$out_dir/longctx_256k.json" \
      || echo "[cmp] WARNING: $eng longctx_256k failed"
  else
    echo "[cmp] [$eng] Workload D: bench_256k_agent 480k (optional)..."
    "$py_bin" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" \
      "${agent256_sess_flag[@]}" \
      --tiers "480k" --tokenizer "$tok_dir" \
      --max-tokens 256 --reasoning-effort low --timeout 1500 \
      --out "$out_dir/longctx_480k.json" \
      || echo "[cmp] NOTE: $eng longctx_480k failed/OOM (non-fatal)"
  fi
}

# ==============================================================================
# Engine 1: Optimized ExecuTorch CUDA (public install.sh: HF sm120 + Release c16)
# ==============================================================================
echo '[bench] {"step": 5, "stage": "engine1_opt_et_install"}'
if [ ! -f "$HOME/.cache/glimmer-opt/models/sm120/model.pte" ]; then
  bash scripts/install.sh --arch sm120 > "$RUN_DIR/opt_et_install.log" 2>&1
fi
OPT_PY="$HOME/.cache/glimmer-opt/venv/bin/python"

echo '[bench] {"step": 15, "stage": "engine1_opt_et_256k"}'
stop_server
start_vram_logger "$RUN_DIR/vram_opt_et_256k.csv"
bash scripts/serve_local_24gb.sh --port "$PORT" --context 262144 > "$RUN_DIR/serve_opt_et_256k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "opt_et_256k" "$RUN_DIR/serve_opt_et_256k.log" 240); then
  run_suite "opt_et" "$MID" 0 0
fi
stop_server

echo '[bench] {"step": 25, "stage": "engine1_opt_et_480k"}'
start_vram_logger "$RUN_DIR/vram_opt_et_480k.csv"
bash scripts/serve_local_24gb.sh --port "$PORT" --context 524288 > "$RUN_DIR/serve_opt_et_480k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "opt_et_480k" "$RUN_DIR/serve_opt_et_480k.log" 240); then
  run_suite "opt_et" "$MID" 0 1
fi
stop_server

# ==============================================================================
# Engine 2: Stock Meta muse-inference (unmodified worker + cuda-nvfp4-text)
# ==============================================================================
echo '[bench] {"step": 32, "stage": "engine2_stock_et_install"}'
STOCK_VENV="/opt/venvs/stock-muse"
if [ ! -x "$STOCK_VENV/bin/muse-inference" ]; then
  uv venv --python ">=3.11" "$STOCK_VENV"
  uv pip install --python "$STOCK_VENV/bin/python" muse-inference
fi
STOCK_VER=$("$STOCK_VENV/bin/python" -c "import importlib.metadata; print(importlib.metadata.version('muse-inference'))")
echo "$STOCK_VER" > "$RUN_DIR/stock_et_version.txt"
STOCK_MUSE_CACHE="/opt/models/stock-muse"
mkdir -p "$STOCK_MUSE_CACHE"
if ! "$STOCK_VENV/bin/muse-inference" pull glimmer_1_5 > "$RUN_DIR/stock_et_pull.log" 2>&1; then
  echo "[cmp] WARNING: stock muse-inference pull failed; tail:"
  tail -n 30 "$RUN_DIR/stock_et_pull.log" || true
fi

echo '[bench] {"step": 40, "stage": "engine2_stock_et_256k"}'
stop_server
STOCK_NATIVE_DIR=$("$STOCK_VENV/bin/python" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')).parent)")
STOCK_CUDART_DIR=$(find "$STOCK_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
STOCK_LD="$STOCK_NATIVE_DIR${STOCK_CUDART_DIR:+:$STOCK_CUDART_DIR}:/usr/local/cuda-13.2/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
start_vram_logger "$RUN_DIR/vram_stock_et_256k.csv"
LD_LIBRARY_PATH="$STOCK_LD" "$STOCK_VENV/bin/python" scripts/serve_muse.py --port "$PORT" --dflash --context 262144 --concurrency 1 --prefix-cache-entries 0 \
  > "$RUN_DIR/serve_stock_et_256k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "stock_et_256k" "$RUN_DIR/serve_stock_et_256k.log" 240); then
  run_suite "stock_et" "$MID" 0 0
fi
stop_server

echo '[bench] {"step": 48, "stage": "engine2_stock_et_480k"}'
start_vram_logger "$RUN_DIR/vram_stock_et_480k.csv"
LD_LIBRARY_PATH="$STOCK_LD" "$STOCK_VENV/bin/python" scripts/serve_muse.py --port "$PORT" --dflash --context 524288 --concurrency 1 --prefix-cache-entries 0 \
  > "$RUN_DIR/serve_stock_et_480k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "stock_et_480k" "$RUN_DIR/serve_stock_et_480k.log" 240); then
  run_suite "stock_et" "$MID" 0 1
fi
stop_server

# Free stock model cache to leave plenty of disk for Basalt & llama.cpp
rm -rf "$HOME/.cache/muse" /root/.cache/huggingface/hub/models--meta-models* 2>/dev/null || true

# ==============================================================================
# Engine 3: Basalt v0.11.0 (jesdga/Muse-Glimmer-1.5-Basalt NVFP4 + DFlash-2)
# ==============================================================================
echo '[bench] {"step": 55, "stage": "engine3_basalt_install"}'
if [ ! -x /opt/basalt/bin/basalt ]; then
  mkdir -p /opt/basalt
  curl -fL --retry 3 -o /tmp/basalt.tar.gz \
    "https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-linux-x64.tar.gz"
  tar -C /opt/basalt --strip-components=1 -xzf /tmp/basalt.tar.gz
  rm -f /tmp/basalt.tar.gz
  (cd /opt/basalt && uv sync) > "$RUN_DIR/basalt_uv_sync.log" 2>&1 || true
fi
# Ensure CUDA 13 cuBLAS runtime (libcublasLt.so.13) is available for Basalt
if ! find /opt/basalt /usr/local "$HOME/.cache" -name "libcublasLt.so.13*" 2>/dev/null | grep -q .; then
  uv pip install --python "$OPT_PY" nvidia-cublas-cu13 >/dev/null 2>&1 \
    || (
      UBU_VER=$(. /etc/os-release && echo "${VERSION_ID:-24.04}" | tr -d '.')
      python3 -c "import urllib.request; urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBU_VER}/x86_64/cuda-keyring_1.1-1_all.deb', '/tmp/cuda-keyring.deb')" \
        && dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 && rm -f /tmp/cuda-keyring.deb
      apt-get update -qq && apt-get install -y -qq --no-install-recommends libcublas-13-2
    ) || true
fi
BASALT_CUDA_DIRS=$(find /opt/venvs "$HOME/.cache/glimmer-opt/venv" /usr/local/cuda* -name "libcublasLt.so.13*" -printf "%h:" 2>/dev/null | sed 's/:$//' || true)
[ -n "${BASALT_CUDA_DIRS:-}" ] && echo "[cmp] Basalt cuBLAS 13 dirs: $BASALT_CUDA_DIRS"
LD_LIBRARY_PATH="${BASALT_CUDA_DIRS:+$BASALT_CUDA_DIRS:}${LD_LIBRARY_PATH:-}" /opt/basalt/bin/basalt --version > "$RUN_DIR/basalt_version.txt" 2>&1 || true
LD_LIBRARY_PATH="${BASALT_CUDA_DIRS:+$BASALT_CUDA_DIRS:}${LD_LIBRARY_PATH:-}" /opt/basalt/bin/basalt doctor > "$RUN_DIR/basalt_doctor.txt" 2>&1 || true
cat "$RUN_DIR/basalt_version.txt" "$RUN_DIR/basalt_doctor.txt" || true

BASALT_MODEL="/opt/models/basalt/Muse-Glimmer-1.5-30B-NVFP4.basalt"
if [ ! -f "$BASALT_MODEL" ]; then
  "$OPT_PY" - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id="jesdga/Muse-Glimmer-1.5-Basalt",
    filename="Muse-Glimmer-1.5-30B-NVFP4.basalt",
    local_dir="/opt/models/basalt",
)
print("Downloaded:", p, flush=True)
PY
fi

echo '[bench] {"step": 65, "stage": "engine3_basalt_256k"}'
stop_server
start_vram_logger "$RUN_DIR/vram_basalt_256k.csv"
(cd /opt/basalt && LD_LIBRARY_PATH="${BASALT_CUDA_DIRS:+$BASALT_CUDA_DIRS:}${LD_LIBRARY_PATH:-}" bin/basalt serve "$BASALT_MODEL" --port "$PORT" --kv int8 --spec 16 --max-context 262144) \
  > "$RUN_DIR/serve_basalt_256k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "basalt_256k" "$RUN_DIR/serve_basalt_256k.log" 300); then
  run_suite "basalt" "$MID" 1 0
fi
stop_server

echo '[bench] {"step": 73, "stage": "engine3_basalt_480k"}'
start_vram_logger "$RUN_DIR/vram_basalt_480k.csv"
(cd /opt/basalt && LD_LIBRARY_PATH="${BASALT_CUDA_DIRS:+$BASALT_CUDA_DIRS:}${LD_LIBRARY_PATH:-}" bin/basalt serve "$BASALT_MODEL" --port "$PORT" --kv nvfp4 --spec 16 --max-context 524288) \
  > "$RUN_DIR/serve_basalt_480k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "basalt_480k" "$RUN_DIR/serve_basalt_480k.log" 300); then
  run_suite "basalt" "$MID" 1 1
fi
stop_server

# Free Basalt pack to keep disk roomy for GGUF
rm -f "$BASALT_MODEL"

# ==============================================================================
# Engine 4: llama.cpp b13714 (Q4_K + DFlash-2, hybrid q4_1/f16 KV)
# ==============================================================================
echo '[bench] {"step": 78, "stage": "engine4_llamacpp_install"}'
if [ ! -x /opt/llamacpp/llama-server ]; then
  mkdir -p /opt/llamacpp
  DL_OK=0
  for variant in cuda-13.5 cuda-12.8; do
    if curl -fL --retry 2 -o /tmp/llama.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/b13714/llama-b13714-bin-ubuntu-${variant}-x64.tar.gz" && \
       curl -fL --retry 2 -o /tmp/cudart.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/b13714/cudart-llama-b13714-bin-ubuntu-${variant}-x64.tar.gz"; then
      tar -C /opt/llamacpp --strip-components=1 -xzf /tmp/llama.tar.gz
      tar -C /opt/llamacpp --strip-components=1 -xzf /tmp/cudart.tar.gz
      rm -f /tmp/llama.tar.gz /tmp/cudart.tar.gz
      echo "b13714-${variant}" > "$RUN_DIR/llamacpp_version.txt"
      DL_OK=1
      break
    fi
  done
  [ "$DL_OK" -eq 1 ] || echo "[cmp] ERROR: failed to download llama.cpp b13714" >&2
fi

LLAMA_M="/opt/models/llamacpp/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
LLAMA_D="/opt/models/llamacpp/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
if [ ! -f "$LLAMA_M" ] || [ ! -f "$LLAMA_D" ]; then
  "$OPT_PY" - <<'PY'
from huggingface_hub import hf_hub_download
for fn in ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"):
    p = hf_hub_download(repo_id="meta-models/Muse-Glimmer-1.5-30B-GGUF", filename=fn, local_dir="/opt/models/llamacpp")
    print("Downloaded:", p, flush=True)
PY
fi

launch_llama() {
  local tag="$1" ctx="$2" ctk="$3"
  local log="$RUN_DIR/serve_llamacpp_${tag}.log"
  stop_server
  start_vram_logger "$RUN_DIR/vram_llamacpp_${tag}.csv"
  local kv_args=()
  if [ "$ctk" = "q4_1" ]; then
    kv_args=(-ctk q4_1 -ctv q4_1)
  elif [ "$ctk" = "q8_0" ]; then
    kv_args=(-ctk q8_0 -ctv q8_0)
  fi
  LD_LIBRARY_PATH="/opt/llamacpp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    /opt/llamacpp/llama-server \
      -m "$LLAMA_M" --model-draft "$LLAMA_D" \
      --spec-type draft-dflash --spec-draft-n-max 15 \
      -ngl 999 -ngld 999 -fa on "${kv_args[@]}" \
      -c "$ctx" --host 127.0.0.1 --port "$PORT" \
    > "$log" 2>&1 &
  SERVER_PID=$!
  wait_ready_and_model "llamacpp_${tag}" "$log" 240
}

echo '[bench] {"step": 85, "stage": "engine4_llamacpp_256k"}'
if [ -x /opt/llamacpp/llama-server ] && [ -f "$LLAMA_M" ]; then
  LLAMA_FLAGS_USED=""
  if MID=$(launch_llama "256k_q4_1" 262144 "q4_1"); then
    LLAMA_FLAGS_USED="262144 q4_1/f16"
  elif MID=$(launch_llama "256k_q8_0" 262144 "q8_0"); then
    LLAMA_FLAGS_USED="262144 q8_0/f16"
  elif MID=$(launch_llama "256k_f16" 262144 "f16"); then
    LLAMA_FLAGS_USED="262144 f16/f16"
  elif MID=$(launch_llama "128k_f16" 131072 "f16"); then
    LLAMA_FLAGS_USED="131072 f16/f16"
  fi
  echo "$LLAMA_FLAGS_USED" > "$RUN_DIR/llamacpp_flags_used.txt"
  if [ -n "${MID:-}" ] && [ -n "$LLAMA_FLAGS_USED" ]; then
    run_suite "llamacpp" "$MID" 1 0
  fi
  stop_server
fi

# ==============================================================================
# Aggregate unified comparison_summary.json
# ==============================================================================
echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, json, pathlib

rd = pathlib.Path(__import__("os").environ["RUN_DIR"])

def peak_vram(pattern):
    mx = 0.0
    for cp in rd.glob(pattern):
        with cp.open() as f:
            for row in csv.DictReader(f):
                try:
                    mx = max(mx, float(row.get("mem_used_mib") or 0))
                except ValueError:
                    pass
    return mx or None

out = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "versions": {
        "stock_et": (rd / "stock_et_version.txt").read_text().strip() if (rd / "stock_et_version.txt").exists() else "",
        "basalt": (rd / "basalt_version.txt").read_text().strip() if (rd / "basalt_version.txt").exists() else "",
        "llamacpp": (rd / "llamacpp_version.txt").read_text().strip() if (rd / "llamacpp_version.txt").exists() else "",
        "llamacpp_flags": (rd / "llamacpp_flags_used.txt").read_text().strip() if (rd / "llamacpp_flags_used.txt").exists() else "",
    },
    "engines": {},
}

for eng in ("opt_et", "stock_et", "basalt", "llamacpp"):
    ed = rd / eng
    rec = {
        "peak_vram_256k_mib": peak_vram(f"vram_{eng}_256k*.csv"),
        "peak_vram_480k_mib": peak_vram(f"vram_{eng}_480k*.csv"),
        "bench_muse": None,
        "agent_32k": None,
        "longctx_256k": None,
        "longctx_480k": None,
    }
    bm = ed / "bench_muse.json"
    if bm.exists():
        d = json.loads(bm.read_text())
        cases = {}
        for cn, cv in (d.get("results") or {}).items():
            runs = cv.get("runs") or []
            if runs:
                r0 = runs[0]
                cases[cn] = {
                    "decode_tok_s": r0.get("decode_tok_s"),
                    "steady_decode_tok_s": r0.get("steady_decode_tok_s"),
                    "ttft_ms": r0.get("ttft_ms"),
                    "vstep_ms": r0.get("verify_step_ms_p50"),
                    "acc": r0.get("est_accepted_per_step"),
                }
        rec["bench_muse"] = cases
    ag = ed / "agent_32k.json"
    if ag.exists():
        rec["agent_32k"] = json.loads(ag.read_text()).get("summary")
    for fn, key in (("longctx_256k.json", "longctx_256k"), ("longctx_480k.json", "longctx_480k")):
        fp = ed / fn
        if fp.exists():
            d = json.loads(fp.read_text())
            tiers = {}
            for tier, td in (d.get("results") or {}).items():
                turns = td.get("turns") or []
                tiers[tier] = {
                    "hits": sum(t.get("needle_hits", 0) for t in turns),
                    "total": sum(t.get("needle_total", 0) for t in turns),
                    "cold_ttft_s": turns[0].get("ttft_s") if turns else None,
                    "cold_prefill_tok_s": turns[0].get("prefill_tok_s") if turns else None,
                    "decode_tok_s": [t.get("decode_tok_s") for t in turns],
                    "cached_ttft_s": [t.get("ttft_s") for t in turns[1:]],
                }
            rec[key] = tiers
    out["engines"][eng] = rec

(rd / "comparison_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print("Wrote", rd / "comparison_summary.json", flush=True)
print(json.dumps(out, indent=2)[:4000], flush=True)
PY

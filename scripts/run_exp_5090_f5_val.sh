#!/usr/bin/env bash
# Same-host RTX 5090 validation + nsys profiling of model artifact (default glimmer15-f5-frontier-sm120-v1):
#   - Arm 0 (<label>_lin16_sam6):      tree=0,  SAM min=4, preempt=6, max=31 (bench_muse + agent_32k + parity)
#   - Arm 1 (<label>_tree32_all_sam6): tree=32, gate=65536, SAM min=6, preempt=6, max=31 (bench_muse + agent_32k + parity)
#   - Arm 2 (<label>_longctx_256k):    128K/240K needles + GSM8K n=50
#   - Arm 3 (<label>_longctx_480k):    480K needles
#   - Arm 4 (nsys):                    5090_<label>_tree32_med (256 tok med_code) + 5090_<label>_lin16_480k (append-only history)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
WORK_DIR="${WORK:-/work}"
WORKER_SRC="$WORK_DIR/data/worker"
MODEL_ARTIFACT="${MUSE_OPT_MODEL_ARTIFACT:-glimmer15-f5-frontier-sm120-v1}"
MODEL_LABEL="${MUSE_OPT_MODEL_LABEL:-f5}"
MODEL_DIR="/opt/models/${MODEL_LABEL}-sm120"
MODEL_PTE="$MODEL_DIR/model.pte"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$RUN_DIR/parity" "$RUN_DIR/eval/gsm8k" "$RUN_DIR/${MODEL_LABEL}_longctx" "$RUN_DIR/profiles" "$MODEL_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader > "$RUN_DIR/env_info.txt" 2>&1 || true
cat "$RUN_DIR/env_info.txt"

SERVER_PID=""
VRAM_PID=""
LAUNCH_PID=""
ACTIVE_SESSION=""
NSYS_BIN=""

cleanup_procs() {
  python3 - <<'PY'
import os, signal, time
def matching():
    me = os.getpid()
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit() or int(e) == me:
            continue
        try:
            cmd = open(f"/proc/{e}/cmdline", "rb").read().decode("utf-8", "ignore")
        except OSError:
            continue
        if "serve_muse.py" in cmd or "muse_glimmer_batching_worker" in cmd:
            out.append(int(e))
    return out
for sig in (signal.SIGTERM, signal.SIGKILL):
    pids = matching()
    if not pids:
        break
    for pid in pids:
        try: os.kill(pid, sig)
        except ProcessLookupError: pass
    end = time.time() + (10 if sig == signal.SIGTERM else 3)
    while time.time() < end and matching():
        time.sleep(0.5)
PY
}

stop_server() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$ACTIVE_SESSION" ] && [ -n "$NSYS_BIN" ]; then
    timeout 30 "$NSYS_BIN" shutdown --session="$ACTIVE_SESSION" >/dev/null 2>&1 || true
    ACTIVE_SESSION=""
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
  cleanup_procs || true
  if [ -n "$LAUNCH_PID" ]; then
    wait "$LAUNCH_PID" 2>/dev/null || true
    LAUNCH_PID=""
  fi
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
  local name="$1" log_file="$2" max_wait="${3:-240}"
  for i in $(seq 1 "$max_wait"); do
    if [ -n "$SERVER_PID" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[f5val] ERROR: $name exited early!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if [ -n "$LAUNCH_PID" ] && ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "[f5val] ERROR: $name nsys exited early!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      local mid hcode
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
      hcode=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || echo "000")
      if [ -n "$mid" ] && { [ "$hcode" = "200" ] || [ "$hcode" = "404" ]; }; then
        echo "[f5val] $name ready in ${i}s (model_id=$mid)" >&2
        echo "$mid"
        return 0
      fi
    fi
    sleep 1
  done
  echo "[f5val] ERROR: $name timed out" >&2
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

run_parity() {
  local arm="$1"
  PORT="$PORT" OUT_JSON="$RUN_DIR/parity/${arm}.json" "$OPT_PY" - <<'PY'
import hashlib, json, os, time, urllib.request
from pathlib import Path

base = f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions"
prompts = {
    "p1_quicksort": "Write concise Python function quicksort(arr) returning sorted list. Code only, no explanation.",
    "p2_arith": "Compute 17 * 23 + 19. Answer with just the number.",
    "p3_lru": "Implement concise O(1) LRU cache class in Python using OrderedDict with get and put methods. Code only.",
    "p4_edit": (
        "Refactor this Python class by renaming `timeout_s` to `deadline_s` while keeping ALL other lines identical:\n\n"
        "```python\nclass RetryPolicy:\n    def __init__(self, max_attempts=5, backoff_ms=100, timeout_s=30, jitter=True):\n"
        "        self.max_attempts = max_attempts\n        self.backoff_ms = backoff_ms\n"
        "        self.timeout_s = timeout_s\n        self.jitter = jitter\n"
        "    def compute_delay(self, attempt: int) -> float:\n"
        "        base = self.backoff_ms * (2 ** max(0, attempt - 1))\n"
        "        return min(base, self.timeout_s * 1000.0) / 1000.0\n"
        "    def should_retry(self, attempt: int, status_code: int) -> bool:\n"
        "        if attempt >= self.max_attempts:\n            return False\n"
        "        return status_code in (429, 500, 502, 503, 504)\n```\nOutput code only."
    ),
    "p5_edit_repeat": (
        "Now take that exact same RetryPolicy class and add a docstring to `should_retry`, keeping ALL other lines identical:\n\n"
        "```python\nclass RetryPolicy:\n    def __init__(self, max_attempts=5, backoff_ms=100, deadline_s=30, jitter=True):\n"
        "        self.max_attempts = max_attempts\n        self.backoff_ms = backoff_ms\n"
        "        self.deadline_s = deadline_s\n        self.jitter = jitter\n"
        "    def compute_delay(self, attempt: int) -> float:\n"
        "        base = self.backoff_ms * (2 ** max(0, attempt - 1))\n"
        "        return min(base, self.deadline_s * 1000.0) / 1000.0\n"
        "    def should_retry(self, attempt: int, status_code: int) -> bool:\n"
        "        if attempt >= self.max_attempts:\n            return False\n"
        "        return status_code in (429, 500, 502, 503, 504)\n```\nOutput code only."
    ),
}
out = {}
for k, msg in prompts.items():
    body = json.dumps({"model": "glimmer_1_5", "messages": [{"role": "user", "content": msg}], "max_tokens": 384, "temperature": 0.0}).encode()
    req = urllib.request.Request(base, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    el = time.perf_counter() - t0
    m = d["choices"][0]["message"]
    txt = (m.get("content") or "") + "\n<R>\n" + (m.get("reasoning_content") or "")
    out[k] = {
        "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
        "content_sha256": hashlib.sha256((m.get("content") or "").encode("utf-8")).hexdigest()[:16],
        "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
        "elapsed_s": round(el, 3),
    }
Path(os.environ["OUT_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
print(f"[parity] {os.environ['OUT_JSON']}:", {k: v["sha256"] for k, v in out.items()}, flush=True)
PY
}

# 1. Install venv only (skip HF model download), deploy worker, download model artifact from B2.
echo '[bench] {"step": 5, "stage": "install_venv_and_worker"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
bash scripts/install.sh --arch sm120 --skip-worker --skip-model > "$RUN_DIR/install.log" 2>&1 || bash scripts/install.sh --arch sm120 --skip-worker > "$RUN_DIR/install.log" 2>&1
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
OPT_PY="$OPT_HOME/venv/bin/python"
TOK_DIR=$("$OPT_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
sha256sum "$INSTALLED_BIN" "$INSTALLED_DIR/libmuse_dma_stage.so" | tee "$RUN_DIR/worker_sha256.txt"

echo "[bench] {\"step\": 10, \"stage\": \"download_${MODEL_LABEL}_b2\"}"
"$OPT_PY" -c "import boto3" >/dev/null 2>&1 || {
  command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
  uv pip install --python "$OPT_PY" boto3 >/dev/null 2>&1 || "$OPT_PY" -m pip install -q boto3
}
MODEL_DIR="$MODEL_DIR" MODEL_ARTIFACT="$MODEL_ARTIFACT" PYTHONPATH="$REPO_ROOT/src" "$OPT_PY" - <<'PY'
import os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds

dst = pathlib.Path(os.environ["MODEL_DIR"])
artifact = os.environ["MODEL_ARTIFACT"]
root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
prefix = f"{root}/artifacts/{artifact}" if root else f"artifacts/{artifact}"
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)
resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix + "/")
for obj in resp.get("Contents", []):
    key = obj["Key"]
    name = key.rsplit("/", 1)[-1]
    out = dst / name
    if out.exists() and out.stat().st_size == obj["Size"]:
        print(f"Already present: {name} ({obj['Size']/1e9:.2f} GB)", flush=True)
        continue
    print(f"Downloading {name} ({obj['Size']/1e9:.2f} GB)...", flush=True)
    s3.download_file(bucket, key, str(out), Config=b2._transfer_config())
PY
ls -lh "$MODEL_DIR" | tee "$RUN_DIR/${MODEL_LABEL}_files.txt"

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$OPT_HOME/venv" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"

launch_arm() {
  local arm="$1" ctx="$2" tree="$3" tgate="$4" smin="$5" spre="$6"
  local log_file="$RUN_DIR/serve_${arm}.log"
  local vram_csv="$RUN_DIR/vram_${arm}.csv"
  local sam_in_tree=1 sam_dec=0
  if [ "$tree" = "0" ]; then
    sam_in_tree=0
    sam_dec=1
  fi
  start_vram_logger "$vram_csv"
  env \
    MUSE_OPT_TREE_VERIFY="$tree" \
    MUSE_OPT_TREE_TEMP=1.0 \
    MUSE_OPT_TREE_MAX_FRONTIER="$tgate" \
    MUSE_OPT_SAM_IN_TREE="$sam_in_tree" \
    MUSE_OPT_SAM_DECODING="$sam_dec" \
    MUSE_OPT_SAM_SHARED_POOL=1 \
    MUSE_OPT_SAM_TREE_BRANCH=15 \
    MUSE_OPT_SAM_MIN_MATCH="$smin" \
    MUSE_OPT_SAM_MAX_PROPOSALS=31 \
    MUSE_OPT_SAM_PREEMPT_LEN="$spre" \
    MUSE_OPT_COALESCE_TEXT=1 \
    MUSE_OPT_CPU_DRAFT_SAMPLE=1 \
    MUSE_OPT_DRAFT_GRAPH_32=1 \
    MUSE_OPT_GRAPH_VERIFIER=1 \
    MUSE_OPT_PINNED_IO=1 \
    MUSE_OPT_STEP_TIMING=1 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=4096 \
    MUSE_OPT_MAX_DRAFT_CHUNK=4096 \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_SINGLE_COL=1 \
    MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
    MALLOC_ARENA_MAX=2 \
    "$OPT_PY" "$REPO_ROOT/scripts/serve_muse.py" \
      --model "$MODEL_PTE" \
      --port "$PORT" \
      --dflash \
      --context "$ctx" \
      --concurrency 1 \
      --prefix-cache-entries 0 \
      > "$log_file" 2>&1 &
  SERVER_PID=$!
}

run_core_bench() {
  local arm="$1"
  local out_dir="$RUN_DIR/$arm"
  mkdir -p "$out_dir"
  local mid
  mid=$(wait_ready_and_model "$arm" "$RUN_DIR/serve_${arm}.log" 240)
  warmup_model "$mid" || echo "[f5val] WARNING: $arm warmup failed"
  run_parity "$arm" || echo "[f5val] WARNING: $arm parity failed"
  "$OPT_PY" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model "$mid" \
    --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${arm}_bench" --out "$out_dir/bench_muse.json" || echo "[f5val] WARNING: $arm bench_muse failed"
  "$OPT_PY" scripts/bench_coding_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$mid" \
    --tag "${arm}_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
    --out "$out_dir/agent_32k.json" || echo "[f5val] WARNING: $arm agent_32k failed"
}

# 2. Arm 0: linear16 + SAM preempt=6
echo "[bench] {\"step\": 18, \"stage\": \"arm0_${MODEL_LABEL}_lin16_sam6\"}"
stop_server
launch_arm "${MODEL_LABEL}_lin16_sam6" 262144 0 0 4 6
run_core_bench "${MODEL_LABEL}_lin16_sam6"
stop_server

# 3. Arm 1: tree32 everywhere + SAM preempt=6
echo "[bench] {\"step\": 35, \"stage\": \"arm1_${MODEL_LABEL}_tree32_all_sam6\"}"
launch_arm "${MODEL_LABEL}_tree32_all_sam6" 262144 32 65536 6 6
run_core_bench "${MODEL_LABEL}_tree32_all_sam6"
stop_server

# 4. Arm 2: long context (128K/240K) + GSM8K n=50
echo "[bench] {\"step\": 52, \"stage\": \"arm2_${MODEL_LABEL}_longctx_256k_gsm8k\"}"
launch_arm "${MODEL_LABEL}_longctx_256k" 262144 32 65536 6 6
if MID=$(wait_ready_and_model "${MODEL_LABEL}_longctx_256k" "$RUN_DIR/serve_${MODEL_LABEL}_longctx_256k.log" 240); then
  warmup_model "$MID" || true
  "$OPT_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$MID" --use-sessions \
    --tiers "128k,240k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1200 \
    --out "$RUN_DIR/${MODEL_LABEL}_longctx/longctx_256k.json" || echo "[f5val] WARNING: longctx_256k failed"

  if [ ! -x /opt/venvs/eval/bin/lm_eval ]; then
    command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
    uv venv --python 3.12 /opt/venvs/eval >/dev/null 2>&1 || python3 -m venv /opt/venvs/eval
    uv pip install --python /opt/venvs/eval/bin/python "lm-eval[api]" transformers >/dev/null 2>&1 \
      || /opt/venvs/eval/bin/pip install -q "lm-eval[api]" transformers
  fi
  echo "[bench] {\"step\": 64, \"stage\": \"arm2_${MODEL_LABEL}_gsm8k_50\"}"
  /opt/venvs/eval/bin/lm_eval \
    --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=${MID},base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
    && touch "$RUN_DIR/eval/gsm8k_done" || echo "[f5val] WARNING: gsm8k failed"
fi
stop_server

# 5. Arm 3: 480K needles
echo "[bench] {\"step\": 74, \"stage\": \"arm3_${MODEL_LABEL}_longctx_480k\"}"
launch_arm "${MODEL_LABEL}_longctx_480k" 524288 32 65536 6 6
if MID=$(wait_ready_and_model "${MODEL_LABEL}_longctx_480k" "$RUN_DIR/serve_${MODEL_LABEL}_longctx_480k.log" 240); then
  warmup_model "$MID" || true
  "$OPT_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$MID" --use-sessions \
    --tiers "480k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1500 \
    --out "$RUN_DIR/${MODEL_LABEL}_longctx/longctx_480k.json" || echo "[f5val] WARNING: longctx_480k failed"
fi
stop_server

# 6. Arm 4: nsys captures (5090_<label>_tree32_med + FIXED append-only 5090_<label>_lin16_480k)
echo '[bench] {"step": 82, "stage": "arm4_ensure_nsys"}'
find_nsys() {
  if command -v nsys >/dev/null 2>&1; then command -v nsys; return 0; fi
  for cand in /usr/local/cuda*/bin/nsys /opt/nvidia/nsight-systems*/*/nsys /opt/nvidia/nsight-systems*/bin/nsys; do
    if [ -x "$cand" ]; then echo "$cand"; return 0; fi
  done
  return 1
}
if ! NSYS_BIN=$(find_nsys); then
  UBU_REPO="ubuntu2204"
  if [ -f /etc/os-release ] && grep -q 'VERSION_ID="24\.04"' /etc/os-release; then UBU_REPO="ubuntu2404"; fi
  python3 - "$UBU_REPO" <<'PY'
import sys, urllib.request
urllib.request.urlretrieve(
    f"https://developer.download.nvidia.com/compute/cuda/repos/{sys.argv[1]}/x86_64/cuda-keyring_1.1-1_all.deb",
    "/tmp/cuda-keyring.deb",
)
PY
  dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 && rm -f /tmp/cuda-keyring.deb || true
  apt-get update -qq || true
  NSYS_PKG=$(apt-cache search '^nsight-systems-202' 2>/dev/null | sort -V | tail -n1 | awk '{print $1}' || true)
  if [ -n "${NSYS_PKG:-}" ]; then
    apt-get install -y -qq --no-install-recommends "$NSYS_PKG" || true
  else
    apt-get install -y -qq --no-install-recommends -t "o=NVIDIA" nsight-systems-cli || true
  fi
  NSYS_BIN=$(find_nsys || true)
fi

if [ -n "${NSYS_BIN:-}" ]; then
  echo "[f5val] nsys: $NSYS_BIN ($("$NSYS_BIN" --version 2>/dev/null | head -n1 || true))" | tee -a "$RUN_DIR/env_info.txt"

  start_nsys_session() {
    local name="$1" ctx="$2" tree="$3" tgate="$4" smin="$5"
    stop_server
    local sam_in_tree=1 sam_dec=0
    if [ "$tree" = "0" ]; then sam_in_tree=0; sam_dec=1; fi
    ACTIVE_SESSION="nsys_${name}_$$"
    env \
      MUSE_OPT_TREE_VERIFY="$tree" \
      MUSE_OPT_TREE_TEMP=1.0 \
      MUSE_OPT_TREE_MAX_FRONTIER="$tgate" \
      MUSE_OPT_SAM_IN_TREE="$sam_in_tree" \
      MUSE_OPT_SAM_DECODING="$sam_dec" \
      MUSE_OPT_SAM_SHARED_POOL=1 \
      MUSE_OPT_SAM_TREE_BRANCH=15 \
      MUSE_OPT_SAM_MIN_MATCH="$smin" \
      MUSE_OPT_SAM_MAX_PROPOSALS=31 \
      MUSE_OPT_SAM_PREEMPT_LEN=6 \
      MUSE_OPT_COALESCE_TEXT=1 \
      MUSE_OPT_CPU_DRAFT_SAMPLE=1 \
      MUSE_OPT_DRAFT_GRAPH_32=1 \
      MUSE_OPT_GRAPH_VERIFIER=1 \
      MUSE_OPT_PINNED_IO=1 \
      MUSE_OPT_STEP_TIMING=1 \
      MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
      MUSE_OPT_INPLACE_REWIND=1 \
      MUSE_OPT_PROMPT_LOOKUP=1 \
      MUSE_OPT_LOOKUP_PROPOSALS=15 \
      MUSE_OPT_MAX_PREFILL_CHUNK=4096 \
      MUSE_OPT_MAX_DRAFT_CHUNK=4096 \
      MUSE_OPT_KV_MAX_COLUMNS=2 \
      MUSE_OPT_KV_SINGLE_COL=1 \
      MUSE_OPT_KV_SINGLE_COL_PAD=1 \
      MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
      MALLOC_ARENA_MAX=2 \
      "$NSYS_BIN" launch \
        --session-new="$ACTIVE_SESSION" \
        --trace=cuda,nvtx,osrt \
        --trace-fork-before-exec=true \
        --cuda-graph-trace=node \
        "$OPT_PY" "$REPO_ROOT/scripts/serve_muse.py" \
          --model "$MODEL_PTE" --port "$PORT" --dflash --context "$ctx" \
          --concurrency 1 --prefix-cache-entries 0 \
          > "$RUN_DIR/serve_${name}.log" 2>&1 &
    LAUNCH_PID=$!
    wait_ready_and_model "$name" "$RUN_DIR/serve_${name}.log" 240 >/dev/null
  }

  export_and_analyze() {
    local cap="$1"
    local rep="/tmp/${cap}.nsys-rep"
    local sq="/tmp/${cap}.sqlite"
    local base="$RUN_DIR/profiles/${cap}"
    [ -f "$rep" ] || { echo "[f5val] ERROR: missing $rep" >&2; return 1; }
    for rpt in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
      timeout 180 "$NSYS_BIN" stats --report "$rpt" --format csv "$rep" > "${base}_${rpt}.csv" 2>/dev/null || true
    done
    timeout 180 "$NSYS_BIN" export --type sqlite --force-overwrite true -o "$sq" "$rep"
    python3 "$REPO_ROOT/scripts/analyze_nsys_v12.py" "$sq" --label "$cap" --out "${base}_analysis.json"
    rm -f "$rep" "$sq"
  }

  # Capture 1: 5090_<label>_tree32_med
  echo "[bench] {\"step\": 87, \"stage\": \"cap_5090_${MODEL_LABEL}_tree32_med\"}"
  start_nsys_session "nsys_tree32_med" 262144 32 65536 6
  warmup_model "glimmer_1_5" || true
  "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 64 --temperature 0.0 \
    --tag "warm_med" --out "$RUN_DIR/profiles/warm_med.json" || true
  timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o "/tmp/5090_${MODEL_LABEL}_tree32_med" --force-overwrite=true
  "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 256 --temperature 0.0 \
    --tag "cap_${MODEL_LABEL}_tree32_med" --out "$RUN_DIR/profiles/5090_${MODEL_LABEL}_tree32_med_bench.json" || true
  timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
  export_and_analyze "5090_${MODEL_LABEL}_tree32_med" || echo "[f5val] WARNING: 5090_${MODEL_LABEL}_tree32_med analyze failed"
  stop_server

  # Capture 2: 5090_<label>_lin16_480k with FIXED append-only conversation history!
  echo "[bench] {\"step\": 92, \"stage\": \"cap_5090_${MODEL_LABEL}_lin16_480k\"}"
  start_nsys_session "nsys_lin16_480k" 524288 32 65536 6
  warmup_model "glimmer_1_5" || true
  REPO_ROOT="$REPO_ROOT" PORT="$PORT" MODEL_LABEL="$MODEL_LABEL" HIST_JSON="$RUN_DIR/profiles/hist_480k.json" OUT_T1="$RUN_DIR/profiles/warm_${MODEL_LABEL}_480k_t1.json" \
    "$OPT_PY" - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import bench_256k_agent as b256

base = f"http://127.0.0.1:{os.environ['PORT']}"
lbl = os.environ["MODEL_LABEL"]
target_chars = int(480000 * 3.6)
parts, cur, idx = [], 0, 0
while cur < target_chars:
    c = b256._code_module_chunk(idx)
    parts.append(c)
    cur += len(c)
    idx += 1
corpus = "\n".join(parts)
t1_msgs = [
    {"role": "system", "content": b256.SYSTEM_PROMPT},
    {"role": "user", "content": corpus + "\n\nSummarize the retry and batching constants in these modules in 2 concise sentences."},
]
res = b256._post_chat_sse(base, "glimmer_1_5", t1_msgs, max_tokens=24, reasoning_effort="low", timeout=1200, session_id=f"prof_{lbl}_480k")
t1_text = res.get("text") or res.get("content") or "OK."
Path(os.environ["HIST_JSON"]).write_text(json.dumps(t1_msgs + [{"role": "assistant", "content": t1_text}]))
summary = {k: res.get(k) for k in ("ttft_s", "total_s", "completion_tokens", "decode_tok_s", "prompt_tokens", "cached_tokens", "vstep_ms", "acc_per_step")}
Path(os.environ["OUT_T1"]).write_text(json.dumps(summary, indent=2) + "\n")
print("[480k t1]", summary, flush=True)
PY
  timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o "/tmp/5090_${MODEL_LABEL}_lin16_480k" --force-overwrite=true
  REPO_ROOT="$REPO_ROOT" PORT="$PORT" MODEL_LABEL="$MODEL_LABEL" HIST_JSON="$RUN_DIR/profiles/hist_480k.json" OUT_T2="$RUN_DIR/profiles/5090_${MODEL_LABEL}_lin16_480k_bench.json" \
    "$OPT_PY" - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import bench_256k_agent as b256

base = f"http://127.0.0.1:{os.environ['PORT']}"
lbl = os.environ["MODEL_LABEL"]
hist = json.loads(Path(os.environ["HIST_JSON"]).read_text())
t2_msgs = hist + [
    {"role": "user", "content": "Write a clean Python utility module implementing a retry scheduler with exponential backoff, jitter, and metrics counters using the patterns from the files above. Output detailed code and docstrings."},
]
res = b256._post_chat_sse(base, "glimmer_1_5", t2_msgs, max_tokens=128, reasoning_effort="low", timeout=900, session_id=f"prof_{lbl}_480k")
summary = {k: res.get(k) for k in ("ttft_s", "total_s", "completion_tokens", "decode_tok_s", "prompt_tokens", "cached_tokens", "vstep_ms", "acc_per_step")}
Path(os.environ["OUT_T2"]).write_text(json.dumps(summary, indent=2) + "\n")
print("[480k t2]", summary, flush=True)
if (summary.get("cached_tokens") or 0) <= 400000:
    print(f"WARNING: expected cached_tokens > 400000 on 480K follow-up, got {summary.get('cached_tokens')}", flush=True)
PY
  timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
  export_and_analyze "5090_${MODEL_LABEL}_lin16_480k" || echo "[f5val] WARNING: 5090_${MODEL_LABEL}_lin16_480k analyze failed"
  rm -f "$RUN_DIR/profiles/hist_480k.json"
  stop_server
else
  echo "[f5val] WARNING: nsys unavailable; skipping Arm 4 captures"
fi

# 7. Summary JSON
echo '[bench] {"step": 98, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" MODEL_LABEL="$MODEL_LABEL" MODEL_ARTIFACT="$MODEL_ARTIFACT" python3 - <<'PY'
import csv, glob, json, os, pathlib
rd = pathlib.Path(os.environ["RUN_DIR"])
lbl = os.environ.get("MODEL_LABEL", "f5")
longctx_key = f"{lbl}_longctx"
arm_lin = f"{lbl}_lin16_sam6"
arm_tree = f"{lbl}_tree32_all_sam6"

def peak_vram(name):
    cp = rd / f"vram_{name}.csv"
    if not cp.exists():
        return None
    mx = 0.0
    with cp.open() as f:
        for row in csv.DictReader(f):
            try:
                mx = max(mx, float(row.get("mem_used_mib") or 0))
            except ValueError:
                pass
    return mx or None

def log_tails(name):
    lp = rd / f"serve_{name}.log"
    if not lp.exists():
        return []
    out = []
    for line in lp.read_text(errors="replace").splitlines():
        if any(k in line for k in (
            "[muse-opt C18] timing",
            "[muse-opt C19] subtiming",
            "sam_in_tree summary",
            "ERROR",
            "Traceback",
            "WorkerError",
        )):
            if "re2.cc" not in line:
                out.append(line.strip())
    return out[-30:]

base_p = rd / "parity" / f"{arm_lin}.json"
base_par = json.loads(base_p.read_text()) if base_p.exists() else {}

out = {
    "model_label": lbl,
    "model_artifact": os.environ.get("MODEL_ARTIFACT", ""),
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "worker_sha256": (rd / "worker_sha256.txt").read_text().strip() if (rd / "worker_sha256.txt").exists() else "",
    "arms": {},
    "parity": {},
    longctx_key: {},
    "gsm8k": None,
    "nsys_captures": {},
}

for arm in (arm_lin, arm_tree):
    pp = rd / "parity" / f"{arm}.json"
    if pp.exists():
        pd = json.loads(pp.read_text())
        out["parity"][arm] = {
            "exact_content_matches": sum(1 for k in base_par if pd.get(k, {}).get("content_sha256") == base_par[k]["content_sha256"]),
            "exact_full_matches": sum(1 for k in base_par if pd.get(k, {}).get("sha256") == base_par[k]["sha256"]),
            "total": len(base_par),
            "hashes": pd,
        }
    ad = rd / arm
    rec = {"peak_vram_mib": peak_vram(arm), "bench_muse": None, "agent_32k": None, "agent_32k_turns": None, "log_highlights": log_tails(arm)}
    bm = ad / "bench_muse.json"
    if bm.exists():
        d = json.loads(bm.read_text())
        rec["bench_muse"] = {
            cn: {
                "decode_tok_s": (cv.get("runs") or [{}])[0].get("decode_tok_s"),
                "steady_decode_tok_s": (cv.get("runs") or [{}])[0].get("steady_decode_tok_s"),
                "ttft_ms": (cv.get("runs") or [{}])[0].get("ttft_ms"),
                "itl_p50_ms": (cv.get("runs") or [{}])[0].get("itl_p50_ms"),
                "vstep_ms": (cv.get("runs") or [{}])[0].get("verify_step_ms_p50"),
                "acc": (cv.get("runs") or [{}])[0].get("est_accepted_per_step"),
            }
            for cn, cv in (d.get("results") or {}).items()
        }
    ag = ad / "agent_32k.json"
    if ag.exists():
        agd = json.loads(ag.read_text())
        rec["agent_32k"] = agd.get("summary")
        rec["agent_32k_turns"] = [
            {
                "turn": t.get("turn"),
                "kind": t.get("kind"),
                "ttft_ms": t.get("ttft_ms"),
                "decode_tok_s": t.get("decode_tok_s"),
                "vstep_ms": t.get("verify_step_ms_p50"),
                "acc": t.get("est_accepted_per_step"),
                "itl_p50_ms": t.get("itl_p50_ms"),
            }
            for t in (agd.get("turns") or [])
        ]
    out["arms"][arm] = rec

for fn, key, vname in (("longctx_256k.json", "longctx_256k", f"{lbl}_longctx_256k"), ("longctx_480k.json", "longctx_480k", f"{lbl}_longctx_480k")):
    fp = rd / longctx_key / fn
    if fp.exists():
        d = json.loads(fp.read_text())
        out[longctx_key][key] = {
            "peak_vram_mib": peak_vram(vname),
            "tiers": {
                tier: {
                    "hits": sum(t.get("needle_hits", 0) for t in (td.get("turns") or [])),
                    "total": sum(t.get("needle_total", 0) for t in (td.get("turns") or [])),
                    "cold_ttft_s": (td.get("turns") or [{}])[0].get("ttft_s"),
                    "cold_prefill_tok_s": (td.get("turns") or [{}])[0].get("prefill_tok_s"),
                    "decode_tok_s": [t.get("decode_tok_s") for t in (td.get("turns") or [])],
                    "vstep_ms": [t.get("vstep_ms") for t in (td.get("turns") or [])],
                    "cached_ttft_s": [t.get("ttft_s") for t in (td.get("turns") or [])[1:]],
                    "needle_maps": [t.get("needle_map") for t in (td.get("turns") or [])],
                }
                for tier, td in (d.get("results") or {}).items()
            },
        }

gsm_files = sorted(glob.glob(str(rd / "eval" / "gsm8k" / "**" / "results*.json"), recursive=True))
if gsm_files:
    gd = json.loads(pathlib.Path(gsm_files[-1]).read_text())
    out["gsm8k"] = gd.get("results", {}).get("gsm8k")

for c in (f"5090_{lbl}_tree32_med", f"5090_{lbl}_lin16_480k"):
    ap = rd / "profiles" / f"{c}_analysis.json"
    bp = rd / "profiles" / f"{c}_bench.json"
    if ap.exists():
        out["nsys_captures"][c] = {
            "analysis": json.loads(ap.read_text()),
            "bench": json.loads(bp.read_text()) if bp.exists() else None,
        }

(rd / "comparison_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:5000], flush=True)
PY
echo '[bench] {"step": 100, "stage": "done"}'

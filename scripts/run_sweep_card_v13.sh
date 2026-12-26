#!/usr/bin/env bash
# Unified v1.3-frontier (f5 + workers/c20) consumer GPU hardware sweep runner.
# Supports 24gb, 16gb, and 12gb tiers across sm120, sm89, and sm86.
#
# Env inputs:
#   SWEEP_CARD          slug (e.g. rtx4090, rtx4080s, rtx3060)
#   SWEEP_TIER          24gb | 16gb | 12gb
#   SWEEP_ARCH          sm120 | sm89 | sm86
#   SWEEP_MODEL_SOURCE  hf | b2:<artifact_name>
#   SWEEP_RUN_GSM8K     0 | 1 (default 0)
#   SWEEP_LONG_TIERS    comma-separated (e.g. "128k,240k,480k" or "128k")
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
WORK_DIR="${WORK:-/work}"
WORKER_SRC="$WORK_DIR/data/worker"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

CARD="${SWEEP_CARD:?SWEEP_CARD required}"
TIER="${SWEEP_TIER:?SWEEP_TIER required}"
ARCH="${SWEEP_ARCH:?SWEEP_ARCH required}"
MODEL_SOURCE="${SWEEP_MODEL_SOURCE:-hf}"
RUN_GSM8K="${SWEEP_RUN_GSM8K:-0}"
LONG_TIERS="${SWEEP_LONG_TIERS:-128k}"

mkdir -p "$RUN_DIR/parity" "$RUN_DIR/eval/gsm8k" "$RUN_DIR/longctx" "$RUN_DIR/core"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

echo '[bench] {"step": 5, "stage": "env_and_pcie"}'
{
  nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true
  lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
  free -h | head -n 2 || true
} | tee "$RUN_DIR/env_info.txt"

python3 - <<'PY' > "$RUN_DIR/pcie_bw.json" 2>/dev/null || echo '{}' > "$RUN_DIR/pcie_bw.json"
import json, time
try:
    import torch
    out = {"gpu": torch.cuda.get_device_name(0), "sizes": {}}
    for mb in (16, 64, 144):
        n = (mb * 1024 * 1024) // 4
        h = torch.empty(n, dtype=torch.float32, pin_memory=True)
        d = torch.empty(n, dtype=torch.float32, device="cuda")
        for _ in range(3):
            d.copy_(h, non_blocking=False); h.copy_(d, non_blocking=False)
        torch.cuda.synchronize()
        iters = 20 if mb <= 64 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            d.copy_(h, non_blocking=False)
        torch.cuda.synchronize()
        h2d = (mb * 1024**2 * iters) / (time.perf_counter() - t0) / 1e9
        t0 = time.perf_counter()
        for _ in range(iters):
            h.copy_(d, non_blocking=False)
        torch.cuda.synchronize()
        d2h = (mb * 1024**2 * iters) / (time.perf_counter() - t0) / 1e9
        out["sizes"][f"{mb}MiB"] = {"h2d_gb_s": round(h2d, 2), "d2h_gb_s": round(d2h, 2)}
    print(json.dumps(out, indent=2))
except Exception as exc:
    print(json.dumps({"error": str(exc)}))
PY
cat "$RUN_DIR/pcie_bw.json" || true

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

wait_ready() {
  local name="$1" log="$2" max_wait="${3:-240}"
  for i in $(seq 1 "$max_wait"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[sweep] ERROR: $name exited early!" >&2
      tail -n 60 "$log" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[sweep] $name ready in ${i}s" >&2
      return 0
    fi
    sleep 1
  done
  echo "[sweep] ERROR: $name timed out" >&2
  tail -n 60 "$log" >&2 || true
  return 1
}

warmup() {
  python3 - "$PORT" <<'PY'
import json, sys, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
body = json.dumps({"model": "glimmer_1_5", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0.0}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=240) as r:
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
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    txt = (m.get("content") or "") + "\n<R>\n" + (m.get("reasoning_content") or "")
    out[k] = {
        "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
        "content_sha256": hashlib.sha256((m.get("content") or "").encode("utf-8")).hexdigest()[:16],
        "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
Path(os.environ["OUT_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
print(f"[parity] {arm}:", {k: v["content_sha256"] for k, v in out.items()}, flush=True)
PY
}

echo '[bench] {"step": 10, "stage": "install_and_model"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
if [[ "$MODEL_SOURCE" == b2:* ]]; then
  bash "$REPO_ROOT/scripts/install.sh" --arch "$ARCH" --skip-worker --skip-model > "$RUN_DIR/install.log" 2>&1
else
  bash "$REPO_ROOT/scripts/install.sh" --arch "$ARCH" --skip-worker > "$RUN_DIR/install.log" 2>&1
fi
OPT_PY="$OPT_HOME/venv/bin/python"
TOK_DIR=$("$OPT_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
cp -p "$WORKER_SRC"/* "$OPT_HOME/workers/" 2>/dev/null || true

if [[ "$MODEL_SOURCE" == b2:* ]]; then
  ART_NAME="${MODEL_SOURCE#b2:}"
  MODEL_DIR="/opt/models/$ART_NAME"
  mkdir -p "$MODEL_DIR"
  echo "[bench] {\"step\": 18, \"stage\": \"download_${ART_NAME}\"}"
  "$OPT_PY" -c "import boto3" >/dev/null 2>&1 || {
    command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
    uv pip install --python "$OPT_PY" boto3 >/dev/null 2>&1 || "$OPT_PY" -m pip install -q boto3
  }
  MODEL_DIR="$MODEL_DIR" ART_NAME="$ART_NAME" PYTHONPATH="$REPO_ROOT/src" "$OPT_PY" - <<'PY'
import os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds
dst = pathlib.Path(os.environ["MODEL_DIR"])
root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
prefix = f"{root}/artifacts/{os.environ['ART_NAME']}" if root else f"artifacts/{os.environ['ART_NAME']}"
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)
for obj in s3.list_objects_v2(Bucket=bucket, Prefix=prefix + "/").get("Contents", []):
    key = obj["Key"]
    name = key.rsplit("/", 1)[-1]
    out = dst / name
    if out.exists() and out.stat().st_size == obj["Size"]:
        continue
    print(f"Downloading {name} ({obj['Size']/1e9:.2f} GB)...", flush=True)
    s3.download_file(bucket, key, str(out), Config=b2._transfer_config())
PY
  MODEL_PATH="$MODEL_DIR/model.pte"
else
  MODEL_PATH="$OPT_HOME/models/${ARCH}/model.pte"
fi
ls -lh "$(dirname "$MODEL_PATH")" | tee "$RUN_DIR/model_files.txt"

launch_launcher() {
  local arm="$1"; shift
  local log="$RUN_DIR/serve_${arm}.log"
  local csv="$RUN_DIR/vram_${arm}.csv"
  start_vram_logger "$csv"
  "$@" > "$log" 2>&1 &
  SERVER_PID=$!
}

if [ "$TIER" = "24gb" ]; then
  echo '[bench] {"step": 28, "stage": "24gb_lin16_parity"}'
  launch_launcher "lin16" bash "$REPO_ROOT/scripts/serve_local_24gb.sh" \
    --arch "$ARCH" --model "$MODEL_PATH" --context 262144 --tree-verify 0 --skip-deploy --port "$PORT"
  if wait_ready "lin16" "$RUN_DIR/serve_lin16.log" 240; then
    warmup || true
    run_parity "lin16" || echo "[sweep] WARNING: lin16 parity failed"
  fi
  stop_server

  echo '[bench] {"step": 42, "stage": "24gb_tree32_core"}'
  launch_launcher "tree32" bash "$REPO_ROOT/scripts/serve_local_24gb.sh" \
    --arch "$ARCH" --model "$MODEL_PATH" --context 262144 --tree-verify 32 --tree-max-frontier 65536 --skip-deploy --port "$PORT"
  if wait_ready "tree32" "$RUN_DIR/serve_tree32.log" 240; then
    warmup || true
    run_parity "tree32" || echo "[sweep] WARNING: tree32 parity failed"
    "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${CARD}_tree32_bench" --out "$RUN_DIR/core/bench_muse.json" || echo "[sweep] WARNING: bench_muse failed"
    "$OPT_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "${CARD}_tree32_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 900 \
      --out "$RUN_DIR/core/agent_32k.json" || echo "[sweep] WARNING: agent_32k failed"

    echo '[bench] {"step": 62, "stage": "24gb_longctx_256k"}'
    L256=$(echo "$LONG_TIERS" | tr ',' '\n' | grep -E '^(128k|240k)$' | paste -sd, - || true)
    if [ -n "${L256:-}" ]; then
      "$OPT_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
        --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
        --tiers "$L256" --tokenizer "$TOK_DIR" \
        --max-tokens 256 --reasoning-effort low --timeout 1500 \
        --out "$RUN_DIR/longctx/longctx_256k.json" || echo "[sweep] WARNING: longctx_256k failed"
    fi

    if [ "$RUN_GSM8K" = "1" ]; then
      echo '[bench] {"step": 74, "stage": "24gb_gsm8k_50"}'
      if [ ! -x /opt/venvs/eval/bin/lm_eval ]; then
        command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
        uv venv --python 3.12 /opt/venvs/eval >/dev/null 2>&1 || python3 -m venv /opt/venvs/eval
        uv pip install --python /opt/venvs/eval/bin/python "lm-eval[api]" transformers >/dev/null 2>&1 \
          || /opt/venvs/eval/bin/pip install -q "lm-eval[api]" transformers
      fi
      /opt/venvs/eval/bin/lm_eval \
        --model local-chat-completions --tasks gsm8k --limit 50 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
        --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
        --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
        && touch "$RUN_DIR/eval/gsm8k_done" || echo "[sweep] WARNING: gsm8k failed"
    fi
  fi
  stop_server

  if echo ",$LONG_TIERS," | grep -q ",480k,"; then
    echo '[bench] {"step": 86, "stage": "24gb_longctx_480k"}'
    launch_launcher "longctx_480k" bash "$REPO_ROOT/scripts/serve_local_24gb.sh" \
      --arch "$ARCH" --model "$MODEL_PATH" --context 524288 --tree-verify 32 --tree-max-frontier 65536 --skip-deploy --port "$PORT"
    if wait_ready "longctx_480k" "$RUN_DIR/serve_longctx_480k.log" 240; then
      warmup || true
      "$OPT_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
        --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
        --tiers "480k" --tokenizer "$TOK_DIR" \
        --max-tokens 256 --reasoning-effort low --timeout 1800 \
        --out "$RUN_DIR/longctx/longctx_480k.json" || echo "[sweep] WARNING: longctx_480k failed"
    fi
    stop_server
  fi

elif [ "$TIER" = "16gb" ]; then
  echo '[bench] {"step": 30, "stage": "16gb_balanced_256k"}'
  launch_launcher "balanced_256k" bash "$REPO_ROOT/scripts/serve_local_16gb.sh" \
    --profile balanced-256k --model "$MODEL_PATH" --tree-verify 32 --tree-max-frontier 65536 --skip-deploy --port "$PORT"
  if wait_ready "balanced_256k" "$RUN_DIR/serve_balanced_256k.log" 240; then
    warmup || true
    "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --cases "short_cold,reasoning_cold,med_code" --reps 1 --warmup 1 --temperature 0.0 \
      --tag "${CARD}_16gb_bench" --out "$RUN_DIR/core/bench_muse.json" || echo "[sweep] WARNING: bench_muse failed"
    "$OPT_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "${CARD}_16gb_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 900 \
      --out "$RUN_DIR/core/agent_32k.json" || echo "[sweep] WARNING: agent_32k failed"
    echo '[bench] {"step": 70, "stage": "16gb_longctx"}'
    "$OPT_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
      --tiers "$LONG_TIERS" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 1500 \
      --out "$RUN_DIR/longctx/longctx_256k.json" || echo "[sweep] WARNING: longctx failed"
  fi
  stop_server

elif [ "$TIER" = "12gb" ]; then
  echo '[bench] {"step": 30, "stage": "12gb_balanced_128k"}'
  launch_launcher "balanced_128k" bash "$REPO_ROOT/scripts/serve_local_12gb.sh" \
    --profile balanced-128k --arch "$ARCH" --model "$MODEL_PATH" --tree-verify 32 --skip-deploy --port "$PORT"
  if wait_ready "balanced_128k" "$RUN_DIR/serve_balanced_128k.log" 240; then
    warmup || true
    "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --cases "short_cold,med_code" --reps 1 --warmup 1 --temperature 0.0 \
      --tag "${CARD}_12gb_bench" --out "$RUN_DIR/core/bench_muse.json" || echo "[sweep] WARNING: bench_muse failed"
    "$OPT_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tag "${CARD}_12gb_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 1200 \
      --out "$RUN_DIR/core/agent_32k.json" || echo "[sweep] WARNING: agent_32k failed"
  fi
  stop_server

  echo '[bench] {"step": 68, "stage": "12gb_tiered_longctx"}'
  launch_launcher "tiered_256k" bash "$REPO_ROOT/scripts/serve_local_12gb.sh" \
    --profile deep-256k --arch "$ARCH" --model "$MODEL_PATH" --tiered-256k --tree-verify 32 --skip-deploy --port "$PORT"
  if wait_ready "tiered_256k" "$RUN_DIR/serve_tiered_256k.log" 240; then
    warmup || true
    "$OPT_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
      --tiers "$LONG_TIERS" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 1500 \
      --out "$RUN_DIR/longctx/longctx_256k.json" || echo "[sweep] WARNING: tiered longctx failed"
  fi
  stop_server
else
  echo "[sweep] ERROR: unknown tier '$TIER'" >&2
  exit 2
fi

echo '[bench] {"step": 96, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" CARD="$CARD" TIER="$TIER" ARCH="$ARCH" MODEL_SOURCE="$MODEL_SOURCE" python3 - <<'PY'
import csv, glob, json, os, pathlib
rd = pathlib.Path(os.environ["RUN_DIR"])

def peak_vram(name):
    cp = rd / f"vram_{name}.csv"
    if not cp.exists(): return None
    mx = 0.0
    with cp.open() as f:
        for row in csv.DictReader(f):
            try: mx = max(mx, float(row.get("mem_used_mib") or 0))
            except ValueError: pass
    return mx or None

def log_stats(name):
    lp = rd / f"serve_{name}.log"
    if not lp.exists(): return {}
    txt = lp.read_text(errors="replace")
    lines = txt.splitlines()
    return {
        "kv_fb": sum(1 for ln in lines if "offgraph_kv managed fallback" in ln or "kv_managed_fallback" in ln.lower()),
        "alloc_fb": sum(1 for ln in lines if "alloc_managed_fallback" in ln.lower() or "allocate_async" in ln.lower() and "fallback" in ln.lower()),
        "oom": sum(1 for ln in lines if "out of memory" in ln.lower()),
        "worker_err": sum(1 for ln in lines if "WorkerError" in ln),
    }

out = {
    "card": os.environ["CARD"],
    "tier": os.environ["TIER"],
    "arch": os.environ["ARCH"],
    "model_source": os.environ["MODEL_SOURCE"],
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "pcie_bw": json.loads((rd / "pcie_bw.json").read_text()) if (rd / "pcie_bw.json").exists() else {},
    "peak_vram_mib": {},
    "fallbacks": {},
    "bench_muse": None,
    "agent_32k": None,
    "agent_32k_turns": None,
    "longctx": {},
    "parity": None,
    "gsm8k": None,
}
for vp in sorted(rd.glob("vram_*.csv")):
    nm = vp.stem[len("vram_"):]
    out["peak_vram_mib"][nm] = peak_vram(nm)
    out["fallbacks"][nm] = log_stats(nm)

bm = rd / "core" / "bench_muse.json"
if bm.exists():
    d = json.loads(bm.read_text())
    out["bench_muse"] = {
        cn: {
            "decode_tok_s": (cv.get("runs") or [{}])[0].get("decode_tok_s"),
            "steady_decode_tok_s": (cv.get("runs") or [{}])[0].get("steady_decode_tok_s"),
            "ttft_ms": (cv.get("runs") or [{}])[0].get("ttft_ms"),
            "vstep_ms": (cv.get("runs") or [{}])[0].get("verify_step_ms_p50"),
            "acc": (cv.get("runs") or [{}])[0].get("est_accepted_per_step"),
        }
        for cn, cv in (d.get("results") or {}).items()
    }

ag = rd / "core" / "agent_32k.json"
if ag.exists():
    d = json.loads(ag.read_text())
    out["agent_32k"] = d.get("summary")
    out["agent_32k_turns"] = [
        {"turn": t.get("turn"), "kind": t.get("kind"), "decode_tok_s": t.get("decode_tok_s"), "vstep_ms": t.get("verify_step_ms_p50"), "acc": t.get("est_accepted_per_step")}
        for t in (d.get("turns") or [])
    ]

for lf in ("longctx_256k.json", "longctx_480k.json"):
    lp = rd / "longctx" / lf
    if lp.exists():
        d = json.loads(lp.read_text())
        for tier, td in (d.get("results") or {}).items():
            out["longctx"][tier] = {
                "hits": sum(t.get("needle_hits", 0) for t in (td.get("turns") or [])),
                "total": sum(t.get("needle_total", 0) for t in (td.get("turns") or [])),
                "cold_ttft_s": (td.get("turns") or [{}])[0].get("ttft_s"),
                "cold_prefill_tok_s": (td.get("turns") or [{}])[0].get("prefill_tok_s"),
                "decode_tok_s": [t.get("decode_tok_s") for t in (td.get("turns") or [])],
                "vstep_ms": [t.get("vstep_ms") for t in (td.get("turns") or [])],
                "cached_ttft_s": [t.get("ttft_s") for t in (td.get("turns") or [])[1:]],
            }

p_lin = rd / "parity" / "lin16.json"
p_t32 = rd / "parity" / "tree32.json"
if p_lin.exists() and p_t32.exists():
    dl, dt = json.loads(p_lin.read_text()), json.loads(p_t32.read_text())
    out["parity"] = {
        "exact_content_matches": sum(1 for k in dl if dt.get(k, {}).get("content_sha256") == dl[k]["content_sha256"]),
        "exact_full_matches": sum(1 for k in dl if dt.get(k, {}).get("sha256") == dl[k]["sha256"]),
        "total": len(dl),
    }

gsm_files = sorted(glob.glob(str(rd / "eval" / "gsm8k" / "**" / "results*.json"), recursive=True))
if gsm_files:
    gd = json.loads(pathlib.Path(gsm_files[-1]).read_text())
    out["gsm8k"] = gd.get("results", {}).get("gsm8k")

(rd / "card_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:4000], flush=True)
PY
echo '[bench] {"step": 100, "stage": "done"}'

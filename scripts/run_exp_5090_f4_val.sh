#!/usr/bin/env bash
# Same-host RTX 5090 A/B validation of glimmer15-f4-frontier-sm120-v1 vs f3-frontier-sm120-v1 (workers/c19):
#   - Arm 0 (f3_c19_baseline):   f3 model, tree=64, max_frontier=2048  (bench_muse + agent_32k + parity)
#   - Arm 1 (f4_c19_linear16):   f4 model, tree=0                      (bench_muse + agent_32k + parity)
#   - Arm 2 (f4_c19_tree32_all): f4 model, tree=32, max_frontier=65536 (bench_muse + agent_32k + parity)
#   - Arm 3 (f4_longctx_gsm8k):  f4 model, tree=32, max_frontier=65536 (128K/240K + GSM8K n=50 + 480K)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
WORK_DIR="${WORK:-/work}"
WORKER_SRC="$WORK_DIR/data/worker"
F4_DIR="/opt/models/f4-sm120"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$RUN_DIR/parity" "$RUN_DIR/eval/gsm8k" "$RUN_DIR/f4_longctx" "$F4_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader > "$RUN_DIR/env_info.txt" 2>&1 || true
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
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[f4val] ERROR: $name exited early!" >&2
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
        echo "[f4val] $name ready in ${i}s (model_id=$mid)" >&2
        echo "$mid"
        return 0
      fi
    fi
    sleep 1
  done
  echo "[f4val] ERROR: $name timed out" >&2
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

# 1. Install venv + public HF sm120 (f3) model, deploy workers/c19, download f4 from B2.
echo '[bench] {"step": 5, "stage": "install_f3_and_c19"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
bash scripts/install.sh --arch sm120 --skip-worker > "$RUN_DIR/install.log" 2>&1
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
OPT_PY="$OPT_HOME/venv/bin/python"
F3_MODEL="$OPT_HOME/models/sm120/model.pte"
F4_MODEL="$F4_DIR/model.pte"
TOK_DIR=$("$OPT_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
sha256sum "$INSTALLED_BIN" "$INSTALLED_DIR/libmuse_dma_stage.so" | tee "$RUN_DIR/worker_sha256.txt"

echo '[bench] {"step": 12, "stage": "download_f4_b2"}'
"$OPT_PY" -c "import boto3" >/dev/null 2>&1 || {
  command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
  uv pip install --python "$OPT_PY" boto3 >/dev/null 2>&1 || "$OPT_PY" -m pip install -q boto3
}
F4_DIR="$F4_DIR" PYTHONPATH="$REPO_ROOT/src" "$OPT_PY" - <<'PY'
import os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds

dst = pathlib.Path(os.environ["F4_DIR"])
root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
prefix = f"{root}/artifacts/glimmer15-f4-frontier-sm120-v1" if root else "artifacts/glimmer15-f4-frontier-sm120-v1"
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
ls -lh "$F4_DIR" | tee "$RUN_DIR/f4_files.txt"

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$OPT_HOME/venv" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"

launch_arm() {
  local arm="$1" model="$2" ctx="$3" tree="$4" tgate="$5"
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
    MUSE_OPT_SAM_MIN_MATCH=6 \
    MUSE_OPT_SAM_MAX_PROPOSALS=31 \
    MUSE_OPT_SAM_PREEMPT_LEN=8 \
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
      --model "$model" \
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
  warmup_model "$mid" || echo "[f4val] WARNING: $arm warmup failed"
  run_parity "$arm" || echo "[f4val] WARNING: $arm parity failed"
  "$OPT_PY" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model "$mid" \
    --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
    --tag "${arm}_bench" --out "$out_dir/bench_muse.json" || echo "[f4val] WARNING: $arm bench_muse failed"
  "$OPT_PY" scripts/bench_coding_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$mid" \
    --tag "${arm}_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
    --out "$out_dir/agent_32k.json" || echo "[f4val] WARNING: $arm agent_32k failed"
}

# 2. Arm 0: f3 baseline (same host!)
echo '[bench] {"step": 22, "stage": "arm0_f3_c19_baseline"}'
stop_server
launch_arm "f3_c19_baseline" "$F3_MODEL" 262144 64 2048
run_core_bench "f3_c19_baseline"
stop_server

# 3. Arm 1: f4 linear16 (direct M=16 vstep comparison vs f3 and vs Basalt 12.47ms!)
echo '[bench] {"step": 40, "stage": "arm1_f4_c19_linear16"}'
launch_arm "f4_c19_linear16" "$F4_MODEL" 262144 0 0
run_core_bench "f4_c19_linear16"
stop_server

# 4. Arm 2: f4 tree32 everywhere (short, med, 32K)
echo '[bench] {"step": 58, "stage": "arm2_f4_c19_tree32_all"}'
launch_arm "f4_c19_tree32_all" "$F4_MODEL" 262144 32 65536
run_core_bench "f4_c19_tree32_all"
stop_server

# 5. Arm 3: f4 128K/240K + GSM8K n=50 + 480K
echo '[bench] {"step": 72, "stage": "arm3_f4_longctx_256k_gsm8k"}'
launch_arm "f4_longctx_256k" "$F4_MODEL" 262144 32 65536
if MID=$(wait_ready_and_model "f4_longctx_256k" "$RUN_DIR/serve_f4_longctx_256k.log" 240); then
  warmup_model "$MID" || true
  "$OPT_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$MID" --use-sessions \
    --tiers "128k,240k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1200 \
    --out "$RUN_DIR/f4_longctx/longctx_256k.json" || echo "[f4val] WARNING: longctx_256k failed"

  # Install lm-eval into isolated venv for GSM8K n=50 accuracy gate.
  if [ ! -x /opt/venvs/eval/bin/lm_eval ]; then
    command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
    uv venv --python 3.12 /opt/venvs/eval >/dev/null 2>&1 || python3 -m venv /opt/venvs/eval
    uv pip install --python /opt/venvs/eval/bin/python "lm-eval[api]" transformers >/dev/null 2>&1 \
      || /opt/venvs/eval/bin/pip install -q "lm-eval[api]" transformers
  fi
  echo '[bench] {"step": 82, "stage": "arm3_f4_gsm8k_50"}'
  /opt/venvs/eval/bin/lm_eval \
    --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=${MID},base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
    && touch "$RUN_DIR/eval/gsm8k_done" || echo "[f4val] WARNING: gsm8k failed"
fi
stop_server

echo '[bench] {"step": 90, "stage": "arm3_f4_longctx_480k"}'
launch_arm "f4_longctx_480k" "$F4_MODEL" 524288 32 65536
if MID=$(wait_ready_and_model "f4_longctx_480k" "$RUN_DIR/serve_f4_longctx_480k.log" 240); then
  warmup_model "$MID" || true
  "$OPT_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$MID" --use-sessions \
    --tiers "480k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1500 \
    --out "$RUN_DIR/f4_longctx/longctx_480k.json" || echo "[f4val] WARNING: longctx_480k failed"
fi
stop_server

# 6. Summary JSON
echo '[bench] {"step": 98, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, glob, json, os, pathlib
rd = pathlib.Path(os.environ["RUN_DIR"])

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
            "ERROR",
            "Traceback",
            "WorkerError",
        )):
            if "re2.cc" not in line:
                out.append(line.strip())
    return out[-30:]

base_p = rd / "parity" / "f3_c19_baseline.json"
base_par = json.loads(base_p.read_text()) if base_p.exists() else {}

out = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "worker_sha256": (rd / "worker_sha256.txt").read_text().strip() if (rd / "worker_sha256.txt").exists() else "",
    "arms": {},
    "parity": {},
    "f4_longctx": {},
    "gsm8k": None,
}

for arm in ("f3_c19_baseline", "f4_c19_linear16", "f4_c19_tree32_all"):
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

for fn, key, vname in (("longctx_256k.json", "longctx_256k", "f4_longctx_256k"), ("longctx_480k.json", "longctx_480k", "f4_longctx_480k")):
    fp = rd / "f4_longctx" / fn
    if fp.exists():
        d = json.loads(fp.read_text())
        out["f4_longctx"][key] = {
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

(rd / "comparison_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:5000], flush=True)
PY
echo '[bench] {"step": 100, "stage": "done"}'

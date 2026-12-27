#!/usr/bin/env bash
# Same-host RTX 5090 A/B comparison: glimmer15-f5-frontier-sm120-v1 vs glimmer15-f6-frontier-sm120-v1
# Logs nvidia-smi clocks/power/temp before & during every arm + captures nsys mid80 on BOTH models
# on the exact same GPU to isolate kernel deltas from host clock/driver variance.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
WORK_DIR="${WORK:-/work}"
WORKER_SRC="$WORK_DIR/data/worker"
F5_DIR="/opt/models/f5-sm120"
F6_DIR="/opt/models/f6-sm120"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$RUN_DIR/profiles" "$F5_DIR" "$F6_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

log_gpu() {
  local label="$1"
  echo "=== GPU [$label] $(date -u +%H:%M:%S) ===" | tee -a "$RUN_DIR/gpu_clocks.log"
  nvidia-smi --query-gpu=name,clocks.gr,clocks.mem,power.draw,power.limit,temperature.gpu,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee -a "$RUN_DIR/gpu_clocks.log"
}
log_gpu "boot"

SERVER_PID=""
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
  sleep 2
}
trap stop_server EXIT INT TERM

wait_ready() {
  local name="$1" log_file="$2" max_wait="${3:-240}"
  for i in $(seq 1 "$max_wait"); do
    if [ -n "$SERVER_PID" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[ab] ERROR: $name exited early!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if [ -n "$LAUNCH_PID" ] && ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "[ab] ERROR: $name nsys exited early!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[ab] $name ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "[ab] ERROR: $name timed out" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

warmup_model() {
  curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"glimmer_1_5","temperature":0.0,"max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}' \
    >/dev/null 2>&1 || true
}

# 1. Install venv + c20 worker
echo '[ab] {"step": 5, "stage": "install_venv_and_c20"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
bash scripts/install.sh --arch sm120 --skip-worker --skip-model > "$RUN_DIR/install.log" 2>&1 || bash scripts/install.sh --arch sm120 --skip-worker > "$RUN_DIR/install.log" 2>&1
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
OPT_PY="$OPT_HOME/venv/bin/python"
INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done

# 2. Download BOTH f5 and f6 from B2
echo '[ab] {"step": 15, "stage": "download_f5_and_f6"}'
"$OPT_PY" -c "import boto3" >/dev/null 2>&1 || {
  command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
  uv pip install --python "$OPT_PY" boto3 >/dev/null 2>&1 || "$OPT_PY" -m pip install -q boto3
}
F5_DIR="$F5_DIR" F6_DIR="$F6_DIR" PYTHONPATH="$REPO_ROOT/src" "$OPT_PY" - <<'PY'
import os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds

root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)
for name, dst_env in [
    ("glimmer15-f5-frontier-sm120-v1", "F5_DIR"),
    ("glimmer15-f6-frontier-sm120-v1", "F6_DIR"),
]:
    dst = pathlib.Path(os.environ[dst_env])
    prefix = f"{root}/artifacts/{name}" if root else f"artifacts/{name}"
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix + "/")
    for obj in resp.get("Contents", []):
        key = obj["Key"]
        fname = key.rsplit("/", 1)[-1]
        out = dst / fname
        if out.exists() and out.stat().st_size == obj["Size"]:
            print(f"Already present: {name}/{fname}", flush=True)
            continue
        print(f"Downloading {name}/{fname} ({obj['Size']/1e9:.2f} GB)...", flush=True)
        s3.download_file(bucket, key, str(out), Config=b2._transfer_config())
PY

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$OPT_HOME/venv" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"

# Locate / install nsys
find_nsys() {
  for p in /usr/local/bin/nsys /usr/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys; do
    [ -x "$p" ] && echo "$p" && return 0
  done
  command -v nsys 2>/dev/null || return 1
}
NSYS_BIN=$(find_nsys || true)
if [ -z "${NSYS_BIN:-}" ]; then
  NSYS_PKG=$(apt-cache search --names-only '^nsight-systems-cli' | awk '{print $1}' | sort -V | tail -n1 || true)
  if [ -n "${NSYS_PKG:-}" ]; then
    apt-get install -y -qq --no-install-recommends "$NSYS_PKG" || true
  fi
  NSYS_BIN=$(find_nsys || true)
fi
echo "[ab] nsys=${NSYS_BIN:-MISSING}"

run_model_arm() {
  local tag="$1" model_path="$2" tree="$3" tgate="$4" smin="$5" cases="$6" reps="$7" out_json="$8"
  local sam_in_tree=1 sam_dec=0
  if [ "$tree" = "0" ]; then sam_in_tree=0; sam_dec=1; fi
  stop_server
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
    "$OPT_PY" "$REPO_ROOT/scripts/serve_muse.py" \
      --model "$model_path" --port "$PORT" --dflash --context 262144 \
      --concurrency 1 --prefix-cache-entries 0 \
      > "$RUN_DIR/serve_${tag}.log" 2>&1 &
  SERVER_PID=$!
  wait_ready "$tag" "$RUN_DIR/serve_${tag}.log" 240
  warmup_model
  log_gpu "${tag}_before"
  "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --cases "$cases" --reps "$reps" --warmup 1 --temperature 0.0 \
    --tag "$tag" --out "$out_json"
  log_gpu "${tag}_after"
  stop_server
}

run_nsys_med() {
  local tag="$1" model_path="$2"
  [ -n "${NSYS_BIN:-}" ] || return 0
  stop_server
  ACTIVE_SESSION="nsys_${tag}_$$"
  env \
    MUSE_OPT_TREE_VERIFY=32 \
    MUSE_OPT_TREE_TEMP=1.0 \
    MUSE_OPT_TREE_MAX_FRONTIER=65536 \
    MUSE_OPT_SAM_IN_TREE=1 \
    MUSE_OPT_SAM_DECODING=0 \
    MUSE_OPT_SAM_SHARED_POOL=1 \
    MUSE_OPT_SAM_TREE_BRANCH=15 \
    MUSE_OPT_SAM_MIN_MATCH=6 \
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
        --model "$model_path" --port "$PORT" --dflash --context 262144 \
        --concurrency 1 --prefix-cache-entries 0 \
        > "$RUN_DIR/serve_nsys_${tag}.log" 2>&1 &
  LAUNCH_PID=$!
  wait_ready "nsys_${tag}" "$RUN_DIR/serve_nsys_${tag}.log" 240
  warmup_model
  "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 64 --temperature 0.0 \
    --tag "warm_${tag}" --out "$RUN_DIR/profiles/warm_${tag}.json" || true
  log_gpu "nsys_${tag}_start"
  timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o "/tmp/${tag}" --force-overwrite=true
  "$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 256 --temperature 0.0 \
    --tag "cap_${tag}" --out "$RUN_DIR/profiles/${tag}_bench.json" || true
  timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
  log_gpu "nsys_${tag}_stop"
  local rep="/tmp/${tag}.nsys-rep" sq="/tmp/${tag}.sqlite" base="$RUN_DIR/profiles/${tag}"
  timeout 180 "$NSYS_BIN" stats --report cuda_gpu_kern_sum --format csv "$rep" > "${base}_cuda_gpu_kern_sum.csv" 2>/dev/null || true
  timeout 180 "$NSYS_BIN" export --type sqlite --force-overwrite true -o "$sq" "$rep"
  python3 "$REPO_ROOT/scripts/analyze_nsys_v12.py" "$sq" --label "$tag" --out "${base}_analysis.json"
  rm -f "$rep" "$sq"
  stop_server
}

# Run f5 then f6 back-to-back on the exact same GPU
echo '[ab] {"step": 35, "stage": "f5_tree32"}'
run_model_arm "f5_tree32" "$F5_DIR/model.pte" 32 65536 6 "short_cold,reasoning_cold,med_code" 2 "$RUN_DIR/f5_tree32.json"
echo '[ab] {"step": 48, "stage": "f5_lin16"}'
run_model_arm "f5_lin16" "$F5_DIR/model.pte" 0 0 4 "short_cold,reasoning_cold" 2 "$RUN_DIR/f5_lin16.json"
echo '[ab] {"step": 60, "stage": "f5_nsys_med"}'
run_nsys_med "ab_f5_tree32_med" "$F5_DIR/model.pte"

echo '[ab] {"step": 72, "stage": "f6_tree32"}'
run_model_arm "f6_tree32" "$F6_DIR/model.pte" 32 65536 6 "short_cold,reasoning_cold,med_code" 2 "$RUN_DIR/f6_tree32.json"
echo '[ab] {"step": 85, "stage": "f6_lin16"}'
run_model_arm "f6_lin16" "$F6_DIR/model.pte" 0 0 4 "short_cold,reasoning_cold" 2 "$RUN_DIR/f6_lin16.json"
echo '[ab] {"step": 92, "stage": "f6_nsys_med"}'
run_nsys_med "ab_f6_tree32_med" "$F6_DIR/model.pte"

# Summarize exact same-host A/B diff
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import json, pathlib

rd = pathlib.Path(__import__("os").environ["RUN_DIR"])
summary = {"gpu_clocks_log": (rd / "gpu_clocks.log").read_text(), "arms": {}, "nsys_mid80_diff": {}}
for arm in ["f5_tree32", "f6_tree32", "f5_lin16", "f6_lin16"]:
    p = rd / f"{arm}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    summary["arms"][arm] = {
        k: {
            "decode_tok_s": v.get("decode_tok_s_p50"),
            "steady_decode_tok_s": v.get("steady_decode_tok_s_p50"),
            "vstep_ms": v.get("verify_step_ms_p50"),
            "ttft_ms": v.get("ttft_p50_ms"),
            "acc": v.get("est_accepted_per_step_p50"),
        }
        for k, v in d.get("results", {}).items()
    }

p5 = rd / "profiles/ab_f5_tree32_med_analysis.json"
p6 = rd / "profiles/ab_f6_tree32_med_analysis.json"
if p5.exists() and p6.exists():
    m5 = json.loads(p5.read_text())["mid80"]
    m6 = json.loads(p6.read_text())["mid80"]
    k5 = {k["short_name"]: k for k in m5["top_kernels"]}
    k6 = {k["short_name"]: k for k in m6["top_kernels"]}
    summary["nsys_mid80_diff"] = {
        "wall_ms": [m5["capture_wall_ms"], m6["capture_wall_ms"]],
        "compute_ms": [m5["compute_union_ms"], m6["compute_union_ms"]],
        "gpu_busy_pct": [m5["gpu_busy_pct"], m6["gpu_busy_pct"]],
        "kernels": {},
    }
    for name in [
        "_gate_up_to_nvfp4",
        "_w4a16_permute",
        "_w4a4",
        "_mxfp8_gemm",
        "_sdpa_varlen_tree_split_kernel",
        "_sdpa_varlen_tree_merge_kernel",
        "_reduce_partials",
        "_nvfp4_bf16_gate_up_kernel",
        "_w8a16_conv_mm_kernel",
    ]:
        a, b = k5.get(name), k6.get(name)
        summary["nsys_mid80_diff"]["kernels"][name] = {
            "f5_ms": a["total_ms"] if a else None,
            "f6_ms": b["total_ms"] if b else None,
            "f5_med_us": a["med_us"] if a else None,
            "f6_med_us": b["med_us"] if b else None,
            "f5_avg_us": a["avg_us"] if a else None,
            "f6_avg_us": b["avg_us"] if b else None,
            "f5_n": a["count"] if a else None,
            "f6_n": b["count"] if b else None,
        }

(rd / "ab_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
echo '[ab] {"step": 100, "stage": "done"}'

#!/usr/bin/env bash
# Kernel-level nsys profiling of v1.2-frontier (f4-v2 + workers/c20) on RTX 5090:
#   - 5090_tree32_med  (256 tok steady-state med_code decode)
#   - 5090_tree32_32k  (256 tok 32K cached follow-up decode)
#   - 5090_lin16_32k   (256 tok 32K cached follow-up linear M=16 decode)
#   - 5090_lin16_480k  (128 tok 480K cached follow-up linear M=16 + TidalDecode-3L decode)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILES_DIR="$RUN_DIR/profiles"
mkdir -p "$PROFILES_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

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

echo '[bench] {"step": 5, "stage": "ensure_nsys"}'
if ! NSYS_BIN=$(find_nsys); then
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    [ -f "$f" ] && sed -i 's|http://mirror\.rabisu\.com/ubuntu|http://archive.ubuntu.com/ubuntu|g' "$f" || true
  done
  UBU_REPO="ubuntu2204"
  if [ -f /etc/os-release ] && grep -q 'VERSION_ID="24\.04"' /etc/os-release; then
    UBU_REPO="ubuntu2404"
  fi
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
    echo "[v12-nsys] Installing $NSYS_PKG"
    apt-get install -y -qq --no-install-recommends "$NSYS_PKG"
  else
    apt-get install -y -qq --no-install-recommends -t "o=NVIDIA" nsight-systems-cli \
      || apt-get install -y -qq --no-install-recommends cuda-nsight-systems-12-8
  fi
  NSYS_BIN=$(find_nsys)
fi
echo "[v12-nsys] nsys: $NSYS_BIN ($("$NSYS_BIN" --version 2>/dev/null | head -n1 || true))" | tee -a "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 12, "stage": "install_v12_frontier"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
bash "$REPO_ROOT/scripts/install.sh" --arch sm120 > "$RUN_DIR/install.log" 2>&1
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
OPT_PY="$OPT_HOME/venv/bin/python"
MODEL_PATH="$OPT_HOME/models/sm120/model.pte"
WORKER_SRC="$OPT_HOME/workers"

INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
sha256sum "$INSTALLED_BIN" "$INSTALLED_DIR/libmuse_dma_stage.so" | tee "$RUN_DIR/worker_sha256.txt"

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$OPT_HOME/venv" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"

LAUNCH_PID=""
ACTIVE_SESSION=""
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
stop_nsys_session() {
  if [ -n "$ACTIVE_SESSION" ]; then
    timeout 30 "$NSYS_BIN" shutdown --session="$ACTIVE_SESSION" >/dev/null 2>&1 || true
    ACTIVE_SESSION=""
  fi
  cleanup_procs || true
  if [ -n "$LAUNCH_PID" ]; then
    wait "$LAUNCH_PID" 2>/dev/null || true
    LAUNCH_PID=""
  fi
  sleep 2
}
trap stop_nsys_session EXIT INT TERM

start_nsys_session() {
  local name="$1" ctx="$2" tree="$3" tgate="$4" smin="$5"
  stop_nsys_session
  local sam_in_tree=1 sam_dec=0
  if [ "$tree" = "0" ]; then
    sam_in_tree=0
    sam_dec=1
  fi
  local log_file="$RUN_DIR/serve_${name}.log"
  ACTIVE_SESSION="nsys_${name}_$$"
  echo "[v12-nsys] Starting session=$ACTIVE_SESSION (ctx=$ctx tree=$tree gate=$tgate)"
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
        --model "$MODEL_PATH" --port "$PORT" --dflash --context "$ctx" \
        --concurrency 1 --prefix-cache-entries 0 \
        > "$log_file" 2>&1 &
  LAUNCH_PID=$!

  for i in $(seq 1 180); do
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "[v12-nsys] ERROR: session $name exited early" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[v12-nsys] $name ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "[v12-nsys] ERROR: session $name timed out" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

export_and_analyze() {
  local cap="$1"
  local rep="/tmp/${cap}.nsys-rep"
  local sq="/tmp/${cap}.sqlite"
  local base="$PROFILES_DIR/${cap}"
  if [ ! -f "$rep" ]; then
    echo "[v12-nsys] ERROR: missing $rep" >&2
    return 1
  fi
  echo "[v12-nsys] Exporting $cap ($(du -h "$rep" | cut -f1))..."
  for rpt in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
    timeout 180 "$NSYS_BIN" stats --report "$rpt" --format csv "$rep" > "${base}_${rpt}.csv" 2>/dev/null || true
  done
  timeout 180 "$NSYS_BIN" export --type sqlite --force-overwrite true -o "$sq" "$rep"
  python3 "$REPO_ROOT/scripts/analyze_nsys_v12.py" "$sq" --label "$cap" --out "${base}_analysis.json"
  rm -f "$rep" "$sq"
}

run_turn() {
  local mode="$1" target_toks="$2" max_toks="$3" session_id="$4" turn="$5" out_json="$6" effort="${7:-low}"
  REPO_ROOT="$REPO_ROOT" PORT="$PORT" MODE="$mode" TARGET_TOKS="$target_toks" MAX_TOKS="$max_toks" \
    SESSION_ID="$session_id" TURN="$turn" OUT_JSON="$out_json" EFFORT="$effort" \
    "$OPT_PY" - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import bench_256k_agent as b256

base = f"http://127.0.0.1:{os.environ['PORT']}"
mode = os.environ["MODE"]
sid = os.environ["SESSION_ID"]
turn = int(os.environ["TURN"])
target = int(os.environ["TARGET_TOKS"])
max_toks = int(os.environ["MAX_TOKS"])
effort = os.environ["EFFORT"]

if mode == "ctx":
    # Build deterministic code corpus matching ~target tokens (~3.6 chars/tok).
    target_chars = int(target * 3.6)
    parts = []
    cur = 0
    idx = 0
    while cur < target_chars:
        c = b256._code_module_chunk(idx)
        parts.append(c)
        cur += len(c)
        idx += 1
    corpus = "\n".join(parts)
    if turn == 1:
        msgs = [
            {"role": "system", "content": b256.SYSTEM_PROMPT},
            {"role": "user", "content": corpus + "\n\nSummarize the retry and batching constants in these modules in 2 concise sentences."},
        ]
    else:
        msgs = [
            {"role": "user", "content": "Write a clean Python utility module implementing a retry scheduler with exponential backoff, jitter, and metrics counters using the patterns from the files above. Output detailed code and docstrings."},
        ]
else:
    raise ValueError(mode)

res = b256._post_chat_sse(
    base, "glimmer_1_5", msgs,
    max_tokens=max_toks,
    reasoning_effort=effort,
    timeout=900,
    session_id=sid,
)
summary = {k: res.get(k) for k in ("ttft_s", "total_s", "completion_tokens", "decode_tok_s", "prompt_tokens", "cached_tokens", "itl_p50_ms", "vstep_ms_p50")}
Path(os.environ["OUT_JSON"]).write_text(json.dumps(summary, indent=2) + "\n")
print(f"[turn] {os.environ['OUT_JSON']}:", summary, flush=True)
PY
}

# --- Session A: tree=32 (med_code + 32K follow-up) ---
echo '[bench] {"step": 25, "stage": "session_a_tree32"}'
start_nsys_session "a_tree32" 262144 32 65536 6
# Unprofiled warmup
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "short_cold" --reps 1 --warmup 0 --max-tokens-override 32 --temperature 0.0 \
  --tag "warm_short" --out "$PROFILES_DIR/warm_short.json"
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 64 --temperature 0.0 \
  --tag "warm_med" --out "$PROFILES_DIR/warm_med.json"

echo '[bench] {"step": 35, "stage": "cap_5090_tree32_med"}'
timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o /tmp/5090_tree32_med --force-overwrite=true
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 256 --temperature 0.0 \
  --tag "cap_tree32_med" --out "$PROFILES_DIR/5090_tree32_med_bench.json"
timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
export_and_analyze "5090_tree32_med"

echo '[bench] {"step": 45, "stage": "cap_5090_tree32_32k"}'
run_turn ctx 32000 16 "prof_t32_32k" 1 "$PROFILES_DIR/warm_t32_32k_t1.json" low
timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o /tmp/5090_tree32_32k --force-overwrite=true
run_turn ctx 32000 256 "prof_t32_32k" 2 "$PROFILES_DIR/5090_tree32_32k_bench.json" low
timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
export_and_analyze "5090_tree32_32k"
stop_nsys_session

# --- Session A2: lin16 (32K follow-up apples-to-apples) ---
echo '[bench] {"step": 58, "stage": "session_a2_lin16"}'
start_nsys_session "a2_lin16" 262144 0 0 4
run_turn ctx 32000 16 "prof_l16_32k" 1 "$PROFILES_DIR/warm_l16_32k_t1.json" low
echo '[bench] {"step": 65, "stage": "cap_5090_lin16_32k"}'
timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o /tmp/5090_lin16_32k --force-overwrite=true
run_turn ctx 32000 256 "prof_l16_32k" 2 "$PROFILES_DIR/5090_lin16_32k_bench.json" low
timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
export_and_analyze "5090_lin16_32k"
stop_nsys_session

# --- Session B: 480K follow-up (auto lin16 + TidalDecode-3L) ---
echo '[bench] {"step": 75, "stage": "session_b_480k"}'
start_nsys_session "b_480k" 524288 32 65536 6
run_turn ctx 480000 16 "prof_l16_480k" 1 "$PROFILES_DIR/warm_l16_480k_t1.json" low
echo '[bench] {"step": 88, "stage": "cap_5090_lin16_480k"}'
timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o /tmp/5090_lin16_480k --force-overwrite=true
run_turn ctx 480000 128 "prof_l16_480k" 2 "$PROFILES_DIR/5090_lin16_480k_bench.json" low
timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
export_and_analyze "5090_lin16_480k"
stop_nsys_session

# Aggregate summary
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import json
from pathlib import Path
import os

rd = Path(os.environ["RUN_DIR"])
pdir = rd / "profiles"
caps = ["5090_tree32_med", "5090_tree32_32k", "5090_lin16_32k", "5090_lin16_480k"]
out = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "worker_sha256": (rd / "worker_sha256.txt").read_text().strip() if (rd / "worker_sha256.txt").exists() else "",
    "captures": {},
    "step_timings": {},
}
for c in caps:
    ap = pdir / f"{c}_analysis.json"
    bp = pdir / f"{c}_bench.json"
    if ap.exists():
        out["captures"][c] = {
            "analysis": json.loads(ap.read_text()),
            "bench": json.loads(bp.read_text()) if bp.exists() else None,
        }
for lf in sorted(rd.glob("serve_*.log")):
    lines = [ln for ln in lf.read_text(errors="ignore").splitlines() if "[muse-opt C18] timing" in ln or "[muse-opt C19] subtiming" in ln]
    out["step_timings"][lf.stem] = lines[-20:]
(rd / "profile_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print("[v12-nsys] Wrote profile_summary.json with captures:", list(out["captures"].keys()))
PY
echo '[bench] {"step": 100, "stage": "done"}'

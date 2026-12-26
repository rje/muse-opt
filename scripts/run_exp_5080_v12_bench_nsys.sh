#!/usr/bin/env bash
# RTX 5080 (16 GB, PCIe Gen5 x16) benchmark + nsys DMA-overlap profile of v1.2-frontier (f4-v2 + c20):
#   - Arm 1: 5080_v12_tree64 (serve_local_5080.sh default balanced-256k + c20)
#   - Arm 2: 5080_v12_tree32 (tree=32 + parallel sliding-window split-K + c20)
#   - Stage 3: nsys DMA-overlap trace on faster arm (5080_med_decode & 5080_32k_decode)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILES_DIR="$RUN_DIR/profiles"
mkdir -p "$PROFILES_DIR" "$RUN_DIR/5080_v12_tree64" "$RUN_DIR/5080_v12_tree32"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

{
  nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true
  lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
  free -h || true
} | tee "$RUN_DIR/env_info.txt"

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
    echo "[5080-v12] Installing $NSYS_PKG"
    apt-get install -y -qq --no-install-recommends "$NSYS_PKG"
  else
    apt-get install -y -qq --no-install-recommends -t "o=NVIDIA" nsight-systems-cli \
      || apt-get install -y -qq --no-install-recommends cuda-nsight-systems-12-8
  fi
  NSYS_BIN=$(find_nsys)
fi
echo "[5080-v12] nsys: $NSYS_BIN ($("$NSYS_BIN" --version 2>/dev/null | head -n1 || true))" | tee -a "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 12, "stage": "install_v12_frontier"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
bash "$REPO_ROOT/scripts/install.sh" --arch sm120 > "$RUN_DIR/install.log" 2>&1
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
OPT_PY="$OPT_HOME/venv/bin/python"
MODEL_PATH="$OPT_HOME/models/sm120/model.pte"
WORKER_SRC="$OPT_HOME/workers"
TOK_DIR=$("$OPT_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")

INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
DMA_SO="$INSTALLED_DIR/libmuse_dma_stage.so"
sha256sum "$INSTALLED_BIN" "$DMA_SO" | tee "$RUN_DIR/worker_sha256.txt"

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$OPT_HOME/venv" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"

echo "[5080-v12] Pinned H2D/D2H bandwidth check:" | tee "$RUN_DIR/pcie_bw.txt"
python3 - <<'PY' | tee -a "$RUN_DIR/pcie_bw.txt" || echo "[5080-v12] NOTE: PCIe bw check skipped"
import time, torch
print("GPU:", torch.cuda.get_device_name(0))
for mb in (16, 64, 144, 256):
    n = (mb * 1024 * 1024) // 4
    h = torch.empty(n, dtype=torch.float32, pin_memory=True)
    d = torch.empty(n, dtype=torch.float32, device="cuda")
    iters = 30 if mb <= 64 else 12
    for _ in range(3):
        d.copy_(h, non_blocking=False)
        h.copy_(d, non_blocking=False)
    torch.cuda.synchronize()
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
    print(f"  {mb:4d} MiB: H2D={h2d:6.2f} GB/s  D2H={d2h:6.2f} GB/s")
PY

PAT_18MLP="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."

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
stop_server() {
  if [ -n "$ACTIVE_SESSION" ]; then
    timeout 30 "$NSYS_BIN" shutdown --session="$ACTIVE_SESSION" >/dev/null 2>&1 || true
    ACTIVE_SESSION=""
  fi
  if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    kill -TERM "$LAUNCH_PID" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$LAUNCH_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$LAUNCH_PID" 2>/dev/null || true
  fi
  cleanup_procs || true
  if [ -n "$LAUNCH_PID" ]; then
    wait "$LAUNCH_PID" 2>/dev/null || true
    LAUNCH_PID=""
  fi
  sleep 2
}
trap stop_server EXIT INT TERM

launch_5080() {
  local name="$1" tree="$2" use_nsys="$3"
  stop_server
  local log_file="$RUN_DIR/serve_${name}.log"
  local prefix=()
  if [ "$use_nsys" = "1" ]; then
    ACTIVE_SESSION="nsys_${name}_$$"
    prefix=(
      "$NSYS_BIN" launch
      --session-new="$ACTIVE_SESSION"
      --trace=cuda,nvtx,osrt
      --trace-fork-before-exec=true
      --cuda-graph-trace=node
    )
  fi
  env \
    LD_PRELOAD="$DMA_SO" \
    MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 MUSE_OPT_DMA_STAGE_EARLY_FORK=1 \
    MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_SLOT_MB=144 MUSE_OPT_DMA_STAGE_RING_SLOTS=2 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$PAT_18MLP" MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_MANAGED_PATTERNS="embed_tokens" MUSE_OPT_MANAGED_HOST_PREFERRED=1 \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft." MUSE_OPT_VRAM_RESERVE_MB=2400 \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    MUSE_OPT_TREE_VERIFY="$tree" MUSE_OPT_TREE_TEMP=1.0 MUSE_OPT_TREE_MAX_FRONTIER=0 \
    MUSE_OPT_SAM_IN_TREE=1 MUSE_OPT_SAM_DECODING=0 MUSE_OPT_SAM_SHARED_POOL=1 \
    MUSE_OPT_SAM_TREE_BRANCH=15 MUSE_OPT_SAM_MIN_MATCH=6 \
    MUSE_OPT_SAM_MAX_PROPOSALS=31 MUSE_OPT_SAM_PREEMPT_LEN=6 \
    MUSE_OPT_COALESCE_TEXT=1 \
    MUSE_OPT_CPU_DRAFT_SAMPLE=1 \
    MUSE_OPT_DRAFT_GRAPH_32=1 \
    MUSE_OPT_GRAPH_VERIFIER=1 \
    MUSE_OPT_PINNED_IO=1 \
    MUSE_OPT_STEP_TIMING=1 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_KV_MAX_COLUMNS=2 MUSE_OPT_KV_SINGLE_COL=1 MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 MALLOC_ARENA_MAX=2 \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 MUSE_OPT_KV_GROW_STEP_MB=256 \
    "${prefix[@]}" \
    "$OPT_PY" "$REPO_ROOT/scripts/serve_muse.py" \
      --model "$MODEL_PATH" --port "$PORT" --dflash --context 327680 \
      --concurrency 1 --prefix-cache-entries 0 \
      > "$log_file" 2>&1 &
  LAUNCH_PID=$!

  for i in $(seq 1 180); do
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "[5080-v12] ERROR: $name exited early" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[5080-v12] $name ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "[5080-v12] ERROR: $name timed out" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

run_32k_turn() {
  local turn="$1" max_toks="$2" sid="$3" out_json="$4"
  REPO_ROOT="$REPO_ROOT" PORT="$PORT" TURN="$turn" MAX_TOKS="$max_toks" SID="$sid" OUT_JSON="$out_json" \
    "$OPT_PY" - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import bench_256k_agent as b256

base = f"http://127.0.0.1:{os.environ['PORT']}"
turn = int(os.environ["TURN"])
max_toks = int(os.environ["MAX_TOKS"])
sid = os.environ["SID"]
parts, cur, idx = [], 0, 0
while cur < int(32000 * 3.6):
    c = b256._code_module_chunk(idx)
    parts.append(c)
    cur += len(c)
    idx += 1
t1_user = "\n".join(parts) + "\n\nSummarize the retry and batching constants in 2 concise sentences."
t1_reply_path = Path("/tmp/t1_reply.txt")
if turn == 1:
    msgs = [
        {"role": "system", "content": b256.SYSTEM_PROMPT},
        {"role": "user", "content": t1_user},
    ]
else:
    t1_reply = t1_reply_path.read_text(encoding="utf-8") if t1_reply_path.exists() else ""
    msgs = [
        {"role": "system", "content": b256.SYSTEM_PROMPT},
        {"role": "user", "content": t1_user},
        {"role": "assistant", "content": t1_reply},
        {"role": "user", "content": "Write a clean Python utility module implementing a retry scheduler with exponential backoff, jitter, and metrics counters using the patterns from the files above. Output detailed code and docstrings."},
    ]
res = b256._post_chat_sse(base, "glimmer_1_5", msgs, max_tokens=max_toks, reasoning_effort="low", timeout=600, session_id=sid)
if turn == 1:
    t1_reply_path.write_text(res.get("content") or "", encoding="utf-8")
summary = {k: res.get(k) for k in ("ttft_s", "total_s", "completion_tokens", "decode_tok_s", "prompt_tokens", "cached_tokens", "cache_hit_ratio", "vstep_ms", "acc_per_step")}
Path(os.environ["OUT_JSON"]).write_text(json.dumps(summary, indent=2) + "\n")
print(f"[turn] {os.environ['OUT_JSON']}:", summary, flush=True)
PY
}

export_and_analyze() {
  local cap="$1"
  local rep="/tmp/${cap}.nsys-rep"
  local sq="/tmp/${cap}.sqlite"
  local base="$PROFILES_DIR/${cap}"
  if [ ! -f "$rep" ]; then
    echo "[5080-v12] ERROR: missing $rep" >&2
    return 1
  fi
  echo "[5080-v12] Exporting $cap ($(du -h "$rep" | cut -f1))..."
  for rpt in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
    timeout 180 "$NSYS_BIN" stats --report "$rpt" --format csv "$rep" > "${base}_${rpt}.csv" 2>/dev/null || true
  done
  timeout 180 "$NSYS_BIN" export --type sqlite --force-overwrite true -o "$sq" "$rep"
  python3 "$REPO_ROOT/scripts/analyze_nsys_v12.py" "$sq" --label "$cap" --out "${base}_analysis.json"
  rm -f "$rep" "$sq"
}

# --- Arm 1: 5080_v12_tree64 ---
echo '[bench] {"step": 24, "stage": "arm1_5080_v12_tree64"}'
launch_5080 "5080_v12_tree64" 64 0
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
  --tag "5080_v12_tree64_bench" --out "$RUN_DIR/5080_v12_tree64/bench_muse.json"
"$OPT_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "5080_v12_tree64_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/5080_v12_tree64/agent_32k.json"
"$OPT_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
  --tiers "128k" --tokenizer "$TOK_DIR" \
  --max-tokens 256 --reasoning-effort low --timeout 900 \
  --out "$RUN_DIR/5080_v12_tree64/longctx_128k.json" || echo "[5080-v12] WARNING: 128k failed"
stop_server

# --- Arm 2: 5080_v12_tree32 ---
echo '[bench] {"step": 52, "stage": "arm2_5080_v12_tree32"}'
launch_5080 "5080_v12_tree32" 32 0
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
  --tag "5080_v12_tree32_bench" --out "$RUN_DIR/5080_v12_tree32/bench_muse.json"
"$OPT_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "5080_v12_tree32_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/5080_v12_tree32/agent_32k.json"
stop_server

# Pick faster 32K arm for nsys DMA-overlap capture
BEST_TREE=$(RUN_DIR="$RUN_DIR" python3 - <<'PY'
import json, os
from pathlib import Path
rd = Path(os.environ["RUN_DIR"])
def wall(arm):
    p = rd / arm / "agent_32k.json"
    if not p.exists():
        return 1e9
    d = json.loads(p.read_text())
    return float((d.get("summary") or d).get("total_wall_s", 1e9))
w64, w32 = wall("5080_v12_tree64"), wall("5080_v12_tree32")
print(32 if w32 < w64 else 64)
PY
)
echo "[5080-v12] Selected tree=${BEST_TREE} for nsys DMA-overlap capture"

# --- Stage 3: nsys DMA-overlap profile ---
echo '[bench] {"step": 74, "stage": "stage3_5080_nsys"}'
launch_5080 "5080_nsys_t${BEST_TREE}" "$BEST_TREE" 1
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 64 --temperature 0.0 \
  --tag "5080_warm_med" --out "$PROFILES_DIR/warm_med.json"

echo '[bench] {"step": 80, "stage": "cap_5080_med_decode"}'
timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o /tmp/5080_med_decode --force-overwrite=true
"$OPT_PY" "$REPO_ROOT/scripts/bench_muse.py" --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --cases "med_code" --reps 1 --warmup 0 --max-tokens-override 128 --temperature 0.0 \
  --tag "5080_med_decode" --out "$PROFILES_DIR/5080_med_decode_bench.json"
timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
export_and_analyze "5080_med_decode"

echo '[bench] {"step": 88, "stage": "cap_5080_32k_decode"}'
run_32k_turn 1 16 "prof_5080_32k" "$PROFILES_DIR/warm_5080_32k_t1.json"
timeout 60 "$NSYS_BIN" start --session="$ACTIVE_SESSION" --sample=none --cpuctxsw=none -o /tmp/5080_32k_decode --force-overwrite=true
run_32k_turn 2 128 "prof_5080_32k" "$PROFILES_DIR/5080_32k_decode_bench.json"
timeout 180 "$NSYS_BIN" stop --session="$ACTIVE_SESSION"
export_and_analyze "5080_32k_decode"
stop_server

# Aggregate summary.json
RUN_DIR="$RUN_DIR" BEST_TREE="$BEST_TREE" python3 - <<'PY'
import json, os
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
pdir = rd / "profiles"
out = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "pcie_bw": (rd / "pcie_bw.txt").read_text().strip() if (rd / "pcie_bw.txt").exists() else "",
    "worker_sha256": (rd / "worker_sha256.txt").read_text().strip() if (rd / "worker_sha256.txt").exists() else "",
    "best_tree": int(os.environ["BEST_TREE"]),
    "arms": {},
    "nsys": {},
    "dma_and_timing_logs": {},
}
for arm in ("5080_v12_tree64", "5080_v12_tree32"):
    ad = rd / arm
    rec = {}
    for fn in ("bench_muse.json", "agent_32k.json", "longctx_128k.json"):
        p = ad / fn
        if p.exists():
            rec[fn[:-5]] = json.loads(p.read_text())
    out["arms"][arm] = rec
for c in ("5080_med_decode", "5080_32k_decode"):
    ap = pdir / f"{c}_analysis.json"
    bp = pdir / f"{c}_bench.json"
    if ap.exists():
        out["nsys"][c] = {
            "analysis": json.loads(ap.read_text()),
            "bench": json.loads(bp.read_text()) if bp.exists() else None,
        }
for lf in sorted(rd.glob("serve_*.log")):
    lines = [
        ln for ln in lf.read_text(errors="ignore").splitlines()
        if any(tok in ln for tok in ("[muse-opt C18] timing", "[muse-opt C19] subtiming", "[muse-opt DMA] graph capture"))
    ]
    out["dma_and_timing_logs"][lf.stem] = lines[-25:]
(rd / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
print("[5080-v12] Wrote summary.json; best_tree=", out["best_tree"], "nsys=", list(out["nsys"].keys()))
PY
echo '[bench] {"step": 100, "stage": "done"}'

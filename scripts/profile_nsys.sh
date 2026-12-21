#!/usr/bin/env bash
# Startup-free, isolated Nsight Systems profiling for muse-inference via `nsys launch` / `start` / `stop`.
#
# Runs warmup FIRST (profiling paused) so model load, .so extraction, offgraph_kv growth, and
# CUDA graph captures finish BEFORE recording begins. Produces two clean reports per label:
#   <out_dir>/<label>_decode.{nsys-rep,csv}       -- isolated steady-state decode (med_code)
#   <out_dir>/<label>_prefill16k.{nsys-rep,csv}   -- isolated 16k cold prefill (-> 8 tok)
#
# Usage:
#   bash scripts/profile_nsys.sh <out_dir> <label> <decode_tokens> [extra serve_muse.py flags...]
#   bash scripts/profile_nsys.sh --ncu-probe <out_dir>
set -euo pipefail

MUSE_PY="${MUSE_PY:-/opt/venvs/muse/bin/python}"
PORT="${MUSE_PORT:-8000}"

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

find_ncu() {
  if command -v ncu >/dev/null 2>&1; then
    command -v ncu
    return 0
  fi
  for cand in /usr/local/cuda*/bin/ncu /opt/nvidia/nsight-compute*/*/ncu /opt/nvidia/nsight-compute*/bin/ncu; do
    if [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

cleanup_procs() {
  python - <<'PY'
import os, signal, time

def matching_pids():
    me = os.getpid()
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == me:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="ignore")
        except OSError:
            continue
        if "serve_muse.py" in cmd or "muse_glimmer_batching_worker" in cmd or "muse-inference serve" in cmd:
            pids.append(pid)
    return pids

for sig in (signal.SIGTERM, signal.SIGKILL):
    pids = matching_pids()
    if not pids:
        break
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
    deadline = time.time() + (10 if sig == signal.SIGTERM else 3)
    while time.time() < deadline and matching_pids():
        time.sleep(0.5)
PY
}

if [ "${1:-}" = "--ncu-probe" ]; then
  OUT_DIR="${2:?OUT_DIR required}"
  mkdir -p "$OUT_DIR"
  PROBE_TXT="$OUT_DIR/ncu_probe.txt"
  {
    echo "=== NCU PROBE $(date -u +%FT%TZ) ==="
    if ! NCU_BIN=$(find_ncu); then
      echo "ncu binary not found"
      exit 0
    fi
    echo "ncu: $NCU_BIN"
    "$NCU_BIN" --version || true
    echo "--- running trivial kernel probe ---"
    "$NCU_BIN" --target-processes all --launch-count 1 --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed \
      python -c "import torch; x = torch.randn(1024, device='cuda'); y = x + 1.0; torch.cuda.synchronize(); print('ok', float(y[0]))" 2>&1 || true
  } > "$PROBE_TXT" 2>&1
  cat "$PROBE_TXT"
  exit 0
fi

OUT_DIR="${1:?OUT_DIR required}"
LABEL="${2:?LABEL required}"
DECODE_TOKS="${3:?DECODE_TOKS required}"
shift 3 || true
EXTRA_FLAGS=("$@")

mkdir -p "$OUT_DIR"
DEC_BASE="$OUT_DIR/${LABEL}_decode"
PRE_BASE="$OUT_DIR/${LABEL}_prefill16k"

if [ -f "${DEC_BASE}_cuda_gpu_kern_sum.csv" ] && [ -f "${PRE_BASE}_cuda_gpu_kern_sum.csv" ]; then
  echo "[profile_nsys] ${LABEL} CSVs already exist; skipping."
  exit 0
fi

if ! NSYS_BIN=$(find_nsys); then
  echo "[profile_nsys] WARNING: nsys not available; skipping $LABEL" | tee "$OUT_DIR/${LABEL}_skipped.txt"
  exit 0
fi

SESSION="muse_${LABEL}_$$"
LAUNCH_PID=""

cleanup() {
  if [ -n "${NSYS_BIN:-}" ]; then
    timeout 30 "$NSYS_BIN" shutdown --session="$SESSION" >/dev/null 2>&1 || true
  fi
  cleanup_procs || true
  if [ -n "${LAUNCH_PID:-}" ]; then
    wait "$LAUNCH_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[profile_nsys] launching session=$SESSION ($LABEL): $MUSE_PY scripts/serve_muse.py --port $PORT ${EXTRA_FLAGS[*]:-}"
"$NSYS_BIN" launch \
  --session-new="$SESSION" \
  --trace=cuda,nvtx,osrt \
  --trace-fork-before-exec=true \
  --cuda-graph-trace=node \
  "$MUSE_PY" scripts/serve_muse.py --port "$PORT" "${EXTRA_FLAGS[@]}" > "$OUT_DIR/${LABEL}_serve.log" 2>&1 &
LAUNCH_PID=$!

READY=0
for i in $(seq 1 120); do
  if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "[profile_nsys] ERROR: nsys launch exited early; tail of log:" >&2
    tail -n 60 "$OUT_DIR/${LABEL}_serve.log" >&2 || true
    exit 1
  fi
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
    echo "[profile_nsys] server ready after ~$((i * 2))s"
    READY=1
    break
  fi
  sleep 2
done

if [ "$READY" -ne 1 ]; then
  echo "[profile_nsys] ERROR: server did not become ready; tail of log:" >&2
  tail -n 60 "$OUT_DIR/${LABEL}_serve.log" >&2 || true
  exit 1
fi

echo "[profile_nsys] running unprofiled warmup (med_code + long_ctx_16k) to stabilize KV pool & CUDA graphs..."
python scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "med_code" \
  --reps 1 --warmup 0 --max-tokens-override 64 \
  --tag "nsys-warmup-${LABEL}-med" \
  --out "$OUT_DIR/${LABEL}_warmup_med.json"
python scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "long_ctx_16k" \
  --reps 1 --warmup 0 --max-tokens-override 16 \
  --tag "nsys-warmup-${LABEL}-16k" \
  --out "$OUT_DIR/${LABEL}_warmup_16k.json"

# Capture 1: Isolated steady-state decode (med_code -> DECODE_TOKS)
if [ ! -f "${DEC_BASE}_cuda_gpu_kern_sum.csv" ]; then
  echo "[profile_nsys] capture 1: ${LABEL}_decode (${DECODE_TOKS} tok)..."
  timeout 60 "$NSYS_BIN" start --session="$SESSION" --sample=none --cpuctxsw=none \
    -o "$DEC_BASE" --force-overwrite=true
  python scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" \
    --cases "med_code" \
    --reps 1 --warmup 0 --max-tokens-override "$DECODE_TOKS" \
    --tag "nsys-${LABEL}-decode" \
    --out "$OUT_DIR/${LABEL}_decode_bench.json"
  timeout 180 "$NSYS_BIN" stop --session="$SESSION" || echo "[profile_nsys] WARNING: nsys stop decode returned nonzero"
fi

# Capture 2: Isolated 16k cold prefill (long_ctx_16k -> 8 tok)
if [ ! -f "${PRE_BASE}_cuda_gpu_kern_sum.csv" ]; then
  echo "[profile_nsys] capture 2: ${LABEL}_prefill16k (16k -> 8 tok)..."
  timeout 60 "$NSYS_BIN" start --session="$SESSION" --sample=none --cpuctxsw=none \
    -o "$PRE_BASE" --force-overwrite=true
  python scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" \
    --cases "long_ctx_16k" \
    --reps 1 --warmup 0 --max-tokens-override 8 \
    --tag "nsys-${LABEL}-prefill16k" \
    --out "$OUT_DIR/${LABEL}_prefill16k_bench.json"
  timeout 180 "$NSYS_BIN" stop --session="$SESSION" || echo "[profile_nsys] WARNING: nsys stop prefill16k returned nonzero"
fi

echo "[profile_nsys] shutting down nsys session=$SESSION and cleaning worker PIDs..."
timeout 30 "$NSYS_BIN" shutdown --session="$SESSION" >/dev/null 2>&1 || true
cleanup_procs || true
wait "$LAUNCH_PID" 2>/dev/null || true
LAUNCH_PID=""
trap - EXIT INT TERM

for BASE in "$DEC_BASE" "$PRE_BASE"; do
  REP="${BASE}.nsys-rep"
  if [ -f "$REP" ]; then
    echo "[profile_nsys] report ready: $REP ($(du -h "$REP" | cut -f1))"
    for rpt in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
      timeout 180 "$NSYS_BIN" stats --report "$rpt" --format csv "$REP" \
        > "${BASE}_${rpt}.csv" 2>"${BASE}_${rpt}.err" || true
      [ -s "${BASE}_${rpt}.err" ] || rm -f "${BASE}_${rpt}.err"
    done
    if [ -s "${BASE}_cuda_gpu_kern_sum.csv" ]; then
      echo "=== TOP 15 KERNELS: $(basename "$BASE") ==="
      head -n 16 "${BASE}_cuda_gpu_kern_sum.csv" || true
    fi
  else
    echo "[profile_nsys] WARNING: missing $REP" | tee "${BASE}_missing.txt"
  fi
done

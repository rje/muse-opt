#!/usr/bin/env bash
# Profile muse-inference serve (and its native C++ muse_glimmer_batching_worker subprocess) with Nsight Systems.
#
# Usage:
#   bash scripts/profile_nsys.sh <out_dir> <label> [extra muse-inference serve flags...]
#   bash scripts/profile_nsys.sh --ncu-probe <out_dir>
set -euo pipefail

MUSE_BIN="${MUSE_BIN:-/opt/venvs/muse/bin/muse-inference}"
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
shift 2 || true
EXTRA_FLAGS=("$@")

mkdir -p "$OUT_DIR"
REPORT_BASE="$OUT_DIR/$LABEL"
if [ -f "${REPORT_BASE}_cuda_gpu_kern_sum.csv" ]; then
  echo "[profile_nsys] ${REPORT_BASE}_cuda_gpu_kern_sum.csv already exists; skipping."
  exit 0
fi

if ! NSYS_BIN=$(find_nsys); then
  echo "[profile_nsys] WARNING: nsys not available; skipping $LABEL" | tee "$OUT_DIR/${LABEL}_skipped.txt"
  exit 0
fi

echo "[profile_nsys] starting nsys profile ($LABEL) with: $MUSE_BIN serve --port $PORT ${EXTRA_FLAGS[*]:-}"
"$NSYS_BIN" profile \
  --trace=cuda,nvtx,osrt \
  --trace-fork-before-exec=true \
  --cuda-graph-trace=node \
  --sample=none \
  --cpuctxsw=none \
  -o "$REPORT_BASE" \
  --force-overwrite=true \
  "$MUSE_BIN" serve --port "$PORT" "${EXTRA_FLAGS[@]}" > "$OUT_DIR/${LABEL}_serve.log" 2>&1 &
NSYS_PID=$!

cleanup() {
  if [ -n "${NSYS_PID:-}" ] && kill -0 "$NSYS_PID" 2>/dev/null; then
    echo "[profile_nsys] sending SIGTERM to nsys wrapper (pid=$NSYS_PID)..."
    kill -TERM "$NSYS_PID" 2>/dev/null || true
    # Wait up to 90s for nsys to finalize .nsys-rep cleanly; do NOT SIGKILL early.
    for _ in $(seq 1 45); do
      kill -0 "$NSYS_PID" 2>/dev/null || break
      sleep 2
    done
    wait "$NSYS_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

READY=0
for i in $(seq 1 120); do
  if ! kill -0 "$NSYS_PID" 2>/dev/null; then
    echo "[profile_nsys] ERROR: nsys/server exited early; tail of log:"
    tail -n 60 "$OUT_DIR/${LABEL}_serve.log" || true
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
  echo "[profile_nsys] ERROR: server did not become ready; tail of log:"
  tail -n 60 "$OUT_DIR/${LABEL}_serve.log" || true
  exit 1
fi

echo "[profile_nsys] sending compact profile workload (warmup + med_code + long_ctx_16k)..."
python scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "med_code" \
  --reps 1 \
  --warmup 1 \
  --max-tokens-override 128 \
  --tag "nsys-${LABEL}-med" \
  --out "$OUT_DIR/${LABEL}_med_bench.json"

python scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "long_ctx_16k" \
  --reps 1 \
  --warmup 0 \
  --max-tokens-override 64 \
  --tag "nsys-${LABEL}-16k" \
  --out "$OUT_DIR/${LABEL}_16k_bench.json"

echo "[profile_nsys] stopping server cleanly to finalize ${REPORT_BASE}.nsys-rep..."
# Find child muse-inference process so it shuts down cleanly and lets nsys flush.
pkill -TERM -P "$NSYS_PID" 2>/dev/null || kill -TERM "$NSYS_PID" 2>/dev/null || true
for _ in $(seq 1 60); do
  kill -0 "$NSYS_PID" 2>/dev/null || break
  sleep 2
done
wait "$NSYS_PID" 2>/dev/null || true
NSYS_PID=""
trap - EXIT INT TERM

if [ -f "${REPORT_BASE}.nsys-rep" ]; then
  echo "[profile_nsys] report created: $(du -h "${REPORT_BASE}.nsys-rep" | cut -f1)"
  for rpt in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
    "$NSYS_BIN" stats --report "$rpt" --format csv "${REPORT_BASE}.nsys-rep" \
      > "${REPORT_BASE}_${rpt}.csv" 2>"${REPORT_BASE}_${rpt}.err" || true
    # Drop empty stderr files.
    [ -s "${REPORT_BASE}_${rpt}.err" ] || rm -f "${REPORT_BASE}_${rpt}.err"
  done
  ls -lh "$OUT_DIR" | grep "$LABEL" || true
else
  echo "[profile_nsys] WARNING: ${REPORT_BASE}.nsys-rep was not produced" | tee "$OUT_DIR/${LABEL}_missing.txt"
fi

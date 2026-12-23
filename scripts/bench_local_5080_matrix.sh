#!/usr/bin/env bash
# Reusable single-config benchmark runner for local RTX 5080 (PCIe Gen5 x16).
# Usage:
#   bash scripts/bench_local_5080_matrix.sh <label> <out_dir> [env overrides...]
# Example:
#   DMA_SO=.../libmuse_dma_stage.v2.so GRAPH_PF=1 PROFILE=fast-128k \
#     bash scripts/bench_local_5080_matrix.sh fast128k_gpf1 /mnt/data/muse-opt/runs/local-5080/gpf1
set -euo pipefail

LABEL="${1:?label required}"
OUT_DIR="${2:?out_dir required}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MUSE_VENV="${MUSE_VENV:-/mnt/data/muse-opt/venvs/muse}"
MUSE_PY="$MUSE_VENV/bin/python"
export HF_HOME="${HF_HOME:-/mnt/data/muse-opt/cache/hf}"
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.execstack=2}"
PORT="${MUSE_PORT:-8000}"

PROFILE="${PROFILE:-fast-128k}"
CONTEXT="${CONTEXT:-}"
PREFIX_CACHE="${PREFIX_CACHE:-}"
HM_PATTERNS="${HM_PATTERNS:-}"
DMA_SO="${DMA_SO:-/mnt/data/muse-opt/artifacts/workers/libmuse_dma_stage.so}"
USE_DMA="${USE_DMA:-1}"
GRAPH_PF="${GRAPH_PF:-1}"
DMA_EARLY_FORK="${DMA_EARLY_FORK:-1}"
DMA_SLOT_MB="${DMA_SLOT_MB:-144}"
DMA_SLOT_MBS="${DMA_SLOT_MBS:-}"
DMA_RING_SLOTS="${DMA_RING_SLOTS:-2}"
USE_ASYNC="${USE_ASYNC:-1}"
USE_LOOKUP="${USE_LOOKUP:-1}"
LOOKUP_PROPOSALS="${LOOKUP_PROPOSALS:-15}"
VRAM_RESERVE_MB="${VRAM_RESERVE_MB:-2800}"
VRAM_CAP_MB="${VRAM_CAP_MB:-0}"
KV_MAX_COLUMNS="${KV_MAX_COLUMNS:-3}"
KV_SINGLE_COL="${KV_SINGLE_COL:-0}"
MEMPOOL_RELEASE_MB="${MEMPOOL_RELEASE_MB:-}"
MANAGED_PATTERNS="${MANAGED_PATTERNS:-}"
MANAGED_HOST_PREFERRED="${MANAGED_HOST_PREFERRED:-0}"
MALLOC_ARENA_MAX_VAL="${MALLOC_ARENA_MAX_VAL:-}"
INPLACE_REWIND="${INPLACE_REWIND:-0}"
KV_VRAM_BUDGET_MB="${KV_VRAM_BUDGET_MB:-256}"
KV_GROW_STEP_MB="${KV_GROW_STEP_MB:-256}"
MAX_PREFILL_CHUNK="${MAX_PREFILL_CHUNK:-512}"
MAX_DRAFT_CHUNK="${MAX_DRAFT_CHUNK:-512}"
MODEL_ARG="${MODEL_ARG:-}"
RUN_BENCH_MUSE="${RUN_BENCH_MUSE:-1}"
BENCH_CASES="${BENCH_CASES:-short_cold,reasoning_cold,med_code,long_ctx_16k,long_ctx_32k}"
BENCH_REPS="${BENCH_REPS:-2}"
RUN_AGENT="${RUN_AGENT:-1}"
AGENT_INIT="${AGENT_INIT:-16000}"
RUN_EDIT="${RUN_EDIT:-1}"
RUN_NSYS="${RUN_NSYS:-0}"

case "$PROFILE" in
  balanced-256k)
    : "${CONTEXT:=327680}"
    : "${PREFIX_CACHE:=0}"
    : "${HM_PATTERNS:=embed_tokens,lm_head,layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.}"
    ;;
  fast-128k)
    : "${CONTEXT:=131072}"
    : "${PREFIX_CACHE:=1}"
    : "${HM_PATTERNS:=embed_tokens,lm_head,layers.3.mlp.,layers.7.mlp.,layers.11.mlp.,layers.15.mlp.,layers.19.mlp.,layers.23.mlp.,layers.27.mlp.,layers.31.mlp.,layers.35.mlp.,layers.39.mlp.,layers.43.mlp.,layers.47.mlp.}"
    ;;
  custom)
    : "${CONTEXT:=131072}"
    : "${PREFIX_CACHE:=1}"
    [ -n "$HM_PATTERNS" ] || { echo "HM_PATTERNS required for custom profile" >&2; exit 2; }
    ;;
  *)
    echo "Unknown PROFILE=$PROFILE" >&2; exit 2
    ;;
esac

mkdir -p "$OUT_DIR"
NATIVE_DIR=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')).parent)")
export LD_LIBRARY_PATH="$NATIVE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SERVER_PID=""
VRAM_PID=""
stop_all() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  # Ensure no stray worker child holds VRAM (never use pkill -f, which matches bash -c wrappers!)
  if [ -n "$SERVER_PID" ]; then
    pkill -P "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -x muse_glimmer_ba 2>/dev/null || true
  SERVER_PID=""
  VRAM_PID=""
}
trap stop_all EXIT

PRELOAD_ENV=()
if [ "$USE_DMA" = "1" ] && [ -f "$DMA_SO" ]; then
  PRELOAD_ENV=(LD_PRELOAD="$DMA_SO" MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1 MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH="$GRAPH_PF" MUSE_OPT_DMA_STAGE_EARLY_FORK="$DMA_EARLY_FORK" MUSE_OPT_DMA_STAGE_SLOT_MB="$DMA_SLOT_MB" MUSE_OPT_DMA_STAGE_SLOT_MBS="$DMA_SLOT_MBS" MUSE_OPT_DMA_STAGE_RING_SLOTS="$DMA_RING_SLOTS")
else
  PRELOAD_ENV=(MUSE_OPT_DMA_STAGE=0)
fi

EXTRA_MODEL=()
[ -n "$MODEL_ARG" ] && EXTRA_MODEL=(--model "$MODEL_ARG")

LOG="$OUT_DIR/serve_${LABEL}.log"
VRAM_LOG="$OUT_DIR/vram_${LABEL}.csv"
CMD=(
  env
  "${PRELOAD_ENV[@]}"
  MUSE_OPT_ASYNC_GRAPH_EXEC="$USE_ASYNC"
  MUSE_OPT_INPLACE_REWIND="$INPLACE_REWIND"
  MUSE_OPT_PROMPT_LOOKUP="$USE_LOOKUP"
  MUSE_OPT_LOOKUP_PROPOSALS="$LOOKUP_PROPOSALS"
  MUSE_OPT_MAX_PREFILL_CHUNK="$MAX_PREFILL_CHUNK"
  MUSE_OPT_MAX_DRAFT_CHUNK="$MAX_DRAFT_CHUNK"
  MUSE_OPT_HOST_MAPPED_PATTERNS="$HM_PATTERNS"
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0"
  MUSE_OPT_MANAGED_PATTERNS="$MANAGED_PATTERNS"
  MUSE_OPT_MANAGED_HOST_PREFERRED="$MANAGED_HOST_PREFERRED"
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft."
  MUSE_OPT_VRAM_RESERVE_MB="$VRAM_RESERVE_MB"
  MUSE_OPT_VRAM_CAP_MB="$VRAM_CAP_MB"
  MUSE_OPT_KV_MAX_COLUMNS="$KV_MAX_COLUMNS"
  MUSE_OPT_KV_SINGLE_COL="$KV_SINGLE_COL"
  MUSE_OPT_MEMPOOL_RELEASE_MB="$MEMPOOL_RELEASE_MB"
  ${MALLOC_ARENA_MAX_VAL:+MALLOC_ARENA_MAX="$MALLOC_ARENA_MAX_VAL"}
  MUSE_OPT_KV_VRAM_BUDGET_MB="$KV_VRAM_BUDGET_MB"
  MUSE_OPT_KV_GROW_STEP_MB="$KV_GROW_STEP_MB"
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1
  MUSE_OPT_KV_MANAGED_FALLBACK=1
  "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py"
  "${EXTRA_MODEL[@]}"
  --dflash
  --port "$PORT"
  --context "$CONTEXT"
  --concurrency 1
  --prefix-cache-entries "$PREFIX_CACHE"
)

if [ "$RUN_NSYS" = "1" ]; then
  NSYS_OUT="$OUT_DIR/nsys_${LABEL}"
  echo "[5080] Launching $LABEL under nsys -> $NSYS_OUT.nsys-rep"
  nsys profile -o "$NSYS_OUT" --force-overwrite=true --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    "${CMD[@]}" > "$LOG" 2>&1 &
else
  echo "[5080] Launching $LABEL (profile=$PROFILE ctx=$CONTEXT pcache=$PREFIX_CACHE gpf=$GRAPH_PF K=$LOOKUP_PROPOSALS resv=$VRAM_RESERVE_MB)"
  "${CMD[@]}" > "$LOG" 2>&1 &
fi
SERVER_PID=$!

# Sample VRAM + worker host RAM (VmRSS/VmHWM/VmPin/VmLck) peak at 1s intervals
(
  echo "ts,mem_used_mib,mem_free_mib,pcie_gen,pcie_width,vm_rss_mib,vm_hwm_mib,vm_pin_mib,vm_lck_mib"
  while true; do
    g=$(nvidia-smi --query-gpu=timestamp,memory.used,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null || echo ",,,,")
    wpid=$(pgrep -x muse_glimmer_ba 2>/dev/null | sed -n '1p' || true)
    rss=""; hwm=""; pin=""; lck=""
    if [ -n "$wpid" ] && [ -r "/proc/$wpid/status" ]; then
      rss=$(awk '/^VmRSS:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
      hwm=$(awk '/^VmHWM:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
      pin=$(awk '/^VmPin:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
      lck=$(awk '/^VmLck:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
    fi
    echo "$g,$rss,$hwm,$pin,$lck"
    sleep 1
  done
) > "$VRAM_LOG" 2>/dev/null &
VRAM_PID=$!

READY=0
for i in $(seq 1 240); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[5080] $LABEL ready in ${i}s"
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[5080] ERROR: $LABEL died during startup" >&2
    tail -n 60 "$LOG" >&2 || true
    exit 1
  fi
  sleep 1
done
[ "$READY" = "1" ] || { echo "[5080] ERROR: $LABEL timed out waiting for /v1/models" >&2; tail -n 60 "$LOG" >&2 || true; exit 1; }

if [ "$RUN_BENCH_MUSE" = "1" ]; then
  "$MUSE_PY" "$REPO_ROOT/scripts/bench_muse.py" \
    --tag "$LABEL" --model glimmer_1_5 --base-url "http://127.0.0.1:${PORT}" \
    --source real --cases "$BENCH_CASES" --reps "$BENCH_REPS" \
    --max-tokens-override 512 --temperature 0.0 \
    --out "$OUT_DIR/bench_${LABEL}.json"
fi

if [ "$RUN_EDIT" = "1" ]; then
  "$MUSE_PY" "$REPO_ROOT/scripts/bench_code_edit_lookup.py" \
    --base-url "http://127.0.0.1:${PORT}" --model glimmer_1_5 --reps 2 \
    --out "$OUT_DIR/edit_${LABEL}.json"
fi

if [ "$RUN_AGENT" = "1" ]; then
  "$MUSE_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
    --tag "$LABEL" --model glimmer_1_5 --base-url "http://127.0.0.1:${PORT}" \
    --repo-dir "$REPO_ROOT" --initial-tokens "$AGENT_INIT" \
    --out "$OUT_DIR/agent_${LABEL}.json"
fi

stop_all
echo "[5080] $LABEL DMA/stats:"
grep -E "muse-opt DMA|allocated|managed|host.mapped|OOM|ERROR" "$LOG" | tail -n 25 || true
python3 - <<PY
import csv
p = "$VRAM_LOG"
rows = list(csv.DictReader(open(p)))
if rows:
    peak = max(int(r["mem_used_mib"].strip()) for r in rows if (r.get("mem_used_mib") or "").strip().isdigit())
    gens = sorted({r["pcie_gen"].strip() for r in rows if (r.get("pcie_gen") or "").strip().isdigit()})
    rss = max((int(r["vm_rss_mib"].strip()) for r in rows if (r.get("vm_rss_mib") or "").strip().isdigit()), default=0)
    hwm = max((int(r["vm_hwm_mib"].strip()) for r in rows if (r.get("vm_hwm_mib") or "").strip().isdigit()), default=0)
    pin = max((int(r["vm_pin_mib"].strip()) for r in rows if (r.get("vm_pin_mib") or "").strip().isdigit()), default=0)
    print(f"[5080] $LABEL peak_vram_mib={peak} vm_rss_mib={rss} vm_hwm_mib={hwm} vm_pin_mib={pin} pcie_gens={gens}")
PY

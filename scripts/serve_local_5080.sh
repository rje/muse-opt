#!/usr/bin/env bash
# Turnkey local RTX 5080 (16 GB) launcher for Muse Glimmer 1.5 using workers/c9
# (stock Meta cuda-nvfp4-text model + libmuse_dma_stage.so interleaved async double-buffered
# DMA staging + async CUDA graph replay + Hybrid Prompt-Lookup + DFlash-2 + KV_MAX_COLUMNS=3).
#
# Profiles (verified in exp-16gb-c7-v3 on PCIe Gen5 x16 RTX 5080):
#   balanced-256k (default) -- 24/24 needles up to 241K tokens, 0 OOM, 3,153 tok/s 32K prefill
#                              (--context 327680, 16 interleaved MLPs, prefix_cache=0)
#   fast-128k               -- fastest short/16K/code-edit: 53.3 tok/s short, 112.8 tok/s edit,
#                              9.75s 16K prefill, 96.0% GSM8K (--context 131072, 12 interleaved MLPs)
#   deep-512k               -- 512K headroom (--context 524288, 18 interleaved MLPs, prefix_cache=0)
#
# Usage:
#   bash scripts/serve_local_5080.sh [--profile balanced-256k|fast-128k|deep-512k]
#                                    [--port 8000]
#                                    [--worker-dir /mnt/data/muse-opt/artifacts/workers]
#                                    [--venv /opt/venvs/muse]
#                                    [--prefix-cache-entries N]
#                                    [--lookup-proposals N]  # default 15; try 31 for code edits
#                                    [--no-async]
#                                    [--no-dma]
#                                    [--no-lookup]
#                                    [--check-pcie]
#                                    [--skip-deploy]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="balanced-256k"
PORT=8000
WORKER_DIR="/mnt/data/muse-opt/artifacts/workers"
MUSE_VENV="/opt/venvs/muse"
PREFIX_CACHE_OVERRIDE=""
USE_DMA=1
USE_LOOKUP=1
USE_ASYNC=1
LOOKUP_PROPOSALS=15
CHECK_PCIE=0
SKIP_DEPLOY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)
      PROFILE="${2:?--profile requires a value}"
      shift 2
      ;;
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --worker-dir)
      WORKER_DIR="${2:?--worker-dir requires a path}"
      shift 2
      ;;
    --venv)
      MUSE_VENV="${2:?--venv requires a path}"
      shift 2
      ;;
    --prefix-cache-entries)
      PREFIX_CACHE_OVERRIDE="${2:?--prefix-cache-entries requires an integer}"
      shift 2
      ;;
    --lookup-proposals)
      LOOKUP_PROPOSALS="${2:?--lookup-proposals requires an integer}"
      shift 2
      ;;
    --no-async)
      USE_ASYNC=0
      shift
      ;;
    --no-dma)
      USE_DMA=0
      shift
      ;;
    --no-lookup)
      USE_LOOKUP=0
      shift
      ;;
    --check-pcie)
      CHECK_PCIE=1
      shift
      ;;
    --skip-deploy)
      SKIP_DEPLOY=1
      shift
      ;;
    -h|--help)
      sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

MUSE_PY="$MUSE_VENV/bin/python"
if [ ! -x "$MUSE_PY" ]; then
  echo "[serve_local_5080] ERROR: Python not found at $MUSE_PY (pass --venv)" >&2
  exit 1
fi

echo "[serve_local_5080] GPU / PCIe link:"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true
PCIE_GEN=$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)
PCIE_WIDTH=$(nvidia-smi --query-gpu=pcie.link.width.current --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)
if [ -n "$PCIE_GEN" ] && [ "$PCIE_GEN" != "5" ]; then
  echo "[serve_local_5080] WARNING: GPU is at PCIe Gen${PCIE_GEN} x${PCIE_WIDTH} (idle link power-save can report Gen1/2; verify under load with --check-pcie)." >&2
fi

if [ "$CHECK_PCIE" = "1" ]; then
  echo "[serve_local_5080] Running pinned H2D/D2H bandwidth check..."
  "$MUSE_PY" - <<'PY'
import time, torch
print("GPU:", torch.cuda.get_device_name(0))
for mb in (16, 64, 256, 512):
    n = (mb * 1024 * 1024) // 4
    h = torch.empty(n, dtype=torch.float32, pin_memory=True)
    d = torch.empty(n, dtype=torch.float32, device="cuda")
    iters = 30 if mb <= 64 else 10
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
fi

case "$PROFILE" in
  balanced-256k)
    CONTEXT=327680
    PREFIX_CACHE_ENTRIES=0
    HM_PATTERNS="embed_tokens,lm_head,layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp."
    ;;
  fast-128k)
    CONTEXT=131072
    PREFIX_CACHE_ENTRIES=1
    HM_PATTERNS="embed_tokens,lm_head,layers.3.mlp.,layers.7.mlp.,layers.11.mlp.,layers.15.mlp.,layers.19.mlp.,layers.23.mlp.,layers.27.mlp.,layers.31.mlp.,layers.35.mlp.,layers.39.mlp.,layers.43.mlp.,layers.47.mlp."
    ;;
  deep-512k)
    CONTEXT=524288
    PREFIX_CACHE_ENTRIES=0
    HM_PATTERNS="embed_tokens,lm_head,layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
    ;;
  *)
    echo "[serve_local_5080] ERROR: unknown profile '$PROFILE' (expected balanced-256k|fast-128k|deep-512k)" >&2
    exit 2
    ;;
esac

[ -n "$PREFIX_CACHE_OVERRIDE" ] && PREFIX_CACHE_ENTRIES="$PREFIX_CACHE_OVERRIDE"

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

if [ "$SKIP_DEPLOY" != "1" ]; then
  if [ ! -f "$WORKER_DIR/muse_glimmer_batching_worker" ]; then
    echo "[serve_local_5080] ERROR: worker binary not found in $WORKER_DIR" >&2
    exit 1
  fi
  echo "[serve_local_5080] Deploying workers/c9 from $WORKER_DIR -> $INSTALLED_DIR"
  cp -p "$WORKER_DIR/muse_glimmer_batching_worker" "$INSTALLED_BIN"
  chmod +x "$INSTALLED_BIN"
  for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
    [ -f "$WORKER_DIR/$so" ] && cp -p "$WORKER_DIR/$so" "$INSTALLED_DIR/$so" || true
  done
fi

DMA_SO="$INSTALLED_DIR/libmuse_dma_stage.so"
export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"

PRELOAD_ENV=()
if [ "$USE_DMA" = "1" ] && [ -f "$DMA_SO" ]; then
  PRELOAD_ENV=(LD_PRELOAD="$DMA_SO" MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1)
else
  PRELOAD_ENV=(MUSE_OPT_DMA_STAGE=0)
fi

echo "[serve_local_5080] Launching profile=$PROFILE context=$CONTEXT port=$PORT prefix_cache=$PREFIX_CACHE_ENTRIES dma=$USE_DMA async=$USE_ASYNC lookup=$USE_LOOKUP(K=$LOOKUP_PROPOSALS)"
exec env \
  "${PRELOAD_ENV[@]}" \
  MUSE_OPT_ASYNC_GRAPH_EXEC="$USE_ASYNC" \
  MUSE_OPT_PROMPT_LOOKUP="$USE_LOOKUP" \
  MUSE_OPT_LOOKUP_PROPOSALS="$LOOKUP_PROPOSALS" \
  MUSE_OPT_MAX_PREFILL_CHUNK=512 \
  MUSE_OPT_MAX_DRAFT_CHUNK=512 \
  MUSE_OPT_HOST_MAPPED_PATTERNS="$HM_PATTERNS" \
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
  MUSE_OPT_VRAM_RESERVE_MB=2800 \
  MUSE_OPT_KV_MAX_COLUMNS=3 \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_KV_GROW_STEP_MB=256 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  MUSE_OPT_KV_MANAGED_FALLBACK=1 \
  "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py" \
    --port "$PORT" \
    --dflash \
    --context "$CONTEXT" \
    --concurrency 1 \
    --prefix-cache-entries "$PREFIX_CACHE_ENTRIES"

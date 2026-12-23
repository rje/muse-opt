#!/usr/bin/env bash
# Turnkey <=10 GB VRAM launcher for Muse Glimmer 1.5 on 12 GB consumer GPUs
# (RTX 5070 12 GB on cuda-nvfp4-text; same interleaved layer patterns also work on
# sm_86/sm_89 RTX 3060 / 4070 / 4070 Super / 4070 Ti 12 GB with cuda-int4-text / d1-v7,
# which is ~1.6 GB smaller and fits even more MLPs in VRAM).
#
# Strict peak VRAM ceiling: <= 10,240 MiB (10.0 GiB), leaving ~2.0 GiB for OS/compositor/driver.
# Uses workers/c10 (in-place session KV rewind, cols=2 always, hard MUSE_OPT_VRAM_CAP_MB)
# + libmuse_dma_stage.so v3 (early graph-start fork, 2x144 MiB ring) + keep_lm_head.
#
# Verified on PCIe Gen5 x16 RTX 5080 (57.74 GB/s H2D, VRAM_CAP_MB=9600, 0 OOM, bit-exact):
#   balanced-128k (default) -- 44 interleaved MLPs (lm_head IN VRAM), peak 9,570 MiB @ 23K,
#                              176.1 ms/step, 21.85 tok/s agent, 64.7/59.2 tok/s code_edit,
#                              5.63s cold / 1.12s cached TTFT (80.1% hit, --context 131072)
#   fast-64k                -- 42 interleaved MLPs (lm_head IN VRAM), peak 10,000 MiB @ 23K,
#                              168.2 ms/step, 23.69 tok/s agent, 67.7/61.9 tok/s code_edit,
#                              5.39s cold / 1.08s cached TTFT (80.1% hit, --context 65536)
#   deep-256k               -- 46 interleaved MLPs (lm_head IN VRAM), peak 9,266 MiB @ 40K,
#                              183.9 ms/step, 19.63 tok/s 32K->40K agent, 62.0/56.7 tok/s edit,
#                              12.05s cold / 1.24s cached TTFT (81.5% hit, --context 262144)
#
# Note on PCIe scaling:
#   - PCIe Gen5 x16 (~55-58 GB/s, RTX 5070): expect ~19-24 tok/s normal, ~57-68 tok/s edits.
#   - PCIe Gen4 x16 (~25-27 GB/s, RTX 3060/4070): expect ~2x higher vstep (bandwidth-bound).
#
# Usage:
#   bash scripts/serve_local_12gb.sh [--profile balanced-128k|fast-64k|deep-256k]
#                                    [--port 8000]
#                                    [--model /path/to/model.pte]
#                                    [--worker-dir /mnt/data/muse-opt/artifacts/workers]
#                                    [--venv /mnt/data/muse-opt/venvs/muse]
#                                    [--vram-cap-mb 9600]
#                                    [--lookup-proposals 15]
#                                    [--no-async]
#                                    [--no-rewind]
#                                    [--no-dma]
#                                    [--no-graph-prefetch]
#                                    [--no-lookup]
#                                    [--check-pcie]
#                                    [--skip-deploy]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="balanced-128k"
PORT=8000
MODEL_PATH=""
WORKER_DIR="/mnt/data/muse-opt/artifacts/workers"
MUSE_VENV=""
for _cand_venv in /opt/venvs/muse /mnt/data/muse-opt/venvs/muse; do
  if [ -x "$_cand_venv/bin/python" ]; then
    MUSE_VENV="$_cand_venv"
    break
  fi
done
[ -z "$MUSE_VENV" ] && MUSE_VENV="/mnt/data/muse-opt/venvs/muse"
if [ -z "${HF_HOME:-}" ] && [ -d /mnt/data/muse-opt/cache/hf ]; then
  export HF_HOME="/mnt/data/muse-opt/cache/hf"
fi
VRAM_CAP_MB=9600
USE_DMA=1
USE_GRAPH_PF=1
USE_LOOKUP=1
USE_ASYNC=1
USE_REWIND=1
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
    --model)
      MODEL_PATH="${2:?--model requires a path}"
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
    --vram-cap-mb)
      VRAM_CAP_MB="${2:?--vram-cap-mb requires an integer}"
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
    --no-rewind)
      USE_REWIND=0
      shift
      ;;
    --no-dma)
      USE_DMA=0
      shift
      ;;
    --no-graph-prefetch)
      USE_GRAPH_PF=0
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
      sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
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
  echo "[serve_local_12gb] ERROR: Python not found at $MUSE_PY (pass --venv)" >&2
  exit 1
fi

echo "[serve_local_12gb] GPU / PCIe link:"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true

if [ "$CHECK_PCIE" = "1" ]; then
  echo "[serve_local_12gb] Running pinned H2D/D2H bandwidth check..."
  "$MUSE_PY" - <<'PY'
import time, torch
print("GPU:", torch.cuda.get_device_name(0))
for mb in (16, 64, 256):
    n = (mb * 1024 * 1024) // 4
    h = torch.empty(n, dtype=torch.float32, pin_memory=True)
    d = torch.empty(n, dtype=torch.float32, device="cuda")
    for _ in range(3):
        d.copy_(h, non_blocking=False)
        h.copy_(d, non_blocking=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        d.copy_(h, non_blocking=False)
    torch.cuda.synchronize()
    h2d = (mb * 1024**2 * 20) / (time.perf_counter() - t0) / 1e9
    print(f"  {mb:4d} MiB: H2D={h2d:6.2f} GB/s")
PY
fi

case "$PROFILE" in
  balanced-128k)
    CONTEXT=131072
    HM_PATTERNS="embed_tokens,layers.0.mlp.,layers.1.mlp.,layers.2.mlp.,layers.4.mlp.,layers.5.mlp.,layers.6.mlp.,layers.7.mlp.,layers.8.mlp.,layers.9.mlp.,layers.11.mlp.,layers.12.mlp.,layers.13.mlp.,layers.14.mlp.,layers.15.mlp.,layers.17.mlp.,layers.18.mlp.,layers.19.mlp.,layers.20.mlp.,layers.21.mlp.,layers.23.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.28.mlp.,layers.30.mlp.,layers.31.mlp.,layers.32.mlp.,layers.33.mlp.,layers.34.mlp.,layers.36.mlp.,layers.37.mlp.,layers.38.mlp.,layers.39.mlp.,layers.40.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."
    ;;
  fast-64k)
    CONTEXT=65536
    HM_PATTERNS="embed_tokens,layers.0.mlp.,layers.1.mlp.,layers.2.mlp.,layers.4.mlp.,layers.5.mlp.,layers.6.mlp.,layers.7.mlp.,layers.9.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.16.mlp.,layers.17.mlp.,layers.19.mlp.,layers.20.mlp.,layers.21.mlp.,layers.22.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.29.mlp.,layers.30.mlp.,layers.31.mlp.,layers.32.mlp.,layers.34.mlp.,layers.35.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."
    ;;
  deep-256k)
    CONTEXT=262144
    HM_PATTERNS="embed_tokens,layers.0.mlp.,layers.1.mlp.,layers.2.mlp.,layers.3.mlp.,layers.5.mlp.,layers.6.mlp.,layers.7.mlp.,layers.8.mlp.,layers.9.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.16.mlp.,layers.17.mlp.,layers.18.mlp.,layers.19.mlp.,layers.20.mlp.,layers.22.mlp.,layers.23.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.28.mlp.,layers.29.mlp.,layers.31.mlp.,layers.32.mlp.,layers.33.mlp.,layers.34.mlp.,layers.35.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.48.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."
    ;;
  *)
    echo "[serve_local_12gb] ERROR: unknown profile '$PROFILE' (expected balanced-128k|fast-64k|deep-256k)" >&2
    exit 2
    ;;
esac

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

if [ "$SKIP_DEPLOY" != "1" ]; then
  if [ ! -f "$WORKER_DIR/muse_glimmer_batching_worker" ]; then
    echo "[serve_local_12gb] ERROR: worker binary not found in $WORKER_DIR" >&2
    exit 1
  fi
  echo "[serve_local_12gb] Deploying workers/c10 from $WORKER_DIR -> $INSTALLED_DIR"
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
  PRELOAD_ENV=(LD_PRELOAD="$DMA_SO" MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1 MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH="$USE_GRAPH_PF" MUSE_OPT_DMA_STAGE_EARLY_FORK=1 MUSE_OPT_DMA_STAGE_SLOT_MB=144 MUSE_OPT_DMA_STAGE_RING_SLOTS=2)
else
  PRELOAD_ENV=(MUSE_OPT_DMA_STAGE=0)
fi

MODEL_ARGS=()
[ -n "$MODEL_PATH" ] && MODEL_ARGS=(--model "$MODEL_PATH")

if [ -z "${GLIBC_TUNABLES:-}" ]; then
  export GLIBC_TUNABLES="glibc.rtld.execstack=2"
fi
echo "[serve_local_12gb] Launching profile=$PROFILE context=$CONTEXT port=$PORT vram_cap=${VRAM_CAP_MB}M rewind=$USE_REWIND dma=$USE_DMA(gpf=$USE_GRAPH_PF,ef=1,144Mx2) async=$USE_ASYNC lookup=$USE_LOOKUP(K=$LOOKUP_PROPOSALS)"
exec env \
  "${PRELOAD_ENV[@]}" \
  MUSE_OPT_ASYNC_GRAPH_EXEC="$USE_ASYNC" \
  MUSE_OPT_INPLACE_REWIND="$USE_REWIND" \
  MUSE_OPT_PROMPT_LOOKUP="$USE_LOOKUP" \
  MUSE_OPT_LOOKUP_PROPOSALS="$LOOKUP_PROPOSALS" \
  MUSE_OPT_MAX_PREFILL_CHUNK=512 \
  MUSE_OPT_MAX_DRAFT_CHUNK=512 \
  MUSE_OPT_HOST_MAPPED_PATTERNS="$HM_PATTERNS" \
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
  MUSE_OPT_VRAM_RESERVE_MB=0 \
  MUSE_OPT_VRAM_CAP_MB="$VRAM_CAP_MB" \
  MUSE_OPT_KV_MAX_COLUMNS=2 \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_KV_GROW_STEP_MB=128 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  MUSE_OPT_KV_MANAGED_FALLBACK=1 \
  "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py" \
    "${MODEL_ARGS[@]}" \
    --port "$PORT" \
    --dflash \
    --context "$CONTEXT" \
    --concurrency 1 \
    --prefix-cache-entries 0

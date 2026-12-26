#!/usr/bin/env bash
# Turnkey <=10 GB VRAM launcher for Muse Glimmer 1.5 on 12 GB consumer GPUs.
# Auto-detects GPU architecture (or pass --arch sm120|sm86|sm89):
#   - sm_120 (RTX 5070 12 GB, stock cuda-nvfp4-text): 40-42 interleaved MLPs (38 headless), 144,72 MiB ring
#   - sm_86 / sm_89 (RTX 3060 / 4070 / 4070 Ti 12 GB, glimmer15-d1-sm86-v7 / d1-sm89-v7):
#     32-38 interleaved MLPs (30 headless, ~1.4 GB smaller .ptd), 134,68 MiB ring, --context auto-clamped <= 131072!
#
# Uses workers/c11 (in-place session KV rewind, lazy single-column KV cols=1, 128 MiB mempool release,
# pageable host-preferred embed_tokens UVM, hard MUSE_OPT_VRAM_CAP_MB) + libmuse_dma_stage.so v4
# (early graph-start fork, asymmetric 2-slot ring) + keep_lm_head.
#
# Verified results (0 OOM, 5/5 rewind hits, 0 MiB VmPin):
#   sm_120 (c11 <=10 GB cap on Gen5 x16 5080, 144,72 = 216 MiB ring; real 5070 Gen5 validated on c10):
#     balanced-128k (default) -- 40 MLPs, peak  9,920 MiB, 160.5 ms/step, 71.7/69.1 tok/s edit, 9.5 GiB RSS
#     fast-64k                -- 40 MLPs, peak  9,920 MiB (strict <=10 GiB, ctx=65536)
#     deep-256k               -- 42 MLPs, peak  9,586 MiB (32K->40K), 168.2 ms/step, 67.6/61.9 tok/s edit
#     headless-64k            -- 38 MLPs (cap 11200 MiB), peak 10,320 MiB, 152.7 ms/step, 74.5/68.2 tok/s edit, 9.1 GiB RSS
#   RTX 3060 12 GB (real Vast val-12gb-3060-c11-v2, Gen4 x16, d1-sm86-v7, 134,68 = 202 MiB ring, $0.09):
#     balanced-128k (default) -- 36 MLPs, peak  9,963 MiB, 319.4 ms/step, 12.17 tok/s agent, 36.2 tok/s edit, 2.83s cached TTFT, 7.8 GiB RSS
#     fast-64k                -- 32 MLPs (cap 10400 MiB), peak 10,681 MiB, 286.6 ms/step, 19.24 tok/s agent, 39.5 tok/s edit, 2.72s cached TTFT, 7.1 GiB RSS
#     headless-64k            -- 30 MLPs (cap 11200 MiB), peak 11,071 MiB, 269.4 ms/step, 16.43 tok/s agent, 42.0 tok/s edit, 2.66s cached TTFT, 6.7 GiB RSS
#
# Usage:
#   bash scripts/serve_local_12gb.sh [--profile balanced-128k|fast-64k|deep-256k|headless-64k]
#                                    [--arch auto|sm120|sm86|sm89]
#                                    [--model-variant auto|f3-frontier|stock]
#                                    [--tiered-256k]          # Enable C16 Anchor-Pinned Host KV Tiering (opt-in)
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
GLIMMER_OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
PROFILE="balanced-128k"
ARCH="auto"
MODEL_VARIANT="auto"
TREE_VERIFY="auto"
TIERED_256K=0
PORT=8000
MODEL_PATH=""
WORKER_DIR=""
for _cand_worker in "$GLIMMER_OPT_HOME/workers" /mnt/data/muse-opt/artifacts/workers_c20 /mnt/data/muse-opt/artifacts/workers_c19 /mnt/data/muse-opt/artifacts/workers; do
  if [ -f "$_cand_worker/muse_glimmer_batching_worker" ]; then
    WORKER_DIR="$_cand_worker"
    break
  fi
done
[ -z "$WORKER_DIR" ] && WORKER_DIR="$GLIMMER_OPT_HOME/workers"
MUSE_VENV=""
for _cand_venv in "$GLIMMER_OPT_HOME/venv" /opt/venvs/muse /mnt/data/muse-opt/venvs/muse; do
  if [ -x "$_cand_venv/bin/python" ]; then
    MUSE_VENV="$_cand_venv"
    break
  fi
done
[ -z "$MUSE_VENV" ] && MUSE_VENV="$GLIMMER_OPT_HOME/venv"
if [ -z "${HF_HOME:-}" ] && [ -d /mnt/data/muse-opt/cache/hf ]; then
  export HF_HOME="/mnt/data/muse-opt/cache/hf"
fi
VRAM_CAP_MB=""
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
    --arch)
      ARCH="${2:?--arch requires auto|sm120|sm86|sm89}"
      shift 2
      ;;
    --model-variant)
      MODEL_VARIANT="${2:?--model-variant requires auto|f3-frontier|stock}"
      shift 2
      ;;
    --tree-verify)
      TREE_VERIFY="${2:?--tree-verify requires auto|0|32|64}"
      shift 2
      ;;
    --tiered-256k)
      TIERED_256K=1
      shift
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
      sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'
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
nvidia-smi --query-gpu=name,memory.total,compute_cap,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true

if [ "$ARCH" = "auto" ]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n '1p' | tr -d ' ' || echo "12.0")
  ARCH=$(python3 - "$CC" <<'PY'
import sys
v = float(sys.argv[1])
if v >= 10.0:
    print("sm120")
elif v >= 8.9:
    print("sm89")
else:
    print("sm86")
PY
)
  echo "[serve_local_12gb] Auto-detected arch=$ARCH (compute_cap=$CC)"
fi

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

DEFAULT_CAP=9600
case "$ARCH" in
  sm120)
    DMA_SLOT_MBS="144,72"
    case "$PROFILE" in
      balanced-128k)
        CONTEXT=131072
        HM_PATTERNS="layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.5.mlp.,layers.7.mlp.,layers.8.mlp.,layers.9.mlp.,layers.10.mlp.,layers.12.mlp.,layers.13.mlp.,layers.14.mlp.,layers.16.mlp.,layers.17.mlp.,layers.18.mlp.,layers.20.mlp.,layers.21.mlp.,layers.22.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.29.mlp.,layers.30.mlp.,layers.31.mlp.,layers.33.mlp.,layers.34.mlp.,layers.35.mlp.,layers.37.mlp.,layers.38.mlp.,layers.39.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
        ;;
      fast-64k)
        CONTEXT=65536
        HM_PATTERNS="layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.5.mlp.,layers.7.mlp.,layers.8.mlp.,layers.9.mlp.,layers.10.mlp.,layers.12.mlp.,layers.13.mlp.,layers.14.mlp.,layers.16.mlp.,layers.17.mlp.,layers.18.mlp.,layers.20.mlp.,layers.21.mlp.,layers.22.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.29.mlp.,layers.30.mlp.,layers.31.mlp.,layers.33.mlp.,layers.34.mlp.,layers.35.mlp.,layers.37.mlp.,layers.38.mlp.,layers.39.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
        ;;
      deep-256k)
        CONTEXT=262144
        HM_PATTERNS="layers.0.mlp.,layers.1.mlp.,layers.2.mlp.,layers.4.mlp.,layers.5.mlp.,layers.6.mlp.,layers.7.mlp.,layers.9.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.16.mlp.,layers.17.mlp.,layers.19.mlp.,layers.20.mlp.,layers.21.mlp.,layers.22.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.29.mlp.,layers.30.mlp.,layers.31.mlp.,layers.32.mlp.,layers.34.mlp.,layers.35.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."
        ;;
      headless-64k)
        CONTEXT=65536
        DEFAULT_CAP=11200
        HM_PATTERNS="layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.6.mlp.,layers.7.mlp.,layers.8.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.17.mlp.,layers.18.mlp.,layers.19.mlp.,layers.21.mlp.,layers.22.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.29.mlp.,layers.30.mlp.,layers.32.mlp.,layers.33.mlp.,layers.34.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
        ;;
      *)
        echo "[serve_local_12gb] ERROR: unknown profile '$PROFILE' (expected balanced-128k|fast-64k|deep-256k|headless-64k)" >&2
        exit 2
        ;;
    esac
    ;;
  sm86|sm89)
    # glimmer15-d1-sm86-v7 / d1-sm89-v7 are ~1.4 GB smaller and exported with max_context=131072.
    # gate_up_proj is 130.71 MiB (codes 126.75 + scale 1.98 + offset 1.98), so slot 0 must be >=134 MiB.
    DMA_SLOT_MBS="134,68"
    case "$PROFILE" in
      balanced-128k)
        CONTEXT=131072
        HM_PATTERNS="layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.6.mlp.,layers.7.mlp.,layers.9.mlp.,layers.10.mlp.,layers.12.mlp.,layers.13.mlp.,layers.15.mlp.,layers.16.mlp.,layers.17.mlp.,layers.19.mlp.,layers.20.mlp.,layers.22.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.29.mlp.,layers.31.mlp.,layers.32.mlp.,layers.34.mlp.,layers.35.mlp.,layers.36.mlp.,layers.38.mlp.,layers.39.mlp.,layers.41.mlp.,layers.42.mlp.,layers.44.mlp.,layers.45.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
        ;;
      fast-64k)
        CONTEXT=65536
        DEFAULT_CAP=10400
        HM_PATTERNS="layers.0.mlp.,layers.2.mlp.,layers.3.mlp.,layers.5.mlp.,layers.7.mlp.,layers.8.mlp.,layers.10.mlp.,layers.12.mlp.,layers.13.mlp.,layers.15.mlp.,layers.16.mlp.,layers.18.mlp.,layers.20.mlp.,layers.21.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.30.mlp.,layers.31.mlp.,layers.33.mlp.,layers.35.mlp.,layers.36.mlp.,layers.38.mlp.,layers.39.mlp.,layers.41.mlp.,layers.43.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp.,layers.49.mlp.,layers.51.mlp."
        ;;
      headless-64k)
        CONTEXT=65536
        DEFAULT_CAP=11200
        HM_PATTERNS="layers.0.mlp.,layers.2.mlp.,layers.4.mlp.,layers.5.mlp.,layers.7.mlp.,layers.9.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.16.mlp.,layers.18.mlp.,layers.19.mlp.,layers.21.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.33.mlp.,layers.35.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
        ;;
      deep-256k)
        echo "[serve_local_12gb] NOTE: clamping context 262144 -> 131072 (d1-sm86/sm89-v7 export max_context=131072)." >&2
        CONTEXT=131072
        HM_PATTERNS="layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.6.mlp.,layers.7.mlp.,layers.8.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.17.mlp.,layers.18.mlp.,layers.19.mlp.,layers.21.mlp.,layers.22.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.29.mlp.,layers.30.mlp.,layers.32.mlp.,layers.33.mlp.,layers.34.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
        ;;
      *)
        echo "[serve_local_12gb] ERROR: unknown profile '$PROFILE' (expected balanced-128k|fast-64k|deep-256k|headless-64k)" >&2
        exit 2
        ;;
    esac
    ;;
  *)
    echo "[serve_local_12gb] ERROR: unknown arch '$ARCH' (expected auto|sm120|sm86|sm89)" >&2
    exit 2
    ;;
esac

[ -z "$VRAM_CAP_MB" ] && VRAM_CAP_MB="$DEFAULT_CAP"

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

if [ "$SKIP_DEPLOY" != "1" ]; then
  if [ ! -f "$WORKER_DIR/muse_glimmer_batching_worker" ]; then
    echo "[serve_local_12gb] ERROR: worker binary not found in $WORKER_DIR" >&2
    exit 1
  fi
  echo "[serve_local_12gb] Deploying worker from $WORKER_DIR -> $INSTALLED_DIR"
  cp -p "$WORKER_DIR/muse_glimmer_batching_worker" "$INSTALLED_BIN"
  chmod +x "$INSTALLED_BIN"
  for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
    [ -f "$WORKER_DIR/$so" ] && cp -p "$WORKER_DIR/$so" "$INSTALLED_DIR/$so" || true
  done
fi

DMA_SO="$INSTALLED_DIR/libmuse_dma_stage.so"
export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done

PRELOAD_ENV=()
if [ "$USE_DMA" = "1" ] && [ -f "$DMA_SO" ]; then
  PRELOAD_ENV=(LD_PRELOAD="$DMA_SO" MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1 MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH="$USE_GRAPH_PF" MUSE_OPT_DMA_STAGE_EARLY_FORK=1 MUSE_OPT_DMA_STAGE_SLOT_MB=144 MUSE_OPT_DMA_STAGE_SLOT_MBS="$DMA_SLOT_MBS" MUSE_OPT_DMA_STAGE_RING_SLOTS=2)
else
  PRELOAD_ENV=(MUSE_OPT_DMA_STAGE=0)
fi

MODEL_ARGS=()
ACTIVE_VARIANT="$MODEL_VARIANT"
if [ "$ACTIVE_VARIANT" = "auto" ]; then
  if [ -n "$MODEL_PATH" ]; then
    case "$MODEL_PATH" in
      *f5-frontier*|*f4-frontier*|*f3-frontier*|*/sm120/model.pte|*/sm89/model.pte|*/sm86/model.pte) ACTIVE_VARIANT="f3-frontier" ;;
      *) ACTIVE_VARIANT="stock" ;;
    esac
  elif [ -f "$GLIMMER_OPT_HOME/models/${ARCH}/model.pte" ]; then
    MODEL_PATH="$GLIMMER_OPT_HOME/models/${ARCH}/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ "$ARCH" = "sm120" ] && [ -f /mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ "$ARCH" = "sm120" ] && [ -f /mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ "$ARCH" = "sm120" ] && [ -f /mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif { [ "$ARCH" = "sm86" ] || [ "$ARCH" = "sm89" ]; } && [ -f "/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif { [ "$ARCH" = "sm86" ] || [ "$ARCH" = "sm89" ]; } && [ -f "/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  else
    ACTIVE_VARIANT="stock"
  fi
elif [ "$ACTIVE_VARIANT" = "f3-frontier" ] && [ -z "$MODEL_PATH" ]; then
  if [ -f "$GLIMMER_OPT_HOME/models/${ARCH}/model.pte" ]; then
    MODEL_PATH="$GLIMMER_OPT_HOME/models/${ARCH}/model.pte"
  elif [ -f "/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte"
  elif [ "$ARCH" = "sm120" ] && [ -f /mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte"
  elif [ -f "/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte"
  else
    echo "[serve_local_12gb] ERROR: --model-variant f3-frontier requested but no local ${ARCH} model.pte found (run 'bash scripts/install.sh')" >&2
    exit 1
  fi
fi
if [ "$TIERED_256K" = "1" ] && [ "$ACTIVE_VARIANT" = "f3-frontier" ] && [ "$PROFILE" = "deep-256k" ]; then
  CONTEXT=262144
fi
[ -n "$MODEL_PATH" ] && MODEL_ARGS=(--model "$MODEL_PATH")

C16_ENV=()
if [ "$ACTIVE_VARIANT" = "f3-frontier" ]; then
  RESOLVED_TREE="$TREE_VERIFY"
  if [ "$RESOLVED_TREE" = "auto" ]; then
    if [[ "$MODEL_PATH" == *f3-frontier* ]]; then
      RESOLVED_TREE=64
    else
      RESOLVED_TREE=32
    fi
  fi
  RESOLVED_GATE=0
  [ "$RESOLVED_TREE" = "32" ] && RESOLVED_GATE=65536
  C16_ENV=(
    MUSE_OPT_TREE_VERIFY="$RESOLVED_TREE"
    MUSE_OPT_TREE_TEMP=1.0
    MUSE_OPT_TREE_MAX_FRONTIER="$RESOLVED_GATE"
    MUSE_OPT_SAM_IN_TREE=1
    MUSE_OPT_SAM_DECODING=0
    MUSE_OPT_SAM_SHARED_POOL=1
    MUSE_OPT_SAM_TREE_BRANCH=15
    MUSE_OPT_SAM_MIN_MATCH=6
    MUSE_OPT_SAM_PREEMPT_LEN=6
    MUSE_OPT_SAM_MAX_PROPOSALS=31
    MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1
  )
fi
if [ "$TIERED_256K" = "1" ]; then
  C16_ENV+=(
    MUSE_OPT_KV_HOST_LAYERS="7,11,15,23,27,31,39,43,47,51"
    MUSE_OPT_KV_ANCHOR_LAYERS="3,19,35"
    MUSE_OPT_KV_HOST_MIN_ROWS=65536
  )
fi

if [ -z "${GLIBC_TUNABLES:-}" ]; then
  export GLIBC_TUNABLES="glibc.rtld.execstack=2"
fi
echo "[serve_local_12gb] Launching arch=$ARCH variant=$ACTIVE_VARIANT profile=$PROFILE tiered=$TIERED_256K context=$CONTEXT port=$PORT vram_cap=${VRAM_CAP_MB}M rewind=$USE_REWIND dma=$USE_DMA(gpf=$USE_GRAPH_PF,ef=1,slots=${DMA_SLOT_MBS}M) async=$USE_ASYNC lookup=$USE_LOOKUP(K=$LOOKUP_PROPOSALS)"
exec env \
  "${PRELOAD_ENV[@]}" \
  "${C16_ENV[@]}" \
  MUSE_OPT_ASYNC_GRAPH_EXEC="$USE_ASYNC" \
  MUSE_OPT_INPLACE_REWIND="$USE_REWIND" \
  MUSE_OPT_COALESCE_TEXT=1 \
  MUSE_OPT_PROMPT_LOOKUP="$USE_LOOKUP" \
  MUSE_OPT_LOOKUP_PROPOSALS="$LOOKUP_PROPOSALS" \
  MUSE_OPT_MAX_PREFILL_CHUNK=512 \
  MUSE_OPT_MAX_DRAFT_CHUNK=512 \
  MUSE_OPT_HOST_MAPPED_PATTERNS="$HM_PATTERNS" \
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
  MUSE_OPT_MANAGED_PATTERNS="embed_tokens" \
  MUSE_OPT_MANAGED_HOST_PREFERRED=1 \
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft.,lm_head" \
  MUSE_OPT_VRAM_RESERVE_MB=0 \
  MUSE_OPT_VRAM_CAP_MB="$VRAM_CAP_MB" \
  MUSE_OPT_KV_MAX_COLUMNS=2 \
  MUSE_OPT_KV_SINGLE_COL=1 \
  MUSE_OPT_KV_SINGLE_COL_PAD=1 \
  MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
  MALLOC_ARENA_MAX=2 \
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

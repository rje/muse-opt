#!/usr/bin/env bash
# Turnkey 24-32 GB consumer GPU launcher for Muse Glimmer 1.5 (100% VRAM resident, zero DMA offloading).
# Auto-detects GPU architecture (or pass --arch sm120|sm89|sm86):
#   - sm_120 (RTX 5090 32 GB): glimmer15-f5-frontier-sm120-v1 + workers/c20 (chunk=4096, tree=32 <=64K -> M=16 >64K, SAM-31 preempt=6, coalesce=1)
#   - sm_89  (RTX 4090 24 GB): glimmer15-f3-frontier-sm89-v1  + workers/c20 (chunk=2048, tree=64 <=2K -> M=16 >2K, SAM-31 preempt=6, coalesce=1)
#   - sm_86  (RTX 3090 24 GB): glimmer15-f3-frontier-sm86-v1  + workers/c20 (chunk=2048, tree=64 <=2K -> M=16 >2K, SAM-31 preempt=6, coalesce=1)
#
# Usage:
#   bash scripts/serve_local_24gb.sh [--context 262144]
#                                    [--arch auto|sm120|sm89|sm86]
#                                    [--port 8000]
#                                    [--model /path/to/model.pte]
#                                    [--worker-dir /mnt/data/muse-opt/artifacts/workers_c20]
#                                    [--venv /mnt/data/muse-opt/venvs/muse]
#                                    [--tree-verify auto|32|64|0]
#                                    [--tree-max-frontier auto|65536|2048]
#                                    [--prefill-chunk auto|4096|2048|512]
#                                    [--sam-63]
#                                    [--no-sam]
#                                    [--no-coalesce]
#                                    [--skip-deploy]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GLIMMER_OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
CONTEXT=262144
ARCH="auto"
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
TREE_VERIFY="auto"
TREE_MAX_FRONTIER="auto"
PREFILL_CHUNK="auto"
USE_SAM_IN_TREE=1
SAM_MAX_PROPOSALS=31
COALESCE_TEXT=1
SKIP_DEPLOY=0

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

while [ $# -gt 0 ]; do
  case "$1" in
    --context) CONTEXT="${2:?--context requires an integer}"; shift 2 ;;
    --arch) ARCH="${2:?--arch requires auto|sm120|sm89|sm86}"; shift 2 ;;
    --port) PORT="${2:?--port requires a value}"; shift 2 ;;
    --model) MODEL_PATH="${2:?--model requires a path}"; shift 2 ;;
    --worker-dir) WORKER_DIR="${2:?--worker-dir requires a path}"; shift 2 ;;
    --venv) MUSE_VENV="${2:?--venv requires a path}"; shift 2 ;;
    --tree-verify) TREE_VERIFY="${2:?--tree-verify requires auto|32|64|0}"; shift 2 ;;
    --tree-max-frontier) TREE_MAX_FRONTIER="${2:?--tree-max-frontier requires auto or an integer}"; shift 2 ;;
    --prefill-chunk) PREFILL_CHUNK="${2:?--prefill-chunk requires auto or an integer}"; shift 2 ;;
    --sam-63) SAM_MAX_PROPOSALS=63; shift ;;
    --no-sam) USE_SAM_IN_TREE=0; shift ;;
    --no-coalesce) COALESCE_TEXT=0; shift ;;
    --skip-deploy) SKIP_DEPLOY=1; shift ;;
    -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

MUSE_PY="$MUSE_VENV/bin/python"
if [ ! -x "$MUSE_PY" ]; then
  echo "[serve_local_24gb] ERROR: Python not found at $MUSE_PY (pass --venv)" >&2
  exit 1
fi

nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || true

if [ "$ARCH" = "auto" ]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n '1p' | tr -d ' ' || echo "8.9")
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
  echo "[serve_local_24gb] Auto-detected arch=$ARCH (compute_cap=$CC)"
fi

if [ -z "$MODEL_PATH" ]; then
  for cand in \
    "$GLIMMER_OPT_HOME/models/${ARCH}/model.pte" \
    "/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte" \
    "/mnt/data/muse-opt/models/glimmer15-f4-frontier-${ARCH}-v2/model.pte" \
    "/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte" \
    "$GLIMMER_OPT_HOME/models/sm120/model.pte" \
    "/mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte" \
    "/mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte" \
    "/mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte"; do
    if [ -f "$cand" ]; then
      MODEL_PATH="$cand"
      break
    fi
  done
fi
if [ "$TREE_VERIFY" = "auto" ]; then
  if [ "$ARCH" = "sm120" ] || [[ "$MODEL_PATH" == *f5-frontier* ]] || [[ "$MODEL_PATH" == *f4-frontier* ]]; then
    TREE_VERIFY=32
  else
    TREE_VERIFY=64
  fi
fi
if [ "$TREE_MAX_FRONTIER" = "auto" ]; then
  if [ "$TREE_VERIFY" = "32" ]; then
    TREE_MAX_FRONTIER=65536
  else
    TREE_MAX_FRONTIER=2048
  fi
fi
MODEL_ARGS=()
[ -n "$MODEL_PATH" ] && MODEL_ARGS=(--model "$MODEL_PATH")

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

if [ "$SKIP_DEPLOY" != "1" ]; then
  if [ ! -f "$WORKER_DIR/muse_glimmer_batching_worker" ]; then
    echo "[serve_local_24gb] ERROR: worker binary not found in $WORKER_DIR" >&2
    exit 1
  fi
  cp -p "$WORKER_DIR/muse_glimmer_batching_worker" "$INSTALLED_BIN"
  chmod +x "$INSTALLED_BIN"
  for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
    [ -f "$WORKER_DIR/$so" ] && cp -p "$WORKER_DIR/$so" "$INSTALLED_DIR/$so" || true
  done
fi

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
[ -z "${GLIBC_TUNABLES:-}" ] && export GLIBC_TUNABLES="glibc.rtld.execstack=2"

SAM_ENV=()
if [ "$TREE_VERIFY" -gt 1 ] && [ "$USE_SAM_IN_TREE" = "1" ]; then
  SAM_ENV=(
    MUSE_OPT_SAM_IN_TREE=1
    MUSE_OPT_SAM_DECODING=0
    MUSE_OPT_SAM_SHARED_POOL=1
    MUSE_OPT_SAM_TREE_BRANCH=15
    MUSE_OPT_SAM_MIN_MATCH=6
    MUSE_OPT_SAM_PREEMPT_LEN=6
    MUSE_OPT_SAM_MAX_PROPOSALS="$SAM_MAX_PROPOSALS"
  )
elif [ "$USE_SAM_IN_TREE" = "1" ]; then
  SAM_ENV=(
    MUSE_OPT_SAM_IN_TREE=0
    MUSE_OPT_SAM_DECODING=1
    MUSE_OPT_SAM_SHARED_POOL=1
    MUSE_OPT_SAM_MIN_MATCH=6
    MUSE_OPT_SAM_PREEMPT_LEN=6
    MUSE_OPT_SAM_MAX_PROPOSALS="$SAM_MAX_PROPOSALS"
  )
fi

if [ "$PREFILL_CHUNK" = "auto" ]; then
  VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sed -n '1p' | tr -d ' ' || echo "24576")
  if [ "${VRAM_MIB:-0}" -ge 28000 ]; then
    PREFILL_CHUNK=4096
  else
    PREFILL_CHUNK=2048
  fi
fi

echo "[serve_local_24gb] Launching arch=$ARCH context=$CONTEXT port=$PORT chunk=$PREFILL_CHUNK tree=$TREE_VERIFY(max_fr=$TREE_MAX_FRONTIER) sam_in_tree=$USE_SAM_IN_TREE(max=$SAM_MAX_PROPOSALS) coalesce=$COALESCE_TEXT model=${MODEL_PATH:-auto}"
exec env \
  "${SAM_ENV[@]}" \
  MUSE_OPT_TREE_VERIFY="$TREE_VERIFY" \
  MUSE_OPT_TREE_TEMP=1.0 \
  MUSE_OPT_TREE_MAX_FRONTIER="$TREE_MAX_FRONTIER" \
  MUSE_OPT_COALESCE_TEXT="$COALESCE_TEXT" \
  MUSE_OPT_CPU_DRAFT_SAMPLE=1 \
  MUSE_OPT_DRAFT_GRAPH_32=1 \
  MUSE_OPT_GRAPH_VERIFIER=1 \
  MUSE_OPT_PINNED_IO=1 \
  MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
  MUSE_OPT_INPLACE_REWIND=1 \
  MUSE_OPT_PROMPT_LOOKUP=1 \
  MUSE_OPT_LOOKUP_PROPOSALS=15 \
  MUSE_OPT_MAX_PREFILL_CHUNK="$PREFILL_CHUNK" \
  MUSE_OPT_MAX_DRAFT_CHUNK="$PREFILL_CHUNK" \
  MUSE_OPT_KV_MAX_COLUMNS=2 \
  MUSE_OPT_KV_SINGLE_COL=1 \
  MUSE_OPT_KV_SINGLE_COL_PAD=1 \
  MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
  MALLOC_ARENA_MAX=2 \
  "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py" \
    "${MODEL_ARGS[@]}" \
    --port "$PORT" \
    --dflash \
    --context "$CONTEXT" \
    --concurrency 1 \
    --prefix-cache-entries 0

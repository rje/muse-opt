#!/usr/bin/env bash
# Turnkey local RTX 5080 (16 GB) launcher for Muse Glimmer 1.5 using workers/c13
# (glimmer15-f2-tree-sm120-v1 / glimmer15-f2-sm120-v4 / stock Meta cuda-nvfp4-text
# + libmuse_dma_stage.so v4 interleaved async double-buffered DMA staging with early
# graph-start fork & dynamic 76 MiB slots + keep_lm_head + async CUDA graph replay
# + in-place session KV rewind + lazy single-column KV + C12 single-col tail-padding
# + 128 MiB mempool release + pageable host-preferred embed_tokens UVM + Hybrid
# Prompt-Lookup + DFlash-2 + optional C13 Tree Verification).
#
# Profiles (verified on PCIe Gen5 x16 RTX 5080, 0 OOM, dynamic frontier-gated workers/c13):
#   balanced-256k (default) -- 18 interleaved full MLPs + auto tree=64 (T=1.0, gate=160K -> linear M=16);
#                              83.4-120.2 tok/s at 128K (6/6 needles), 65.4-109.9 tok/s at 240K (0 alloc_fb, 9 graceful kv_fb).
#   fast-128k               -- 44 down_proj (tree=64/0) / 46 (tree=128) on f2-sm120, verified through 129.7K
#                              (85.7-128.9 tok/s at 128K, 6/6 needles; hits UVM cliff past ~130K).
#   turbo-24k               -- 36 down_proj (keep_lm_head, 2x76 MiB ring), 51.7 ms/step
#   agent-cached            -- 18 interleaved full MLPs (keep_lm_head), prefix_cache=1 fallback
#   deep-512k               -- 24 even-spaced full MLPs (--context 524288, auto tree=64, gate=160K -> linear M=16);
#                              47.8-70.7 tok/s at 480K (10.5x vs 18mlp's 6.1-6.7 tok/s, 6/6 needles, 0 alloc_fb, 0 OOM).
#
# Usage:
#   bash scripts/serve_local_5080.sh [--profile balanced-256k|fast-128k|turbo-24k|agent-cached|deep-512k]
#                                    [--port 8000]
#                                    [--model /path/to/model.pte]
#                                    [--model-variant auto|f4-loop|f3-frontier|f2-sm120|stock]
#                                    [--loop-count auto|0|1|2|3]    # C17/F4 explicit override or auto effort-gated
#                                    [--effort-loop-map <spec>]     # e.g. low:0,medium:0,high:1,xhigh:2,max:3
#                                    [--tree-verify auto|0|64|128]  # default auto (64 on f3-frontier/f2-tree-sm120-v1)
#                                    [--tree-temp <float>]          # default 1.0 (M=64), 2.0 (M=128)
#                                    [--tree-max-frontier <int>]    # default 0 (unlimited) on f3-frontier; C13 160000 (M=64) / 80000 (M=128) on f2-tree
#                                    [--worker-dir /mnt/data/muse-opt/artifacts/workers]
#                                    [--venv /mnt/data/muse-opt/venvs/muse]
#                                    [--prefix-cache-entries N]
#                                    [--lookup-proposals N]  # default 15; opt-in 31 (may OOM on long agents)
#                                    [--sam]                 # opt-in linear SAM-Decoding (default OFF on f2-tree; on f3-frontier tree=64 uses SAM-in-Tree!)
#                                    [--no-sam]
#                                    [--sam-min-match N]     # optional override (default 6 on tree>1, 4 on linear)
#                                    [--sam-max-proposals N] # default 31 on f3-frontier, 15 on f2-tree-v1 (verifier cap 16)
#                                    [--no-draft-prefetch]   # disable C16 draft-overlapped early DMA prefetch (default ON with tree=64)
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
PROFILE="balanced-256k"
PORT=8000
MODEL_PATH=""
MODEL_VARIANT="auto"
TREE_VERIFY="auto"
TREE_TEMP=""
TREE_MAX_FRONTIER=""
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
PREFIX_CACHE_OVERRIDE=""
USE_DMA=1
USE_GRAPH_PF=1
USE_DRAFT_PF=1
USE_LOOKUP=1
USE_SAM=0
USE_SAM_IN_TREE="auto"
NO_SAM_FLAG=0
SAM_TREE_BRANCH=15
SAM_MIN_MATCH=""
SAM_MAX_PROPOSALS=""
USE_ASYNC=1
USE_REWIND=1
LOOP_COUNT="0"
EFFORT_LOOP_MAP="low:0,medium:0,high:0,xhigh:0,max:0"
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
    --model-variant)
      MODEL_VARIANT="${2:?--model-variant requires auto|f4-loop|f3-frontier|f2-sm120|stock}"
      shift 2
      ;;
    --loop-count)
      LOOP_COUNT="${2:?--loop-count requires auto|0|1|2|3}"
      shift 2
      ;;
    --effort-loop-map)
      EFFORT_LOOP_MAP="${2:?--effort-loop-map requires a mapping spec}"
      shift 2
      ;;
    --tree-verify)
      TREE_VERIFY="${2:?--tree-verify requires 0|64|128|auto}"
      shift 2
      ;;
    --tree-temp)
      TREE_TEMP="${2:?--tree-temp requires a float}"
      shift 2
      ;;
    --tree-max-frontier)
      TREE_MAX_FRONTIER="${2:?--tree-max-frontier requires an integer}"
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
    --sam)
      USE_SAM=1
      NO_SAM_FLAG=0
      shift
      ;;
    --no-sam)
      USE_SAM=0
      USE_SAM_IN_TREE=0
      NO_SAM_FLAG=1
      shift
      ;;
    --no-draft-prefetch)
      USE_DRAFT_PF=0
      shift
      ;;
    --sam-min-match)
      SAM_MIN_MATCH="${2:?--sam-min-match requires an integer}"
      shift 2
      ;;
    --sam-max-proposals)
      SAM_MAX_PROPOSALS="${2:?--sam-max-proposals requires an integer}"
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
  echo "[serve_local_5080] ERROR: Python not found at $MUSE_PY (pass --venv)" >&2
  exit 1
fi

echo "[serve_local_5080] GPU / PCIe link:"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true
GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)
PCIE_GEN=$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)
PCIE_WIDTH=$(nvidia-smi --query-gpu=pcie.link.width.current --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)
if [ -n "$PCIE_GEN" ] && [ "$PCIE_GEN" != "5" ]; then
  echo "[serve_local_5080] WARNING: GPU is at PCIe Gen${PCIE_GEN} x${PCIE_WIDTH} (idle link power-save can report Gen1/2; verify under load with --check-pcie)." >&2
fi

# Auto-detect GPU architecture for 16 GB cards (sm120 / sm89 / sm86).
ARCH="sm120"
if [ -n "$GPU_CC" ]; then
  ARCH=$(python3 - "$GPU_CC" <<'PY'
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
fi

# Auto-select best model artifact for this GPU architecture when --model is not passed.
ACTIVE_VARIANT="$MODEL_VARIANT"
if [ "$ACTIVE_VARIANT" = "auto" ]; then
  if [ -n "$MODEL_PATH" ]; then
    case "$MODEL_PATH" in
      *f4-loop*) ACTIVE_VARIANT="f4-loop" ;;
      *f5-frontier*|*f4-frontier*|*f3-frontier*|*/sm120/model.pte|*/sm89/model.pte|*/sm86/model.pte) ACTIVE_VARIANT="f3-frontier" ;;
      *f2-tree-sm120*|*f2-sm120*) ACTIVE_VARIANT="f2-sm120" ;;
      *) ACTIVE_VARIANT="stock" ;;
    esac
  elif [ -f "$GLIMMER_OPT_HOME/models/${ARCH}/model.pte" ]; then
    MODEL_PATH="$GLIMMER_OPT_HOME/models/${ARCH}/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ -f "/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-${ARCH}-v1/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ -f "/mnt/data/muse-opt/models/glimmer15-f4-frontier-${ARCH}-v2/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f4-frontier-${ARCH}-v2/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ -f "/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte" ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f3-frontier-${ARCH}-v1/model.pte"
    ACTIVE_VARIANT="f3-frontier"
  elif [ "$ARCH" = "sm120" ] && [ -f /mnt/data/muse-opt/models/glimmer15-f2-tree-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f2-tree-sm120-v1/model.pte"
    ACTIVE_VARIANT="f2-sm120"
  elif [ "$ARCH" = "sm120" ] && [ -f /mnt/data/muse-opt/models/glimmer15-f2-sm120-v4/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f2-sm120-v4/model.pte"
    ACTIVE_VARIANT="f2-sm120"
  else
    ACTIVE_VARIANT="stock"
  fi
elif [ "$ACTIVE_VARIANT" = "f4-loop" ] && [ -z "$MODEL_PATH" ]; then
  if [ -f /mnt/data/muse-opt/models/glimmer15-f4-loop-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f4-loop-sm120-v1/model.pte"
  else
    echo "[serve_local_5080] ERROR: --model-variant f4-loop requested but no local glimmer15-f4-loop-sm120-v1/model.pte found" >&2
    exit 1
  fi
elif [ "$ACTIVE_VARIANT" = "f3-frontier" ] && [ -z "$MODEL_PATH" ]; then
  if [ -f "$GLIMMER_OPT_HOME/models/sm120/model.pte" ]; then
    MODEL_PATH="$GLIMMER_OPT_HOME/models/sm120/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f4-frontier-sm120-v2/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f3-frontier-sm120-v1/model.pte"
  else
    echo "[serve_local_5080] ERROR: --model-variant f3-frontier requested but no local sm120 model.pte found (run 'bash scripts/install.sh')" >&2
    exit 1
  fi
elif [ "$ACTIVE_VARIANT" = "f2-sm120" ] && [ -z "$MODEL_PATH" ]; then
  if [ -f /mnt/data/muse-opt/models/glimmer15-f2-tree-sm120-v1/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f2-tree-sm120-v1/model.pte"
  elif [ -f /mnt/data/muse-opt/models/glimmer15-f2-sm120-v4/model.pte ]; then
    MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f2-sm120-v4/model.pte"
  else
    echo "[serve_local_5080] ERROR: --model-variant f2-sm120 requested but no local f2-sm120 model.pte found" >&2
    exit 1
  fi
fi
echo "[serve_local_5080] Model variant=$ACTIVE_VARIANT model=${MODEL_PATH:-<default stock>} cc=${GPU_CC:-unknown}"

# Resolve tree verification width, frontier gate, SAM cap, and default temperature.
RESOLVED_TREE="$TREE_VERIFY"
if [ "$RESOLVED_TREE" = "auto" ]; then
  if { [[ "$MODEL_PATH" == *f5-frontier* ]] || [[ "$MODEL_PATH" == *f4-frontier* ]] || [[ "$MODEL_PATH" == */sm120/model.pte ]] || [[ "$MODEL_PATH" == */sm89/model.pte ]] || [[ "$MODEL_PATH" == */sm86/model.pte ]]; } && { [ "$PROFILE" = "balanced-256k" ] || [ "$PROFILE" = "fast-128k" ] || [ "$PROFILE" = "deep-512k" ]; }; then
    RESOLVED_TREE="32"
  elif { [[ "$MODEL_PATH" == *f4-loop* ]] || [[ "$MODEL_PATH" == *f3-frontier* ]] || [[ "$MODEL_PATH" == *f2-tree-sm120* ]]; } && { [ "$PROFILE" = "balanced-256k" ] || [ "$PROFILE" = "fast-128k" ] || [ "$PROFILE" = "deep-512k" ]; }; then
    RESOLVED_TREE="64"
  else
    RESOLVED_TREE="0"
  fi
fi
if [ -z "$TREE_MAX_FRONTIER" ] && { [ "$ACTIVE_VARIANT" = "f3-frontier" ] || [ "$ACTIVE_VARIANT" = "f4-loop" ]; }; then
  if [ "$RESOLVED_TREE" = "32" ]; then
    TREE_MAX_FRONTIER="65536"
  else
    TREE_MAX_FRONTIER="0"
  fi
fi
if [ -z "$SAM_MAX_PROPOSALS" ]; then
  if [ "$ACTIVE_VARIANT" = "f3-frontier" ] || [ "$ACTIVE_VARIANT" = "f4-loop" ]; then
    SAM_MAX_PROPOSALS=31
  else
    SAM_MAX_PROPOSALS=15
  fi
fi
# Phase 2C verified on Vast RTX 5080 (workers/c16 + glimmer15-f3-frontier-sm120-v1):
#   SAM-in-Tree (branch=15, min_match=6) lifts 32K coding agent +49.5% overall (+83.1% edit, peak 183 tok/s)
#   with 5/5 bit-exact parity and 0 regressions!
if [ "$USE_SAM_IN_TREE" = "auto" ]; then
  if [ "$NO_SAM_FLAG" = "0" ] && [ "$USE_SAM" = "0" ] && { [ "$ACTIVE_VARIANT" = "f3-frontier" ] || [ "$ACTIVE_VARIANT" = "f4-loop" ]; } && { [ "$RESOLVED_TREE" = "32" ] || [ "$RESOLVED_TREE" = "64" ]; }; then
    USE_SAM_IN_TREE=1
    [ -z "$SAM_MIN_MATCH" ] && SAM_MIN_MATCH=6
  else
    USE_SAM_IN_TREE=0
  fi
fi
# Keep C16 draft-overlapped early DMA prefetch ON only when DMA + tree=32/64 are active.
if [ "$USE_DMA" != "1" ] || { [ "$RESOLVED_TREE" != "32" ] && [ "$RESOLVED_TREE" != "64" ]; }; then
  USE_DRAFT_PF=0
fi
case "$RESOLVED_TREE" in
  0|32|64|128) ;;
  *)
    echo "[serve_local_5080] ERROR: invalid --tree-verify '$TREE_VERIFY' (expected auto|0|32|64|128)" >&2
    exit 2
    ;;
esac
if [ -z "$TREE_TEMP" ]; then
  if [ "$RESOLVED_TREE" = "32" ] || [ "$RESOLVED_TREE" = "64" ]; then
    TREE_TEMP="1.0"
  elif [ "$RESOLVED_TREE" = "128" ]; then
    TREE_TEMP="2.0"
  fi
fi

# Verified f2-sm120 down_proj patterns on RTX 5080 (PCIe Gen5 x16, 0 OOM):
#   F2_HM_D40: 68.5K max (hits allocate_async UVM cliff below 128K).
#   F2_HM_D44: 129.7K max (85.7-128.9 tok/s at 128K, 6/6 needles; hits allocate_async UVM cliff past ~130K).
#   F2_HM_D46: tree=128 68.5K-verified / 128K profile.
#   F2_HM_D52: all 52 down_proj, verified clean through 241.8K tok (0 alloc_fb, 17 graceful kv_fb, 0 OOM).
F2_HM_D40="layers.1.mlp.down_proj.,layers.2.mlp.down_proj.,layers.4.mlp.down_proj.,layers.5.mlp.down_proj.,layers.6.mlp.down_proj.,layers.7.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.14.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.21.mlp.down_proj.,layers.22.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.29.mlp.down_proj.,layers.30.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.37.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.44.mlp.down_proj.,layers.45.mlp.down_proj.,layers.46.mlp.down_proj.,layers.47.mlp.down_proj.,layers.49.mlp.down_proj.,layers.50.mlp.down_proj."
F2_HM_D44="layers.1.mlp.down_proj.,layers.2.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.6.mlp.down_proj.,layers.7.mlp.down_proj.,layers.8.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.14.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.18.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.22.mlp.down_proj.,layers.23.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.28.mlp.down_proj.,layers.29.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.33.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.37.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.43.mlp.down_proj.,layers.44.mlp.down_proj.,layers.45.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.49.mlp.down_proj.,layers.50.mlp.down_proj."
F2_HM_D46="layers.1.mlp.down_proj.,layers.2.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.5.mlp.down_proj.,layers.6.mlp.down_proj.,layers.8.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.13.mlp.down_proj.,layers.14.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.18.mlp.down_proj.,layers.20.mlp.down_proj.,layers.21.mlp.down_proj.,layers.22.mlp.down_proj.,layers.23.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.28.mlp.down_proj.,layers.29.mlp.down_proj.,layers.30.mlp.down_proj.,layers.31.mlp.down_proj.,layers.33.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.37.mlp.down_proj.,layers.38.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.43.mlp.down_proj.,layers.45.mlp.down_proj.,layers.46.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.49.mlp.down_proj.,layers.50.mlp.down_proj."
F2_HM_D52="layers.0.mlp.down_proj.,layers.1.mlp.down_proj.,layers.2.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.5.mlp.down_proj.,layers.6.mlp.down_proj.,layers.7.mlp.down_proj.,layers.8.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.13.mlp.down_proj.,layers.14.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.18.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.21.mlp.down_proj.,layers.22.mlp.down_proj.,layers.23.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.28.mlp.down_proj.,layers.29.mlp.down_proj.,layers.30.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.33.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.37.mlp.down_proj.,layers.38.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.43.mlp.down_proj.,layers.44.mlp.down_proj.,layers.45.mlp.down_proj.,layers.46.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.49.mlp.down_proj.,layers.50.mlp.down_proj.,layers.51.mlp.down_proj."
f2_hm_for_128k() {
  case "$1" in
    128) printf '%s' "$F2_HM_D46" ;;
    *)   printf '%s' "$F2_HM_D44" ;;
  esac
}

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
    if [ "$ACTIVE_VARIANT" = "f4-loop" ]; then
      # Loop-aware placement: keep 100% of looped window [16..27] VRAM-resident (0 extra PCIe DMA per loop pass!).
      # 21 full MLPs strictly from [0..15] U [28..51] give ~642 MiB extra headroom for 88 virtual KV layers
      # + 9 extra CUDA loop methods so cudaGraph capture succeeds with 0 managed fallbacks on 16 GB RTX 5080.
      VRAM_RESERVE_MB=2600
      DMA_SLOT_MB=144
      DMA_RING_SLOTS=2
      DMA_EARLY_FORK=1
      HM_PATTERNS="layers.1.mlp.,layers.3.mlp.,layers.5.mlp.,layers.7.mlp.,layers.9.mlp.,layers.11.mlp.,layers.13.mlp.,layers.15.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.34.mlp.,layers.36.mlp.,layers.38.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
    elif [ "$ACTIVE_VARIANT" = "f2-sm120" ] || [ "$ACTIVE_VARIANT" = "f3-frontier" ]; then
      if [ "$ARCH" = "sm89" ] || [ "$ARCH" = "sm86" ]; then
        # sm89/sm86 INT4 .ptd is 16.0 GB (~1.4 GB smaller than sm120's 17.4 GB): 14 interleaved MLPs, 134 MiB ring.
        VRAM_RESERVE_MB=2400
        DMA_SLOT_MB=134
        DMA_RING_SLOTS=2
        DMA_EARLY_FORK=1
        HM_PATTERNS="layers.2.mlp.,layers.6.mlp.,layers.10.mlp.,layers.14.mlp.,layers.18.mlp.,layers.21.mlp.,layers.25.mlp.,layers.29.mlp.,layers.33.mlp.,layers.37.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.50.mlp."
      else
        # Verified on RTX 5080 (f5+c20 & f3+c15): 18 full MLPs keep 0 kv_fb through 128K (0 alloc_fb, 0 OOM).
        VRAM_RESERVE_MB=2400
        DMA_SLOT_MB=144
        DMA_RING_SLOTS=2
        DMA_EARLY_FORK=1
        HM_PATTERNS="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
      fi
    else
      VRAM_RESERVE_MB=1200
      DMA_SLOT_MB=76
      DMA_RING_SLOTS=2
      DMA_EARLY_FORK=1
      HM_PATTERNS="layers.0.mlp.down_proj.,layers.1.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.5.mlp.down_proj.,layers.7.mlp.down_proj.,layers.8.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.12.mlp.down_proj.,layers.13.mlp.down_proj.,layers.14.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.18.mlp.down_proj.,layers.20.mlp.down_proj.,layers.21.mlp.down_proj.,layers.22.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.29.mlp.down_proj.,layers.30.mlp.down_proj.,layers.31.mlp.down_proj.,layers.33.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.37.mlp.down_proj.,layers.38.mlp.down_proj.,layers.39.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.43.mlp.down_proj.,layers.44.mlp.down_proj.,layers.46.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.50.mlp.down_proj.,layers.51.mlp.down_proj."
    fi
    ;;
  fast-128k)
    CONTEXT=131072
    PREFIX_CACHE_ENTRIES=0
    VRAM_RESERVE_MB=1200
    DMA_SLOT_MB=76
    DMA_RING_SLOTS=2
    DMA_EARLY_FORK=1
    if [ "$ACTIVE_VARIANT" = "f4-loop" ]; then
      # Loop-aware placement: keep 100% of looped window [16..27] VRAM-resident (0 extra PCIe DMA per loop pass!).
      # 21 full MLPs strictly from [0..15] U [28..51] give ~642 MiB extra headroom for 88 virtual KV layers
      # + 9 extra CUDA loop methods so cudaGraph capture succeeds with 0 managed fallbacks on 16 GB RTX 5080.
      VRAM_RESERVE_MB=2600
      DMA_SLOT_MB=144
      DMA_RING_SLOTS=2
      DMA_EARLY_FORK=1
      HM_PATTERNS="layers.1.mlp.,layers.3.mlp.,layers.5.mlp.,layers.7.mlp.,layers.9.mlp.,layers.11.mlp.,layers.13.mlp.,layers.15.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.34.mlp.,layers.36.mlp.,layers.38.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp."
    elif [ "$ACTIVE_VARIANT" = "f2-sm120" ] || [ "$ACTIVE_VARIANT" = "f3-frontier" ]; then
      # Verified clean through 129.7K tok on Vast RTX 5080 (d44: 85.7-128.9 tok/s, 6/6 needles; d40 timed out below 128K).
      HM_PATTERNS="$(f2_hm_for_128k "$RESOLVED_TREE")"
    else
      HM_PATTERNS="layers.0.mlp.down_proj.,layers.1.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.5.mlp.down_proj.,layers.7.mlp.down_proj.,layers.8.mlp.down_proj.,layers.9.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.13.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.21.mlp.down_proj.,layers.23.mlp.down_proj.,layers.24.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.28.mlp.down_proj.,layers.30.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.38.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.42.mlp.down_proj.,layers.43.mlp.down_proj.,layers.44.mlp.down_proj.,layers.46.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.50.mlp.down_proj.,layers.51.mlp.down_proj."
    fi
    ;;
  turbo-24k)
    CONTEXT=24576
    PREFIX_CACHE_ENTRIES=0
    VRAM_RESERVE_MB=1200
    DMA_SLOT_MB=76
    DMA_RING_SLOTS=2
    DMA_EARLY_FORK=1
    HM_PATTERNS="layers.0.mlp.down_proj.,layers.1.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.6.mlp.down_proj.,layers.7.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.12.mlp.down_proj.,layers.13.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.22.mlp.down_proj.,layers.23.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.28.mlp.down_proj.,layers.29.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.38.mlp.down_proj.,layers.39.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.44.mlp.down_proj.,layers.45.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.50.mlp.down_proj.,layers.51.mlp.down_proj."
    ;;
  agent-cached)
    CONTEXT=262144
    PREFIX_CACHE_ENTRIES=1
    VRAM_RESERVE_MB=2000
    DMA_SLOT_MB=144
    DMA_RING_SLOTS=2
    DMA_EARLY_FORK=1
    HM_PATTERNS="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
    ;;
  deep-512k)
    CONTEXT=524288
    PREFIX_CACHE_ENTRIES=0
    VRAM_RESERVE_MB=2400
    DMA_SLOT_MB=144
    DMA_RING_SLOTS=2
    DMA_EARLY_FORK=1
    # Verified on Vast RTX 5080 (workers/c13 gated 160K): 24 zero-adjacent even-spaced full MLPs
    # lift 480K decode from 6.1-6.7 tok/s (18mlp) to 47.8-70.7 tok/s (10.5x!), 6/6 needles, 0 alloc_fb, 0 OOM.
    HM_PATTERNS="layers.2.mlp.,layers.4.mlp.,layers.6.mlp.,layers.8.mlp.,layers.10.mlp.,layers.12.mlp.,layers.14.mlp.,layers.16.mlp.,layers.18.mlp.,layers.20.mlp.,layers.22.mlp.,layers.24.mlp.,layers.26.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.34.mlp.,layers.36.mlp.,layers.38.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp."
    ;;
  *)
    echo "[serve_local_5080] ERROR: unknown profile '$PROFILE' (expected balanced-256k|fast-128k|turbo-24k|agent-cached|deep-512k)" >&2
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
  echo "[serve_local_5080] Deploying worker from $WORKER_DIR -> $INSTALLED_DIR"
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
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done

PRELOAD_ENV=()
if [ "$USE_DMA" = "1" ] && [ -f "$DMA_SO" ]; then
  PRELOAD_ENV=(LD_PRELOAD="$DMA_SO" MUSE_OPT_DMA_STAGE=1 MUSE_OPT_DMA_STAGE_PREFETCH=1 MUSE_OPT_DMA_STAGE_GRAPH=1 MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH="$USE_GRAPH_PF" MUSE_OPT_DMA_STAGE_EARLY_FORK="$DMA_EARLY_FORK" MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH="$USE_DRAFT_PF" MUSE_OPT_DMA_STAGE_SLOT_MB="$DMA_SLOT_MB" MUSE_OPT_DMA_STAGE_RING_SLOTS="$DMA_RING_SLOTS")
else
  PRELOAD_ENV=(MUSE_OPT_DMA_STAGE=0)
fi

MODEL_ARGS=()
[ -n "$MODEL_PATH" ] && MODEL_ARGS=(--model "$MODEL_PATH")

TREE_ENV=(MUSE_OPT_TREE_VERIFY="$RESOLVED_TREE")
[ -n "$TREE_TEMP" ] && TREE_ENV+=(MUSE_OPT_TREE_TEMP="$TREE_TEMP")
[ -n "$TREE_MAX_FRONTIER" ] && TREE_ENV+=(MUSE_OPT_TREE_MAX_FRONTIER="$TREE_MAX_FRONTIER")

SAM_SHARED="$USE_SAM"
[ "$USE_SAM_IN_TREE" = "1" ] && SAM_SHARED=1
SAM_ENV=(MUSE_OPT_SAM_DECODING="$USE_SAM" MUSE_OPT_SAM_IN_TREE="$USE_SAM_IN_TREE" MUSE_OPT_SAM_TREE_BRANCH="$SAM_TREE_BRANCH" MUSE_OPT_SAM_SHARED_POOL="$SAM_SHARED" MUSE_OPT_SAM_MAX_PROPOSALS="$SAM_MAX_PROPOSALS")
if [ "$USE_SAM_IN_TREE" = "1" ] || [ "$USE_SAM" = "1" ]; then
  SAM_ENV+=(MUSE_OPT_SAM_PREEMPT_LEN=6)
fi
[ -n "$SAM_MIN_MATCH" ] && SAM_ENV+=(MUSE_OPT_SAM_MIN_MATCH="$SAM_MIN_MATCH")

LOOP_ENV=(MUSE_OPT_EFFORT_LOOP_MAP="$EFFORT_LOOP_MAP")
if [ "$LOOP_COUNT" != "auto" ]; then
  LOOP_ENV+=(MUSE_OPT_LOOP_COUNT="$LOOP_COUNT")
fi

if [ -z "${GLIBC_TUNABLES:-}" ]; then
  export GLIBC_TUNABLES="glibc.rtld.execstack=2"
fi
echo "[serve_local_5080] Launching profile=$PROFILE variant=$ACTIVE_VARIANT tree=$RESOLVED_TREE${TREE_TEMP:+(T=$TREE_TEMP)}${TREE_MAX_FRONTIER:+(gate=$TREE_MAX_FRONTIER)} loop=$LOOP_COUNT(map=$EFFORT_LOOP_MAP) context=$CONTEXT port=$PORT prefix_cache=$PREFIX_CACHE_ENTRIES rewind=$USE_REWIND dma=$USE_DMA(gpf=$USE_GRAPH_PF,ef=$DMA_EARLY_FORK,dpf=$USE_DRAFT_PF,${DMA_SLOT_MB}Mx${DMA_RING_SLOTS}) async=$USE_ASYNC lookup=$USE_LOOKUP(K=$LOOKUP_PROPOSALS) sam=$USE_SAM/tree=$USE_SAM_IN_TREE(b=$SAM_TREE_BRANCH,max=$SAM_MAX_PROPOSALS${SAM_MIN_MATCH:+,min=$SAM_MIN_MATCH}) resv=${VRAM_RESERVE_MB}M"
exec env \
  "${PRELOAD_ENV[@]}" \
  "${TREE_ENV[@]}" \
  "${SAM_ENV[@]}" \
  "${LOOP_ENV[@]}" \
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
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
  MUSE_OPT_VRAM_RESERVE_MB="$VRAM_RESERVE_MB" \
  MUSE_OPT_KV_MAX_COLUMNS=2 \
  MUSE_OPT_KV_SINGLE_COL=1 \
  MUSE_OPT_KV_SINGLE_COL_PAD=1 \
  MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
  MALLOC_ARENA_MAX=2 \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_KV_GROW_STEP_MB=256 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  MUSE_OPT_KV_MANAGED_FALLBACK=1 \
  "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py" \
    "${MODEL_ARGS[@]}" \
    --port "$PORT" \
    --dflash \
    --context "$CONTEXT" \
    --concurrency 1 \
    --prefix-cache-entries "$PREFIX_CACHE_ENTRIES"

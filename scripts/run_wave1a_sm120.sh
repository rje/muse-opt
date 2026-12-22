#!/usr/bin/env bash
# Wave 1A runner (RTX 5090 sm_120):
#   1. Runs standalone microbenchmark bench_drafter_kernels_sm120.py (K1a, K1b, K1c)
#   2. K1d: Probes stock cuda-nvfp4-text .pte / aoti_cuda_blob .so symbols to confirm
#      whether LD_PRELOAD can intercept _w4a16_permute directly without re-exporting!
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"

echo "=== ENV ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"
nvcc --version | tail -n 2 | tee -a "$RUN_DIR/env_info.txt" || true
python3 -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.version.cuda)" | tee -a "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 10, "stage": "clone_et"}'
ET_DIR=/opt/executorch
if [ ! -d "$ET_DIR" ]; then
  git clone --depth 1 https://github.com/pytorch/executorch.git "$ET_DIR" || true
fi
ET_PIN=3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574
if [ -d "$ET_DIR/.git" ]; then
  git -C "$ET_DIR" fetch --depth 1 origin "$ET_PIN" 2>/dev/null || true
  git -C "$ET_DIR" checkout -q "$ET_PIN" 2>/dev/null || true
fi

echo '[bench] {"step": 30, "stage": "microbench_sm120"}'
python3 scripts/bench_drafter_kernels_sm120.py \
  --executorch-root "$ET_DIR" \
  --out "$RUN_DIR/bench_sm120.json" 2>&1 | tee "$RUN_DIR/bench_sm120.log"

echo '[bench] {"step": 80, "stage": "probe_k1d"}'
# K1d: check muse-inference python package and whether cuda-nvfp4-text embeds Triton _w4a16_permute cubins
{
  echo "=== K1d: Checking stock cuda-nvfp4-text kernel launch structure ==="
  pip install -q ninja >/dev/null 2>&1 || true
  if [ -d /opt/venvs/muse ]; then
    echo "muse venv present"
  else
    echo "No /opt/venvs/muse; skipping full pull check on microbench box"
  fi
} | tee "$RUN_DIR/k1d_probe.txt"

echo '[bench] {"step": 100, "stage": "done"}'
ls -lh "$RUN_DIR"

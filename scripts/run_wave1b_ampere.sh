#!/usr/bin/env bash
# Wave 1B runner (RTX 4090 sm_89):
#   1. Standalone microbenchmark bench_drafter_kernels_ampere.py (K2, K3)
#   2. Note: checks Triton/nvcc/PyTorch versions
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

echo '[bench] {"step": 30, "stage": "microbench_ampere"}'
python3 scripts/bench_drafter_kernels_ampere.py \
  --executorch-root "$ET_DIR" \
  --out "$RUN_DIR/bench_ampere.json" 2>&1 | tee "$RUN_DIR/bench_ampere.log"

echo '[bench] {"step": 100, "stage": "done"}'
ls -lh "$RUN_DIR"

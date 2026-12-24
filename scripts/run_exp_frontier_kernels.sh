#!/usr/bin/env bash
# Lightweight SM120 NVFP4 Triton + PCIe DMA kernel benchmark runner (RTX 5080 / RTX 5090).
# Zero model downloads! Uses system python3 (PyTorch 2.10 + Triton 3.6).
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
TAG="${2:-sm120}"
mkdir -p "$RUN_DIR"

echo "=== ENV INFO ($TAG) ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"
lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 | tee -a "$RUN_DIR/env_info.txt" || true

echo '[kernels] {"step": 15, "stage": "run_bench"}'
python3 scripts/bench_frontier_kernels_sm120.py --out "$RUN_DIR/frontier_kernels.json" 2>&1 | tee "$RUN_DIR/frontier_kernels.log"
echo '[kernels] {"step": 100, "stage": "done"}'

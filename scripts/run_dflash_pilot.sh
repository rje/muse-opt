#!/usr/bin/env bash
# Phase 6B (DRAFT — do NOT launch until Phase 6A review complete):
# H100 80GB wrapper for DFlash-2 LoRA + Conv/Selector pilot.
set -euo pipefail
RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"
python3 -m pip install -q --break-system-packages huggingface_hub safetensors datasets 2>/dev/null \
  || python3 -m pip install -q huggingface_hub safetensors datasets
python3 scripts/train_dflash_lora_pilot.py --dry-run --out-dir "$RUN_DIR/dry_check"
echo '[bench] {"step": 100, "stage": "draft_ready"}'

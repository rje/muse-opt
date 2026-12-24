#!/usr/bin/env bash
# Vast A100 80 GB runner for Glimmer 1.5 Frontier Probes (GRIFFIN/TEAL, XAttention/TidalDecode, TurboQuant).
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[probes] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers accelerate

TARGET_DIR="/workspace/target_int4"
mkdir -p "$TARGET_DIR"

echo '[probes] {"step": 10, "stage": "download_target"}'
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=["*.json", "tokenizer*", "chat_template*", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
)
print("downloaded target shards 1-3 OK")
PY

python3 scripts/exp_frontier_probes_2026.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR" \
  --seq-len 8192

echo '[probes] {"step": 100, "stage": "done"}'

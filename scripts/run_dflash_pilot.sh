#!/usr/bin/env bash
# Phase 6B: 80 GB A100/H100 wrapper for DFlash-2 LoRA + Conv/Selector pilot.
set -euo pipefail
RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"

python3 -m pip install -q --break-system-packages huggingface_hub safetensors datasets "tokenizers<1.0" 2>/dev/null \
  || python3 -m pip install -q huggingface_hub safetensors datasets "tokenizers<1.0"

# Fast CPU sanity check before downloading weights
python3 scripts/train_dflash_lora_pilot.py --dry-run --out-dir "$RUN_DIR/dry_check"

echo '[bench] {"step": 2, "stage": "download_models"}'
TARGET_DIR="/opt/models/Muse-Glimmer-1.5-30B-INT4"
ASST_DIR="/opt/models/Muse-Glimmer-1.5-30B-assistant"
mkdir -p "$TARGET_DIR" "$ASST_DIR"

python3 - <<'PY'
from huggingface_hub import snapshot_download
print("Downloading Muse-Glimmer-1.5-30B-INT4 (shards 1-3, text only)...", flush=True)
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="/opt/models/Muse-Glimmer-1.5-30B-INT4",
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    ],
)
print("Downloading Muse-Glimmer-1.5-30B-assistant (BF16)...", flush=True)
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-assistant",
    local_dir="/opt/models/Muse-Glimmer-1.5-30B-assistant",
    allow_patterns=["config.json", "model.safetensors"],
)
print("Downloads complete.", flush=True)
PY

python3 scripts/train_dflash_lora_pilot.py \
  --target-dir "$TARGET_DIR" \
  --assistant-dir "$ASST_DIR" \
  --out-dir "$RUN_DIR" \
  --max-steps 500 \
  --max-train-minutes 35 \
  --eval-every 125 \
  2>&1 | tee "$RUN_DIR/train_pilot.log"

test -f "$RUN_DIR/pilot_summary.json"
echo '[bench] {"step": 100, "stage": "done"}'

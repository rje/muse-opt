#!/usr/bin/env bash
# Phase 6C Job 2: On-policy DFlash-2 LoRA + Conv/Selector distillation on 80 GB A100/H100
# using exact Muse-Glimmer chat_template.jinja + RTX 5090 on-policy trajectories.
set -euo pipefail
RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
ONPOLICY_JSONL="${ONPOLICY_JSONL:-${DATA:-/workspace/data}/onpolicy/onpolicy_trajectories.jsonl}"
mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"
test -f "$ONPOLICY_JSONL" || { echo "ERROR: missing $ONPOLICY_JSONL" >&2; exit 1; }

python3 -m pip install -q --break-system-packages huggingface_hub safetensors datasets "tokenizers<1.0" jinja2 2>/dev/null \
  || python3 -m pip install -q huggingface_hub safetensors datasets "tokenizers<1.0" jinja2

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
  --onpolicy-jsonl "$ONPOLICY_JSONL" \
  --out-dir "$RUN_DIR" \
  --lora-r 64 \
  --lora-alpha 64 \
  --lr-lora 4e-5 \
  --lr-conv-sel 8e-6 \
  --seq-len 1280 \
  --m-blocks 24 \
  --grad-accum 4 \
  --max-steps 400 \
  --eval-every 100 \
  --max-train-minutes 30 \
  --rollout-max-new-tokens 160 \
  2>&1 | tee "$RUN_DIR/train_onpolicy.log"

test -f "$RUN_DIR/pilot_summary.json"
echo '[bench] {"step": 100, "stage": "done"}'

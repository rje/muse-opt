#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
mkdir -p "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN_DIR/env_info.txt"
python3 -m pip install -q --break-system-packages huggingface_hub safetensors 2>/dev/null || python3 -m pip install -q huggingface_hub safetensors

AST_DIR="/opt/models/Muse-Glimmer-1.5-30B-INT4-assistant"
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", local_dir="$AST_DIR", allow_patterns=["*.json", "*.safetensors"])
PY
python3 scripts/bench_wave4_conv.py --assistant-dir "$AST_DIR" --out "$RUN_DIR/bench_wave4_conv.json"
echo '[bench] {"step": 100, "stage": "done"}'

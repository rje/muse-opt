#!/usr/bin/env bash
# Phase 2 Vast H100/A100 runner: Train multi-domain difficulty-anchored LoopBridge
# + fast 3-domain held-out NLL & DFlash-2 tree=64 validation (no slow eager decode).
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/loop_bridge" "$RUN_DIR/datasets"

WIN_START="${LOOP_WIN_START:-16}"
WIN_END="${LOOP_WIN_END:-28}"
L_MAX="${LOOP_L_MAX:-3}"
RANK="${LOOP_RANK:-384}"
INIT_ALPHAS="${LOOP_INIT_ALPHAS:-0.30,0.20,0.15}"
INIT_BETA="${LOOP_INIT_BETA:-0.15}"
STEPS="${LOOP_STEPS:-350}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[train_lb] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate

TARGET_DIR="/workspace/target_int4"
DRAFT_DIR="/workspace/draft_assistant"
mkdir -p "$TARGET_DIR" "$DRAFT_DIR"

echo '[train_lb] {"step": 8, "stage": "download_target_draft_and_excl"}'
python3 - <<PY
import json, pathlib, random
from datasets import load_dataset
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=[
        "*.json", "tokenizer*", "chat_template*",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    ],
)
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-assistant",
    local_dir="$DRAFT_DIR",
    allow_patterns=["*.json", "*.safetensors"],
)

ds_dir = pathlib.Path("$RUN_DIR/datasets")
# Build exclusion JSONLs for contamination-free training
ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
with (ds_dir / "excl_aime.jsonl").open("w") as f:
    for r in ds24:
        f.write(json.dumps({"problem": r["problem"]}) + "\n")
    for r in load_dataset("math-ai/aime25", split="test"):
        f.write(json.dumps({"problem": r["problem"]}) + "\n")

with (ds_dir / "excl_math500.jsonl").open("w") as f:
    for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        f.write(json.dumps({"problem": r["problem"]}) + "\n")

try:
    with (ds_dir / "excl_he.jsonl").open("w") as f:
        for r in load_dataset("evalplus/humanevalplus", split="test"):
            f.write(json.dumps({"prompt": r["prompt"]}) + "\n")
except Exception as e:
    print("excl_he skip:", e)

try:
    with (ds_dir / "excl_swe.jsonl").open("w") as f:
        for r in load_dataset("princeton-nlp/SWE-bench_Verified", split="test"):
            f.write(json.dumps({"problem_statement": r["problem_statement"]}) + "\n")
except Exception as e:
    print("excl_swe skip:", e)
print("Models & exclusion sets ready")
PY

python3 scripts/train_loop_bridge.py \
  --target-dir "$TARGET_DIR" \
  --draft-dir "$DRAFT_DIR" \
  --out-dir "$RUN_DIR/loop_bridge" \
  --excl-jsonl "$RUN_DIR/datasets/excl_aime.jsonl" "$RUN_DIR/datasets/excl_math500.jsonl" "$RUN_DIR/datasets/excl_he.jsonl" "$RUN_DIR/datasets/excl_swe.jsonl" \
  --window-start "$WIN_START" \
  --window-end "$WIN_END" \
  --l-max "$L_MAX" \
  --rank "$RANK" \
  --init-alphas "$INIT_ALPHAS" \
  --init-beta "$INIT_BETA" \
  --steps "$STEPS" \
  --grad-accum 4 \
  --seq-len 1536 \
  --max-examples 1000 \
  --lr 2.5e-4 \
  --hard-weight 2.0 \
  --kl-weight 0.05 \
  --val-every 50

cp "$RUN_DIR/loop_bridge/summary.json" "$RUN_DIR/summary.json"
echo '[train_lb] {"step": 100, "stage": "done"}'

#!/usr/bin/env bash
# Phase 2 Vast H100/A100 runner: Train LoopBridge adapter + evaluate L=0,1,2,3 on MATH-500 L5 & AIME.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/loop_bridge" "$RUN_DIR/datasets" "$RUN_DIR/eval"

WIN_START="${LOOP_WIN_START:-12}"
WIN_END="${LOOP_WIN_END:-26}"
L_MAX="${LOOP_L_MAX:-3}"
RANK="${LOOP_RANK:-256}"
INIT_ALPHAS="${LOOP_INIT_ALPHAS:-0.4,0.3,0.25}"
INIT_BETA="${LOOP_INIT_BETA:-0.15}"
STEPS="${LOOP_STEPS:-400}"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[train_lb] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate sympy || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate sympy

TARGET_DIR="/workspace/target_int4"
mkdir -p "$TARGET_DIR"

echo '[train_lb] {"step": 8, "stage": "download_target_and_eval_datasets"}'
DRAFT_DIR="/workspace/draft_assistant"
mkdir -p "$DRAFT_DIR"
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
ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
aime_rows = [
    {"id": f"aime2024_{r.get('id', i)}", "year": 2024, "problem": r["problem"].strip(), "answer": str(int(str(r["answer"]).strip()))}
    for i, r in enumerate(ds24)
]
ds25 = load_dataset("math-ai/aime25", split="test")
for i, r in enumerate(ds25):
    aime_rows.append({"id": f"aime2025_{r.get('id', i)}", "year": 2025, "problem": r["problem"].strip(), "answer": str(int(str(r["answer"]).strip()))})
with (ds_dir / "aime_24_25.jsonl").open("w") as f:
    for r in aime_rows:
        f.write(json.dumps(r) + "\n")

dsm = load_dataset("HuggingFaceH4/MATH-500", split="test")
l5 = sorted([r for r in dsm if int(r["level"]) == 5], key=lambda r: r.get("unique_id", r["problem"]))
rng = random.Random(42)
rng.shuffle(l5)
l5_100 = sorted(l5[:100], key=lambda r: r.get("unique_id", r["problem"]))
with (ds_dir / "math500_l5.jsonl").open("w") as f:
    for i, r in enumerate(l5_100):
        f.write(json.dumps({"id": r.get("unique_id") or f"math500_l5_{i}", "problem": r["problem"].strip(), "answer": str(r["answer"]).strip()}) + "\n")
print("Target & eval datasets ready")
PY

python3 scripts/train_loop_bridge.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR/loop_bridge" \
  --excl-jsonl "$RUN_DIR/datasets/aime_24_25.jsonl" "$RUN_DIR/datasets/math500_l5.jsonl" \
  --window-start "$WIN_START" \
  --window-end "$WIN_END" \
  --l-max "$L_MAX" \
  --rank "$RANK" \
  --init-alphas "$INIT_ALPHAS" \
  --init-beta "$INIT_BETA" \
  --steps "$STEPS" \
  --grad-accum 4 \
  --seq-len 1536 \
  --max-examples 800 \
  --val-every 50

echo '[train_lb] {"step": 80, "stage": "eval_heldout_l0_to_lmax"}'
python3 scripts/eval_loop_bridge_a100.py \
  --target-dir "$TARGET_DIR" \
  --bridge-ckpt "$RUN_DIR/loop_bridge/loop_bridge.pt" \
  --draft-dir "$DRAFT_DIR" \
  --math500-jsonl "$RUN_DIR/datasets/math500_l5.jsonl" \
  --aime-jsonl "$RUN_DIR/datasets/aime_24_25.jsonl" \
  --out-dir "$RUN_DIR/eval" \
  --batch-size 16 \
  --math-limit 48 \
  --aime-offset 30 \
  --aime-limit 30 \
  --math-max-tokens 4096 \
  --aime-max-tokens 6144

cp "$RUN_DIR/eval/eval_summary.json" "$RUN_DIR/summary.json"
echo '[train_lb] {"step": 100, "stage": "done"}'

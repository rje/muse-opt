#!/usr/bin/env bash
# Phase 1 Vast A100 80 GB runner: Multi-iteration latent looping science sweep + batched reasoning eval.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/loop_science" "$RUN_DIR/datasets"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[loop_sci] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate sympy || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate sympy

TARGET_DIR="/workspace/target_int4"
DRAFT_DIR="/workspace/draft_assistant"
mkdir -p "$TARGET_DIR" "$DRAFT_DIR"

echo '[loop_sci] {"step": 8, "stage": "download_models_and_datasets"}'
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
# Exact same frozen AIME 24/25 & MATH-500 L5 ordering as local /mnt/data/muse-opt/datasets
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
print(f"Prepared target, draft, aime={len(aime_rows)}, math500_l5={len(l5_100)}")
PY

python3 scripts/exp_loop_science_a100.py \
  --target-dir "$TARGET_DIR" \
  --draft-dir "$DRAFT_DIR" \
  --out-dir "$RUN_DIR/loop_science" \
  --math500-jsonl "$RUN_DIR/datasets/math500_l5.jsonl" \
  --aime-jsonl "$RUN_DIR/datasets/aime_24_25.jsonl" \
  --batch-size 24 \
  --math-max-tokens 4096 \
  --aime-max-tokens 6144

cp "$RUN_DIR/loop_science/loop_science_report.json" "$RUN_DIR/summary.json"
echo '[loop_sci] {"step": 100, "stage": "done"}'

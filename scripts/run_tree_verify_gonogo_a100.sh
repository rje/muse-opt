#!/usr/bin/env bash
# Vast A100 80 GB runner for Track A: DFlash-2 Tree Verification Go/No-Go Simulation.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/tree_verify"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[tree] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate

TARGET_DIR="/workspace/target_int4"
DRAFT_DIR="/workspace/draft_assistant"
mkdir -p "$TARGET_DIR" "$DRAFT_DIR"

echo '[tree] {"step": 10, "stage": "download_target_and_draft"}'
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=["*.json", "tokenizer*", "chat_template*", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
)
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-assistant",
    local_dir="$DRAFT_DIR",
    allow_patterns=["*.json", "*.safetensors"],
)
print("downloaded target shards 1-3 + draft assistant OK")
PY

echo '[tree] {"step": 20, "stage": "download_test6_prompts"}'
TEST6_JSONL="/workspace/lcb_test6.jsonl"
python3 - <<PY
import json
from huggingface_hub import hf_hub_download
p = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
rows = []
with open(p, encoding="utf-8") as f:
    for ln in f:
        if not ln.strip(): continue
        r = json.loads(ln)
        if r.get("difficulty") == "hard":
            rows.append({"question_id": r["question_id"], "difficulty": r["difficulty"], "question_content": r["question_content"][:2500]})
        if len(rows) >= 12:
            break
with open("$TEST6_JSONL", "w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} hard test6 prompts")
PY

python3 scripts/exp_tree_verify_gonogo.py \
  --target-dir "$TARGET_DIR" \
  --draft-dir "$DRAFT_DIR" \
  --out-dir "$RUN_DIR/tree_verify" \
  --test6-jsonl "$TEST6_JSONL" \
  --max-new-tokens 192 \
  --stride 8

echo '[tree] {"step": 95, "stage": "summarize"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
rep = json.loads((rd / "tree_verify" / "tree_verify_report.json").read_text())
summary = {
    "elapsed_s": rep.get("elapsed_s"),
    "vram_gib": rep.get("vram_gib"),
    "n_anchors": rep.get("n_anchors"),
    "all": (rep.get("summary") or {}).get("all"),
    "code": (rep.get("summary") or {}).get("code"),
    "lcb_hard": (rep.get("summary") or {}).get("lcb_hard"),
    "math": (rep.get("summary") or {}).get("math"),
}
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo '[tree] {"step": 100, "stage": "done"}'

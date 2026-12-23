#!/usr/bin/env bash
# Fast BF16-cached A100 80 GB Pass@1 Showdown runner.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/bf16_pass1"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[bf16] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate

TARGET_DIR="/workspace/target_int4"
mkdir -p "$TARGET_DIR"
echo '[bf16] {"step": 12, "stage": "download_target_shards_1_3"}'
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=["*.json", "tokenizer*", "chat_template*", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
)
print("downloaded target shards 1-3 OK")
PY

echo '[bf16] {"step": 25, "stage": "download_test6_prompts"}'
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
        rows.append({"question_id": r["question_id"], "difficulty": r["difficulty"], "question_content": r["question_content"][:3500]})
        if len(rows) >= 20:
            break
with open("$TEST6_JSONL", "w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} test6 prompts")
PY

python3 scripts/exp_bf16_pass1_showdown.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR/bf16_pass1" \
  --test6-jsonl "$TEST6_JSONL" \
  --max-new-tokens 1024

echo '[bf16] {"step": 98, "stage": "summarize"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
rep = json.loads((rd / "bf16_pass1" / "showdown_report.json").read_text())
summary = {
    "elapsed_s": rep.get("elapsed_s"),
    "vram_after_unpack_gib": rep.get("vram_after_unpack_gib"),
    "results": {
        k: {
            "local_base_pass": v["local_base_pass"],
            "total": v["total"],
            "flipped_vs_baseline": v["flipped_vs_baseline"],
            "regressed_vs_baseline": v["regressed_vs_baseline"],
            "evalplus_base": (v.get("evalplus") or {}).get("base_pass"),
            "evalplus_plus": (v.get("evalplus") or {}).get("plus_pass"),
            "elapsed_s": v["elapsed_s"],
        }
        for k, v in (rep.get("results") or {}).items()
    },
}
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo '[bf16] {"step": 100, "stage": "done"}'

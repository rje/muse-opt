#!/usr/bin/env bash
# Track C: Vast A100 80 GB runner for batched (B=8) full HumanEval+ (n=164) looping validation.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/loop_val"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[loop_val] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate

TARGET_DIR="/workspace/target_int4"
mkdir -p "$TARGET_DIR"
echo '[loop_val] {"step": 10, "stage": "download_target_shards_1_3"}'
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=["*.json", "tokenizer*", "chat_template*", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
)
print("downloaded target shards 1-3 OK")
PY

python3 scripts/exp_loop_batched_val.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR/loop_val" \
  --batch-size 8 \
  --max-new-tokens 1024

echo '[loop_val] {"step": 98, "stage": "summarize"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
rep = json.loads((rd / "loop_val" / "loop_val_report.json").read_text())
summary = {
    "elapsed_s": rep.get("elapsed_s"),
    "batch_size": rep.get("batch_size"),
    "results": {
        k: {
            "local_base_pass": v["local_base_pass"],
            "flipped_vs_baseline": len(v["flipped_vs_baseline"]),
            "regressed_vs_baseline": len(v["regressed_vs_baseline"]),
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
echo '[loop_val] {"step": 100, "stage": "done"}'

#!/usr/bin/env bash
# Combined Vast A100 80 GB runner for Overnight Plan v2 Waves 4 (Sub-4-bit audit) & 3 (RYS looping sweep).
# Downloads meta-models/Muse-Glimmer-1.5-30B-INT4 (shards 1-3 only) ONCE to avoid duplicate transfer.
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/sub4bit" "$RUN_DIR/rys_looping"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"
free -h | tee -a "$RUN_DIR/env_info.txt"
df -h /workspace / | tee -a "$RUN_DIR/env_info.txt"

echo '[a100] {"step": 5, "stage": "install_deps"}'
# Ensure torch/safetensors/transformers are available even on PEP 668 Ubuntu images.
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate

TARGET_DIR="/workspace/target_int4"
mkdir -p "$TARGET_DIR"
echo '[a100] {"step": 15, "stage": "download_target_shards_1_3"}'
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=["*.json", "tokenizer*", "chat_template*", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
)
print("downloaded target shards 1-3 OK")
PY

echo '[a100] {"step": 35, "stage": "download_lcb_prompts"}'
PROMPTS_JSONL="/workspace/lcb_prompts.jsonl"
python3 - <<PY
import json
from huggingface_hub import hf_hub_download
p = hf_hub_download("livecodebench/code_generation_lite", "test5.jsonl", repo_type="dataset")
rows = []
with open(p, encoding="utf-8") as f:
    for ln in f:
        if not ln.strip(): continue
        r = json.loads(ln)
        rows.append({"question_id": r["question_id"], "difficulty": r["difficulty"], "question_content": r["question_content"][:3500]})
        if len(rows) >= 60:
            break
with open("$PROMPTS_JSONL", "w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} prompts to $PROMPTS_JSONL")
PY

echo '[a100] {"step": 45, "stage": "wave4_sub4bit_audit"}'
python3 scripts/analyze_sub4bit_offload.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR/sub4bit" \
  --prompts-jsonl "$PROMPTS_JSONL" \
  --n-prompts 8 --seq-len 256

echo '[a100] {"step": 70, "stage": "wave3_rys_looping_sweep"}'
python3 scripts/exp_rys_looping_sweep.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR/rys_looping" \
  --prompts-jsonl "$PROMPTS_JSONL" \
  --n-prompts 12 --seq-len 256 --gen-tokens 192

echo '[a100] {"step": 95, "stage": "summarize"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
s4 = json.loads((rd / "sub4bit" / "sub4bit_audit.json").read_text()) if (rd / "sub4bit" / "sub4bit_audit.json").is_file() else {}
rys = json.loads((rd / "rys_looping" / "rys_looping_report.json").read_text()) if (rd / "rys_looping" / "rys_looping_report.json").is_file() else {}
summary = {
    "sub4bit_recon": s4.get("recon_summary"),
    "sub4bit_combined": {k: {fk: v[fk] for fk in ("mean_kl", "max_kl", "top1_agree", "gate_kl_lt_002", "pcie_5080")} for k, v in (s4.get("combined") or {}).items()},
    "rys_baseline": rys.get("baseline"),
    "rys_best": rys.get("best_looped"),
    "rys_any_beats_baseline": rys.get("any_beats_baseline_nll"),
}
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo '[a100] {"step": 100, "stage": "done"}'

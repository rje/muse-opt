#!/usr/bin/env bash
# Combined Vast A100 80 GB runner for Stage 3B (Damped Looping Pass@1) + Wave 4B (SwiGLU AWQ 3-Bit).
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
mkdir -p "$RUN_DIR/stage3b"

echo "=== ENV INFO ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"

echo '[s3b] {"step": 5, "stage": "install_deps"}'
python3 -m pip install -q --no-cache-dir --break-system-packages huggingface_hub safetensors transformers datasets accelerate || \
  pip install -q --no-cache-dir huggingface_hub safetensors transformers datasets accelerate

TARGET_DIR="/workspace/target_int4"
mkdir -p "$TARGET_DIR"
echo '[s3b] {"step": 15, "stage": "download_target_shards_1_3"}'
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
    local_dir="$TARGET_DIR",
    allow_patterns=["*.json", "tokenizer*", "chat_template*", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"],
)
print("downloaded target shards 1-3 OK")
PY

echo '[s3b] {"step": 30, "stage": "download_test6_prompts"}'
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
        if len(rows) >= 40:
            break
with open("$TEST6_JSONL", "w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} disjoint test6 prompts to $TEST6_JSONL")
PY

python3 scripts/exp_stage3b_looping_and_awq3.py \
  --target-dir "$TARGET_DIR" \
  --out-dir "$RUN_DIR/stage3b" \
  --test6-jsonl "$TEST6_JSONL" \
  --n-awq-prompts 8 --n-nll-prompts 12 --n-he-nll 24 --seq-len 256 --max-new-tokens 384

echo '[s3b] {"step": 95, "stage": "summarize"}'
python3 - "$RUN_DIR" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
rep = json.loads((rd / "stage3b" / "stage3b_report.json").read_text())
summary = {
    "elapsed_s": rep.get("elapsed_s"),
    "awq3_passing_kl_002": {k: v for k, v in (rep.get("awq3_selective") or {}).items() if v.get("gate_kl_lt_002")},
    "nll_baseline": rep.get("nll_baseline"),
    "best_by_he_sol_nll": rep.get("best_by_he_sol_nll"),
    "best_by_t6_nll": rep.get("best_by_t6_nll"),
    "canonical_sanity": rep.get("canonical_sanity"),
    "pass1_he30": {k: {fk: v[fk] for fk in ("pass_count", "total", "pass_rate", "flipped_vs_baseline", "regressed_vs_baseline", "elapsed_s")} for k, v in (rep.get("pass1_he30") or {}).items()},
}
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo '[s3b] {"step": 100, "stage": "done"}'

#!/usr/bin/env bash
# Idempotent remote setup for muse-opt Phase-0 baseline on Vast.ai CUDA hosts.
#
# Creates two isolated virtual environments to avoid transformers/huggingface-hub version clashes:
#   /opt/venvs/muse  - muse-inference (pins transformers<5.19,>=5.18, huggingface-hub<3,>=1.32)
#   /opt/venvs/eval  - aiperf, lm-eval[api], datasets, openai, evalplus
#
# Also checks glibc >= 2.34, GLIBCXX_3.4.30, CUDA driver, and ensures nsys (Nsight Systems) is usable.
set -euo pipefail

echo "=== [setup_remote] BASE PYTHON CHECK ==="
if ! command -v python >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
      [ -f "$f" ] && sed -i 's|http://mirror\.rabisu\.com/ubuntu|http://archive.ubuntu.com/ubuntu|g' "$f" || true
    done
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends python3 python3-pip python-is-python3 ca-certificates git
  fi
fi

echo "=== [setup_remote] SYSTEM CHECK ==="
date -u +%FT%TZ
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
nvidia-smi | grep -i "CUDA Version" || true

python - <<'PY'
import os, re, sys
s = os.confstr("CS_GNU_LIBC_VERSION")
print("glibc:", s)
m = re.search(r"(\d+)\.(\d+)", s or "")
if not m:
    print(f"ERROR: could not parse glibc version from {s!r}", file=sys.stderr)
    sys.exit(1)
v = (int(m.group(1)), int(m.group(2)))
if v < (2, 34):
    print(f"ERROR: glibc {v} < 2.34 required by muse-inference", file=sys.stderr)
    sys.exit(1)
print("glibc check OK:", v)
PY

python -c "
p = '/usr/lib/x86_64-linux-gnu/libstdc++.so.6'
try:
    found = b'GLIBCXX_3.4.30' in open(p, 'rb').read()
except OSError as exc:
    found = False
    print(f'WARNING: could not inspect {p}: {exc}')
print('GLIBCXX_3.4.30 found:', found)
if not found:
    print('WARNING: GLIBCXX_3.4.30 not found; muse-inference wheel may fail to load')
"

echo "=== [setup_remote] NSIGHT TOOLS ==="
find_nsys() {
  if command -v nsys >/dev/null 2>&1; then
    command -v nsys
    return 0
  fi
  for cand in /usr/local/cuda*/bin/nsys /opt/nvidia/nsight-systems*/*/nsys /opt/nvidia/nsight-systems*/bin/nsys; do
    if [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

find_ncu() {
  if command -v ncu >/dev/null 2>&1; then
    command -v ncu
    return 0
  fi
  for cand in /usr/local/cuda*/bin/ncu /opt/nvidia/nsight-compute*/*/ncu /opt/nvidia/nsight-compute*/bin/ncu; do
    if [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

if ! NSYS_BIN=$(find_nsys); then
  echo "nsys not found; attempting install from NVIDIA CUDA repo (avoiding Ubuntu libnvidia-compute-* conflict)..."
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    # Vast runtime images can ship a broken mirror.rabisu.com apt source.
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
      [ -f "$f" ] && sed -i 's|http://mirror\.rabisu\.com/ubuntu|http://archive.ubuntu.com/ubuntu|g' "$f" || true
    done
    # Auto-detect Ubuntu 24.04 vs 22.04 for NVIDIA CUDA keyring repo.
    UBU_REPO="ubuntu2204"
    if [ -f /etc/os-release ] && grep -q 'VERSION_ID="24\.04"' /etc/os-release; then
      UBU_REPO="ubuntu2404"
    fi
    # Use NVIDIA's official CUDA keyring repo so we get modern nsight-systems-cli without pulling Ubuntu driver packages.
    python -c "import urllib.request; urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/${UBU_REPO}/x86_64/cuda-keyring_1.1-1_all.deb', '/tmp/cuda-keyring.deb')" \
      && dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 \
      && rm -f /tmp/cuda-keyring.deb \
      || echo "WARNING: could not install cuda-keyring"
    apt-get update -qq || true
    NSYS_PKG=$(apt-cache search '^nsight-systems-202' 2>/dev/null | sort -V | tail -n1 | awk '{print $1}' || true)
    if [ -n "${NSYS_PKG:-}" ]; then
      echo "Installing NVIDIA package: $NSYS_PKG"
      apt-get install -y -qq --no-install-recommends "$NSYS_PKG" \
        || echo "WARNING: failed to install $NSYS_PKG"
    else
      apt-get install -y -qq --no-install-recommends -t "o=NVIDIA" nsight-systems-cli 2>/dev/null \
        || apt-get install -y -qq --no-install-recommends cuda-nsight-systems-12-8 2>/dev/null \
        || echo "WARNING: could not install nsight-systems from NVIDIA repo"
    fi
  fi
  NSYS_BIN=$(find_nsys || true)
fi

if [ -n "${NSYS_BIN:-}" ]; then
  echo "nsys found: $NSYS_BIN ($("$NSYS_BIN" --version 2>/dev/null | head -n1 || true))"
else
  echo "WARNING: nsys unavailable; nsys profiling stage will be skipped"
fi

if NCU_BIN=$(find_ncu); then
  echo "ncu found: $NCU_BIN ($("$NCU_BIN" --version 2>/dev/null | head -n1 || true))"
else
  echo "ncu not found (optional for Phase 0)"
fi

echo "=== [setup_remote] UV & VENVS ==="
if ! command -v uv >/dev/null 2>&1; then
  pip install -q --break-system-packages uv 2>/dev/null || pip install -q uv
fi
echo "uv: $(uv --version)"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
mkdir -p /opt/venvs

if [ ! -x "$MUSE_VENV/bin/muse-inference" ]; then
  echo "[setup_remote] creating $MUSE_VENV and installing muse-inference..."
  uv venv --python ">=3.11" "$MUSE_VENV"
  uv pip install --python "$MUSE_VENV/bin/python" muse-inference
else
  echo "[setup_remote] $MUSE_VENV already has muse-inference; skipping install"
fi

echo "=== [setup_remote] MUSE-INFERENCE INFO ==="
"$MUSE_VENV/bin/python" - <<'PY'
import importlib.metadata, muse_inference
from muse_inference.resources import resource_path
print("muse-inference version:", importlib.metadata.version("muse-inference"))
print("muse_inference path:", muse_inference.__file__)
tok = resource_path("tokenizers/glimmer_1_5")
print("bundled glimmer_1_5 tokenizer:", tok, "exists:", (tok / "tokenizer.json").is_file())
PY

if [ ! -x "$EVAL_VENV/bin/python" ]; then
  echo "[setup_remote] creating $EVAL_VENV..."
  uv venv --python ">=3.11" "$EVAL_VENV"
fi

echo "[setup_remote] installing eval packages into $EVAL_VENV (isolated from muse-inference)..."
# Install core packages one group at a time so one optional failure does not block the rest.
uv pip install --python "$EVAL_VENV/bin/python" datasets openai || echo "WARNING: datasets/openai install failed"
uv pip install --python "$EVAL_VENV/bin/python" aiperf || echo "WARNING: aiperf install failed"
uv pip install --python "$EVAL_VENV/bin/python" "lm-eval[api,ruler]" || uv pip install --python "$EVAL_VENV/bin/python" "lm-eval[api]" wonderwords nltk || echo "WARNING: lm-eval[api,ruler] install failed"
uv pip install --python "$EVAL_VENV/bin/python" evalplus || echo "WARNING: evalplus install failed"

echo "=== [setup_remote] EVAL TOOL CHECK ==="
for tool in aiperf lm-eval evalplus.evaluate; do
  if [ -x "$EVAL_VENV/bin/$tool" ]; then
    echo "  OK: $EVAL_VENV/bin/$tool"
  else
    echo "  MISSING: $EVAL_VENV/bin/$tool"
  fi
done

echo "=== [setup_remote] DONE ==="

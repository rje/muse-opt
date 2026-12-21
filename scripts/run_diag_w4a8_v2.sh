#!/usr/bin/env bash
# Surgical RTX 3090 diagnostic v2 (zero full-model export, ~4 min):
#   Stage 1: scripts/diag_drafter_w4a8.py (exact DFlashGroupedConv, prefill GEMM M=1,2,16,32,
#            unit/multi_scale/outlier distributions, 5 modes with per-layer cosine/rel_l2).
#   Stage 2: Compare constant methods / metadata of glimmer15-b2-sm86/model.pte vs
#            stock meta-models/Muse-Glimmer-1.5-30B-ExecuTorch cuda-int4-text/model.pte (~66 MB).
#   Stage 3: 1-prompt decode on glimmer15-b2-sm86 saving full 128-token output + SSE timings.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-rtx3090-b2-diag2}"
PORT="${MUSE_PORT:-8000}"

ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
ET_DIR="/opt/executorch"
SRC_DRAFT="/opt/models/Muse-Glimmer-1.5-30B-INT4-assistant"
MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"
B2_DIR="${DATA:-/workspace/data}/glimmer15_b2_sm86"
B2_MODEL="$B2_DIR/model.pte"

mkdir -p "$RUN_DIR" /opt/models
{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
} > "$RUN_DIR/env_info.txt" 2>&1

# Stage 1: Numerical diagnostic v2
echo '[bench] {"step": 10, "stage": "diag_python_numerics_v2"}'
if ! command -v gcc >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends build-essential
fi
python -m pip install -q --break-system-packages safetensors huggingface_hub flatbuffers || python -m pip install -q safetensors huggingface_hub flatbuffers

if [ ! -d "$ET_DIR/backends/cuda/triton" ]; then
  git init "$ET_DIR"
  git -C "$ET_DIR" remote add origin https://github.com/pytorch/executorch.git
  git -C "$ET_DIR" config core.sparseCheckout true
  git -C "$ET_DIR" sparse-checkout set backends/cuda/autotune backends/cuda/triton backends/cuda/utils backends/cuda/q4_zpf16_a8_linear.py schema
  git -C "$ET_DIR" fetch --depth 1 --filter=blob:none origin "$ET_SHA"
  git -C "$ET_DIR" checkout FETCH_HEAD
fi

python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", local_dir="${SRC_DRAFT}")
PY

python scripts/diag_drafter_w4a8.py \
  --assistant-dir "$SRC_DRAFT" \
  --executorch-root "$ET_DIR" \
  --out "$RUN_DIR/diag_w4a8_v2.json" \
  2>&1 | tee "$RUN_DIR/diag_w4a8_v2.log"

# Stage 2: Compare model.pte constant methods / metadata (candidate vs stock)
echo '[bench] {"step": 50, "stage": "compare_pte_metadata"}'
STOCK_PTE=$(python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download("meta-models/Muse-Glimmer-1.5-30B-ExecuTorch", "cuda-int4-text/model.pte")
print(p)
PY
)
echo "[diag2] stock pte: $STOCK_PTE"

B2_MODEL="$B2_MODEL" STOCK_PTE="$STOCK_PTE" OUT="$RUN_DIR/pte_metadata.json" python - <<'PY'
import json, os, re, struct, pathlib

def parse_fb_pte_methods(path: str) -> dict:
    """Exact FlatBuffers reader for ExecuTorch schema/program.fbs (ET12)."""
    buf = pathlib.Path(path).read_bytes()
    size = len(buf)
    ascii_keys = sorted(set(m.decode("ascii") for m in re.findall(rb"\bget_[a-z0-9_]{3,60}\b", buf)))

    def u32(off): return struct.unpack_from("<I", buf, off)[0]
    def i32(off): return struct.unpack_from("<i", buf, off)[0]
    def u16(off): return struct.unpack_from("<H", buf, off)[0]
    def u64(off): return struct.unpack_from("<Q", buf, off)[0]
    def i64(off): return struct.unpack_from("<q", buf, off)[0]
    def f64(off): return struct.unpack_from("<d", buf, off)[0]
    def u8(off): return buf[off]

    def fb_str(off):
        if off <= 0 or off + 4 > size: return None
        n = u32(off)
        if n > 200000 or off + 4 + n > size: return None
        try: return buf[off + 4 : off + 4 + n].decode("utf-8")
        except Exception: return None

    def fb_bytes(off):
        if off <= 0 or off + 4 > size: return b""
        n = u32(off)
        if off + 4 + n > size: return b""
        return buf[off + 4 : off + 4 + n]

    def field_off(tbl, fid):
        vtable = tbl - i32(tbl)
        vlen = u16(vtable)
        pos = 4 + fid * 2
        if pos + 2 > vlen: return 0
        rel = u16(vtable + pos)
        return (tbl + rel) if rel else 0

    def deref(off):
        return off + u32(off)

    def vec_offsets(tbl, fid):
        fo = field_off(tbl, fid)
        if not fo: return []
        vec = deref(fo)
        n = u32(vec)
        return [vec + 4 + i * 4 for i in range(n)]

    # Extended header at offset 8: magic "eh00" -> len(4), header_size(4), segment_base_offset(8), segment_data_size(8)
    seg_base = 0
    if size >= 32 and buf[8:12] == b"eh00":
        seg_base = u64(16)

    root = u32(0)
    # Program.segments = field 4 ([DataSegment]: offset=0 uint64, size=1 uint64)
    segments = []
    for slot in vec_offsets(root, 4):
        stbl = deref(slot)
        off_fo = field_off(stbl, 0)
        sz_fo = field_off(stbl, 1)
        segments.append((u64(off_fo) if off_fo else 0, u64(sz_fo) if sz_fo else 0))

    # Program.constant_segment = field 5 (SubsegmentOffsets: segment_index=0 uint, offsets=1 [uint64])
    cs_seg_idx = None
    cs_offsets = []
    cs_fo = field_off(root, 5)
    if cs_fo:
        cstbl = deref(cs_fo)
        si_fo = field_off(cstbl, 0)
        cs_seg_idx = u32(si_fo) if si_fo else 0
        of_fo = field_off(cstbl, 1)
        if of_fo:
            ov = deref(of_fo)
            cs_offsets = [u64(ov + 4 + i * 8) for i in range(u32(ov))]

    # Program.constant_buffer = field 2 (legacy inline)
    cb_slots = vec_offsets(root, 2)

    plans = {}
    constants = {}
    compile_specs = {}
    for slot in vec_offsets(root, 1):
        ep = deref(slot)
        no = field_off(ep, 0)
        name = fb_str(deref(no)) if no else None
        if not name:
            continue
        # ExecutionPlan: 0=name, 1=container_meta_type, 2=values, 3=inputs, 4=outputs, 5=chains, 6=operators, 7=delegates
        vals_fo = field_off(ep, 2)
        in_fo = field_off(ep, 3)
        out_fo = field_off(ep, 4)
        n_vals = u32(deref(vals_fo)) if vals_fo else 0
        n_in = u32(deref(in_fo)) if in_fo else 0
        n_out = u32(deref(out_fo)) if out_fo else 0
        plans[name] = {"n_values": n_vals, "n_inputs": n_in, "n_outputs": n_out}

        # Extract delegate compile_specs for forward_16 / draft_forward / forward_others
        if name in ("forward_16", "forward_1", "draft_forward", "forward_others"):
            dspecs = []
            for dslot in vec_offsets(ep, 7):
                dtbl = deref(dslot)
                id_fo = field_off(dtbl, 0)
                did = fb_str(deref(id_fo)) if id_fo else ""
                specs = {}
                for cslot in vec_offsets(dtbl, 2):
                    ctbl = deref(cslot)
                    k_fo = field_off(ctbl, 0)
                    v_fo = field_off(ctbl, 1)
                    k = fb_str(deref(k_fo)) if k_fo else ""
                    v = fb_bytes(deref(v_fo)).decode("utf-8", errors="replace") if v_fo else ""
                    specs[k] = v
                dspecs.append({"id": did, "specs": specs})
            compile_specs[name] = dspecs

        if name.startswith(("get_", "use_", "enable_", "has_")) and n_in == 0 and n_out == 1 and out_fo and vals_fo:
            outs_vec = deref(out_fo)
            out_idx = i32(outs_vec + 4)
            vals_vec = deref(vals_fo)
            if 0 <= out_idx < n_vals:
                ev = deref(vals_vec + 4 + out_idx * 4)
                vt_fo = field_off(ev, 0)
                val_fo = field_off(ev, 1)
                vt = u8(vt_fo) if vt_fo else 0
                # KernelTypes: 0=NONE, 1=Null, 2=Int, 3=Bool, 4=Double, 5=Tensor, 6=String, 7=IntList, 8=DoubleList, 9=BoolList
                if vt == 2 and val_fo:
                    vtbl = deref(val_fo)
                    constants[name] = {"type": "Int", "val": i64(field_off(vtbl, 0)) if field_off(vtbl, 0) else 0}
                elif vt == 3 and val_fo:
                    vtbl = deref(val_fo)
                    constants[name] = {"type": "Bool", "val": bool(u8(field_off(vtbl, 0))) if field_off(vtbl, 0) else False}
                elif vt == 4 and val_fo:
                    vtbl = deref(val_fo)
                    constants[name] = {"type": "Double", "val": f64(field_off(vtbl, 0)) if field_off(vtbl, 0) else 0.0}
                elif vt == 6 and val_fo:
                    vtbl = deref(val_fo)
                    so = field_off(vtbl, 0)
                    constants[name] = {"type": "String", "val": fb_str(deref(so)) if so else ""}
                elif vt == 5 and val_fo:
                    vtbl = deref(val_fo)
                    # Tensor: 0=scalar_type, 1=storage_offset, 2=sizes, 5=data_buffer_idx
                    st = u8(field_off(vtbl, 0)) if field_off(vtbl, 0) else 0
                    sz_fo = field_off(vtbl, 2)
                    sizes = []
                    if sz_fo:
                        sv = deref(sz_fo)
                        sizes = [i32(sv + 4 + j * 4) for j in range(u32(sv))]
                    cb_idx = u32(field_off(vtbl, 5)) if field_off(vtbl, 5) else 0
                    info = {"type": "Tensor", "scalar_type": st, "sizes": sizes, "data_buffer_idx": cb_idx}
                    elem_bytes = {1: 1, 2: 2, 3: 4, 4: 8, 5: 4, 6: 8, 7: 4}.get(st, 0)
                    numel = 1
                    for d in sizes:
                        numel *= max(d, 0)
                    nbytes = numel * elem_bytes
                    raw = b""
                    if cb_idx > 0 and nbytes > 0 and nbytes <= 4096:
                        if cs_seg_idx is not None and cb_idx < len(cs_offsets) and cs_seg_idx < len(segments):
                            seg_off, _ = segments[cs_seg_idx]
                            start = seg_base + seg_off + cs_offsets[cb_idx]
                            if start + nbytes <= size:
                                raw = buf[start : start + nbytes]
                        elif cb_idx < len(cb_slots):
                            btbl = deref(cb_slots[cb_idx])
                            bfo = field_off(btbl, 0)
                            if bfo:
                                raw = fb_bytes(deref(bfo))[:nbytes]
                    if raw:
                        if st == 3 and len(raw) % 4 == 0:
                            info["val"] = list(struct.unpack(f"<{len(raw)//4}i", raw))
                        elif st == 4 and len(raw) % 8 == 0:
                            info["val"] = list(struct.unpack(f"<{len(raw)//8}q", raw))
                        elif st == 6 and len(raw) % 4 == 0:
                            info["val"] = list(struct.unpack(f"<{len(raw)//4}f", raw))
                        else:
                            info["val_hex"] = raw.hex()
                    constants[name] = info
                else:
                    constants[name] = {"type": f"vt_{vt}"}
    return {
        "file_bytes": size,
        "plans": plans,
        "constants": constants,
        "compile_specs": compile_specs,
        "ascii_get_keys": ascii_keys,
    }

b2 = parse_fb_pte_methods(os.environ["B2_MODEL"])
st = parse_fb_pte_methods(os.environ["STOCK_PTE"])
diffs = {}
all_keys = sorted(set(b2["constants"]) | set(st["constants"]))
for k in all_keys:
    vb = b2["constants"].get(k)
    vs = st["constants"].get(k)
    if vb != vs:
        diffs[k] = {"candidate_b2": vb, "stock_int4": vs}
spec_diffs = {}
for m in sorted(set(b2["compile_specs"]) | set(st["compile_specs"])):
    sb = b2["compile_specs"].get(m)
    ss = st["compile_specs"].get(m)
    if sb != ss:
        spec_diffs[m] = {"candidate_b2": sb, "stock_int4": ss}
plan_diffs = {
    "only_in_candidate": sorted(set(b2["plans"]) - set(st["plans"])),
    "only_in_stock": sorted(set(st["plans"]) - set(b2["plans"])),
}
out = {
    "candidate_b2": b2,
    "stock_int4": st,
    "constant_diffs": diffs,
    "compile_spec_diffs": spec_diffs,
    "plan_diffs": plan_diffs,
}
pathlib.Path(os.environ["OUT"]).write_text(json.dumps(out, indent=2) + "\n")
print("=== PLAN DIFFS ===", plan_diffs)
print(f"=== CONSTANT DIFFS ({len(diffs)}) ===")
for k, v in diffs.items():
    print(f"  {k}: b2={v['candidate_b2']}  stock={v['stock_int4']}")
print(f"=== COMPILE SPEC DIFFS ({len(spec_diffs)}) ===")
for m, v in spec_diffs.items():
    print(f"  {m}:")
    print(f"    b2:    {v['candidate_b2']}")
    print(f"    stock: {v['stock_int4']}")
PY

# Stage 3: Quick 1-prompt decode on glimmer15-b2-sm86 saving full 128-token output + SSE timings
echo '[bench] {"step": 75, "stage": "sample_trace_b2"}'
PREBUILT_DIR="${DATA:-/workspace/data}/worker"
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
[ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
chmod +x "$PREBUILT_DIR/muse_glimmer_batching_worker"
cp -p "$PREBUILT_DIR/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  if [ -f "$PREBUILT_DIR/$so" ]; then
    [ -f "$WORKER_DIR/$so" ] && [ ! -f "$WORKER_DIR/${so}.orig" ] && cp -p "$WORKER_DIR/$so" "$WORKER_DIR/${so}.orig" || true
    cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so"
  fi
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi

"$MUSE_PY" scripts/serve_muse.py --port "$PORT" --model "$B2_MODEL" --dflash \
  --context 65536 --concurrency 2 --prefix-cache-entries 2 > "$RUN_DIR/sample_serve.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[diag2] ERROR: server exited early:" >&2
    tail -n 40 "$RUN_DIR/sample_serve.log" >&2 || true
    exit 1
  fi
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

PORT="$PORT" OUT="$RUN_DIR/sample_trace.json" python - <<'PY'
import json, os, time, urllib.request
port = os.environ["PORT"]
body = json.dumps({
    "model": "glimmer_1_5",
    "messages": [{"role": "user", "content": "Write a concise Python function for binary search on a sorted list."}],
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": True,
}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
events = []
reasoning = []
content = []
with urllib.request.urlopen(req, timeout=120) as resp:
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "): continue
        payload = line[6:]
        if payload == "[DONE]": break
        obj = json.loads(payload)
        dt = (time.perf_counter() - t0) * 1000.0
        delta = obj["choices"][0].get("delta", {})
        rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
        cc = delta.get("content") or ""
        if rc: reasoning.append(rc)
        if cc: content.append(cc)
        events.append({"t_ms": round(dt, 2), "r": rc, "c": cc})
dts = [round(events[i]["t_ms"] - events[i-1]["t_ms"], 2) for i in range(1, len(events))]
out = {
    "n_events": len(events),
    "e2e_ms": round(events[-1]["t_ms"], 2) if events else 0,
    "reasoning_text": "".join(reasoning),
    "content_text": "".join(content),
    "inter_event_ms": dts,
}
with open(os.environ["OUT"], "w") as f:
    json.dump(out, f, indent=2)
print(f"[diag2] sample_trace: n_events={len(events)} e2e={out['e2e_ms']}ms dts_sample={dts[:25]}")
print(f"[diag2] reasoning_preview={out['reasoning_text'][:300]!r}")
print(f"[diag2] content_preview={out['content_text'][:300]!r}")
PY
cleanup
SERVER_PID=""
echo '[bench] {"step": 100, "stage": "done"}'

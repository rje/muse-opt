#!/usr/bin/env python3
import ctypes
import json
import pathlib
import sys

ptd = b"/opt/models/hf-sm120/sm120/aoti_cuda_blob.ptd"
tok_json = json.loads(pathlib.Path("/opt/models/hf-sm120/tokenizer.json").read_text())
vocab = tok_json["model"]["vocab"]
id2 = {i: s for s, i in vocab.items()}
for a in tok_json.get("added_tokens", []):
    id2[a["id"]] = a["content"]
def dec(ids):
    return "".join(id2.get(t, f"<{t}>") for t in ids).replace("\u0120", " ").replace("\u010a", "\n")

allowed = {"\u0120", "\u010a", "\u010b", "\u0109", "\u010d"}
hi_list = sorted(
    {i for s, i in vocab.items() if i < 200000 and all(ord(c) < 128 or c in allowed for c in s)}
    | set(range(200000, 202048))
)
hi_arr = (ctypes.c_int32 * len(hi_list))(*hi_list)
prompts = json.loads(pathlib.Path("scripts/native_5090_prompts.json").read_text())["prompts"]

class Cfg(ctypes.Structure):
    _fields_ = [
        ("ptd_path", ctypes.c_char_p), ("max_ctx", ctypes.c_int32), ("offload_mlps", ctypes.c_int32),
        ("kv_dtype", ctypes.c_int32), ("use_tidal", ctypes.c_int32), ("tidal_topk", ctypes.c_int32),
        ("use_draft_graph", ctypes.c_int32), ("eos_token_id", ctypes.c_int32), ("sam_in_tree", ctypes.c_int32),
        ("tree_size", ctypes.c_int32), ("use_pdl", ctypes.c_int32), ("_reserved", ctypes.c_int32 * 1),
    ]

class Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32), ("generated_tokens", ctypes.c_int32),
        ("draft_steps", ctypes.c_int32), ("hit_eos", ctypes.c_int32),
        ("load_s", ctypes.c_double), ("prefill_s", ctypes.c_double), ("decode_s", ctypes.c_double),
        ("avg_accept", ctypes.c_double), ("avg_draft_ms", ctypes.c_double), ("avg_target_ms", ctypes.c_double),
        ("reused_prompt_tokens", ctypes.c_int32), ("_reserved", ctypes.c_int32),
    ]

CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p)

cases = [
    ("v19_off0_ctx262k", "/workspace/data/engine/libglimmer_engine.so", 0, 262144),
    ("v19_off0_ctx4k", "/workspace/data/engine/libglimmer_engine.so", 0, 4096),
    ("v19_off24_ctx262k", "/workspace/data/engine/libglimmer_engine.so", 24, 262144),
    ("v13_off0_ctx262k", "/workspace/data/engine_v13/libglimmer_engine.so", 0, 262144),
]

for label, so, off, mctx in cases:
    if not pathlib.Path(so).exists():
        continue
    lib = ctypes.CDLL(so)
    lib.glimmer_default_config.argtypes = [ctypes.c_char_p]
    lib.glimmer_default_config.restype = Cfg
    lib.glimmer_engine_create_with_shortlist.argtypes = [
        ctypes.POINTER(Cfg), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.glimmer_engine_create_with_shortlist.restype = ctypes.c_void_p
    lib.glimmer_engine_generate.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, CB, ctypes.c_void_p, ctypes.POINTER(Stats), ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.glimmer_engine_generate.restype = ctypes.c_int32
    lib.glimmer_engine_destroy.argtypes = [ctypes.c_void_p]

    cfg = lib.glimmer_default_config(ptd)
    cfg.max_ctx = mctx
    cfg.offload_mlps = off
    cfg.kv_dtype = 1
    cfg.use_tidal = 1
    cfg.tree_size = 16
    cfg.sam_in_tree = 0
    cfg.use_pdl = 1
    err = ctypes.create_string_buffer(512)
    eng = lib.glimmer_engine_create_with_shortlist(ctypes.byref(cfg), hi_arr, len(hi_list), err, 512)
    if not eng:
        print(f"=== {label} CREATE FAILED: {err.value.decode(errors='replace')} ===", flush=True)
        continue

    def run_p(name, max_new):
        ids = prompts[name]
        gen = []
        st = Stats()
        rc = lib.glimmer_engine_generate(
            eng, (ctypes.c_int32 * len(ids))(*ids), len(ids), max_new, 1,
            CB(lambda t, _: (gen.append(int(t)), 0)[1]), None, ctypes.byref(st), err, 512
        )
        assert rc == 0, err.value.decode(errors="replace")
        return gen, st

    g_cold, s_cold = run_p("EDIT", 384)
    print(f"=== {label} COLD EDIT acc={s_cold.avg_accept:.2f} reused={s_cold.reused_prompt_tokens} pf={s_cold.prefill_s*1000:.1f}ms d={s_cold.avg_draft_ms:.2f} t={s_cold.avg_target_ms:.2f} ===", flush=True)
    run_p("PROSE", 160)
    g_warm, s_warm = run_p("EDIT", 384)
    print(f"=== {label} WARM EDIT acc={s_warm.avg_accept:.2f} reused={s_warm.reused_prompt_tokens} pf={s_warm.prefill_s*1000:.1f}ms d={s_warm.avg_draft_ms:.2f} t={s_warm.avg_target_ms:.2f} ===", flush=True)
    print(dec(g_warm)[:600], flush=True)
    print("---", flush=True)
    lib.glimmer_engine_destroy(eng)

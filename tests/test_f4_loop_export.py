from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys


def _load_patcher():
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "patch_executorch_export_f4_loop_sm120.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_export_f4_loop_sm120", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_f4_loop_export_patcher_full_chain_and_idempotent(tmp_path):
    et_src = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
    if not et_src.is_dir():
        return
    rels = [
        "examples/models/muse-glimmer/loaders/checkpoint_loader.py",
        "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
        "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
        "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py",
        "examples/models/muse-glimmer/source_transformations/nvfp4.py",
        "examples/models/muse-glimmer/model/model.py",
        "extension/llm/cache/update_and_attend.py",
        "backends/cuda/triton/kernels/sdpa_varlen.py",
        "backends/cuda/passes/lower_offgraph_kv.py",
        "examples/models/muse-glimmer/source_transformations/cuda.py",
        "examples/models/muse-glimmer/export/export_solo.py",
        "examples/models/muse-glimmer/export/export_dflash.py",
    ]
    dst = tmp_path / "et"
    for rel in rels:
        dp = dst / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(et_src / rel, dp)

    p4 = _load_patcher()
    modified = p4.apply_all(dst)
    assert len(modified) >= 10
    for rel in rels:
        txt = (dst / rel).read_text(encoding="utf-8")
        compile(txt, rel, "exec")
    for rel in (
        "examples/models/muse-glimmer/model/model.py",
        "examples/models/muse-glimmer/source_transformations/cuda.py",
        "examples/models/muse-glimmer/export/export_solo.py",
    ):
        assert "[muse-opt F4]" in (dst / rel).read_text(encoding="utf-8")

    # Guard against 5-layer draft_model indexing target loop window [16, 28)
    cuda_txt = (dst / "examples/models/muse-glimmer/source_transformations/cuda.py").read_text(encoding="utf-8")
    assert cuda_txt.count("if len(model.layers) >= _we:") == 2

    # Must be strictly idempotent on second run.
    assert p4.apply_all(dst) == []


def test_f4_embeddings_step_forward_loops_and_virtual_kv_ids(tmp_path):
    """Execute the patched embeddings_step_forward on a dummy 52-layer DFlash model."""
    import ast
    import types
    import torch

    et_src = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
    if not et_src.is_dir():
        return
    p4 = _load_patcher()
    # Apply the full patch chain (f2 -> f3 -> f4) onto a temp copy of export_solo.py
    rels = [
        "examples/models/muse-glimmer/loaders/checkpoint_loader.py",
        "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
        "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
        "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py",
        "examples/models/muse-glimmer/source_transformations/nvfp4.py",
        "examples/models/muse-glimmer/model/model.py",
        "extension/llm/cache/update_and_attend.py",
        "backends/cuda/triton/kernels/sdpa_varlen.py",
        "backends/cuda/passes/lower_offgraph_kv.py",
        "examples/models/muse-glimmer/source_transformations/cuda.py",
        "examples/models/muse-glimmer/export/export_solo.py",
        "examples/models/muse-glimmer/export/export_dflash.py",
    ]
    dst = tmp_path / "et"
    for rel in rels:
        dp = dst / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(et_src / rel, dp)
    p4.apply_all(dst)
    patched = (dst / "examples/models/muse-glimmer/export/export_solo.py").read_text(encoding="utf-8")
    tree = ast.parse(patched, filename="export_solo.py")

    # Extract only the functions we need so we avoid heavy optional imports.
    want = {"embeddings_step_forward", "_f4_run_loop_passes"}
    mod = ast.Module(
        body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want],
        type_ignores=[],
    )
    ns = {"torch": torch, "MuseGlimmerModel": object}
    exec(compile(mod, "export_solo_patched_slice.py", "exec"), ns)
    embeddings_step_forward = ns["embeddings_step_forward"]

    recorded_lids: list[int] = []
    tidal_events: list[tuple[int, int, int]] = []  # (kv_lid, tidal_mode, before_val)
    anchor_layers = {3, 19, 35}
    sparse_layers = {7, 11, 15, 23, 27, 31, 39, 43, 47, 51}

    class _DummyAttn:
        def __init__(self, idx: int):
            self.layer_idx = idx

    class _DummyLayer:
        def __init__(self, idx: int):
            self.idx = idx
            self.self_attn = _DummyAttn(idx)
            self.scale = 1.0 + 0.01 * (idx + 1)
            self.bias = 0.005 * ((idx % 7) - 3)

        def __call__(self, x, input_pos, sliding_mask, global_mask):
            lid = getattr(self.self_attn, "_loop_kv_layer_id", self.idx)
            recorded_lids.append(lid)
            ts = getattr(self.self_attn, "_tidal_state", None)
            mode = getattr(self.self_attn, "_tidal_mode", 0)
            if ts is not None:
                tidal_events.append((lid, mode, int(ts["blocks"][0, 0].item())))
                if mode == 1:
                    # Anchor layer writes its kv_lid into its Tidal block state
                    ts["blocks"][0, 0] = lid
            return x * self.scale + self.bias

    class _DummyModel:
        def __init__(self):
            self.config = types.SimpleNamespace(residual_fp32=True)
            self.layers = [_DummyLayer(i) for i in range(52)]
            self._dflash_target_layer_ids = (2, 14, 26, 38, 50)
            self.output_norm = lambda z: z
            self.lm_head = lambda z: z

        def _build_masks(self, input_pos):
            return None, None

        def _soft_cap(self, z):
            return z

    def _attach_tidal(m):
        shared = {"blocks": torch.full((2, 4), -1, dtype=torch.int32)}
        for i, layer in enumerate(m.layers):
            if i in anchor_layers:
                layer.self_attn._tidal_state = shared
                layer.self_attn._tidal_mode = 1
            elif i in sparse_layers:
                layer.self_attn._tidal_state = shared
                layer.self_attn._tidal_mode = 2
        return shared

    def _ref_run(m, x0, n_loops=0, ws=16, we=28, alphas=(0.30, 0.20, 0.15)):
        x = x0.float()
        tapped = []
        for i, layer in enumerate(m.layers):
            if i in m._dflash_target_layer_ids:
                tapped.append(x.to(torch.bfloat16))
            x = x * layer.scale + layer.bias
            if n_loops > 0 and i == we - 1:
                h = x
                for lp in range(n_loops):
                    xl = h
                    for j in range(ws, we):
                        xl = xl * m.layers[j].scale + m.layers[j].bias
                    a = float(alphas[min(lp, len(alphas) - 1)])
                    h = h + a * (xl - h)
                x = h
        return x[0], torch.cat(tapped, dim=-1)

    torch.manual_seed(0)
    x0 = torch.randn(1, 3, 8, dtype=torch.bfloat16)
    pos = torch.arange(3, dtype=torch.long)
    keep = torch.arange(3, dtype=torch.long)

    # 1) L=0 must invoke only layer IDs 0..51 and match unlooped reference exactly.
    m0 = _DummyModel()
    _attach_tidal(m0)
    recorded_lids.clear()
    tidal_events.clear()
    out0, taps0 = embeddings_step_forward(m0, x0, pos, keep)
    ref0, ref_taps0 = _ref_run(m0, x0, n_loops=0)
    assert recorded_lids == list(range(52))
    assert sorted(set(recorded_lids)) == list(range(52))
    assert torch.allclose(out0, ref0, atol=1e-6, rtol=1e-6)
    assert torch.equal(taps0, ref_taps0)

    # 2) L=3 must invoke ALL 88 unique virtual KV IDs (0..87), isolate Tidal state
    #    per loop pass, restore attributes cleanly, and match reference damped recurrence.
    m3 = _DummyModel()
    shared_tidal = _attach_tidal(m3)
    m3._active_loop_cfg = {
        "n_loops": 3,
        "window_start": 16,
        "window_end": 28,
        "alphas": (0.30, 0.20, 0.15),
    }
    recorded_lids.clear()
    tidal_events.clear()
    out3, taps3 = embeddings_step_forward(m3, x0, pos, keep)
    ref3, ref_taps3 = _ref_run(m3, x0, n_loops=3)

    expected_seq = (
        list(range(28))
        + list(range(52, 64))
        + list(range(64, 76))
        + list(range(76, 88))
        + list(range(28, 52))
    )
    assert recorded_lids == expected_seq
    assert len(set(recorded_lids)) == 88
    assert sorted(set(recorded_lids)) == list(range(88))
    assert torch.allclose(out3, ref3, atol=1e-5, rtol=1e-5)
    assert torch.equal(taps3, ref_taps3)
    # Taps for layers <= 27 (indices 2, 14, 26) must be identical to L=0.
    assert torch.equal(taps3[..., : 3 * 8], taps0[..., : 3 * 8])

    # Tidal isolation checks:
    # - In loop pass 0, virtual anchor 55 (layer 19) overwrites loop's clone -> virtual 59/63 see 55.
    # - After loop ends, pass-0 layer 31 must STILL see pass-0 anchor 19 (NOT 55/67/79!).
    ev_map = {lid: (mode, before) for lid, mode, before in tidal_events}
    assert ev_map[59][1] == 55
    assert ev_map[63][1] == 55
    assert ev_map[71][1] == 67
    assert ev_map[83][1] == 79
    assert ev_map[31][1] == 19

    # Cleanup checks: no leaked _loop_kv_layer_id and _tidal_state restored to shared dict.
    for j in range(16, 28):
        assert not hasattr(m3.layers[j].self_attn, "_loop_kv_layer_id")
        if j in anchor_layers or j in sparse_layers:
            assert m3.layers[j].self_attn._tidal_state is shared_tidal

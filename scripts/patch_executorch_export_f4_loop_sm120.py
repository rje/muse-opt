#!/usr/bin/env python3
"""Phase 3 Blackwell (sm_120) F4 Effort-Gated Latent Looping Export Patcher.

Extends `scripts/patch_executorch_export_f3_frontier_sm120.py` (keeping TidalDecode-3L,
XAttention prefill, tree=64, widened forward_32) with:
  1. Contiguous virtual KV layers `52 .. 52 + L_max * W - 1` for `L_max` extra passes
     through `[loop_start, loop_end)` (default `[16, 28)`, `W=12`, `L_max=3` => `36`
     virtual layers: `9` NVFP4 global + `27` BF16 SWA `W=2048` = only `~125 MiB` at 32K!).
  2. `_offgraph_attention_forward` uses `getattr(self, "_loop_kv_layer_id", self.layer_idx)`.
  3. Looped `_run_blocks_looped` supporting either:
     - **Zero-shot damped recurrence:** `h <- h + alpha_t * (F_t(h) - h)` (`MUSE_OPT_LOOP_ALPHAS=0.30,0.20,0.15`)
     - **Trained `LoopBridge` adapter weights** (`MUSE_OPT_LOOP_BRIDGE_PT=/path/to/loop_bridge.pt`)
       baked directly as frozen `nn.Module` parameters inside `model.pte`!
     When `L == 0` (`low`/`medium`), `forward_{1,4,16,32,512,tree_64,others}` are 100% untouched.
  4. Exports looped methods sharing 100% of backbone weights in `aoti_cuda_blob.ptd`:
     - `forward_l{k}_16`      (linear fallback w/ TidalDecode-3L)
     - `forward_l{k}_tree_64` (tree verify w/ TidalDecode-3L, step_width_spec b"2:0")
     - `forward_l{k}_512`     (static prefill chunk w/ XAttention)
     - `forward_l{k}_others`  (dynamic prefill tail w/ XAttention)
     Controlled by `MUSE_OPT_LOOP_SIZES=1,2,3`, `MUSE_OPT_LOOP_WINDOW=16,28`.

Usage:
  python3 scripts/patch_executorch_export_f4_loop_sm120.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_muse_cuda_source_transforms_f4(src: str) -> str:
    marker = "# [muse-opt F4] virtual KV layer_id & loop registration"
    if marker in src:
        return src

    # 1. Use getattr(self, "_loop_kv_layer_id", self.layer_idx) in _offgraph_attention_forward
    src = _replace_exact(
        src,
        """    if tidal_state is not None and tidal_mode in (1, 2):
        blocks_in = tidal_state["blocks"]
        if tree_args is not None:
            kv_pos, tree_mask = tree_args
            y, blocks_out = torch.ops.kvcache.update_and_attend_tree_tidal(
                xq, xk, xv, kv_pos.reshape(-1, 1), input_pos, tree_mask,
                blocks_in, self.layer_idx, self.attn_scale, xq.dtype, tidal_mode,
            )
        else:
            y, blocks_out = torch.ops.kvcache.update_and_attend_tidal(
                xq, xk, xv, input_pos.reshape(-1, 1),
                blocks_in, self.layer_idx, self.attn_scale, xq.dtype, tidal_mode,
            )
        tidal_state["blocks"] = blocks_out
    elif tree_args is not None:
        kv_pos, tree_mask = tree_args
        y = torch.ops.kvcache.update_and_attend_tree(
            xq,
            xk,
            xv,
            kv_pos.reshape(-1, 1),
            input_pos,
            tree_mask,
            self.layer_idx,
            self.attn_scale,
            xq.dtype,
        )
    else:
        # The neutral op takes per-token positions as [q_len, n_dims].
        y = torch.ops.kvcache.update_and_attend(
            xq,
            xk,
            xv,
            input_pos.reshape(-1, 1),
            self.layer_idx,
            self.attn_scale,
            xq.dtype,
        )""",
        f"""    {marker}
    kv_lid = getattr(self, "_loop_kv_layer_id", self.layer_idx)
    if tidal_state is not None and tidal_mode in (1, 2):
        blocks_in = tidal_state["blocks"]
        if tree_args is not None:
            kv_pos, tree_mask = tree_args
            y, blocks_out = torch.ops.kvcache.update_and_attend_tree_tidal(
                xq, xk, xv, kv_pos.reshape(-1, 1), input_pos, tree_mask,
                blocks_in, kv_lid, self.attn_scale, xq.dtype, tidal_mode,
            )
        else:
            y, blocks_out = torch.ops.kvcache.update_and_attend_tidal(
                xq, xk, xv, input_pos.reshape(-1, 1),
                blocks_in, kv_lid, self.attn_scale, xq.dtype, tidal_mode,
            )
        tidal_state["blocks"] = blocks_out
    elif tree_args is not None:
        kv_pos, tree_mask = tree_args
        y = torch.ops.kvcache.update_and_attend_tree(
            xq,
            xk,
            xv,
            kv_pos.reshape(-1, 1),
            input_pos,
            tree_mask,
            kv_lid,
            self.attn_scale,
            xq.dtype,
        )
    else:
        # The neutral op takes per-token positions as [q_len, n_dims].
        y = torch.ops.kvcache.update_and_attend(
            xq,
            xk,
            xv,
            input_pos.reshape(-1, 1),
            kv_lid,
            self.attn_scale,
            xq.dtype,
        )""",
        "source_transformations.cuda.f4_kv_lid",
    )

    # 2. Extend enable_offgraph_kv_cache & offgraph_kv_cache_geometry with virtual loop KV layers
    src = _replace_exact(
        src,
        """        del attn.kv_cache
        attn.forward = types.MethodType(_offgraph_attention_forward, attn)

    return json.dumps(""",
        """        del attn.kv_cache
        attn.forward = types.MethodType(_offgraph_attention_forward, attn)

    # [muse-opt F4] append contiguous virtual KV layers for loop passes
    import os as _os_f4
    _loop_sizes_raw = _os_f4.environ.get("MUSE_OPT_LOOP_SIZES", "").strip()
    _loop_win_raw = _os_f4.environ.get("MUSE_OPT_LOOP_WINDOW", "16,28").strip()
    if _loop_sizes_raw:
        _l_max = max(int(s) for s in _loop_sizes_raw.split(",") if s.strip())
        _ws, _we = [int(x) for x in _loop_win_raw.split(",")]
        if len(model.layers) >= _we:
            _base_n = len(model.layers)
            _vid = _base_n
            for _lp in range(_l_max):
                for _j in range(_ws, _we):
                    _src_attn = model.layers[_j].self_attn
                    _entry = {
                        "layer_id": _vid,
                        "policy": "ring" if _src_attn.is_sliding else "flat",
                        "window": _src_attn.window_size if _src_attn.is_sliding else 0,
                    }
                    if kv_dtypes is not None:
                        _entry["kv_dtype"] = kv_dtypes[_j]
                    layers.append(_entry)
                    _vid += 1
            print(f"[muse-opt F4] Registered {_l_max * (_we - _ws)} virtual loop KV layers ({_base_n}..{_vid - 1}) for window [{_ws}, {_we}), L_max={_l_max}")

    return json.dumps(""",
        "source_transformations.cuda.f4_manifest",
    )

    src = _replace_exact(
        src,
        """    for layer in model.layers:
        attn = layer.self_attn
        kv_heads.append(attn.n_kv_heads)
        head_dims.append(attn.head_dim)
        windows.append(attn.window_size if attn.is_sliding else 0)
    return write_cache_geometry(kv_heads, head_dims, windows)""",
        """    for layer in model.layers:
        attn = layer.self_attn
        kv_heads.append(attn.n_kv_heads)
        head_dims.append(attn.head_dim)
        windows.append(attn.window_size if attn.is_sliding else 0)
    import os as _os_f4g
    _loop_sizes_raw = _os_f4g.environ.get("MUSE_OPT_LOOP_SIZES", "").strip()
    _loop_win_raw = _os_f4g.environ.get("MUSE_OPT_LOOP_WINDOW", "16,28").strip()
    if _loop_sizes_raw:
        _l_max = max(int(s) for s in _loop_sizes_raw.split(",") if s.strip())
        _ws, _we = [int(x) for x in _loop_win_raw.split(",")]
        if len(model.layers) >= _we:
            for _lp in range(_l_max):
                for _j in range(_ws, _we):
                    _attn = model.layers[_j].self_attn
                    kv_heads.append(_attn.n_kv_heads)
                    head_dims.append(_attn.head_dim)
                    windows.append(_attn.window_size if _attn.is_sliding else 0)
    return write_cache_geometry(kv_heads, head_dims, windows)""",
        "source_transformations.cuda.f4_geom",
    )
    return src


def patch_model_f4(src: str) -> str:
    marker = "# [muse-opt F4] loop-aware _run_blocks"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """        sliding_mask, global_mask = self._build_masks(input_pos)
        if self.config.residual_fp32:
            x = x.float()
        for layer in self.layers:
            x = layer(x, input_pos, sliding_mask, global_mask)
        return x""",
        f"""        {marker}
        sliding_mask, global_mask = self._build_masks(input_pos)
        if self.config.residual_fp32:
            x = x.float()
        _loop_cfg = getattr(self, "_active_loop_cfg", None)
        _base_n = len(self.layers)
        if _loop_cfg is None or _loop_cfg.get("n_loops", 0) <= 0:
            for layer in self.layers:
                x = layer(x, input_pos, sliding_mask, global_mask)
            return x
        _ws = int(_loop_cfg["window_start"])
        _we = int(_loop_cfg["window_end"])
        _n_loops = int(_loop_cfg["n_loops"])
        _alphas = _loop_cfg["alphas"]
        _bridge = getattr(self, "_loop_bridge", None)
        for _i, layer in enumerate(self.layers):
            x = layer(x, input_pos, sliding_mask, global_mask)
            if _i == _we - 1:
                _h0 = x
                _h = x
                _saved_taps = None
                for _lp in range(_n_loops):
                    if _bridge is not None:
                        _it = _bridge.iters[_lp]
                        _beta = torch.sigmoid(_it.beta_logit).to(torch.float32)
                        _mixed = (1.0 - _beta) * _h.float() + _beta * _h0.float()
                        _hn = torch.nn.functional.rms_norm(
                            _h.float(), (_h.shape[-1],), _it.norm_w.float(), _it.eps
                        ).to(_it.w_down.weight.dtype)
                        _delta = _it.w_up(torch.nn.functional.silu(_it.w_down(_hn))).float()
                        _xl = (_mixed + _delta).to(_h.dtype)
                    else:
                        _xl = _h
                    # Save pass-0 Tidal state if present so loop pass uses isolated block cache
                    _loop_tidal_states = {{}}
                    _prev_tidal = {{}}
                    _prev_lids = {{}}
                    _v_base = _base_n + _lp * (_we - _ws)
                    for _off, _j in enumerate(range(_ws, _we)):
                        _attn = self.layers[_j].self_attn
                        _prev_lids[_j] = getattr(_attn, "_loop_kv_layer_id", None)
                        _attn._loop_kv_layer_id = _v_base + _off
                        _ts = getattr(_attn, "_tidal_state", None)
                        if _ts is not None:
                            _key = id(_ts)
                            if _key not in _loop_tidal_states:
                                _loop_tidal_states[_key] = {{"blocks": _ts["blocks"].clone()}}
                            _prev_tidal[_j] = _ts
                            _attn._tidal_state = _loop_tidal_states[_key]
                    try:
                        for _j in range(_ws, _we):
                            _xl = self.layers[_j](_xl, input_pos, sliding_mask, global_mask)
                    finally:
                        for _j in range(_ws, _we):
                            _attn = self.layers[_j].self_attn
                            if _prev_lids[_j] is None:
                                if hasattr(_attn, "_loop_kv_layer_id"):
                                    delattr(_attn, "_loop_kv_layer_id")
                            else:
                                _attn._loop_kv_layer_id = _prev_lids[_j]
                            if _j in _prev_tidal:
                                _attn._tidal_state = _prev_tidal[_j]
                    if _bridge is not None:
                        _alpha_v = _bridge.iters[_lp].alpha_vec.float()
                        _h = (_h.float() + _alpha_v * (_xl.float() - _h.float())).to(_h.dtype)
                    else:
                        _a = float(_alphas[min(_lp, len(_alphas) - 1)])
                        _h = (_h.float() + _a * (_xl.float() - _h.float())).to(_h.dtype)
                x = _h
        return x""",
        "model.py.f4_run_blocks",
    )


def patch_export_solo_f4(src: str) -> str:
    marker = "# [muse-opt F4] effort-gated loop export methods"
    if marker in src:
        return src

    # 1. step_width_spec recognizes forward_l{k}_tree_* as b"2:0"
    src = _replace_exact(
        src,
        """    if method.startswith("forward_tree_"):
        return b"2:0\"""",
        """    if method.startswith("forward_tree_") or "_tree_" in method:
        return b"2:0\"""",
        "export_solo.f4_step_width",
    )

    # 1b. Patch embeddings_step_forward so DFlash-tapped models (which bypass _run_blocks) run loops!
    src = _replace_exact(
        src,
        """        tapped = []
        for i, layer in enumerate(model.layers):
            if i in model._dflash_target_layer_ids:
                tapped.append(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
            x = layer(x, input_pos, sliding_mask, global_mask)
        taps = torch.cat(tapped, dim=-1)""",
        """        tapped = []
        _f4_loop_cfg = getattr(model, "_active_loop_cfg", None)
        _f4_use_loop = _f4_loop_cfg is not None and int(_f4_loop_cfg.get("n_loops", 0)) > 0
        for i, layer in enumerate(model.layers):
            if i in model._dflash_target_layer_ids:
                tapped.append(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
            x = layer(x, input_pos, sliding_mask, global_mask)
            if _f4_use_loop and i == int(_f4_loop_cfg["window_end"]) - 1:
                x = _f4_run_loop_passes(
                    model, x, input_pos, sliding_mask, global_mask, _f4_loop_cfg
                )
        taps = torch.cat(tapped, dim=-1)""",
        "export_solo.f4_embeddings_step_forward",
    )

    # 2. Add helper functions + loop export block right after forward_others export
    helper_block = f"""{marker}
def _f4_run_loop_passes(
    model: MuseGlimmerModel,
    x: torch.Tensor,
    input_pos: torch.Tensor,
    sliding_mask,
    global_mask,
    loop_cfg: dict,
) -> torch.Tensor:
    _base_n = len(model.layers)
    _ws = int(loop_cfg["window_start"])
    _we = int(loop_cfg["window_end"])
    _n_loops = int(loop_cfg["n_loops"])
    _alphas = loop_cfg["alphas"]
    _bridge = getattr(model, "_loop_bridge", None)
    _h0 = x
    _h = x
    for _lp in range(_n_loops):
        if _bridge is not None:
            _it = _bridge.iters[_lp]
            _beta = torch.sigmoid(_it.beta_logit).to(torch.float32)
            _mixed = (1.0 - _beta) * _h.float() + _beta * _h0.float()
            _hn = torch.nn.functional.rms_norm(
                _h.float(), (_h.shape[-1],), _it.norm_w.float(), _it.eps
            ).to(_it.w_down.weight.dtype)
            _delta = _it.w_up(torch.nn.functional.silu(_it.w_down(_hn))).float()
            _xl = (_mixed + _delta).to(_h.dtype)
        else:
            _xl = _h
        # Isolate Tidal block cache per loop pass and bind virtual KV layer IDs [52..87]
        _loop_tidal_states = {{}}
        _prev_tidal = {{}}
        _prev_lids = {{}}
        _v_base = _base_n + _lp * (_we - _ws)
        for _off, _j in enumerate(range(_ws, _we)):
            _attn = model.layers[_j].self_attn
            _prev_lids[_j] = getattr(_attn, "_loop_kv_layer_id", None)
            _attn._loop_kv_layer_id = _v_base + _off
            _ts = getattr(_attn, "_tidal_state", None)
            if _ts is not None:
                _key = id(_ts)
                if _key not in _loop_tidal_states:
                    _loop_tidal_states[_key] = {{"blocks": _ts["blocks"].clone()}}
                _prev_tidal[_j] = _ts
                _attn._tidal_state = _loop_tidal_states[_key]
        try:
            for _j in range(_ws, _we):
                _xl = model.layers[_j](_xl, input_pos, sliding_mask, global_mask)
        finally:
            for _j in range(_ws, _we):
                _attn = model.layers[_j].self_attn
                if _prev_lids[_j] is None:
                    if hasattr(_attn, "_loop_kv_layer_id"):
                        delattr(_attn, "_loop_kv_layer_id")
                else:
                    _attn._loop_kv_layer_id = _prev_lids[_j]
                if _j in _prev_tidal:
                    _attn._tidal_state = _prev_tidal[_j]
        if _bridge is not None:
            _alpha_v = _bridge.iters[_lp].alpha_vec.float()
            _h = (_h.float() + _alpha_v * (_xl.float() - _h.float())).to(_h.dtype)
        else:
            _a = float(_alphas[min(_lp, len(_alphas) - 1)])
            _h = (_h.float() + _a * (_xl.float() - _h.float())).to(_h.dtype)
    return _h


def _f4_parse_loop_config():
    import os
    raw = os.environ.get("MUSE_OPT_LOOP_SIZES", "").strip()
    if not raw:
        return (), (16, 28), (0.30, 0.20, 0.15), ""
    sizes = tuple(sorted({{int(s) for s in raw.split(",") if s.strip() and int(s) > 0}}))
    win_s, win_e = [int(x) for x in os.environ.get("MUSE_OPT_LOOP_WINDOW", "16,28").split(",")]
    alphas = tuple(float(x) for x in os.environ.get("MUSE_OPT_LOOP_ALPHAS", "0.30,0.20,0.15").split(",") if x.strip())
    bridge_pt = os.environ.get("MUSE_OPT_LOOP_BRIDGE_PT", "").strip()
    return sizes, (win_s, win_e), alphas, bridge_pt


def _f4_attach_loop_bridge(model: MuseGlimmerModel, bridge_pt: str, l_max: int):
    import torch.nn as nn
    if not bridge_pt:
        return None
    payload = torch.load(bridge_pt, map_location="cpu", weights_only=True)
    cd = payload["config"]
    d_model = int(cd["d_model"])
    rank = int(cd["rank"])
    eps = float(cd.get("eps", 1e-5))
    sd = payload["state_dict"]

    class _ExportIterBridge(nn.Module):
        def __init__(self, t: int):
            super().__init__()
            self.eps = eps
            self.norm_w = nn.Parameter(sd[f"iters.{{t}}.norm_w"].float(), requires_grad=False)
            self.beta_logit = nn.Parameter(sd[f"iters.{{t}}.beta_logit"].float(), requires_grad=False)
            self.alpha_vec = nn.Parameter(sd[f"iters.{{t}}.alpha_vec"].float(), requires_grad=False)
            self.w_down = nn.Linear(d_model, rank, bias=False)
            self.w_up = nn.Linear(rank, d_model, bias=False)
            self.w_down.weight = nn.Parameter(sd[f"iters.{{t}}.w_down.weight"].to(torch.bfloat16), requires_grad=False)
            self.w_up.weight = nn.Parameter(sd[f"iters.{{t}}.w_up.weight"].to(torch.bfloat16), requires_grad=False)

    class _ExportLoopBridge(nn.Module):
        def __init__(self):
            super().__init__()
            self.iters = nn.ModuleList([_ExportIterBridge(t) for t in range(l_max)])

    bridge = _ExportLoopBridge().eval()
    model._loop_bridge = bridge
    print(f"[muse-opt F4] Attached LoopBridge from {{bridge_pt}} (rank={{rank}}, l_max={{l_max}}, d={{d_model}})")
    return bridge
"""

    src = _replace_exact(
        src,
        "def tree_step_forward(",
        helper_block + "\ndef tree_step_forward(",
        "export_solo.f4_helpers",
    )

    src = _replace_exact(
        src,
        """    if has_vision:
        embeddings_width = Dim(""",
        """    _f4_sizes, (_f4_ws, _f4_we), _f4_alphas, _f4_bridge_pt = _f4_parse_loop_config()
    if sequence_layout and _f4_sizes:
        _f4_lmax = max(_f4_sizes)
        if _f4_bridge_pt:
            _f4_attach_loop_bridge(model, _f4_bridge_pt, _f4_lmax)
        for _fl in _f4_sizes:
            model._active_loop_cfg = {
                "n_loops": _fl,
                "window_start": _f4_ws,
                "window_end": _f4_we,
                "alphas": _f4_alphas,
            }
            try:
                if 16 in forward_sizes:
                    print(f"[muse-opt F4] Exporting forward_l{_fl}_16 (T=16, L={_fl}, window=[{_f4_ws},{_f4_we}))...")
                    _fn16 = tidal_step_forward if _tidal_decode_enabled() else step_forward
                    with common.BoundMethodForward(model, types.MethodType(_fn16, model)), torch.no_grad():
                        programs[f"forward_l{_fl}_16"] = export(
                            model,
                            (torch.zeros((1, 16), dtype=torch.long), torch.arange(16, dtype=torch.long), torch.zeros(16, dtype=torch.long)),
                            strict=True,
                        )
                if 64 in tree_sizes:
                    print(f"[muse-opt F4] Exporting forward_l{_fl}_tree_64 (M=64, L={_fl})...")
                    with common.BoundMethodForward(model, types.MethodType(tree_step_forward, model)), torch.no_grad():
                        _tmask = torch.tril(torch.ones((64, 64), dtype=torch.uint8))
                        programs[f"forward_l{_fl}_tree_64"] = export(
                            model,
                            (
                                torch.zeros((1, 64), dtype=torch.long),
                                torch.arange(64, dtype=torch.long),
                                torch.arange(64, dtype=torch.long),
                                _tmask,
                                torch.arange(64, dtype=torch.long),
                            ),
                            strict=True,
                        )
                if 512 in forward_sizes:
                    print(f"[muse-opt F4] Exporting forward_l{_fl}_512 (T=512, L={_fl})...")
                    with common.BoundMethodForward(model, types.MethodType(step_forward, model)), torch.no_grad():
                        programs[f"forward_l{_fl}_512"] = export(
                            model,
                            (torch.zeros((1, 512), dtype=torch.long), torch.arange(512, dtype=torch.long), torch.zeros(512, dtype=torch.long)),
                            strict=True,
                        )
                print(f"[muse-opt F4] Exporting forward_l{_fl}_others (L={_fl})...")
                with common.BoundMethodForward(model, types.MethodType(step_forward, model)), torch.no_grad():
                    programs[f"forward_l{_fl}_others"] = export(
                        model,
                        (
                            torch.zeros((1, max_step_tokens), dtype=torch.long),
                            torch.arange(max_step_tokens, dtype=torch.long),
                            torch.zeros(example_rows, dtype=torch.long),
                        ),
                        dynamic_shapes=({1: width}, {0: width}, {0: rows}),
                        strict=True,
                    )
            finally:
                if hasattr(model, "_active_loop_cfg"):
                    delattr(model, "_active_loop_cfg")

    if has_vision:
        embeddings_width = Dim(""",
        "export_solo.f4_export_methods",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    f3 = _load_sibling("patch_executorch_export_f3_frontier_sm120")
    modified: list[pathlib.Path] = list(f3.apply_all(root))

    for rel, fn in [
        ("examples/models/muse-glimmer/model/model.py", patch_model_f4),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", patch_muse_cuda_source_transforms_f4),
        ("examples/models/muse-glimmer/export/export_solo.py", patch_export_solo_f4),
    ]:
        p = root / rel
        orig = p.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            p.write_text(upd, encoding="utf-8")
            if p not in modified:
                modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_export_f4_loop_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

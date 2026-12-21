#!/usr/bin/env python3
"""Deterministic, self-verifying patcher adding `--draft-torchao` support for
QAT-trained `fractional_q4` DFlash-2 checkpoints (e.g.
`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) against
pytorch/executorch @ 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574.

Eliminates the slow W4A16 split-K drafter kernel by routing the 36 quantized
drafter linears through `q4_zpf16_a8_linear` (INT8 tensor cores, 1.75 ms/step
on RTX 3090 vs 8.76-10.75 ms/step in Phase-0b/B1 nsys).

No rotary reordering is applied to the drafter because `DFlashAttention` uses
half-split `rotate_half` directly.

Usage:
  python3 scripts/patch_executorch_export_b2.py /opt/executorch
"""

from __future__ import annotations

import pathlib
import sys


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_dflash_loader(src: str) -> str:
    marker = "# [muse-opt B2] fractional_q4 TorchAO DFlash2 draft loader"
    if marker in src:
        return src

    addition = f'''

{marker}
def read_dflash_torchao_config(
    torchao_dir: str, max_seq_len: int | None = None
) -> DFlashConfig:
    """Read and validate a packed `fractional_q4` DFlash2 draft checkpoint."""
    import json
    import os

    from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashConfig

    with open(os.path.join(torchao_dir, "config.json"), "r") as f:
        c = json.load(f)
    if "DFlash2DraftModel" not in (c.get("architectures") or []):
        raise ValueError("--draft-torchao supports DFlash2 drafts only")
    quant = c.get("quantization_config") or {{}}
    group_size = quant.get("group_size")
    if (
        quant.get("quant_method") != "fractional_q4"
        or quant.get("bits") != 4
        or group_size not in (32, 64, 128, 256)
    ):
        raise ValueError(
            "--draft-torchao expects fractional_q4 4-bit weights with "
            f"group_size in (32, 64, 128, 256), got {{quant}}"
        )
    unsupported = [key for key in _MODELOPT_UNSUPPORTED if c.get(key) is not None]
    if unsupported:
        raise ValueError(f"Unsupported TorchAO DFlash2 config keys: {{unsupported}}")
    d = c["dflash_config"]
    target_layers = d["target_layer_ids"]
    if not all(type(i) is int and i >= 0 for i in target_layers):
        raise ValueError(f"target_layer_ids must be layer indices, got {{target_layers}}")
    return DFlashConfig(
        dim=c["hidden_size"],
        n_layers=c["num_hidden_layers"],
        n_heads=c["num_attention_heads"],
        n_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        ffn_dim=c["intermediate_size"],
        vocab_size=c["vocab_size"],
        block_size=d["block_size"],
        target_layers=[i + 1 for i in target_layers],
        norm_eps=c["rms_norm_eps"],
        mask_token_id=d["mask_token_id"],
        max_seq_len=max_seq_len or c["max_position_embeddings"],
        conv_kernel_size=d["conv_kernel_size"],
        conv_group_size=d["conv_group_size"],
        selector_rank=d["selector_rank"],
        selector_top_k=d["selector_top_k"],
        **_modelopt_attention(c),
        **{{key: d[key] for key in _MODELOPT_SCALES if d.get(key) is not None}},
    )


def _iter_dflash_fractional_q4(torchao_dir: str, group_size: int):
    """Yield (name, tensor) for a packed fractional_q4 DFlash2 checkpoint.

    Each `<base>.weight_packed` / `weight_scale` / `weight_offset` triple becomes
    an `Int4WeightInt8ActTensor` named `<base>.weight`. No rotary reordering is
    performed because `DFlashAttention` uses half-split `rotate_half` directly.
    """
    import contextlib

    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        Int4WeightInt8ActTensor,
    )
    from executorch.extension.llm.export.load import _resolve_shard_paths
    from safetensors import safe_open

    with contextlib.ExitStack() as stack:
        handles = {{}}
        for path in _resolve_shard_paths(torchao_dir):
            f = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            handles.update({{key: f for key in f.keys()}})
        for key in sorted(handles):
            if key.endswith((".weight_scale", ".weight_offset")):
                continue
            if not key.endswith(".weight_packed"):
                yield key, handles[key].get_tensor(key)
                continue
            base = key[: -len(".weight_packed")]
            codes = handles[key].get_tensor(key)
            scale = handles[f"{{base}}.weight_scale"].get_tensor(f"{{base}}.weight_scale")
            offset = handles[f"{{base}}.weight_offset"].get_tensor(f"{{base}}.weight_offset")
            yield (
                f"{{base}}.weight",
                Int4WeightInt8ActTensor(codes, scale, offset, group_size=group_size),
            )


def load_dflash_torchao(
    torchao_dir: str,
    backend: str = "cuda",
    max_seq_len: int = 131072,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """Load a packed fractional_q4 DFlash2 draft for CUDA q4_zpf16_a8 export."""
    import json
    import os

    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )
    from executorch.extension.llm.export.load import load_checkpoint
    from executorch.extension.llm.export.quant.convert import identity

    if backend != "cuda":
        raise ValueError("--draft-torchao DFlash2 drafts export for the CUDA backend")
    if activation_dtype != torch.bfloat16:
        raise ValueError("--draft-torchao requires bfloat16 activations")
    config = read_dflash_torchao_config(torchao_dir)
    with open(os.path.join(torchao_dir, "config.json"), "r") as f:
        group_size = int(json.load(f)["quantization_config"]["group_size"])
    print(
        f"DFlash config: {{config.n_layers}} layers, dim={{config.dim}}, "
        f"block_size={{config.block_size}}, target_layers={{config.target_layers}}, "
        f"group_size={{group_size}}"
    )
    with torch.device("meta"):
        model = DFlashDraftModel(config, max_context_length=max_seq_len)
    print(f"Loading fractional_q4 TorchAO DFlash draft from {{torchao_dir}}...")
    load_checkpoint(
        torchao_dir,
        model,
        key_map=lambda name: _MODELOPT_KEY_MAP.get(name, name),
        convert=identity,
        dtype=activation_dtype,
        raw_iter=lambda p: _iter_dflash_fractional_q4(p, group_size),
    )
    _validate_no_meta(model)
    model.eval()
    print(f"Loaded TorchAO DFlash draft: {{config.n_layers}} layers, dim={{config.dim}}")
    return model, config
'''
    return src.rstrip() + "\n" + addition


def patch_source_transformations_cuda(src: str) -> str:
    marker = "# [muse-opt B2] replace_dflash_8da4w_weights_for_cuda"
    if marker in src:
        return src

    old = '''    replace_8da4w_weights(
        model,
        packed_linear=q4_zpf16_a8_linear,
        quantize_activations=False,
        pack_codes=pack_q4_zpf16_linear,
        packed_embedding=q4_zpf16_embedding,
        packed_gated_linear=gated_linear,
    )'''
    new = old + f'''


{marker}
def _int4_8da4w_to_cuda_coalesced_w4a16(w, name: str):
    """Losslessly wrap a group_size=256 fractional_q4 Int4WeightInt8ActTensor as a
    group_size=32 CudaCoalescedInt4Tensor for exact BF16 W4A16 inference.

    Uses scale_code=1, zero_code=1 (uint8) with the original signed FP16
    scale and -offset as the per-256-super-block steps so dequantization is
    bit-exact with zero uint8 quantization loss and zero sign clamping.
    """
    from executorch.backends.cuda.coalesced_int4_tensor import CudaCoalescedInt4Tensor

    qdata = w.codes.detach().contiguous()
    n, half_k = qdata.shape
    k = half_k * 2
    if w.group_size != 256 or k % 256 != 0:
        raise ValueError(
            f"W4A16 draft conversion for {{name}} expects group_size=256 and K%256==0, "
            f"got group_size={{w.group_size}}, shape={{tuple(w.shape)}}"
        )
    scale_step = w.scale.detach().to(torch.float16).contiguous()
    zero_point_step = (-w.offset.detach()).to(torch.float16).contiguous()
    scale_codes = torch.ones((n, k // 32), dtype=torch.uint8, device=qdata.device)
    zero_codes = torch.ones((n, k // 32), dtype=torch.uint8, device=qdata.device)
    return CudaCoalescedInt4Tensor(
        qdata,
        scale_codes,
        scale_step,
        zero_codes,
        zero_point_step,
        [1, 32],
        w.shape,
    )


def replace_dflash_8da4w_weights_for_cuda(model: nn.Module, mode: str | None = None) -> int:
    """Replace quantized Int4WeightInt8ActTensor nn.Linear layers in a DFlash2 draft.

    Modes (via argument or MUSE_OPT_DRAFT_QUANT env var; default 'w4a16'):
      - 'w4a16': exact BF16 W4A16 via CudaCoalescedInt4Tensor (matches
        packed_quant_config.json; prevents 5-layer W4A8 activation-quant collapse).
      - 'w4a8':  CUDA q4_zpf16_a8 `_PackedLinear` (legacy v5 mode).
    Leaves BF16 selector/conv/norm layers untouched.
    """
    import os

    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        Int4WeightInt8ActTensor,
    )

    quant_mode = (mode or os.environ.get("MUSE_OPT_DRAFT_QUANT", "w4a16")).strip().lower()
    if quant_mode not in ("w4a16", "w4a8"):
        raise ValueError(f"Unsupported MUSE_OPT_DRAFT_QUANT={{quant_mode!r}}; expected 'w4a16' or 'w4a8'")

    if quant_mode == "w4a8":
        from executorch.backends.cuda.q4_zpf16_a8_linear import q4_zpf16_a8_linear
        from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
            pack_q4_zpf16_linear,
        )
        from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
            _PackedLinear,
        )

    replaced = 0
    verified = False
    for name, child in list(model.named_modules()):
        if isinstance(child, nn.Linear) and isinstance(
            child.weight, Int4WeightInt8ActTensor
        ):
            if child.bias is not None:
                raise ValueError(f"Expected bias-free draft projection for {{name}}")
            if quant_mode == "w4a16":
                packed = _int4_8da4w_to_cuda_coalesced_w4a16(child.weight, name)
                if not verified:
                    # Verify bit-exact equivalence before investing in a long compile.
                    ref_rows = child.weight._rows(slice(0, min(4, child.weight.shape[0])))
                    cand_rows = packed.dequantize(torch.bfloat16)[: ref_rows.shape[0]]
                    if not torch.equal(ref_rows, cand_rows):
                        max_diff = (ref_rows.float() - cand_rows.float()).abs().max().item()
                        raise RuntimeError(
                            f"W4A16 draft conversion mismatch on {{name}}: max_diff={{max_diff}}"
                        )
                    verified = True
                child.weight = nn.Parameter(packed, requires_grad=False)
            else:
                model.set_submodule(
                    name,
                    _PackedLinear(
                        child.weight,
                        q4_zpf16_a8_linear,
                        quantize_activations=False,
                        pack_codes=pack_q4_zpf16_linear,
                    ),
                )
            replaced += 1
    model.requires_grad_(False)
    return replaced'''
    return _replace_exact(src, old, new, "source_transformations.cuda")


def patch_export_dflash(src: str) -> str:
    marker = "# [muse-opt B2] --draft-torchao support"
    if marker in src:
        return src

    old_loader = '''def _draft_loader(
    draft_gguf, draft_mlx, draft_modelopt, backend, use_offgraph_kv_cache
):'''
    new_loader = f'''{marker}
def _draft_loader(
    draft_gguf, draft_mlx, draft_modelopt, backend, use_offgraph_kv_cache, draft_torchao=None
):'''
    src = _replace_exact(src, old_loader, new_loader, "export_dflash.draft_loader_sig")

    old_tuple = '''            (
                draft_modelopt,
                dflash_loader.load_dflash_modelopt,
                dflash_loader.read_dflash_modelopt_config,
            ),
        )'''
    new_tuple = '''            (
                draft_modelopt,
                dflash_loader.load_dflash_modelopt,
                dflash_loader.read_dflash_modelopt_config,
            ),
            (
                draft_torchao,
                dflash_loader.load_dflash_torchao,
                dflash_loader.read_dflash_torchao_config,
            ),
        )'''
    src = _replace_exact(src, old_tuple, new_tuple, "export_dflash.draft_loader_tuple")

    old_check = '''    if draft_modelopt is not None:
        if not (backend == "cuda" and use_offgraph_kv_cache):
            raise ValueError(
                "A ModelOpt NVFP4 draft requires the CUDA backend with an off-graph "
                "KV cache"
            )
        # The draft's NVFP4 K/V feed the off-graph cache whatever the target.
        common.check_nvfp4_prefill_output()'''
    new_check = old_check + '''
    if draft_torchao is not None:
        if not (backend == "cuda" and use_offgraph_kv_cache):
            raise ValueError(
                "A TorchAO fractional_q4 draft requires the CUDA backend with an "
                "off-graph KV cache"
            )'''
    src = _replace_exact(src, old_check, new_check, "export_dflash.draft_loader_check")

    old_sig = '''    target_torchao: str | None = None,
    draft_modelopt: str | None = None,'''
    new_sig = '''    target_torchao: str | None = None,
    draft_modelopt: str | None = None,
    draft_torchao: str | None = None,'''
    src = _replace_exact(src, old_sig, new_sig, "export_dflash.export_sig")

    old_call = '''    load_draft, draft_path, check_draft_config = _draft_loader(
        draft_gguf, draft_mlx, draft_modelopt, backend, use_offgraph_kv_cache
    )'''
    new_call = '''    load_draft, draft_path, check_draft_config = _draft_loader(
        draft_gguf, draft_mlx, draft_modelopt, backend, use_offgraph_kv_cache, draft_torchao
    )'''
    src = _replace_exact(src, old_call, new_call, "export_dflash.draft_loader_call")

    old_pack = '''    convert_quantized_tensors_for_cuda(draft_model)
    draft_model.to(torch.bfloat16)'''
    new_pack = '''    if common.has_torchao_8da4w_weights(draft_model):
        # Cast BF16 params BEFORE replacing Int4WeightInt8ActTensor
        # (Int4WeightInt8ActTensor._packed_to_copy preserves FP16 scale/offset!).
        draft_model.to(torch.bfloat16)
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            replace_dflash_8da4w_weights_for_cuda,
        )

        import os

        draft_mode = os.environ.get("MUSE_OPT_DRAFT_QUANT", "w4a16").strip().lower()
        n_replaced = replace_dflash_8da4w_weights_for_cuda(draft_model, mode=draft_mode)
        print(
            f"[muse_glimmer dflash] replaced {n_replaced} 8da4w draft linears with {draft_mode}"
        )
    else:
        convert_quantized_tensors_for_cuda(draft_model)
        draft_model.to(torch.bfloat16)'''
    src = _replace_exact(src, old_pack, new_pack, "export_dflash.pack_draft")

    old_arg = '''    draft_src.add_argument(
        "--draft-modelopt",
        metavar="DIR",
        default=None,
        help="CUDA: a ModelOpt W4A16_NVFP4 DFlash2 draft directory (config.json "
        "and model.safetensors). Its NVFP4 linears take BF16 activations.",
    )'''
    new_arg = old_arg + '''
    draft_src.add_argument(
        "--draft-torchao",
        metavar="DIR",
        default=None,
        help="CUDA: a packed fractional_q4 DFlash2 draft directory (config.json "
        "and model.safetensors) routed through q4_zpf16_a8 INT8 tensor cores.",
    )'''
    src = _replace_exact(src, old_arg, new_arg, "export_dflash.argparse")

    old_arg_check = '''    if args.draft_modelopt and not (
        args.backend == "cuda" and args.use_offgraph_kv_cache
    ):
        parser.error(
            "--draft-modelopt requires --backend cuda --use-offgraph-kv-cache."
        )'''
    new_arg_check = old_arg_check + '''
    if args.draft_torchao and not (
        args.backend == "cuda" and args.use_offgraph_kv_cache
    ):
        parser.error(
            "--draft-torchao requires --backend cuda --use-offgraph-kv-cache."
        )'''
    src = _replace_exact(src, old_arg_check, new_arg_check, "export_dflash.argparse_check")

    old_export_kw = '''        draft_modelopt=args.draft_modelopt,'''
    new_export_kw = '''        draft_modelopt=args.draft_modelopt,
        draft_torchao=args.draft_torchao,'''
    src = _replace_exact(src, old_export_kw, new_export_kw, "export_dflash.main_call")
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    targets = [
        (root / "examples/models/muse-glimmer/loaders/dflash_loader.py", patch_dflash_loader),
        (root / "examples/models/muse-glimmer/source_transformations/cuda.py", patch_source_transformations_cuda),
        (root / "examples/models/muse-glimmer/export/export_dflash.py", patch_export_dflash),
    ]
    modified: list[pathlib.Path] = []
    for path, fn in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing target file: {path}")
        orig = path.read_text(encoding="utf-8")
        updated = fn(orig)
        if updated != orig:
            path.write_text(updated, encoding="utf-8")
            modified.append(path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_export_b2] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

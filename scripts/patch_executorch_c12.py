#!/usr/bin/env python3
"""workers/c12 lossless single-column KV tail-padding fix:
Extends patch_executorch_c11 with opt-in `MUSE_OPT_KV_SINGLE_COL_PAD=1`
(requires `MUSE_OPT_KV_SINGLE_COL=1`).

Problem fixed (discovered during Wave 1A SWE-bench Verified on RTX 5080):
  In workers/c11, any padded single-user target forward (`tokens < write_length`,
  e.g. `tokens=13, write_length=16` on `forward_16`) permanently promoted the
  target KV cache from `columns=1` -> `columns=2`, doubling target KV VRAM
  (e.g. 383 MiB -> 767 MiB @ 37K tokens, +1 GiB @ 128K tokens). That happened
  because `cuda_executor.cpp` padded unused tail positions with `0`, which would
  overwrite live token 0 if written to column 0.

Lossless fix (zero kernel change, zero quality loss):
  When `MUSE_OPT_KV_SINGLE_COL=1` and `MUSE_OPT_KV_SINGLE_COL_PAD=1`:
  1. `backends/cuda/batching/cuda_executor.cpp`:
     In both `execute()` and `execute_embeddings()`, when `n < width` for a
     single sequence with contiguous non-negative positions and
     `last_pos + (width - n) < max_session_tokens_`, pad unused tail positions
     `[n, width)` with `last_pos + 1, last_pos + 2, ...` instead of `0`.
  2. `backends/cuda/runtime/cuda_kv_cache.cpp`:
     In `CudaBatchedSequenceCache::prepare_step()`, when `!dflash_block_size_`
     and `seqs_.size() == 1` and `tokens < write_length` and
     `required + (write_length - tokens) <= cfg_.capacity`, keep `columns_ == 1`
     instead of promoting to `2`, and size `pool_.prepare()` to
     `required + (write_length - tokens)` so those unused tail rows are
     guaranteed allocated. `seq_info[0, 3]` (`end`) and `commit_step()` still
     advance only by real `tokens`, so real queries never read tail slots.
     On sliding-window ring layers, `rows >= window + max_write - 1`, so
     `[pos_0 + n, pos_0 + width)` cannot collide modulo `rows` with any live
     token in `[pos_0 - window + 1, pos_0 + n - 1]`.

Usage:
  python3 scripts/patch_executorch_c12.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c11():
    p = pathlib.Path(__file__).with_name("patch_executorch_c11.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c11", p)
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


def patch_cuda_executor(src: str) -> str:
    marker = "// [muse-opt C12] MUSE_OPT_KV_SINGLE_COL_PAD"
    if marker in src:
        return src

    helper = f"""using llm_batching::BatchInput;

{marker}
static bool kv_single_col_pad_enabled() {{
  static const bool enabled = []() {{
    const char* s = std::getenv("MUSE_OPT_KV_SINGLE_COL");
    const char* p = std::getenv("MUSE_OPT_KV_SINGLE_COL_PAD");
    if (s != nullptr && s[0] == '1' && p != nullptr && p[0] == '1') {{
      ET_LOG(Error, "[muse-opt C12] single-column tail position padding ENABLED");
      return true;
    }}
    return false;
  }}();
  return enabled;
}}

static void pad_positions_for_static_step(
    std::vector<std::int64_t>& position_values,
    const RawTargetStep& step,
    int off,
    int n,
    int width,
    int max_session_tokens) {{
  if (n < width && kv_single_col_pad_enabled() && n > 0) {{
    const std::int32_t sid0 = step.seq_ids[off];
    bool contiguous = (step.positions[off] >= 0);
    for (int i = 1; i < n && contiguous; ++i) {{
      if (step.seq_ids[off + i] != sid0 ||
          step.positions[off + i] != step.positions[off + i - 1] + 1) {{
        contiguous = false;
      }}
    }}
    const std::int64_t last_pos = step.positions[off + n - 1];
    if (contiguous &&
        last_pos + static_cast<std::int64_t>(width - n) <
            static_cast<std::int64_t>(max_session_tokens)) {{
      position_values.reserve(static_cast<std::size_t>(width));
      for (int i = n; i < width; ++i) {{
        position_values.push_back(last_pos + (i - n + 1));
      }}
      return;
    }}
  }}
  position_values.resize(static_cast<std::size_t>(width), 0);
}}"""
    src = _replace_exact(src, "using llm_batching::BatchInput;", helper, "cuda_executor.c12_helper")

    src = _replace_exact(
        src,
        """    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    token_values.resize(slice.width, 0);
    position_values.resize(slice.width, 0);""",
        """    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    token_values.resize(slice.width, 0);
    pad_positions_for_static_step(
        position_values, step, off, n, slice.width, max_session_tokens_);""",
        "cuda_executor.c12_execute",
    )

    src = _replace_exact(
        src,
        """    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    position_values.resize(width, 0);""",
        """    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    pad_positions_for_static_step(
        position_values, step, off, n, width, max_session_tokens_);""",
        "cuda_executor.c12_execute_embeddings",
    )
    return src


def patch_cuda_kv_cache(src: str) -> str:
    marker = "// [muse-opt C12] MUSE_OPT_KV_SINGLE_COL_PAD"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """static int initial_sequence_columns(int max_seqs) {
  return (kv_single_col_enabled() && max_seqs > 1) ? 1 : kInitialSequenceColumns;
}""",
        f"""static int initial_sequence_columns(int max_seqs) {{
  return (kv_single_col_enabled() && max_seqs > 1) ? 1 : kInitialSequenceColumns;
}}

{marker}
static bool kv_single_col_pad_enabled() {{
  static const bool enabled = []() {{
    const char* p = std::getenv("MUSE_OPT_KV_SINGLE_COL_PAD");
    if (kv_single_col_enabled() && p != nullptr && p[0] == '1') {{
      ET_LOG(Error, "[muse-opt C12] single-column KV tail-padding ENABLED (target stays columns=1)");
      return true;
    }}
    return false;
  }}();
  return enabled;
}}""",
        "kv_cache.c12_helper",
    )

    src = _replace_exact(
        src,
        """    // [muse-opt C11] promote lazy columns=1 -> 2 before any padded forward or 2nd owner
    const bool c11_need_scratch =
        (tokens < write_length) || (static_cast<int>(seqs_.size()) > 1);
    if (kv_single_col_enabled() && columns_ == 1 && c11_need_scratch) {
      ET_LOG(
          Error,
          "[muse-opt C11] offgraph_kv: promoting columns 1 -> 2 (tokens=%d write_length=%lld live=%zu)",
          tokens,
          static_cast<long long>(write_length),
          seqs_.size());
      ET_CHECK_OK_OR_RETURN_ERROR(resize_columns(2, 2, stream));
    }""",
        """    // [muse-opt C12] for single-user target padded forwards whose tail fits
    // within cfg_.capacity, write padding rows to unused contiguous tail slots
    // [end, end + pad) in column 0 instead of permanently promoting 1 -> 2.
    const int64_t c12_pad_tokens =
        (tokens < write_length) ? (write_length - tokens) : 0;
    const bool c12_pad_ok =
        kv_single_col_pad_enabled() && !dflash_block_size_ &&
        (static_cast<int>(seqs_.size()) == 1) && (runs.size() == 1) &&
        (c12_pad_tokens > 0) &&
        (required + c12_pad_tokens <= static_cast<int64_t>(cfg_.capacity));
    // [muse-opt C11] promote lazy columns=1 -> 2 before any padded forward or 2nd owner
    const bool c11_need_scratch =
        ((tokens < write_length) && !c12_pad_ok) ||
        (static_cast<int>(seqs_.size()) > 1);
    if (kv_single_col_enabled() && columns_ == 1 && c11_need_scratch) {
      ET_LOG(
          Error,
          "[muse-opt C11] offgraph_kv: promoting columns 1 -> 2 (tokens=%d write_length=%lld live=%zu)",
          tokens,
          static_cast<long long>(write_length),
          seqs_.size());
      ET_CHECK_OK_OR_RETURN_ERROR(resize_columns(2, 2, stream));
    }""",
        "kv_cache.c12_prepare_gate",
    )

    src = _replace_exact(
        src,
        """    const Error pooled = pool_.prepare(
        std::min<int64_t>(required, cfg_.capacity) * columns_,
        live * columns_,
        stream,
        min_columns);""",
        """    const int64_t c12_pool_required =
        (c11_single_ok && c12_pad_ok) ? (required + c12_pad_tokens) : required;
    const Error pooled = pool_.prepare(
        std::min<int64_t>(c12_pool_required, static_cast<int64_t>(cfg_.capacity)) *
            columns_,
        live * columns_,
        stream,
        min_columns);""",
        "kv_cache.c12_pool_prepare",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c11 = _load_c11()
    modified = list(c11.apply_all(root))

    patches = [
        ("backends/cuda/batching/cuda_executor.cpp", patch_cuda_executor),
        ("backends/cuda/runtime/cuda_kv_cache.cpp", patch_cuda_kv_cache),
    ]
    for rel, fn in patches:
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
    print(f"[patch_executorch_c12] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

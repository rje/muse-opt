#!/usr/bin/env python3
"""Track C6 patcher (256K+ 16 GB coding-agent support): extends patch_executorch_c5
with one targeted fix uncovered from exp-16gb-c5-v2 logs:

1. `examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp` —
   `MUSE_OPT_MAX_DRAFT_CHUNK` (falling back to `MUSE_OPT_MAX_PREFILL_CHUNK`):
   Clamps the `fresh_context_` argument passed to `MuseGlimmerCudaDFlashExecutor`
   (stock `max_write - temporary` = 4096) down to `req` (when `block <= req < fresh_context`),
   while leaving `draft_cache_config(..., max_write, ...)` untouched so the compiled
   KV ring-buffer ABI stays intact.

   Why it matters: during 16k+ prefill, `drain()` was feeding 4096 hidden rows at a
   time into the draft model, causing the 832 MiB (`4096 * 212992`) draft scratch/logits
   allocation to miss VRAM by ~230 MiB and fall back to `cudaMallocManaged` (~10 s stall
   per hit, accounting for ~90+ s of `c5c`'s 110.3 s 16k TTFT). Clamping `fresh_context_`
   to 512 shrinks that buffer 8x to 104 MiB.

Usage:
  python3 scripts/patch_executorch_c6.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c5():
    p = pathlib.Path(__file__).with_name("patch_executorch_c5.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c5", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_dflash_fresh_context_clamp(src: str) -> str:
    marker = "// [muse-opt C6] MUSE_OPT_MAX_DRAFT_CHUNK fresh_context clamp"
    if marker in src:
        return src

    old_ctor = """  auto executor = std::unique_ptr<MuseGlimmerCudaDFlashExecutor>(
      new MuseGlimmerCudaDFlashExecutor(
          std::move(target),
          std::move(draft_cache),
          block,
          proposals,
          static_cast<Token>(*mask),
          max_owners,
          max_write - temporary,
          config.max_sessions,
          max_context,
          hidden_width,
          static_cast<int>(top_k)));"""

    new_ctor = f"""  {marker}
  int fresh_context = max_write - temporary;
  const char* draft_chunk_env = std::getenv("MUSE_OPT_MAX_DRAFT_CHUNK");
  if (draft_chunk_env == nullptr || draft_chunk_env[0] == '\\0') {{
    draft_chunk_env = std::getenv("MUSE_OPT_MAX_PREFILL_CHUNK");
  }}
  if (draft_chunk_env != nullptr && draft_chunk_env[0] != '\\0') {{
    const long long req = std::strtoll(draft_chunk_env, nullptr, 10);
    if (req >= block && req < fresh_context) {{
      fresh_context = static_cast<int>(req);
      ET_LOG(
          Error,
          "[muse-opt C6] clamped draft fresh_context %d -> %d (draft max_write stays %d)",
          max_write - temporary,
          fresh_context,
          max_write);
    }}
  }}
  auto executor = std::unique_ptr<MuseGlimmerCudaDFlashExecutor>(
      new MuseGlimmerCudaDFlashExecutor(
          std::move(target),
          std::move(draft_cache),
          block,
          proposals,
          static_cast<Token>(*mask),
          max_owners,
          fresh_context,
          config.max_sessions,
          max_context,
          hidden_width,
          static_cast<int>(top_k)));"""

    return _replace_exact(src, old_ctor, new_ctor, "cuda_dflash_executor.c6_fresh_context")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_c5().apply_all(root))

    dflash_path = root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp"
    if not dflash_path.is_file():
        raise FileNotFoundError(f"Missing target file: {dflash_path}")
    orig = dflash_path.read_text(encoding="utf-8")
    upd = patch_dflash_fresh_context_clamp(orig)
    if upd != orig:
        dflash_path.write_text(upd, encoding="utf-8")
        if dflash_path not in modified:
            modified.append(dflash_path)

    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c6] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

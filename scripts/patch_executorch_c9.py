#!/usr/bin/env python3
"""Wave 4 runtime patcher (workers/c9):
Extends patch_executorch_c8 with opt-in async CUDA graph replay:

- `backends/cuda/runtime/cuda_backend.cpp` — `MUSE_OPT_ASYNC_GRAPH_EXEC=1`:
  Skips the redundant trailing `cudaStreamSynchronize(cs)` inside
  `CudaGraphPhase::Replay` (after D2D input copy -> `cudaGraphLaunch` -> D2D
  output copy on stream `cs`). Subsequent ops (`dflash_verify*`, `dflash2_sample*`,
  next graph replay) execute on the exact same CUDA stream `cs`, so CUDA orders
  them strictly without stalling the host CPU. Host reads still synchronize in
  `copy_host` (D2H + `cudaStreamSynchronize`).

  Expected gain (from `d1_sm120_decode.sqlite`): removes 2 of 4 host sync stalls
  per step and eliminates the ~127 us (`forward_16 -> verify_argmax`) and ~102 us
  (`draft_forward -> dflash2_sample`) inter-graph gaps across 3090/4090/5080/5090.
  100% bit-exact (zero numerical change). Default OFF.

Usage:
  python3 scripts/patch_executorch_c9.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c8():
    p = pathlib.Path(__file__).with_name("patch_executorch_c8.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c8", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_backend_c9(src: str) -> str:
    marker = "// [muse-opt C9] MUSE_OPT_ASYNC_GRAPH_EXEC"
    if marker in src:
        return src

    old_sync = """      ET_CUDA_CHECK_OR_RETURN_ERROR(cudaStreamSynchronize(cs));

      return commit_kv_step();"""

    new_sync = f"""      {marker}
      static const bool async_graph_exec = []() {{
        const char* e = std::getenv("MUSE_OPT_ASYNC_GRAPH_EXEC");
        if (e && e[0] == '1') {{
          ET_LOG(Error, "[muse-opt C9] async CUDA graph replay enabled (skip trailing stream sync)");
          return true;
        }}
        return false;
      }}();
      if (!async_graph_exec) {{
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaStreamSynchronize(cs));
      }}

      return commit_kv_step();"""

    return _replace_exact(src, old_sync, new_sync, "cuda_backend.c9_async_replay")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c8 = _load_c8()
    modified = list(c8.apply_all(root))

    cb_path = root / "backends/cuda/runtime/cuda_backend.cpp"
    orig = cb_path.read_text(encoding="utf-8")
    upd = patch_cuda_backend_c9(orig)
    if upd != orig:
        cb_path.write_text(upd, encoding="utf-8")
        if cb_path not in modified:
            modified.append(cb_path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c9] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

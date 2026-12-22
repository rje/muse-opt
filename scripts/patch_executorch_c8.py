#!/usr/bin/env python3
"""Wave 2 runtime patcher (workers/c8):
Extends patch_executorch_c7 with opt-in, env-gated runtime handoff & speculation upgrades:

1. `backends/cuda/runtime/cuda_backend.cpp` — `MUSE_OPT_NO_GRAPH_AUTOFREE=1`:
   Passes flag `0` instead of `cudaGraphInstantiateFlagAutoFreeOnLaunch` to
   `cudaGraphInstantiate`, testing whether driver-side auto-free bookkeeping
   causes the 1.3 ms `cudaGraphLaunch` host stall measured on RTX 4090/3090.

2. `backends/cuda/runtime/cuda_backend.cpp` — `MUSE_OPT_SKIP_PTR_ATTR_CHECK=1`:
   Skips redundant per-call `cudaPointerGetAttributes` validation on graph Replay
   (pointers are already copied into stable captured device buffers).

3. `examples/models/muse-glimmer/runtime/cuda_dflash_executor.{h,cpp}`:
   - `MUSE_OPT_NO_PER_STEP_SHRINK=1`: skips per-step `DeviceRows::shrink(block_+1)`
     churn inside `speculate()` (keeps high-water device buffer across steady decode).
   - `MUSE_OPT_PINNED_IO=1`: stages small H2D/D2H transfers (`DeviceStaging::upload`
     and `copy_host`) through persistent `cudaHostAlloc` pinned memory instead of
     pageable `std::vector` memory (eliminates driver staging bounce copies).
   - `MUSE_OPT_LOOKUP_PROPOSALS=N` (e.g. `31` for `M=32` verify): when
     `MUSE_OPT_PROMPT_LOOKUP=1` hits a 4-gram match and history contains at least
     `N` continuation tokens (and `hidden.rows() + N + 1 <= fresh_context_`),
     proposes `min(N, max_match)` exact tokens in a single target verify step
     (bit-exact SHA-256 identical; falls back cleanly to `proposals_` if not set).

All flags default OFF (preserving c7 behavior identically when unset).

Usage:
  python3 scripts/patch_executorch_c8.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c7():
    p = pathlib.Path(__file__).with_name("patch_executorch_c7.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c7", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_backend_c8(src: str) -> str:
    marker = "// [muse-opt C8] MUSE_OPT_NO_GRAPH_AUTOFREE"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <cstdio>\n",
            "#include <cstdio>\n#include <cstdlib>\n",
            "cuda_backend.c8_include_cstdlib",
        )

    old_inst = """      gerr = cudaGraphInstantiate(
          &handle->cuda_graph_state.graph_exec,
          handle->cuda_graph_state.graph,
          cudaGraphInstantiateFlagAutoFreeOnLaunch);"""

    new_inst = f"""      {marker}
      static const bool no_graph_autofree = []() {{
        const char* e = std::getenv("MUSE_OPT_NO_GRAPH_AUTOFREE");
        if (e && e[0] == '1') {{
          ET_LOG(Error, "[muse-opt C8] cudaGraphInstantiate flags=0 (no AutoFreeOnLaunch)");
          return true;
        }}
        return false;
      }}();
      gerr = cudaGraphInstantiate(
          &handle->cuda_graph_state.graph_exec,
          handle->cuda_graph_state.graph,
          no_graph_autofree ? 0 : cudaGraphInstantiateFlagAutoFreeOnLaunch);"""

    src = _replace_exact(src, old_inst, new_inst, "cuda_backend.c8_autofree")

    old_attr = """      // device_type above is only metadata. Also verify the storage actually
      // lives in CUDA device memory, so a CUDA-typed tensor that is secretly
      // backed by host memory is caught here instead of corrupting the run.
      cudaPointerAttributes attributes{};
      const cudaError_t attr_err =
          cudaPointerGetAttributes(&attributes, data_ptr);"""

    new_attr = """      // [muse-opt C8] MUSE_OPT_SKIP_PTR_ATTR_CHECK (fast replay path)
      static const bool skip_ptr_attr = []() {
        const char* e = std::getenv("MUSE_OPT_SKIP_PTR_ATTR_CHECK");
        return e && e[0] == '1';
      }();
      if (skip_ptr_attr && handle->cuda_graph_state.phase == CudaGraphPhase::Replay) {
        continue;
      }
      // device_type above is only metadata. Also verify the storage actually
      // lives in CUDA device memory, so a CUDA-typed tensor that is secretly
      // backed by host memory is caught here instead of corrupting the run.
      cudaPointerAttributes attributes{};
      const cudaError_t attr_err =
          cudaPointerGetAttributes(&attributes, data_ptr);"""

    return _replace_exact(src, old_attr, new_attr, "cuda_backend.c8_ptr_attr")


def patch_dflash_header_c8(src: str) -> str:
    marker = "// [muse-opt C8] runtime handoff & extended prompt-lookup"
    if marker in src:
        return src

    old_verify = """  bool verify(
      const RawStep& step,
      const std::vector<batching::SessionId>& owners,
      const std::vector<std::int64_t>& candidates,
      std::vector<std::int64_t>& results);"""

    new_verify = f"""  {marker}
  bool verify(
      const RawStep& step,
      const std::vector<batching::SessionId>& owners,
      const std::vector<std::int64_t>& candidates,
      std::vector<std::int64_t>& results,
      int step_proposals = 0);"""

    src = _replace_exact(src, old_verify, new_verify, "dflash_header.c8_verify")

    old_fields = """  bool prompt_lookup_ = false;
  std::uint64_t prompt_lookup_hits_ = 0;
  std::uint64_t prompt_lookup_misses_ = 0;"""

    new_fields = """  bool prompt_lookup_ = false;
  std::uint64_t prompt_lookup_hits_ = 0;
  std::uint64_t prompt_lookup_misses_ = 0;
  // [muse-opt C8] opt-in handoff & extended lookup controls
  bool no_per_step_shrink_ = false;
  int lookup_max_proposals_ = 0;"""

    src = _replace_exact(src, old_fields, new_fields, "dflash_header.c8_fields")

    old_staging_priv = """ private:
  void* device_ = nullptr;
  std::size_t capacity_ = 0;
};"""

    new_staging_priv = """ private:
  void* device_ = nullptr;
  std::size_t capacity_ = 0;
  void* pinned_host_ = nullptr;
  std::size_t pinned_capacity_ = 0;
};"""

    return _replace_exact(src, old_staging_priv, new_staging_priv, "dflash_header.c8_staging")


def patch_dflash_cpp_c8(src: str) -> str:
    marker = "// [muse-opt C8] MUSE_OPT_PINNED_IO"
    if marker in src:
        return src

    # 1. Persistent pinned host staging in DeviceStaging
    old_staging_dtor = """DeviceStaging::~DeviceStaging() {
  if (device_) {
    free_on(caller_stream(), device_);
  }
}"""

    new_staging_dtor = f"""DeviceStaging::~DeviceStaging() {{
  if (device_) {{
    free_on(caller_stream(), device_);
  }}
  if (pinned_host_) {{
    (void)cudaFreeHost(pinned_host_);
  }}
}}"""

    src = _replace_exact(src, old_staging_dtor, new_staging_dtor, "dflash_cpp.c8_staging_dtor")

    old_upload_loop = """  std::vector<void*> pointers;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    auto* destination = static_cast<std::uint8_t*>(device_) + offsets[i];
    if (cudaMemcpyAsync(
            destination,
            parts[i].first,
            parts[i].second,
            cudaMemcpyHostToDevice,
            static_cast<cudaStream_t>(stream)) != cudaSuccess) {
      return std::nullopt;
    }
    pointers.push_back(destination);
  }"""

    new_upload_loop = f"""  {marker}
  static const bool use_pinned_io = []() {{
    const char* e = std::getenv("MUSE_OPT_PINNED_IO");
    if (e && e[0] == '1') {{
      ET_LOG(Error, "[muse-opt C8] persistent pinned host staging ENABLED");
      return true;
    }}
    return false;
  }}();
  std::vector<void*> pointers;
  if (use_pinned_io && total > 0) {{
    if (total > pinned_capacity_) {{
      if (pinned_host_) {{
        (void)cudaFreeHost(pinned_host_);
        pinned_host_ = nullptr;
        pinned_capacity_ = 0;
      }}
      if (cudaHostAlloc(&pinned_host_, total, cudaHostAllocDefault) == cudaSuccess) {{
        pinned_capacity_ = total;
      }}
    }}
    if (pinned_host_) {{
      auto* hbuf = static_cast<std::uint8_t*>(pinned_host_);
      for (std::size_t i = 0; i < parts.size(); ++i) {{
        std::memcpy(hbuf + offsets[i], parts[i].first, parts[i].second);
        pointers.push_back(static_cast<std::uint8_t*>(device_) + offsets[i]);
      }}
      if (cudaMemcpyAsync(
              device_,
              pinned_host_,
              total,
              cudaMemcpyHostToDevice,
              static_cast<cudaStream_t>(stream)) != cudaSuccess) {{
        return std::nullopt;
      }}
      return pointers;
    }}
  }}
  for (std::size_t i = 0; i < parts.size(); ++i) {{
    auto* destination = static_cast<std::uint8_t*>(device_) + offsets[i];
    if (cudaMemcpyAsync(
            destination,
            parts[i].first,
            parts[i].second,
            cudaMemcpyHostToDevice,
            static_cast<cudaStream_t>(stream)) != cudaSuccess) {{
      return std::nullopt;
    }}
    pointers.push_back(destination);
  }}"""

    src = _replace_exact(src, old_upload_loop, new_upload_loop, "dflash_cpp.c8_staging_upload")

    # 2. Pinned D2H bounce buffer in copy_host (avoids pageable D2H driver stall)
    old_copy_host = """  const auto stream = ::executorch::extension::cuda::getCallerStream().value_or(
      cudaStreamPerThread);
  return cudaMemcpyAsync(
             destination,
             tensor.const_data_ptr(),
             bytes,
             cudaMemcpyDeviceToHost,
             stream) == cudaSuccess &&
      cudaStreamSynchronize(stream) == cudaSuccess;"""

    new_copy_host = """  const auto stream = ::executorch::extension::cuda::getCallerStream().value_or(
      cudaStreamPerThread);
  static const bool use_pinned_d2h = []() {
    const char* e = std::getenv("MUSE_OPT_PINNED_IO");
    return e && e[0] == '1';
  }();
  if (use_pinned_d2h && bytes > 0 && bytes <= (1ULL << 20)) {
    thread_local void* tls_pinned = nullptr;
    thread_local std::size_t tls_cap = 0;
    if (bytes > tls_cap) {
      if (tls_pinned) {
        (void)cudaFreeHost(tls_pinned);
        tls_pinned = nullptr;
        tls_cap = 0;
      }
      if (cudaHostAlloc(&tls_pinned, std::max<std::size_t>(bytes, 4096), cudaHostAllocDefault) == cudaSuccess) {
        tls_cap = std::max<std::size_t>(bytes, 4096);
      }
    }
    if (tls_pinned) {
      if (cudaMemcpyAsync(
              tls_pinned,
              tensor.const_data_ptr(),
              bytes,
              cudaMemcpyDeviceToHost,
              stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
      }
      std::memcpy(destination, tls_pinned, bytes);
      return true;
    }
  }
  return cudaMemcpyAsync(
             destination,
             tensor.const_data_ptr(),
             bytes,
             cudaMemcpyDeviceToHost,
             stream) == cudaSuccess &&
      cudaStreamSynchronize(stream) == cudaSuccess;"""

    src = _replace_exact(src, old_copy_host, new_copy_host, "dflash_cpp.c8_copy_host")

    # 3. Read env flags in constructor
    old_ctor = """  if (prompt_lookup_) {
    ET_LOG(Error, "[muse-opt C7] hybrid prompt-lookup speculation ENABLED");
  }"""

    new_ctor = """  if (prompt_lookup_) {
    ET_LOG(Error, "[muse-opt C7] hybrid prompt-lookup speculation ENABLED");
  }
  const char* nps = std::getenv("MUSE_OPT_NO_PER_STEP_SHRINK");
  no_per_step_shrink_ = (nps && nps[0] == '1');
  if (no_per_step_shrink_) {
    ET_LOG(Error, "[muse-opt C8] per-step DeviceRows::shrink DISABLED");
  }
  const char* lp = std::getenv("MUSE_OPT_LOOKUP_PROPOSALS");
  if (lp && lp[0] != '\\0') {
    const long long v = std::strtoll(lp, nullptr, 10);
    if (v >= proposals_ && v <= 63) {
      lookup_max_proposals_ = static_cast<int>(v);
      ET_LOG(
          Error,
          "[muse-opt C8] extended prompt-lookup max_proposals=%d",
          lookup_max_proposals_);
    }
  }"""

    src = _replace_exact(src, old_ctor, new_ctor, "dflash_cpp.c8_ctor")

    # 4. Parameterize verify() width for extended prompt-lookup proposals
    old_verify_sig = """bool MuseGlimmerCudaDFlashExecutor::verify(
    const RawStep& step,
    const std::vector<SessionId>& owners,
    const std::vector<std::int64_t>& candidates,
    std::vector<std::int64_t>& results) {
  const int width = proposals_ + 1;"""

    new_verify_sig = """bool MuseGlimmerCudaDFlashExecutor::verify(
    const RawStep& step,
    const std::vector<SessionId>& owners,
    const std::vector<std::int64_t>& candidates,
    std::vector<std::int64_t>& results,
    int step_proposals) {
  const int eff_proposals = (step_proposals > 0) ? step_proposals : proposals_;
  const int width = eff_proposals + 1;"""

    src = _replace_exact(src, old_verify_sig, new_verify_sig, "dflash_cpp.c8_verify_sig")

    # 5. Extended prompt-lookup proposals inside speculate()
    old_spec_prop = """          if (m_end >= 3 && m_end + 4 < hn &&
              m_end + 1 + static_cast<std::size_t>(proposals_) <= hn &&
              hist[m_end - 3] == hist[hn - 3] &&
              hist[m_end - 2] == hist[hn - 2] &&
              hist[m_end - 1] == hist[hn - 1] &&
              hist[m_end] == anchors[0]) {
            std::vector<Token> prop;
            prop.reserve(static_cast<std::size_t>(proposals_));
            for (int pj = 0; pj < proposals_; ++pj) {
              prop.push_back(hist[m_end + 1 + static_cast<std::size_t>(pj)]);
            }
            proposals.push_back(std::move(prop));
            used_lookup = true;"""

    new_spec_prop = """          if (m_end >= 3 && m_end + 4 < hn &&
              m_end + 1 + static_cast<std::size_t>(proposals_) <= hn &&
              hist[m_end - 3] == hist[hn - 3] &&
              hist[m_end - 2] == hist[hn - 2] &&
              hist[m_end - 1] == hist[hn - 1] &&
              hist[m_end] == anchors[0]) {
            int pcount = proposals_;
            if (lookup_max_proposals_ > proposals_) {
              const std::size_t avail = hn - (m_end + 1);
              const std::size_t h_room =
                  (max_h > st.hidden.rows() + 1) ? (max_h - st.hidden.rows() - 1) : 0;
              const std::size_t c_room =
                  (static_cast<std::size_t>(max_context_) >
                   static_cast<std::size_t>(st.frontier) + 1)
                      ? (static_cast<std::size_t>(max_context_) -
                         static_cast<std::size_t>(st.frontier) - 1)
                      : 0;
              const std::size_t cap = std::min(
                  static_cast<std::size_t>(lookup_max_proposals_),
                  std::min(avail, std::min(h_room, c_room)));
              if (cap > static_cast<std::size_t>(proposals_)) {
                pcount = static_cast<int>(cap);
              }
            }
            std::vector<Token> prop;
            prop.reserve(static_cast<std::size_t>(pcount));
            for (int pj = 0; pj < pcount; ++pj) {
              prop.push_back(hist[m_end + 1 + static_cast<std::size_t>(pj)]);
            }
            proposals.push_back(std::move(prop));
            used_lookup = true;"""

    src = _replace_exact(src, old_spec_prop, new_spec_prop, "dflash_cpp.c8_spec_prop")

    # 6. Wire step_proposals into verify() + stats_.proposed + skip shrink
    old_width_call = """    const int width = proposals_ + 1;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      const auto& state = sessions_.at(owners[i]);
      starts.push_back(state.frontier);
      for (int j = 0; j < width; ++j) {
        verification.tokens.push_back(
            j == 0 ? anchors[i] : proposals[i][j - 1]);
        verification.positions.push_back(state.frontier + j);
        verification.seq_ids.push_back(state.target_id);
        verification.logit_indices.push_back(verification.tokens.size() - 1);
        candidates.push_back(verification.tokens.back());
      }
    }
    std::vector<std::int64_t> verdicts;
    if (!verify(verification, owners, candidates, verdicts)) {
      return DraftStatus::Failed;
    }"""

    new_width_call = """    const int step_proposals =
        (used_lookup && !proposals.empty())
            ? static_cast<int>(proposals[0].size())
            : proposals_;
    const int width = step_proposals + 1;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      const auto& state = sessions_.at(owners[i]);
      starts.push_back(state.frontier);
      for (int j = 0; j < width; ++j) {
        verification.tokens.push_back(
            j == 0 ? anchors[i] : proposals[i][j - 1]);
        verification.positions.push_back(state.frontier + j);
        verification.seq_ids.push_back(state.target_id);
        verification.logit_indices.push_back(verification.tokens.size() - 1);
        candidates.push_back(verification.tokens.back());
      }
    }
    std::vector<std::int64_t> verdicts;
    if (!verify(verification, owners, candidates, verdicts, step_proposals)) {
      return DraftStatus::Failed;
    }"""

    src = _replace_exact(src, old_width_call, new_width_call, "dflash_cpp.c8_verify_call")

    old_shrink = """    if (!used_lookup) {
      for (const auto owner : owners) {"""
    new_shrink = """    if (!used_lookup && !no_per_step_shrink_) {
      for (const auto owner : owners) {"""
    src = _replace_exact(src, old_shrink, new_shrink, "dflash_cpp.c8_skip_shrink")

    old_proposed = """      stats_.proposed += proposals_;"""
    new_proposed = """      stats_.proposed += proposals[i].size();"""
    return _replace_exact(src, old_proposed, new_proposed, "dflash_cpp.c8_proposed_stat")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_c7().apply_all(root))
    targets = [
        (root / "backends/cuda/runtime/cuda_backend.cpp", patch_cuda_backend_c8),
        (root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header_c8),
        (root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp_c8),
    ]
    for path, fn in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing target file: {path}")
        orig = path.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            path.write_text(upd, encoding="utf-8")
            if path not in modified:
                modified.append(path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c8] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

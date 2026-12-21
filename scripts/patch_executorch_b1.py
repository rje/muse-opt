#!/usr/bin/env python3
"""Deterministic, self-verifying patcher for Track B1-fast against
pytorch/executorch @ 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574.

Applies three minimal C++ runtime changes (NO .pte/.ptd re-export needed):
  1. backends/cuda/runtime/cuda_backend.cpp:
     - Shape-gated CUDA graph replay/capture: when a method's replay inputs do
       not match the captured static input shapes, fall back to eager `run_once`
       instead of returning InvalidArgument.
     - For `draft_forward`, only warm up & capture on the steady-state DFlash-2
       single-owner shape ({1,16}, {1,16,H}, {32}, {32}, {15}); variable-length
       prompt-tail `drain()` calls run eagerly without polluting warmup/capture.
  2. examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp:
     - Register `df::kForward` in `additional_cuda_graph_methods` (unless env
       `MUSE_OPT_DISABLE_DRAFT_GRAPH=1`).
     - For single-owner DFlash-2 decode steps (`count <= block_`), pad inputs
       0..3 via `df::pad_to_static(*plan, 1, block_)` and keep `steps = block_-1`
       so every steady-state decode hits the exact captured `draft_forward` shape.
  3. examples/models/muse-glimmer/runtime/cuda_dflash_executor.{h,cpp}:
     - Adaptive `active_proposals_` EMA gating snapped to power-of-two target
       CUDA graph widths {4, 8, 16} (active_proposals in {3, 7, 15}), clamped to
       [2, proposals_]. Enabled by default; disable with `MUSE_OPT_ADAPTIVE_NDRAFT=0`.

Usage:
  python3 scripts/patch_executorch_b1.py /opt/executorch
"""

from __future__ import annotations

import pathlib
import sys


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_backend(src: str) -> str:
    marker = "// [muse-opt B1] shape-gated draft_forward CUDA graph"
    if marker in src:
        return src

    old_replay = """    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay) {
      Result<cudaStream_t> csr = getCurrentCUDAStream(handle->run_device);
      ET_CHECK_OK_OR_RETURN_ERROR(csr.error());
      cudaStream_t cs = csr.get();

      // Copy new input data (GPU-resident) into static input buffers (D2D)
      for (size_t i = 0; i < n_inputs; i++) {
        auto* et_input = &(args[i]->toTensor());
        const auto sizes = et_input->sizes();
        const auto& captured = handle->cuda_graph_state.static_input_sizes[i];
        ET_CHECK_OR_RETURN_ERROR(
            sizes.size() == captured.size(),
            InvalidArgument,
            "CUDA graph replay: input %zu has %zu dims, captured with %zu",
            i,
            sizes.size(),
            captured.size());
        for (size_t d = 0; d < sizes.size(); d++) {
          ET_CHECK_OR_RETURN_ERROR(
              sizes[d] == captured[d],
              InvalidArgument,
              "CUDA graph replay: input %zu has size %lld in dim %zu, "
              "captured with %lld",
              i,
              static_cast<long long>(sizes[d]),
              d,
              static_cast<long long>(captured[d]));
        }
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            handle->cuda_graph_state.static_input_ptrs[i],
            et_input->const_data_ptr(),
            handle->cuda_graph_state.static_input_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }"""

    new_replay = f"""    {marker}
    const bool is_draft_forward = (handle->method_name == "draft_forward");
    auto shapes_match_captured = [&]() -> bool {{
      if (handle->cuda_graph_state.static_input_sizes.size() != n_inputs) {{
        return false;
      }}
      for (size_t i = 0; i < n_inputs; i++) {{
        const auto sizes = args[i]->toTensor().sizes();
        const auto& captured = handle->cuda_graph_state.static_input_sizes[i];
        if (sizes.size() != captured.size()) {{
          return false;
        }}
        for (size_t d = 0; d < sizes.size(); d++) {{
          if (sizes[d] != captured[d]) {{
            return false;
          }}
        }}
      }}
      return true;
    }};
    auto is_static_dflash2_draft_shape = [&]() -> bool {{
      if (n_inputs != 5) {{
        return false;
      }}
      const auto s0 = args[0]->toTensor().sizes();
      const auto s2 = args[2]->toTensor().sizes();
      const auto s4 = args[4]->toTensor().sizes();
      return s0.size() == 2 && s0[0] == 1 && s0[1] == 16 &&
          s2.size() == 1 && s2[0] == 32 &&
          s4.size() == 1 && s4[0] == 15;
    }};

    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay &&
        !shapes_match_captured()) {{
      bool eager_launched = false;
      Error eager_err = run_once(
          handle, args, n_inputs, n_outputs, /*is_capture_step=*/false, eager_launched);
      ET_CHECK_OK_OR_RETURN_ERROR(eager_err);
      handle->has_run = true;
      return commit_kv_step();
    }}

    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay) {{
      Result<cudaStream_t> csr = getCurrentCUDAStream(handle->run_device);
      ET_CHECK_OK_OR_RETURN_ERROR(csr.error());
      cudaStream_t cs = csr.get();

      // Copy new input data (GPU-resident) into static input buffers (D2D)
      for (size_t i = 0; i < n_inputs; i++) {{
        auto* et_input = &(args[i]->toTensor());
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            handle->cuda_graph_state.static_input_ptrs[i],
            et_input->const_data_ptr(),
            handle->cuda_graph_state.static_input_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }}"""

    src = _replace_exact(src, old_replay, new_replay, "cuda_backend.replay")

    old_capture = """    const bool is_capture_step =
        (handle->cuda_graph_state.phase == CudaGraphPhase::Warmup &&
         handle->cuda_graph_state.warmup_remaining == 0);
    bool graph_launched = false;
    Error error = run_once(
        handle, args, n_inputs, n_outputs, is_capture_step, graph_launched);"""

    new_capture = """    const bool draft_capture_eligible =
        !is_draft_forward || is_static_dflash2_draft_shape();
    const bool is_capture_step =
        draft_capture_eligible &&
        (handle->cuda_graph_state.phase == CudaGraphPhase::Warmup &&
         handle->cuda_graph_state.warmup_remaining == 0);
    const bool preserve_warmup =
        !draft_capture_eligible &&
        handle->cuda_graph_state.phase == CudaGraphPhase::Warmup;
    const int saved_warmup_remaining = handle->cuda_graph_state.warmup_remaining;
    bool graph_launched = false;
    Error error = run_once(
        handle, args, n_inputs, n_outputs, is_capture_step, graph_launched);
    if (preserve_warmup &&
        handle->cuda_graph_state.phase == CudaGraphPhase::Warmup) {
      handle->cuda_graph_state.warmup_remaining = saved_warmup_remaining;
    }"""

    src = _replace_exact(src, old_capture, new_capture, "cuda_backend.capture")
    return src


def patch_dflash_header(src: str) -> str:
    marker = "// [muse-opt B1] dynamic draft graph & adaptive n_draft"
    if marker in src:
        return src

    old = """  // static_drafts_[n]: the program has draft_forward_{n}.
  std::array<bool, cuda_dflash_detail::kOwnerLimit + 1> static_drafts_{};"""

    new = f"""  // static_drafts_[n]: the program has draft_forward_{{n}}.
  std::array<bool, cuda_dflash_detail::kOwnerLimit + 1> static_drafts_{{}};
  {marker}
  bool enable_draft_graph_ = true;
  bool adaptive_ndraft_ = true;
  int active_proposals_ = 0;
  float accept_ema_ = 4.0f;"""

    return _replace_exact(src, old, new, "dflash_header.fields")


def patch_dflash_cpp(src: str) -> str:
    marker = "// [muse-opt B1] dynamic draft graph & adaptive n_draft"
    if marker in src:
        return src

    # Ensure <cstdlib> is included for std::getenv.
    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <cstring>\n",
            "#include <cstdlib>\n#include <cstring>\n",
            "dflash_cpp.include_cstdlib",
        )

    # Initialize fields from env in constructor body (set active_proposals_ = proposals_).
    old_ctor = """      draft_hidden_(row_bytes_),
      draft_context_(row_bytes_) {"""
    new_ctor = f"""      draft_hidden_(row_bytes_),
      draft_context_(row_bytes_),
      active_proposals_(proposals_) {{
  {marker}
  const char* dg = std::getenv("MUSE_OPT_DISABLE_DRAFT_GRAPH");
  enable_draft_graph_ = !(dg && dg[0] == '1');
  const char* an = std::getenv("MUSE_OPT_ADAPTIVE_NDRAFT");
  adaptive_ndraft_ = !(an && an[0] == '0');"""
    src = _replace_exact(src, old_ctor, new_ctor, "dflash_cpp.ctor")

    # Register df::kForward in additional_cuda_graph_methods unless disabled.
    old_reg = """  for (int n = 1; n <= df::kOwnerLimit; ++n) {
    target_config.options.additional_cuda_graph_methods.push_back(
        df::kStaticForwardPrefix + std::to_string(n));
  }"""
    new_reg = """  for (int n = 1; n <= df::kOwnerLimit; ++n) {
    target_config.options.additional_cuda_graph_methods.push_back(
        df::kStaticForwardPrefix + std::to_string(n));
  }
  const char* muse_opt_dg = std::getenv("MUSE_OPT_DISABLE_DRAFT_GRAPH");
  if (!(muse_opt_dg && muse_opt_dg[0] == '1')) {
    target_config.options.additional_cuda_graph_methods.push_back(df::kForward);
  }"""
    src = _replace_exact(src, old_reg, new_reg, "dflash_cpp.register_graph")

    # verify_params uses active_proposals_
    old_vp = """  std::vector<float> params(proposals_ + 4, 0.0f);
  params[0] = sampling.temperature;
  params[1] = static_cast<float>(sampling.top_k);
  params[2] = sampling.top_p;
  if (sampling.temperature > 0.0f) {
    for (int j = 0; j < proposals_; ++j) {"""
    new_vp = """  const int eff_proposals = active_proposals_ > 0 ? active_proposals_ : proposals_;
  std::vector<float> params(eff_proposals + 4, 0.0f);
  params[0] = sampling.temperature;
  params[1] = static_cast<float>(sampling.top_k);
  params[2] = sampling.top_p;
  if (sampling.temperature > 0.0f) {
    for (int j = 0; j < eff_proposals; ++j) {"""
    src = _replace_exact(src, old_vp, new_vp, "dflash_cpp.verify_params")

    # verify() uses active_proposals_
    old_verify = """  const int width = proposals_ + 1;
  if (!verification_hidden_.begin(step.tokens.size(), row_bytes_) ||
      candidates.size() != owners.size() * width) {"""
    new_verify = """  const int eff_proposals = active_proposals_ > 0 ? active_proposals_ : proposals_;
  const int width = eff_proposals + 1;
  if (!verification_hidden_.begin(step.tokens.size(), row_bytes_) ||
      candidates.size() != owners.size() * width) {"""
    src = _replace_exact(src, old_verify, new_verify, "dflash_cpp.verify")

    # draft() pads single-owner DFlash-2 decode steps to static shape & keeps steps = block_ - 1
    old_draft = """  const bool use_static = proposals && static_drafts_[owners.size()] &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
                            return n <= block_;
                          });
  if (use_static &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }
  const int padded = plan->context + plan->padding;
  const int kv_rows = padded + q;
  const int steps = proposals ? proposals_ : 1;"""
    new_draft = """  const bool use_static = proposals && static_drafts_[owners.size()] &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
                            return n <= block_;
                          });
  const bool use_dynamic_static_dflash2 = proposals && selector_top_k_ > 0 &&
      !use_static && enable_draft_graph_ && owners.size() == 1 &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
        return n <= block_;
      });
  if ((use_static || use_dynamic_static_dflash2) &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }
  const int padded = plan->context + plan->padding;
  const int kv_rows = padded + q;
  const int steps = proposals
      ? (use_dynamic_static_dflash2 ? block_ - 1 : proposals_)
      : 1;"""
    src = _replace_exact(src, old_draft, new_draft, "dflash_cpp.draft_pad")

    # draft() slices active_proposals_ out of picked candidates
    old_pick = """      const auto offset = selector_top_k_ ? i * steps : i * block_ + 1;
      proposals->emplace_back(
          picked.begin() + offset, picked.begin() + offset + proposals_);"""
    new_pick = """      const int eff_proposals = active_proposals_ > 0 ? active_proposals_ : proposals_;
      const auto offset = selector_top_k_ ? i * steps : i * block_ + 1;
      proposals->emplace_back(
          picked.begin() + offset, picked.begin() + offset + eff_proposals);"""
    src = _replace_exact(src, old_pick, new_pick, "dflash_cpp.draft_slice")

    # speculate() uses active_proposals_ for verify width & stats, and updates EMA after each cycle
    old_spec_w = """    const int width = proposals_ + 1;"""
    new_spec_w = """    const int eff_proposals = active_proposals_ > 0 ? active_proposals_ : proposals_;
    const int width = eff_proposals + 1;"""
    src = _replace_exact(src, old_spec_w, new_spec_w, "dflash_cpp.speculate_width")

    old_stats = """      ++stats_.cycles;
      stats_.proposed += proposals_;
      stats_.accepted += burst.accepted;
      stats_.bonuses += burst.bonus;
      stats_.rejected += !burst.bonus;"""
    new_stats = """      ++stats_.cycles;
      stats_.proposed += eff_proposals;
      stats_.accepted += burst.accepted;
      stats_.bonuses += burst.bonus;
      stats_.rejected += !burst.bonus;
      if (adaptive_ndraft_) {
        accept_ema_ = 0.8f * accept_ema_ + 0.2f * static_cast<float>(burst.accepted);
        int target_n = proposals_;
        if (accept_ema_ < 1.2f) {
          target_n = 3;   // target forward_4 (CUDA graphed)
        } else if (accept_ema_ < 3.0f) {
          target_n = 7;   // target forward_8 (CUDA graphed)
        }
        active_proposals_ = std::max(2, std::min(proposals_, target_n));
      } else {
        active_proposals_ = proposals_;
      }"""
    src = _replace_exact(src, old_stats, new_stats, "dflash_cpp.speculate_stats")
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    targets = [
        (root / "backends/cuda/runtime/cuda_backend.cpp", patch_cuda_backend),
        (root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header),
        (root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp),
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
    print(f"[patch_executorch_b1] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

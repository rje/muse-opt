#!/usr/bin/env python3
"""Deterministic, self-verifying patcher for Track B2 against
pytorch/executorch @ 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574.

Fixes the B1 crash under concurrent/mixed draft_forward shapes AND removes
harmful executor-wide 15->7->3 adaptive n_draft throttling:

  1. backends/cuda/runtime/cuda_delegate_handle.h:
     - Track `static_output_sizes` alongside `static_input_sizes` in
       `CudaGraphState` and clear it in `release()`.
  2. backends/cuda/runtime/cuda_backend.cpp:
     - Shape-gated CUDA graph replay/capture for `draft_forward` (same as B1:
       capture only on steady-state single-owner DFlash-2 shape
       {1,16}, {1,16,H}, {32}, {32}, {15}; fall back to eager `run_once` when
       replay input shapes differ; preserve `warmup_remaining` across non-eligible
       warmup calls).
     - Record `static_output_sizes` during capture and call `resize_tensor` on
       every Replay output before D2D copy, preventing stale output shapes after
       eager `owners.size() == 2` or `drain()` calls from triggering
       `whole draft cache invalidated` (HTTP 500 -> 429 cascade).
  3. examples/models/muse-glimmer/runtime/cuda_dflash_executor.{h,cpp}:
     - Register `df::kForward` in `additional_cuda_graph_methods` (unless env
       `MUSE_OPT_DISABLE_DRAFT_GRAPH=1`).
     - Pad single-owner DFlash-2 decode steps (`count <= block_`) to the static
       shape via `df::pad_to_static(*plan, 1, block_)` and keep `steps = block_-1`.
     - Remove executor-wide `active_proposals_` / `15->7->3` throttling completely.
     - Add strictly per-session binary bypass state (`State::accept_ema`,
       `State::bypass_steps`), gated by `MUSE_OPT_SESSION_BYPASS=1` (default OFF):
       when a session's `accept_ema < 0.5`, skip drafting for 8 single-owner
       decode steps (target `forward_1`) and reset EMA to 1.0.

Usage:
  python3 scripts/patch_executorch_b2.py /opt/executorch
"""

from __future__ import annotations

import pathlib
import sys


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_delegate_handle(src: str) -> str:
    marker = "// [muse-opt B2] static_output_sizes for shape-gated graph replay"
    if marker in src:
        return src

    old_field = """  std::vector<std::vector<int64_t>> static_input_sizes;"""
    new_field = f"""  std::vector<std::vector<int64_t>> static_input_sizes;
  {marker}
  std::vector<std::vector<int64_t>> static_output_sizes;"""
    src = _replace_exact(src, old_field, new_field, "cuda_delegate_handle.field")

    old_clear = """    static_input_sizes.clear();"""
    new_clear = """    static_input_sizes.clear();
    static_output_sizes.clear();"""
    src = _replace_exact(src, old_clear, new_clear, "cuda_delegate_handle.clear")
    return src


def patch_cuda_backend(src: str) -> str:
    marker = "// [muse-opt B2] shape-gated draft_forward CUDA graph"
    if marker in src:
        return src

    old_replay_inputs = """    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay) {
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

    new_replay_inputs = f"""    {marker}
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
    src = _replace_exact(src, old_replay_inputs, new_replay_inputs, "cuda_backend.replay_inputs")

    old_replay_outputs = """      // Copy outputs from static buffers into the planned GPU ET buffers (D2D)
      for (size_t i = 0; i < n_outputs; i++) {
        auto* et_output = &(args[i + n_inputs]->toTensor());
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            et_output->mutable_data_ptr(),
            handle->cuda_graph_state.static_output_ptrs[i],
            handle->cuda_graph_state.static_output_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }"""

    new_replay_outputs = """      // Copy outputs from static buffers into the planned GPU ET buffers (D2D)
      for (size_t i = 0; i < n_outputs; i++) {
        auto* et_output = &(args[i + n_inputs]->toTensor());
        if (i < handle->cuda_graph_state.static_output_sizes.size()) {
          std::vector<executorch::aten::SizesType> out_sizes(
              handle->cuda_graph_state.static_output_sizes[i].begin(),
              handle->cuda_graph_state.static_output_sizes[i].end());
          ET_CHECK_OK_OR_RETURN_ERROR(
              executorch::ET_RUNTIME_NAMESPACE::resize_tensor(
                  *et_output,
                  executorch::aten::ArrayRef<executorch::aten::SizesType>(
                      out_sizes.data(), out_sizes.size())));
        }
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            et_output->mutable_data_ptr(),
            handle->cuda_graph_state.static_output_ptrs[i],
            handle->cuda_graph_state.static_output_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }"""
    src = _replace_exact(src, old_replay_outputs, new_replay_outputs, "cuda_backend.replay_outputs")

    old_capture_gate = """    const bool is_capture_step =
        (handle->cuda_graph_state.phase == CudaGraphPhase::Warmup &&
         handle->cuda_graph_state.warmup_remaining == 0);
    bool graph_launched = false;
    Error error = run_once(
        handle, args, n_inputs, n_outputs, is_capture_step, graph_launched);"""

    new_capture_gate = """    const bool draft_capture_eligible =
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
    src = _replace_exact(src, old_capture_gate, new_capture_gate, "cuda_backend.capture_gate")

    old_capture_outputs = """      for (size_t i = 0; i < n_outputs; i++) {
        SlimTensor* out = slim_outputs[i];
        handle->cuda_graph_state.static_output_ptrs.push_back(out->data_ptr());
        handle->cuda_graph_state.static_output_nbytes.push_back(out->nbytes());
        slim_outputs[i] = nullptr;
      }"""

    new_capture_outputs = """      for (size_t i = 0; i < n_outputs; i++) {
        SlimTensor* out = slim_outputs[i];
        handle->cuda_graph_state.static_output_ptrs.push_back(out->data_ptr());
        handle->cuda_graph_state.static_output_nbytes.push_back(out->nbytes());
        handle->cuda_graph_state.static_output_sizes.emplace_back(
            out->sizes().begin(), out->sizes().end());
        slim_outputs[i] = nullptr;
      }"""
    src = _replace_exact(src, old_capture_outputs, new_capture_outputs, "cuda_backend.capture_outputs")
    return src


def patch_dflash_header(src: str) -> str:
    marker = "// [muse-opt B2] dynamic draft graph & per-session binary bypass"
    if marker in src:
        return src

    old_state = """    bool poisoned = false;
  };"""
    new_state = """    bool poisoned = false;
    // [muse-opt B2] per-session binary bypass state (default disabled)
    float accept_ema = 4.0f;
    int bypass_steps = 0;
  };"""
    src = _replace_exact(src, old_state, new_state, "dflash_header.state")

    old_fields = """  // static_drafts_[n]: the program has draft_forward_{n}.
  std::array<bool, cuda_dflash_detail::kOwnerLimit + 1> static_drafts_{};"""
    new_fields = f"""  // static_drafts_[n]: the program has draft_forward_{{n}}.
  std::array<bool, cuda_dflash_detail::kOwnerLimit + 1> static_drafts_{{}};
  {marker}
  bool enable_draft_graph_ = true;
  bool session_bypass_ = false;"""
    src = _replace_exact(src, old_fields, new_fields, "dflash_header.fields")
    return src


def patch_dflash_cpp(src: str) -> str:
    marker = "// [muse-opt B2] dynamic draft graph & per-session binary bypass"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <cstring>\n",
            "#include <cstdlib>\n#include <cstring>\n",
            "dflash_cpp.include_cstdlib",
        )

    old_ctor = """      draft_hidden_(row_bytes_),
      draft_context_(row_bytes_) {"""
    new_ctor = f"""      draft_hidden_(row_bytes_),
      draft_context_(row_bytes_) {{
  {marker}
  const char* dg = std::getenv("MUSE_OPT_DISABLE_DRAFT_GRAPH");
  enable_draft_graph_ = !(dg && dg[0] == '1');
  const char* sb = std::getenv("MUSE_OPT_SESSION_BYPASS");
  session_bypass_ = (sb && sb[0] == '1');"""
    src = _replace_exact(src, old_ctor, new_ctor, "dflash_cpp.ctor")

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

    old_spec_loop = """      const auto& input = batch.inputs[cursor];
      auto& state = sessions_.at(input.sid);"""
    new_spec_loop = """      const auto& input = batch.inputs[cursor];
      auto& state = sessions_.at(input.sid);
      if (session_bypass_ && state.bypass_steps > 0) {
        --state.bypass_steps;
        ++cursor;
        continue;
      }"""
    src = _replace_exact(src, old_spec_loop, new_spec_loop, "dflash_cpp.speculate_bypass")

    old_stats = """      ++stats_.cycles;
      stats_.proposed += proposals_;
      stats_.accepted += burst.accepted;
      stats_.bonuses += burst.bonus;
      stats_.rejected += !burst.bonus;"""
    new_stats = """      ++stats_.cycles;
      stats_.proposed += proposals_;
      stats_.accepted += burst.accepted;
      stats_.bonuses += burst.bonus;
      stats_.rejected += !burst.bonus;
      state.accept_ema =
          0.8f * state.accept_ema + 0.2f * static_cast<float>(burst.accepted);
      if (session_bypass_ && state.accept_ema < 0.5f) {
        state.bypass_steps = 8;
        state.accept_ema = 1.0f;
      }"""
    src = _replace_exact(src, old_stats, new_stats, "dflash_cpp.speculate_stats")

    old_exec = """    if (pending_decode) {
      ++stats_.pending_decode_batches;"""
    new_exec = """    if (session_bypass_ && pending_decode && batch.inputs.size() == 1 &&
        sessions_.at(batch.inputs[0].sid).bypass_steps > 0) {
      pending_decode = false;
    }
    if (pending_decode) {
      ++stats_.pending_decode_batches;"""
    src = _replace_exact(src, old_exec, new_exec, "dflash_cpp.execute_bypass")
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    targets = [
        (root / "backends/cuda/runtime/cuda_delegate_handle.h", patch_cuda_delegate_handle),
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
    print(f"[patch_executorch_b2] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

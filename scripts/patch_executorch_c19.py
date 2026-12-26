#!/usr/bin/env python3
"""workers/c19 — Fast draft/verify runtime path + SAM-63 linear chain via forward_tree_64.

Extends `scripts/patch_executorch_c18.py` (which chains off production c16; NO c17):
  1. `backends/cuda/runtime/cuda_delegate_handle.h`:
     Add lazy 2nd `CudaGraphState` slot (`alt`), automatically released and
     recaptured alongside the primary graph state on KV resize and teardown.
  2. `backends/cuda/runtime/cuda_backend.cpp`:
     Dual-shape CUDA graph dispatch using `gs` (primary vs `alt`):
       - `draft_forward`: primary `s2=[32]` (context<=16), `alt` `s2=[48]` (context 17..32).
       - `dflash_verify_argmax` / `dflash_verify_gumbel`: primary `W=16`, `alt` `W=32`.
     Primary slot only captures `s2=[32]` / `W=16`; `alt` lazily captures `s2=[48]` / `W=32`.
  3. `examples/models/muse-glimmer/runtime/cuda_dflash_executor.h` & `.cpp`:
     - `MUSE_OPT_CPU_DRAFT_SAMPLE=1`: For greedy single-owner linear steps, copy
       `first` + `scores` (~4.8 KB) to a thread-local pinned buffer and run the
       exact `dflash2_sampling.h` greedy walk on CPU (<2 us), skipping GPU
       `dflash2_sample` delegate.
     - `MUSE_OPT_DRAFT_GRAPH_32=1`: Pad `17..32` context rows to `32`
       (`pad_to_static_context`) so post-SAM-31 draft steps hit the `s2=[48]`
       `alt` CUDA graph instead of running eagerly (~5.2 ms -> ~2.8 ms).
     - `MUSE_OPT_GRAPH_VERIFIER=1`: Register `dflash_verify_argmax` and
       `dflash_verify_gumbel` in `additional_cuda_graph_methods`.
     - `MUSE_OPT_SAM_MAX_PROPOSALS=63` + `MUSE_OPT_SAM_63_MIN_MATCH` (default 12):
       Feed a 64-token linear causal chain (`anchor + 63 SAM proposals`) into
       the already-exported `forward_tree_64` CUDA graph, skipping `draft()`
       (0 ms) AND skipping `compact_tree_kv` (0 ms, contiguous `0..k-1`).
     - Fine-grained sub-phase timers under `MUSE_OPT_STEP_TIMING=1`
       (`draft_prep`, `draft_fwd`, `draft_samp`, `verify_fwd`, `verify_verdict`).

Usage:
  python3 scripts/patch_executorch_c19.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c18():
    p = pathlib.Path(__file__).with_name("patch_executorch_c18.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c18", p)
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


def patch_cuda_delegate_handle_h(src: str) -> str:
    marker = "// [muse-opt C19] lazy 2nd CudaGraphState slot (alt)"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """  std::vector<void*> graph_allocations;

  CudaGraphState() = default;""",
        f"""  std::vector<void*> graph_allocations;
  {marker}
  std::unique_ptr<CudaGraphState> alt;

  CudaGraphState() = default;""",
        "delegate_handle.c19_alt_field",
    )

    src = _replace_exact(
        src,
        """    static_input_sizes.clear();
    static_output_sizes.clear();
  }""",
        """    static_input_sizes.clear();
    static_output_sizes.clear();
    if (alt) {
      alt->release();
    }
  }""",
        "delegate_handle.c19_alt_release",
    )

    src = _replace_exact(
        src,
        """  void recapture() {
    release();
    phase = CudaGraphPhase::Warmup;
    warmup_remaining = 1;
  }""",
        """  void recapture() {
    release();
    phase = CudaGraphPhase::Warmup;
    warmup_remaining = 1;
    if (alt) {
      alt->recapture();
    }
  }""",
        "delegate_handle.c19_alt_recapture",
    )

    src = _replace_exact(
        src,
        """        graph_allocations(std::move(other.graph_allocations)) {""",
        """        graph_allocations(std::move(other.graph_allocations)),
        alt(std::move(other.alt)) {""",
        "delegate_handle.c19_alt_move_ctor",
    )

    src = _replace_exact(
        src,
        """      graph_allocations = std::move(other.graph_allocations);

      other.graph = nullptr;""",
        """      graph_allocations = std::move(other.graph_allocations);
      alt = std::move(other.alt);

      other.graph = nullptr;""",
        "delegate_handle.c19_alt_move_assign",
    )
    return src


def patch_cuda_backend_cpp(src: str) -> str:
    marker = "// [muse-opt C19] dual-shape CUDA graph dispatch (primary + alt)"
    if marker in src:
        return src

    old_block = """    // [muse-opt B2] shape-gated draft_forward CUDA graph
    const bool is_draft_forward = (handle->method_name == "draft_forward");
    auto shapes_match_captured = [&]() -> bool {
      if (handle->cuda_graph_state.static_input_sizes.size() != n_inputs) {
        return false;
      }
      for (size_t i = 0; i < n_inputs; i++) {
        const auto sizes = args[i]->toTensor().sizes();
        const auto& captured = handle->cuda_graph_state.static_input_sizes[i];
        if (sizes.size() != captured.size()) {
          return false;
        }
        for (size_t d = 0; d < sizes.size(); d++) {
          if (sizes[d] != captured[d]) {
            return false;
          }
        }
      }
      return true;
    };
    auto is_static_dflash2_draft_shape = [&]() -> bool {
      if (n_inputs != 5) {
        return false;
      }
      const auto s0 = args[0]->toTensor().sizes();
      const auto s2 = args[2]->toTensor().sizes();
      const auto s4 = args[4]->toTensor().sizes();
      return s0.size() == 2 && s0[0] == 1 && s0[1] == 16 &&
          s2.size() == 1 && s2[0] == 32 &&
          s4.size() == 1 && s4[0] == 15;
    };

    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay &&
        !shapes_match_captured()) {
      bool eager_launched = false;
      Error eager_err = run_once(
          handle, args, n_inputs, n_outputs, /*is_capture_step=*/false, eager_launched);
      ET_CHECK_OK_OR_RETURN_ERROR(eager_err);
      handle->has_run = true;
      return commit_kv_step();
    }

    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay) {
      Result<cudaStream_t> csr = getCurrentCUDAStream(handle->run_device);
      ET_CHECK_OK_OR_RETURN_ERROR(csr.error());
      cudaStream_t cs = csr.get();

      // Copy new input data (GPU-resident) into static input buffers (D2D)
      for (size_t i = 0; i < n_inputs; i++) {
        auto* et_input = &(args[i]->toTensor());
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            handle->cuda_graph_state.static_input_ptrs[i],
            et_input->const_data_ptr(),
            handle->cuda_graph_state.static_input_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }

      // Replay the captured graph
      cudaError_t gerr =
          cudaGraphLaunch(handle->cuda_graph_state.graph_exec, cs);
      ET_CHECK_OR_RETURN_ERROR(
          gerr == cudaSuccess,
          Internal,
          "cudaGraphLaunch failed: %s",
          cudaGetErrorString(gerr));
      ++handle->cuda_graph_state.metrics.replays;

      // Copy outputs from static buffers into the planned GPU ET buffers (D2D)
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
      }
      // [muse-opt C9] MUSE_OPT_ASYNC_GRAPH_EXEC
      static const bool async_graph_exec = []() {
        const char* e = std::getenv("MUSE_OPT_ASYNC_GRAPH_EXEC");
        if (e && e[0] == '1') {
          ET_LOG(Error, "[muse-opt C9] async CUDA graph replay enabled (skip trailing stream sync)");
          return true;
        }
        return false;
      }();
      if (!async_graph_exec) {
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaStreamSynchronize(cs));
      }

      return commit_kv_step();
    }

    const bool draft_capture_eligible =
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
    }
    if (error != Error::Ok && is_capture_step && !graph_launched) {
      ++handle->cuda_graph_state.metrics.capture_failures;
      // A capture records kernels without running them, so until the new graph
      // runs, the inputs and any state the program updates are untouched. A
      // program that keeps state in host memory, where host code does run
      // during a capture, never gets here: init leaves its graph off.
      ET_LOG(
          Info,
          "CUDA graph: capture failed for '%s'; running this call and later "
          "ones without a graph",
          handle->method_name.c_str());
      // The capture guard turned graphs off, so later calls run eagerly too.
      ET_DCHECK(handle->cuda_graph_state.phase == CudaGraphPhase::Disabled);
      error = run_once(
          handle,
          args,
          n_inputs,
          n_outputs,
          /*is_capture_step=*/false,
          graph_launched);
    }"""

    new_block = f"""    // [muse-opt B2] shape-gated draft_forward CUDA graph
    {marker}
    const bool is_draft_forward = (handle->method_name == "draft_forward");
    const bool is_graph_verifier =
        (handle->method_name == "dflash_verify_argmax" ||
         handle->method_name == "dflash_verify_gumbel");
    auto is_static_dflash2_draft_16 = [&]() -> bool {{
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
    auto is_static_dflash2_draft_32 = [&]() -> bool {{
      if (n_inputs != 5) {{
        return false;
      }}
      const auto s0 = args[0]->toTensor().sizes();
      const auto s2 = args[2]->toTensor().sizes();
      const auto s4 = args[4]->toTensor().sizes();
      return s0.size() == 2 && s0[0] == 1 && s0[1] == 16 &&
          s2.size() == 1 && s2[0] == 48 &&
          s4.size() == 1 && s4[0] == 15;
    }};
    auto is_static_verify_width = [&](int64_t w) -> bool {{
      if (n_inputs < 2) {{
        return false;
      }}
      const auto s0 = args[0]->toTensor().sizes();
      return s0.size() == 3 && s0[0] == 1 && s0[1] == w;
    }};
    const bool is_draft_32 = is_draft_forward && is_static_dflash2_draft_32();
    const bool is_verify_32 = is_graph_verifier && is_static_verify_width(32);
    cuda::CudaGraphState* active_gs = &handle->cuda_graph_state;
    if ((is_draft_32 || is_verify_32) &&
        handle->cuda_graph_state.phase != CudaGraphPhase::Disabled) {{
      if (!handle->cuda_graph_state.alt) {{
        handle->cuda_graph_state.alt = std::make_unique<cuda::CudaGraphState>();
      }}
      if (handle->cuda_graph_state.alt->phase == CudaGraphPhase::Disabled &&
          handle->cuda_graph_state.alt->metrics.capture_failures == 0) {{
        (void)handle->cuda_graph_state.alt->start_warmup();
      }}
      active_gs = handle->cuda_graph_state.alt.get();
    }}
    cuda::CudaGraphState& gs = *active_gs;
    auto shapes_match_captured = [&]() -> bool {{
      if (gs.static_input_sizes.size() != n_inputs) {{
        return false;
      }}
      for (size_t i = 0; i < n_inputs; i++) {{
        const auto sizes = args[i]->toTensor().sizes();
        const auto& captured = gs.static_input_sizes[i];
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
      return is_static_dflash2_draft_16() || is_static_dflash2_draft_32();
    }};

    if (gs.phase == CudaGraphPhase::Replay &&
        !shapes_match_captured()) {{
      bool eager_launched = false;
      Error eager_err = run_once(
          handle, gs, args, n_inputs, n_outputs, /*is_capture_step=*/false, eager_launched);
      ET_CHECK_OK_OR_RETURN_ERROR(eager_err);
      handle->has_run = true;
      return commit_kv_step();
    }}

    if (gs.phase == CudaGraphPhase::Replay) {{
      Result<cudaStream_t> csr = getCurrentCUDAStream(handle->run_device);
      ET_CHECK_OK_OR_RETURN_ERROR(csr.error());
      cudaStream_t cs = csr.get();

      // Copy new input data (GPU-resident) into static input buffers (D2D)
      for (size_t i = 0; i < n_inputs; i++) {{
        auto* et_input = &(args[i]->toTensor());
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            gs.static_input_ptrs[i],
            et_input->const_data_ptr(),
            gs.static_input_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }}

      // Replay the captured graph
      cudaError_t gerr =
          cudaGraphLaunch(gs.graph_exec, cs);
      ET_CHECK_OR_RETURN_ERROR(
          gerr == cudaSuccess,
          Internal,
          "cudaGraphLaunch failed: %s",
          cudaGetErrorString(gerr));
      ++gs.metrics.replays;

      // Copy outputs from static buffers into the planned GPU ET buffers (D2D)
      for (size_t i = 0; i < n_outputs; i++) {{
        auto* et_output = &(args[i + n_inputs]->toTensor());
        if (i < gs.static_output_sizes.size()) {{
          std::vector<executorch::aten::SizesType> out_sizes(
              gs.static_output_sizes[i].begin(),
              gs.static_output_sizes[i].end());
          ET_CHECK_OK_OR_RETURN_ERROR(
              executorch::ET_RUNTIME_NAMESPACE::resize_tensor(
                  *et_output,
                  executorch::aten::ArrayRef<executorch::aten::SizesType>(
                      out_sizes.data(), out_sizes.size())));
        }}
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            et_output->mutable_data_ptr(),
            gs.static_output_ptrs[i],
            gs.static_output_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }}
      // [muse-opt C9] MUSE_OPT_ASYNC_GRAPH_EXEC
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

      return commit_kv_step();
    }}

    const bool draft_capture_eligible =
        !is_draft_forward || is_static_dflash2_draft_shape();
    const bool verify_capture_eligible =
        !is_graph_verifier ||
        is_static_verify_width(16) ||
        is_static_verify_width(32);
    const bool capture_eligible = draft_capture_eligible && verify_capture_eligible;
    const bool is_capture_step =
        capture_eligible &&
        (gs.phase == CudaGraphPhase::Warmup &&
         gs.warmup_remaining == 0);
    const bool preserve_warmup =
        !capture_eligible &&
        gs.phase == CudaGraphPhase::Warmup;
    const int saved_warmup_remaining = gs.warmup_remaining;
    bool graph_launched = false;
    Error error = run_once(
        handle, gs, args, n_inputs, n_outputs, is_capture_step, graph_launched);
    if (preserve_warmup &&
        gs.phase == CudaGraphPhase::Warmup) {{
      gs.warmup_remaining = saved_warmup_remaining;
    }}
    if (error != Error::Ok && is_capture_step && !graph_launched) {{
      ++gs.metrics.capture_failures;
      // A capture records kernels without running them, so until the new graph
      // runs, the inputs and any state the program updates are untouched. A
      // program that keeps state in host memory, where host code does run
      // during a capture, never gets here: init leaves its graph off.
      ET_LOG(
          Info,
          "CUDA graph: capture failed for '%s'; running this call and later "
          "ones without a graph",
          handle->method_name.c_str());
      // The capture guard turned graphs off, so later calls run eagerly too.
      ET_DCHECK(gs.phase == CudaGraphPhase::Disabled);
      error = run_once(
          handle,
          gs,
          args,
          n_inputs,
          n_outputs,
          /*is_capture_step=*/false,
          graph_launched);
    }}"""

    src = _replace_exact(src, old_block, new_block, "cuda_backend.c19_execute_dispatch")

    # Parameterize run_once with CudaGraphState& gs
    run_once_sig_old = """  Error run_once(
      cuda::CudaDelegateHandle* handle,
      Span<EValue*> args,"""
    run_once_sig_new = """  Error run_once(
      cuda::CudaDelegateHandle* handle,
      cuda::CudaGraphState& gs,
      Span<EValue*> args,"""
    src = _replace_exact(src, run_once_sig_old, run_once_sig_new, "cuda_backend.c19_run_once_sig")

    # Inside run_once, replace handle->cuda_graph_state with gs cleanly (scoped to run_once body).
    ro_start = src.index("  Error run_once(\n      cuda::CudaDelegateHandle* handle,\n      cuda::CudaGraphState& gs,")
    ro_end = src.index("  mutable std::mutex cuda_graph_method_mutex_;", ro_start)
    ro_body = src[ro_start:ro_end]
    if "handle->cuda_graph_state" not in ro_body:
        raise RuntimeError("[cuda_backend.c19_run_once_body] expected handle->cuda_graph_state in run_once")
    ro_body = ro_body.replace("handle->cuda_graph_state", "gs")
    src = src[:ro_start] + ro_body + src[ro_end:]
    return src


def patch_dflash_header_c19(src: str) -> str:
    marker = "// [muse-opt C19] fast draft/verify runtime & SAM-63"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """bool pad_to_static(DraftPlan& plan, int owners, int block);""",
        f"""bool pad_to_static(DraftPlan& plan, int owners, int block);
{marker}
bool pad_to_static_context(DraftPlan& plan, int owners, int block, int target_context);""",
        "dflash_h.c19_pad_decl",
    )

    src = _replace_exact(
        src,
        """  std::uint64_t timing_lin_dflash_cycles_ = 0;
  std::uint64_t timing_lin_sam_cycles_ = 0;""",
        """  std::uint64_t timing_lin_dflash_cycles_ = 0;
  std::uint64_t timing_lin_sam_cycles_ = 0;
  // [muse-opt C19] draft/verify opt-in controls & SAM-63
  bool cpu_draft_sample_ = false;
  bool draft_graph_32_ = false;
  int sam_63_min_match_ = 12;
  std::uint64_t sam_63_hits_ = 0;
  double timing_draft_prep_us_ = 0.0;
  double timing_draft_fwd_us_ = 0.0;
  double timing_draft_samp_us_ = 0.0;
  double timing_verify_fwd_us_ = 0.0;
  double timing_verify_verdict_us_ = 0.0;
  std::uint64_t timing_sub_draft_n_ = 0;
  std::uint64_t timing_sub_verify_n_ = 0;""",
        "dflash_h.c19_fields",
    )
    return src


def patch_dflash_cpp_c19(src: str) -> str:
    marker = "// [muse-opt C19] fast draft/verify runtime & SAM-63"
    if marker in src:
        return src

    # 1. Add pad_to_static_context right after pad_to_static
    src = _replace_exact(
        src,
        """bool pad_to_static(DraftPlan& plan, int owners, int block) {
  const int width = owners * block;""",
        f"""{marker}
bool pad_to_static_context(DraftPlan& plan, int owners, int block, int target_context) {{
  const int width = owners * block;
  const int queries = width;
  const int context = plan.context;
  if (plan.padding || context > target_context ||
      plan.positions.size() != static_cast<std::size_t>(context + queries) ||
      plan.kv_order.size() != plan.positions.size()) {{
    return false;
  }}
  const int pad = target_context - context;
  plan.padding = pad;
  plan.positions.insert(plan.positions.begin() + context, pad, 0);
  for (auto& index : plan.kv_order) {{
    if (index >= context) {{
      index += pad;
    }}
  }}
  for (int row = context; row < target_context; ++row) {{
    plan.kv_order.push_back(row);
  }}
  return true;
}}

bool pad_to_static(DraftPlan& plan, int owners, int block) {{
  const int width = owners * block;""",
        "dflash_cpp.c19_pad_impl",
    )

    # 2. Ctor: read C19 env knobs & allow SAM_MAX_PROPOSALS up to 63
    src = _replace_exact(
        src,
        """    if (smp && smp[0] != '\\0') {
      sam_max_proposals_ = std::max(15, std::min(31, std::atoi(smp)));
    } else {
      sam_max_proposals_ = 15;
    }""",
        """    if (smp && smp[0] != '\\0') {
      sam_max_proposals_ = std::max(15, std::min(63, std::atoi(smp)));
    } else {
      sam_max_proposals_ = 15;
    }
    const char* s63m = std::getenv("MUSE_OPT_SAM_63_MIN_MATCH");
    if (s63m && s63m[0] != '\\0') {
      sam_63_min_match_ = std::max(4, std::min(64, std::atoi(s63m)));
    } else {
      sam_63_min_match_ = 12;
    }""",
        "dflash_cpp.c19_sam63_env",
    )

    src = _replace_exact(
        src,
        """  if (step_timing_) {
    ET_LOG(Error, "[muse-opt C18] per-phase step timing ENABLED");
  }""",
        """  if (step_timing_) {
    ET_LOG(Error, "[muse-opt C18] per-phase step timing ENABLED");
  }
  const char* cds = std::getenv("MUSE_OPT_CPU_DRAFT_SAMPLE");
  cpu_draft_sample_ = (cds != nullptr && cds[0] == '1');
  const char* dg32 = std::getenv("MUSE_OPT_DRAFT_GRAPH_32");
  draft_graph_32_ = (dg32 != nullptr && dg32[0] == '1');
  if (cpu_draft_sample_ || draft_graph_32_ || sam_max_proposals_ >= 63) {
    ET_LOG(
        Error,
        "[muse-opt C19] ENABLED (cpu_draft_sample=%d, draft_graph_32=%d, sam_max_proposals=%d, sam_63_min_match=%d)",
        cpu_draft_sample_ ? 1 : 0,
        draft_graph_32_ ? 1 : 0,
        sam_max_proposals_,
        sam_63_min_match_);
  }""",
        "dflash_cpp.c19_ctor_env",
    )

    # 3. Dtor: log C19 subtiming & sam_63_hits_
    src = _replace_exact(
        src,
        """        timing_lin_commit_us_ / (l_n * 1000.0));
  }""",
        """        timing_lin_commit_us_ / (l_n * 1000.0));
    const double sd_n = timing_sub_draft_n_ ? static_cast<double>(timing_sub_draft_n_) : 1.0;
    const double sv_n = timing_sub_verify_n_ ? static_cast<double>(timing_sub_verify_n_) : 1.0;
    ET_LOG(
        Error,
        "[muse-opt C19] subtiming draft_n=%llu prep=%.2fms fwd=%.2fms samp=%.2fms | verify_n=%llu fwd=%.2fms verdict=%.2fms | sam_63_hits=%llu",
        static_cast<unsigned long long>(timing_sub_draft_n_),
        timing_draft_prep_us_ / (sd_n * 1000.0),
        timing_draft_fwd_us_ / (sd_n * 1000.0),
        timing_draft_samp_us_ / (sd_n * 1000.0),
        static_cast<unsigned long long>(timing_sub_verify_n_),
        timing_verify_fwd_us_ / (sv_n * 1000.0),
        timing_verify_verdict_us_ / (sv_n * 1000.0),
        static_cast<unsigned long long>(sam_63_hits_));
  }""",
        "dflash_cpp.c19_dtor_log",
    )

    # 4. Register dflash_verify_argmax and dflash_verify_gumbel as CUDA-graphed methods when MUSE_OPT_GRAPH_VERIFIER=1
    src = _replace_exact(
        src,
        """  const char* muse_opt_dg = std::getenv("MUSE_OPT_DISABLE_DRAFT_GRAPH");
  if (!(muse_opt_dg && muse_opt_dg[0] == '1')) {
    target_config.options.additional_cuda_graph_methods.push_back(df::kForward);
  }""",
        """  const char* muse_opt_dg = std::getenv("MUSE_OPT_DISABLE_DRAFT_GRAPH");
  if (!(muse_opt_dg && muse_opt_dg[0] == '1')) {
    target_config.options.additional_cuda_graph_methods.push_back(df::kForward);
  }
  const char* muse_opt_gv = std::getenv("MUSE_OPT_GRAPH_VERIFIER");
  if (muse_opt_gv && muse_opt_gv[0] == '1') {
    target_config.options.additional_cuda_graph_methods.push_back(df::kVerifyArgmax);
    target_config.options.additional_cuda_graph_methods.push_back(df::kVerifyGumbel);
    ET_LOG(Error, "[muse-opt C19] CUDA graph enabled for dflash_verify_argmax + dflash_verify_gumbel");
  }""",
        "dflash_cpp.c19_graph_verifier_reg",
    )

    # 5. verify() sub-phase timers (target execute_raw vs verdict delegate)
    src = _replace_exact(
        src,
        """  ++stats_.target_verify_calls;
  return target_->execute_raw(step, [&](const cb::RawTargetOutput& output) {
    ++stats_.target_verify_forwards;""",
        """  ++stats_.target_verify_calls;
  const auto c19_vt0 = step_timing_ ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
  return target_->execute_raw(step, [&](const cb::RawTargetOutput& output) {
    const auto c19_vt1 = step_timing_ ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    ++stats_.target_verify_forwards;""",
        "dflash_cpp.c19_verify_t0_t1",
    )

    src = _replace_exact(
        src,
        """      begin = end;
    }
    return true;
  });""",
        """      begin = end;
    }
    if (step_timing_) {
      const auto c19_vt2 = std::chrono::steady_clock::now();
      timing_verify_fwd_us_ +=
          std::chrono::duration<double, std::micro>(c19_vt1 - c19_vt0).count();
      timing_verify_verdict_us_ +=
          std::chrono::duration<double, std::micro>(c19_vt2 - c19_vt1).count();
      ++timing_sub_verify_n_;
      if ((timing_sub_verify_n_ % 50) == 0) {
        const double svn = static_cast<double>(timing_sub_verify_n_);
        const double sdn = timing_sub_draft_n_ ? static_cast<double>(timing_sub_draft_n_) : 1.0;
        ET_LOG(
            Error,
            "[muse-opt C19] subtiming draft_n=%llu prep=%.2fms fwd=%.2fms samp=%.2fms | verify_n=%llu fwd=%.2fms verdict=%.2fms | sam_63_hits=%llu",
            static_cast<unsigned long long>(timing_sub_draft_n_),
            timing_draft_prep_us_ / (sdn * 1000.0),
            timing_draft_fwd_us_ / (sdn * 1000.0),
            timing_draft_samp_us_ / (sdn * 1000.0),
            static_cast<unsigned long long>(timing_sub_verify_n_),
            timing_verify_fwd_us_ / (svn * 1000.0),
            timing_verify_verdict_us_ / (svn * 1000.0),
            static_cast<unsigned long long>(sam_63_hits_));
      }
    }
    return true;
  });""",
        "dflash_cpp.c19_verify_t2",
    )

    # 6. draft() 32-context graph padding (s2=[48]) + sub-phase timers + CPU greedy dflash2_sample
    src = _replace_exact(
        src,
        """  const bool use_dynamic_static_dflash2 = want_draft_outputs && selector_top_k_ > 0 &&
      !use_static && enable_draft_graph_ && owners.size() == 1 &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
        return n <= block_;
      });
  if ((use_static || use_dynamic_static_dflash2) &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }""",
        """  const auto c19_dt0 = step_timing_ ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
  const bool use_dynamic_static_dflash2 = want_draft_outputs && selector_top_k_ > 0 &&
      !use_static && enable_draft_graph_ && owners.size() == 1 &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
        return n <= block_;
      });
  const bool use_dynamic_static_dflash2_32 = want_draft_outputs && selector_top_k_ > 0 &&
      !use_static && !use_dynamic_static_dflash2 && enable_draft_graph_ &&
      draft_graph_32_ && owners.size() == 1 &&
      plan->counts[0] > block_ && plan->counts[0] <= 2 * block_;
  if ((use_static || use_dynamic_static_dflash2) &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }
  if (use_dynamic_static_dflash2_32 &&
      !df::pad_to_static_context(*plan, static_cast<int>(owners.size()), block_, 2 * block_)) {
    return DraftStatus::Failed;
  }""",
        "dflash_cpp.c19_draft_pad32",
    )

    src = _replace_exact(
        src,
        """  const int steps = want_draft_outputs
      ? (use_dynamic_static_dflash2 ? block_ - 1 : proposals_)
      : 1;""",
        """  const int steps = want_draft_outputs
      ? ((use_dynamic_static_dflash2 || use_dynamic_static_dflash2_32) ? block_ - 1 : proposals_)
      : 1;""",
        "dflash_cpp.c19_draft_steps32",
    )

    src = _replace_exact(
        src,
        """  const std::string method = use_static
      ? df::kStaticForwardPrefix + std::to_string(owners.size())
      : std::string(df::kForward);
  auto result = target_->module().execute(method, inputs);""",
        """  const auto c19_dt1 = step_timing_ ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
  const std::string method = use_static
      ? df::kStaticForwardPrefix + std::to_string(owners.size())
      : std::string(df::kForward);
  auto result = target_->module().execute(method, inputs);
  const auto c19_dt2 = step_timing_ ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};""",
        "dflash_cpp.c19_draft_dt1_dt2",
    )

    src = _replace_exact(
        src,
        """    if (proposals) {
      if (first.device_type() != aten::DeviceType::CUDA ||
          scores.device_type() != aten::DeviceType::CUDA) {
        return DraftStatus::Failed;
      }""",
        """    if (proposals) {
      if (first.device_type() != aten::DeviceType::CUDA ||
          scores.device_type() != aten::DeviceType::CUDA) {
        return DraftStatus::Failed;
      }
      const bool c19_cpu_greedy =
          cpu_draft_sample_ && owners.size() == 1 &&
          (!gumbel_ || coupled_temperature(sessions_.at(owners[0])) == 0.0f);
      if (c19_cpu_greedy) {
        const std::size_t fbytes = first.nbytes();
        const std::size_t sbytes = scores.nbytes();
        const std::size_t need = fbytes + sbytes;
        thread_local std::uint8_t* tls_pin = nullptr;
        thread_local std::size_t tls_cap = 0;
        if (need > tls_cap) {
          if (tls_pin) {
            (void)cudaFreeHost(tls_pin);
            tls_pin = nullptr;
            tls_cap = 0;
          }
          if (cudaHostAlloc(&tls_pin, need, cudaHostAllocDefault) != cudaSuccess) {
            return DraftStatus::Failed;
          }
          tls_cap = need;
        }
        if (cudaMemcpyAsync(
                tls_pin, first.const_data_ptr(), fbytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(
                tls_pin + fbytes, scores.const_data_ptr(), sbytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
          return DraftStatus::Failed;
        }
        const auto* h_first = reinterpret_cast<const std::int64_t*>(tls_pin);
        const auto* h_scores = reinterpret_cast<const float*>(tls_pin + fbytes);
        const std::int64_t vocab_i64 = static_cast<std::int64_t>(target_->vocab_size());
        const int k_dim = selector_top_k_;
        picked.assign(static_cast<std::size_t>(steps), 0);
        int previous = 0;
        for (int s = 0; s < steps; ++s) {
          const std::int64_t* ids = h_first + static_cast<std::size_t>(s) * k_dim;
          const float* row = h_scores + (static_cast<std::size_t>(s) * k_dim + previous) * k_dim;
          int best_k = 0;
          float best_v = row[0];
          if (!std::isfinite(best_v) || ids[0] < 0 || ids[0] >= vocab_i64) {
            return DraftStatus::NonFiniteScore;
          }
          for (int k = 1; k < k_dim; ++k) {
            const float v = row[k];
            if (!std::isfinite(v) || ids[k] < 0 || ids[k] >= vocab_i64) {
              return DraftStatus::NonFiniteScore;
            }
            if (v > best_v) {
              best_v = v;
              best_k = k;
            }
          }
          picked[static_cast<std::size_t>(s)] = static_cast<Token>(ids[best_k]);
          previous = best_k;
        }
        proposals->clear();
        proposals->emplace_back(picked.begin(), picked.begin() + proposals_);
        if (step_timing_) {
          const auto c19_dt3 = std::chrono::steady_clock::now();
          timing_draft_prep_us_ +=
              std::chrono::duration<double, std::micro>(c19_dt1 - c19_dt0).count();
          timing_draft_fwd_us_ +=
              std::chrono::duration<double, std::micro>(c19_dt2 - c19_dt1).count();
          timing_draft_samp_us_ +=
              std::chrono::duration<double, std::micro>(c19_dt3 - c19_dt2).count();
          ++timing_sub_draft_n_;
        }
        stats_.warmed_context_tokens += c;
        return DraftStatus::Ok;
      }""",
        "dflash_cpp.c19_cpu_greedy_sample",
    )

    src = _replace_exact(
        src,
        """  stats_.warmed_context_tokens += c;
  return DraftStatus::Ok;
}

MuseGlimmerCudaDFlashExecutor::DraftStatus
MuseGlimmerCudaDFlashExecutor::speculate(""",
        """  if (step_timing_) {
    const auto c19_dt3 = std::chrono::steady_clock::now();
    timing_draft_prep_us_ +=
        std::chrono::duration<double, std::micro>(c19_dt1 - c19_dt0).count();
    timing_draft_fwd_us_ +=
        std::chrono::duration<double, std::micro>(c19_dt2 - c19_dt1).count();
    timing_draft_samp_us_ +=
        std::chrono::duration<double, std::micro>(c19_dt3 - c19_dt2).count();
    ++timing_sub_draft_n_;
  }
  stats_.warmed_context_tokens += c;
  return DraftStatus::Ok;
}

MuseGlimmerCudaDFlashExecutor::DraftStatus
MuseGlimmerCudaDFlashExecutor::speculate(""",
        "dflash_cpp.c19_draft_dt3",
    )

    # 7. SAM-63 linear causal chain via forward_tree_64 (0 ms draft, 0 ms compact_tree_kv!)
    src = _replace_exact(
        src,
        """    std::vector<std::int64_t> sam_tree_chain;
    const int c16_tree_w = target_->tree_verify_width();""",
        """    std::vector<std::int64_t> sam_tree_chain;
    std::vector<std::int64_t> sam_63_props;
    const int c16_tree_w = target_->tree_verify_width();""",
        "dflash_cpp.c19_sam63_decl",
    )

    src = _replace_exact(
        src,
        """        if (best_src != nullptr) {
          const std::size_t avail = best_src_len - static_cast<std::size_t>(best_end + 1);
          int pcount = 0;
          if (sam_in_tree_ && c16_will_use_tree &&""",
        """        if (best_src != nullptr) {
          const std::size_t avail = best_src_len - static_cast<std::size_t>(best_end + 1);
          int pcount = 0;
          if (sam_max_proposals_ >= 63 && best_len >= sam_63_min_match_ &&
              avail >= 63 && room >= 63 && c16_tree_w >= 64 &&
              st.frontier + 64 <= max_context_ && st.sampling &&
              (st.sampling->temperature == 0.0f || coupled_temperature(st) > 0.0f)) {
            sam_63_props.reserve(63);
            for (int pj = 0; pj < 63; ++pj) {
              sam_63_props.push_back(static_cast<std::int64_t>(
                  (*best_src)[static_cast<std::size_t>(best_end + 1 + pj)]));
            }
            used_lookup = true;
            ++sam_hits_;
            ++sam_63_hits_;
            if (best_name[1] == 'h') {
              ++sam_shared_hits_;
            }
            if (sam_63_hits_ <= 5 || (sam_63_hits_ % 25) == 0) {
              ET_LOG(
                  Error,
                  "[muse-opt C19] sam_63_hit #%llu (src=%s, match_len=%d, frontier=%d)",
                  static_cast<unsigned long long>(sam_63_hits_),
                  best_name,
                  best_len,
                  st.frontier);
            }
          } else if (sam_in_tree_ && c16_will_use_tree &&""",
        "dflash_cpp.c19_sam63_select",
    )

    src = _replace_exact(
        src,
        """    // [muse-opt C13] Single-owner DFlash-2 Tree Verification fast path.
    const int tree_w = target_->tree_verify_width();""",
        """    // [muse-opt C19] SAM-63 linear causal chain via forward_tree_64 (0 ms draft, 0 ms compact).
    if (!sam_63_props.empty()) {
      auto& state = sessions_.at(owners[0]);
      const int start_pos = state.frontier;
      constexpr int kChainW = 64;
      std::vector<std::int64_t> tokens(kChainW);
      std::vector<std::int64_t> rope_pos(kChainW);
      std::vector<std::int64_t> kv_pos(kChainW);
      tokens[0] = static_cast<std::int64_t>(anchors[0]);
      rope_pos[0] = start_pos;
      kv_pos[0] = start_pos;
      for (int j = 0; j < 63; ++j) {
        tokens[j + 1] = sam_63_props[j];
        rope_pos[j + 1] = start_pos + j + 1;
        kv_pos[j + 1] = start_pos + j + 1;
      }
      static const std::vector<std::uint8_t> kCausalMask64 = []() {
        std::vector<std::uint8_t> m(kChainW * kChainW, 0);
        for (int i = 0; i < kChainW; ++i) {
          for (int j = 0; j <= i; ++j) {
            m[static_cast<std::size_t>(i * kChainW + j)] = 1;
          }
        }
        return m;
      }();
      if (!verification_hidden_.begin(kChainW, row_bytes_)) {
        return DraftStatus::Failed;
      }
      const auto c19_s0 = step_timing_ ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
      const float ctemp = coupled_temperature(state);
      std::vector<Token> target_preds;
      ++stats_.target_verify_calls;
      const auto c19_stream =
          ::executorch::extension::cuda::getCallerStream().value_or(
              cudaStreamPerThread);
      const auto& c19_dma = c16_dma_hooks();
      C16ScopedTreeVerifyDma c19_tv_dma(
          c19_dma, reinterpret_cast<void*>(c19_stream));
      const bool ok_chain = target_->execute_tree_raw(
          state.target_id,
          tokens,
          rope_pos,
          kv_pos,
          kCausalMask64,
          [&](const cb::RawTargetOutput& output) {
            ++stats_.target_verify_forwards;
            if (!output.taps || output.taps->dim() != 3 ||
                output.taps->scalar_type() != aten::ScalarType::BFloat16 ||
                output.taps->size(2) != hidden_width_ ||
                !verification_hidden_.capture(
                    *output.taps, output.offset, output.length)) {
              return false;
            }
            if (verification_hidden_.on_device()) {
              stats_.hidden_rows_d2d += output.length;
              stats_.hidden_bytes_d2d += output.length * row_bytes_;
            }
            if (ctemp > 0.0f) {
              std::vector<float> temps(kChainW, ctemp);
              std::vector<std::int64_t> keys;
              keys.reserve(kChainW * 2);
              for (int j = 0; j < kChainW; ++j) {
                keys.push_back(static_cast<std::int64_t>(state.seed.value_or(0)));
                keys.push_back(start_pos + 1 + j);
              }
              auto sampled = sample_gumbel(output.logits, temps, keys);
              if (!sampled) {
                return false;
              }
              target_preds = std::move(*sampled);
            } else {
              auto arg = target_->argmax_rows(output.logits, kChainW);
              if (!arg) {
                return false;
              }
              target_preds = std::move(*arg);
            }
            return true;
          });
      const auto c19_s1 = step_timing_ ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
      if (!ok_chain || target_preds.size() != kChainW) {
        (void)verification_hidden_.fence();
        return DraftStatus::Failed;
      }
      std::vector<Token> accepted_tokens;
      accepted_tokens.reserve(kChainW);
      bool is_bonus = false;
      for (int j = 0; j < kChainW; ++j) {
        const Token pred = target_preds[static_cast<std::size_t>(j)];
        accepted_tokens.push_back(pred);
        if (j == kChainW - 1) {
          is_bonus = true;
          break;
        }
        if (static_cast<std::int64_t>(pred) != tokens[static_cast<std::size_t>(j + 1)]) {
          break;
        }
      }
      const int k_committed = static_cast<int>(accepted_tokens.size());
      if (!verification_hidden_.copy_rows(state.hidden, 0, static_cast<std::size_t>(k_committed)) ||
          !verification_hidden_.fence()) {
        return DraftStatus::Failed;
      }
      count_rows(verification_hidden_.on_device(), true, static_cast<std::size_t>(k_committed));
      if (!target_->cache_control().rewind(state.target_id, start_pos + k_committed)) {
        return DraftStatus::Failed;
      }
      state.frontier = start_pos + k_committed;
      if (prompt_lookup_) {
        const auto s_pos = static_cast<std::size_t>(start_pos);
        record_history_tokens(
            state.token_history, state.ngram_index, s_pos, &anchors[0], 1);
        record_history_tokens(
            state.token_history, state.ngram_index, s_pos + 1,
            accepted_tokens.data(), accepted_tokens.size());
        if (sam_decoding_ && sam_shared_pool_) {
          for (const Token t : accepted_tokens) {
            shared_sam_.extend(t);
          }
        }
      }
      auto& output_tokens = out.outputs[indices[0]]->tokens;
      output_tokens.insert(
          output_tokens.end(), accepted_tokens.begin(), accepted_tokens.end());
      ++stats_.cycles;
      stats_.proposed += 63;
      stats_.accepted += static_cast<std::uint64_t>(k_committed - 1);
      stats_.bonuses += is_bonus;
      stats_.rejected += !is_bonus;
      if (step_timing_) {
        const auto c19_s2 = std::chrono::steady_clock::now();
        ++timing_lin_sam_cycles_;
        timing_lin_verify_us_ +=
            std::chrono::duration<double, std::micro>(c19_s1 - c19_s0).count();
        timing_lin_commit_us_ +=
            std::chrono::duration<double, std::micro>(c19_s2 - c19_s1).count();
      }
      continue;
    }
    // [muse-opt C13] Single-owner DFlash-2 Tree Verification fast path.
    const int tree_w = target_->tree_verify_width();""",
        "dflash_cpp.c19_sam63_exec",
    )

    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c18 = _load_c18()
    modified = list(c18.apply_all(root))

    patches = [
        ("backends/cuda/runtime/cuda_delegate_handle.h", patch_cuda_delegate_handle_h),
        ("backends/cuda/runtime/cuda_backend.cpp", patch_cuda_backend_cpp),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header_c19),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp_c19),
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
    print(f"[patch_executorch_c19] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

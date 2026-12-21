"""Unit tests for scripts/patch_executorch_b2.py (anchor safety, idempotency, real ExecuTorch HEAD)."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "patch_executorch_b2.py"
ET_CACHE = Path("/mnt/data/muse-opt/build-cache/executorch")
TARGET_RELS = [
    "backends/cuda/runtime/cuda_delegate_handle.h",
    "backends/cuda/runtime/cuda_backend.cpp",
    "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h",
    "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_executorch_b2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_executorch_b2_fixture_and_idempotent(tmp_path):
    mod = _load_patcher()
    (tmp_path / "backends/cuda/runtime").mkdir(parents=True)
    (tmp_path / "examples/models/muse-glimmer/runtime").mkdir(parents=True)

    cdh = tmp_path / "backends/cuda/runtime/cuda_delegate_handle.h"
    cdh.write_text(
        """  std::vector<std::vector<int64_t>> static_input_sizes;
    static_input_sizes.clear();
""",
        encoding="utf-8",
    )

    cb = tmp_path / "backends/cuda/runtime/cuda_backend.cpp"
    cb.write_text(
        """    if (handle->cuda_graph_state.phase == CudaGraphPhase::Replay) {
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
      }
      // Copy outputs from static buffers into the planned GPU ET buffers (D2D)
      for (size_t i = 0; i < n_outputs; i++) {
        auto* et_output = &(args[i + n_inputs]->toTensor());
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            et_output->mutable_data_ptr(),
            handle->cuda_graph_state.static_output_ptrs[i],
            handle->cuda_graph_state.static_output_nbytes[i],
            cudaMemcpyDeviceToDevice,
            cs));
      }
    }
    const bool is_capture_step =
        (handle->cuda_graph_state.phase == CudaGraphPhase::Warmup &&
         handle->cuda_graph_state.warmup_remaining == 0);
    bool graph_launched = false;
    Error error = run_once(
        handle, args, n_inputs, n_outputs, is_capture_step, graph_launched);
      for (size_t i = 0; i < n_outputs; i++) {
        SlimTensor* out = slim_outputs[i];
        handle->cuda_graph_state.static_output_ptrs.push_back(out->data_ptr());
        handle->cuda_graph_state.static_output_nbytes.push_back(out->nbytes());
        slim_outputs[i] = nullptr;
      }
""",
        encoding="utf-8",
    )

    dfh = tmp_path / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h"
    dfh.write_text(
        """    bool poisoned = false;
  };
  // static_drafts_[n]: the program has draft_forward_{n}.
  std::array<bool, cuda_dflash_detail::kOwnerLimit + 1> static_drafts_{};
""",
        encoding="utf-8",
    )

    df = tmp_path / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp"
    df.write_text(
        """#include <cstring>
      draft_hidden_(row_bytes_),
      draft_context_(row_bytes_) {
  for (int n = 1; n <= df::kOwnerLimit; ++n) {
    target_config.options.additional_cuda_graph_methods.push_back(
        df::kStaticForwardPrefix + std::to_string(n));
  }
  const bool use_static = proposals && static_drafts_[owners.size()] &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
                            return n <= block_;
                          });
  if (use_static &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }
  const int padded = plan->context + plan->padding;
  const int kv_rows = padded + q;
  const int steps = proposals ? proposals_ : 1;
      const auto& input = batch.inputs[cursor];
      auto& state = sessions_.at(input.sid);
      ++stats_.cycles;
      stats_.proposed += proposals_;
      stats_.accepted += burst.accepted;
      stats_.bonuses += burst.bonus;
      stats_.rejected += !burst.bonus;
    if (pending_decode) {
      ++stats_.pending_decode_batches;
""",
        encoding="utf-8",
    )

    mod1 = mod.apply_all(tmp_path)
    assert len(mod1) == 4

    cdh_t = cdh.read_text()
    cb_t = cb.read_text()
    dfh_t = dfh.read_text()
    df_t = df.read_text()

    assert "static_output_sizes;" in cdh_t
    assert "static_output_sizes.clear();" in cdh_t
    assert "resize_tensor(" in cb_t
    assert "static_output_sizes.emplace_back(" in cb_t
    assert "shapes_match_captured" in cb_t
    assert "bypass_steps" in dfh_t
    assert "session_bypass_" in dfh_t
    assert "active_proposals_" not in dfh_t
    assert "active_proposals_" not in df_t
    assert "MUSE_OPT_SESSION_BYPASS" in df_t
    assert "use_dynamic_static_dflash2" in df_t

    # Second run must be a no-op.
    assert mod.apply_all(tmp_path) == []


def test_patch_executorch_b2_against_real_head(tmp_path):
    if not (ET_CACHE / ".git").exists():
        return
    mod = _load_patcher()
    for rel in TARGET_RELS:
        raw = subprocess.check_output(
            ["git", "-c", f"safe.directory={ET_CACHE}", "-C", str(ET_CACHE), "show", f"HEAD:{rel}"],
            text=True,
        )
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw, encoding="utf-8")

    mod1 = mod.apply_all(tmp_path)
    assert len(mod1) == 4
    assert mod.apply_all(tmp_path) == []

    dfh_t = (tmp_path / TARGET_RELS[2]).read_text()
    df_t = (tmp_path / TARGET_RELS[3]).read_text()
    assert "active_proposals_" not in dfh_t
    assert "active_proposals_" not in df_t
    assert "bypass_steps" in dfh_t
    assert "static_output_sizes" in (tmp_path / TARGET_RELS[0]).read_text()
    assert "resize_tensor" in (tmp_path / TARGET_RELS[1]).read_text()

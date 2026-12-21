"""Unit tests for scripts/patch_executorch_b1.py (idempotency & anchor safety)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "patch_executorch_b1.py"


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_executorch_b1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_executorch_b1_idempotent(tmp_path):
    mod = _load_patcher()
    (tmp_path / "backends/cuda/runtime").mkdir(parents=True)
    (tmp_path / "examples/models/muse-glimmer/runtime").mkdir(parents=True)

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
    }
    const bool is_capture_step =
        (handle->cuda_graph_state.phase == CudaGraphPhase::Warmup &&
         handle->cuda_graph_state.warmup_remaining == 0);
    bool graph_launched = false;
    Error error = run_once(
        handle, args, n_inputs, n_outputs, is_capture_step, graph_launched);
""",
        encoding="utf-8",
    )

    dfh = tmp_path / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h"
    dfh.write_text(
        """  // static_drafts_[n]: the program has draft_forward_{n}.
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
  std::vector<float> params(proposals_ + 4, 0.0f);
  params[0] = sampling.temperature;
  params[1] = static_cast<float>(sampling.top_k);
  params[2] = sampling.top_p;
  if (sampling.temperature > 0.0f) {
    for (int j = 0; j < proposals_; ++j) {
  const int width = proposals_ + 1;
  if (!verification_hidden_.begin(step.tokens.size(), row_bytes_) ||
      candidates.size() != owners.size() * width) {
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
      const auto offset = selector_top_k_ ? i * steps : i * block_ + 1;
      proposals->emplace_back(
          picked.begin() + offset, picked.begin() + offset + proposals_);
    const int width = proposals_ + 1;
      ++stats_.cycles;
      stats_.proposed += proposals_;
      stats_.accepted += burst.accepted;
      stats_.bonuses += burst.bonus;
      stats_.rejected += !burst.bonus;
""",
        encoding="utf-8",
    )

    mod1 = mod.apply_all(tmp_path)
    assert len(mod1) == 3
    assert "shapes_match_captured" in cb.read_text()
    assert "active_proposals_" in dfh.read_text()
    assert "use_dynamic_static_dflash2" in df.read_text()
    assert "accept_ema_" in df.read_text()

    # Second run must be a no-op.
    mod2 = mod.apply_all(tmp_path)
    assert mod2 == []

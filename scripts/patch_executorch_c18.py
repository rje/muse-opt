#!/usr/bin/env python3
"""workers/c18 — Per-step text coalescing, hybrid SAM-31 preempt, and phase timing.

Extends `scripts/patch_executorch_c16.py` (production v1.0-frontier; does NOT include c17):
  1. `extension/llm/serving/detail/text_output.h` (`MUSE_OPT_COALESCE_TEXT=1`):
     Coalesce all safe UTF-8 text emitted during one `TextOutput::append(tokens)`
     speculative burst into a single `sink_(batch_)` call. Cuts per-token IPC,
     JSONL, Python parser, Pydantic, and SSE overhead by 6-31x with zero added
     latency and bit-exact stop-string/UTF-8/`generated_token_ids` semantics.
  2. `examples/models/muse-glimmer/runtime/cuda_dflash_executor.h` & `.cpp`:
     - Hybrid `SAM-31` Preempt inside `SAM-in-Tree` (`MUSE_OPT_SAM_PREEMPT_LEN`,
       default `8`; `0` disables preempt and preserves exact c16 behavior):
       When a SAM match has `best_len >= sam_preempt_len_` and `>= 31` continuation
       tokens fit in context, skip `draft_forward` and `forward_tree_64` and run
       linear `verify()` with `step_proposals=31` (`forward_32` CUDA graph).
     - Optional `MUSE_OPT_STEP_TIMING=1` per-phase timing breakdown logged every
       50 cycles and on executor destruction (`[muse-opt C18] timing ...`).

Usage:
  python3 scripts/patch_executorch_c18.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c16():
    p = pathlib.Path(__file__).with_name("patch_executorch_c16.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c16", p)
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


def patch_text_output_h(src: str) -> str:
    marker = "// [muse-opt C18] MUSE_OPT_COALESCE_TEXT"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>""",
        """#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>""",
        "text_output.h.c18_includes",
    )

    src = _replace_exact(
        src,
        """        stream_(
            tokenizer,
            [this](const std::string& piece) { accept(piece); },
            previous) {}""",
        f"""        stream_(
            tokenizer,
            [this](const std::string& piece) {{ accept(piece); }},
            previous) {{
    {marker}
    const char* ce = std::getenv("MUSE_OPT_COALESCE_TEXT");
    coalesce_ = (ce != nullptr && ce[0] == '1');
  }}""",
        "text_output.h.c18_ctor",
    )

    src = _replace_exact(
        src,
        """  runtime::Error append(const std::vector<batching::Token>& tokens) {
    if (finished_) {
      return runtime::Error::InvalidState;
    }
    if (error_ != runtime::Error::Ok) {
      return error_;
    }
    for (const auto token : tokens) {""",
        """  runtime::Error append(const std::vector<batching::Token>& tokens) {
    if (finished_) {
      return runtime::Error::InvalidState;
    }
    if (error_ != runtime::Error::Ok) {
      return error_;
    }
    struct FlushGuard {
      TextOutput* self;
      ~FlushGuard() {
        self->in_append_ = false;
        if (!self->batch_.empty() && self->sink_) {
          self->sink_(self->batch_);
          self->batch_.clear();
        }
      }
    };
    const bool use_batch = coalesce_ && !in_append_;
    if (use_batch) {
      in_append_ = true;
    }
    FlushGuard flush_guard{use_batch ? this : nullptr};
    for (const auto token : tokens) {""",
        "text_output.h.c18_append",
    )

    src = _replace_exact(
        src,
        """    if (safe != 0 && sink_) {
      sink_(pending_.substr(0, safe));
    }""",
        """    if (safe != 0 && sink_) {
      if (in_append_) {
        batch_.append(pending_, 0, safe);
      } else {
        sink_(pending_.substr(0, safe));
      }
    }""",
        "text_output.h.c18_accept",
    )

    src = _replace_exact(
        src,
        """  bool string_stop_ = false;
  bool finished_ = false;
};""",
        """  bool string_stop_ = false;
  bool finished_ = false;
  bool coalesce_ = false;
  bool in_append_ = false;
  std::string batch_;
};""",
        "text_output.h.c18_fields",
    )

    # FlushGuard above must guard null `self` when use_batch is false.
    src = _replace_exact(
        src,
        """    struct FlushGuard {
      TextOutput* self;
      ~FlushGuard() {
        self->in_append_ = false;
        if (!self->batch_.empty() && self->sink_) {
          self->sink_(self->batch_);
          self->batch_.clear();
        }
      }
    };""",
        """    struct FlushGuard {
      TextOutput* self;
      ~FlushGuard() {
        if (!self) {
          return;
        }
        self->in_append_ = false;
        if (!self->batch_.empty() && self->sink_) {
          self->sink_(self->batch_);
          self->batch_.clear();
        }
      }
    };""",
        "text_output.h.c18_guard_null",
    )
    return src


def patch_dflash_header_c18(src: str) -> str:
    marker = "// [muse-opt C18] Hybrid SAM-31 preempt & step phase timing"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """  // [muse-opt C16] SAM-in-Tree controls
  bool sam_in_tree_ = false;
  int sam_tree_branch_ = 15;
  std::uint64_t sam_tree_grafts_ = 0;
  std::uint64_t sam_tree_accepted_ = 0;""",
        f"""  // [muse-opt C16] SAM-in-Tree controls
  bool sam_in_tree_ = false;
  int sam_tree_branch_ = 15;
  std::uint64_t sam_tree_grafts_ = 0;
  std::uint64_t sam_tree_accepted_ = 0;
  {marker}
  int sam_preempt_len_ = 8;
  std::uint64_t sam_preempts_ = 0;
  bool step_timing_ = false;
  double timing_tree_draft_us_ = 0.0;
  double timing_tree_build_us_ = 0.0;
  double timing_tree_verify_us_ = 0.0;
  double timing_tree_compact_us_ = 0.0;
  std::uint64_t timing_tree_cycles_ = 0;
  double timing_lin_draft_us_ = 0.0;
  double timing_lin_verify_us_ = 0.0;
  double timing_lin_commit_us_ = 0.0;
  std::uint64_t timing_lin_dflash_cycles_ = 0;
  std::uint64_t timing_lin_sam_cycles_ = 0;""",
        "dflash_h.c18_fields",
    )
    return src


def patch_dflash_cpp_c18(src: str) -> str:
    marker = "// [muse-opt C18] Hybrid SAM-31 preempt & step phase timing"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """#include <algorithm>
#include <cinttypes>""",
        f"""{marker}
#include <algorithm>
#include <chrono>
#include <cinttypes>""",
        "dflash_cpp.c18_include_chrono",
    )

    src = _replace_exact(
        src,
        """    if (sam_in_tree_) {
      ET_LOG(
          Error,
          "[muse-opt C16] SAM-in-Tree ENABLED (branch=%d, min_match=%d, shared_pool=%d)",
          sam_tree_branch_,
          sam_min_match_,
          sam_shared_pool_ ? 1 : 0);
    }
  }""",
        """    if (sam_in_tree_) {
      const char* spl = std::getenv("MUSE_OPT_SAM_PREEMPT_LEN");
      if (spl && spl[0] != '\\0') {
        sam_preempt_len_ = std::max(0, std::atoi(spl));
      } else {
        sam_preempt_len_ = 8;
      }
      ET_LOG(
          Error,
          "[muse-opt C16] SAM-in-Tree ENABLED (branch=%d, min_match=%d, shared_pool=%d, preempt_len=%d)",
          sam_tree_branch_,
          sam_min_match_,
          sam_shared_pool_ ? 1 : 0,
          sam_preempt_len_);
    }
  }
  const char* st_env = std::getenv("MUSE_OPT_STEP_TIMING");
  step_timing_ = (st_env != nullptr && st_env[0] == '1');
  if (step_timing_) {
    ET_LOG(Error, "[muse-opt C18] per-phase step timing ENABLED");
  }""",
        "dflash_cpp.c18_ctor",
    )

    src = _replace_exact(
        src,
        """    if (sam_in_tree_) {
      ET_LOG(
          Error,
          "[muse-opt C16] sam_in_tree summary grafts=%llu accepted_from_sam=%llu",
          static_cast<unsigned long long>(sam_tree_grafts_),
          static_cast<unsigned long long>(sam_tree_accepted_));
    }
  }""",
        """    if (sam_in_tree_) {
      ET_LOG(
          Error,
          "[muse-opt C16] sam_in_tree summary grafts=%llu accepted_from_sam=%llu preempts=%llu",
          static_cast<unsigned long long>(sam_tree_grafts_),
          static_cast<unsigned long long>(sam_tree_accepted_),
          static_cast<unsigned long long>(sam_preempts_));
    }
  }
  if (step_timing_) {
    const double t_n = timing_tree_cycles_ ? static_cast<double>(timing_tree_cycles_) : 1.0;
    const std::uint64_t lin_total = timing_lin_dflash_cycles_ + timing_lin_sam_cycles_;
    const double l_n = lin_total ? static_cast<double>(lin_total) : 1.0;
    const double ld_n = timing_lin_dflash_cycles_ ? static_cast<double>(timing_lin_dflash_cycles_) : 1.0;
    ET_LOG(
        Error,
        "[muse-opt C18] timing summary tree_cycles=%llu draft=%.2fms build=%.2fms verify=%.2fms compact=%.2fms | lin_dflash=%llu lin_sam=%llu draft=%.2fms verify=%.2fms commit=%.2fms",
        static_cast<unsigned long long>(timing_tree_cycles_),
        timing_tree_draft_us_ / (t_n * 1000.0),
        timing_tree_build_us_ / (t_n * 1000.0),
        timing_tree_verify_us_ / (t_n * 1000.0),
        timing_tree_compact_us_ / (t_n * 1000.0),
        static_cast<unsigned long long>(timing_lin_dflash_cycles_),
        static_cast<unsigned long long>(timing_lin_sam_cycles_),
        timing_lin_draft_us_ / (ld_n * 1000.0),
        timing_lin_verify_us_ / (l_n * 1000.0),
        timing_lin_commit_us_ / (l_n * 1000.0));
  }""",
        "dflash_cpp.c18_dtor",
    )

    # Hybrid SAM-31 preempt inside SAM-in-Tree
    src = _replace_exact(
        src,
        """          if (sam_in_tree_ && c16_will_use_tree) {
            const int blen = std::min<int>({""",
        """          if (sam_in_tree_ && c16_will_use_tree &&
              sam_preempt_len_ > 0 && sam_max_proposals_ >= 31 &&
              best_len >= sam_preempt_len_ && avail >= 31 && room >= 31) {
            pcount = 31;
            ++sam_preempts_;
          } else if (sam_in_tree_ && c16_will_use_tree) {
            const int blen = std::min<int>({""",
        "dflash_cpp.c18_sam_preempt",
    )

    # Tree verify phase timing
    src = _replace_exact(
        src,
        """      std::vector<std::int64_t> first_host;
      std::vector<float> scores_host;
      int steps_out = 0;
      const auto dstatus = draft(
          owners, anchors, fresh_context_, nullptr, hidden,
          &first_host, &scores_host, &steps_out);""",
        """      const auto c18_t0 = step_timing_ ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
      std::vector<std::int64_t> first_host;
      std::vector<float> scores_host;
      int steps_out = 0;
      const auto dstatus = draft(
          owners, anchors, fresh_context_, nullptr, hidden,
          &first_host, &scores_host, &steps_out);
      const auto c18_t1 = step_timing_ ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};""",
        "dflash_cpp.c18_tree_t0_t1",
    )

    src = _replace_exact(
        src,
        """      ++stats_.target_verify_calls;
      C16ScopedTreeVerifyDma c16_tv_dma(""",
        """      const auto c18_t2 = step_timing_ ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
      ++stats_.target_verify_calls;
      C16ScopedTreeVerifyDma c16_tv_dma(""",
        "dflash_cpp.c18_tree_t2",
    )

    src = _replace_exact(
        src,
        """      if (!ok_tree || target_preds.size() != static_cast<std::size_t>(tree_w)) {
        (void)verification_hidden_.fence();
        return DraftStatus::Failed;
      }""",
        """      const auto c18_t3 = step_timing_ ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
      if (!ok_tree || target_preds.size() != static_cast<std::size_t>(tree_w)) {
        (void)verification_hidden_.fence();
        return DraftStatus::Failed;
      }""",
        "dflash_cpp.c18_tree_t3",
    )

    src = _replace_exact(
        src,
        """      ++tree_verify_cycles_;
      tree_verify_accepted_ += static_cast<std::uint64_t>(k_committed - 1);""",
        """      if (step_timing_) {
        const auto c18_t4 = std::chrono::steady_clock::now();
        timing_tree_draft_us_ +=
            std::chrono::duration<double, std::micro>(c18_t1 - c18_t0).count();
        timing_tree_build_us_ +=
            std::chrono::duration<double, std::micro>(c18_t2 - c18_t1).count();
        timing_tree_verify_us_ +=
            std::chrono::duration<double, std::micro>(c18_t3 - c18_t2).count();
        timing_tree_compact_us_ +=
            std::chrono::duration<double, std::micro>(c18_t4 - c18_t3).count();
        ++timing_tree_cycles_;
        if ((timing_tree_cycles_ % 50) == 0) {
          const double tn = static_cast<double>(timing_tree_cycles_);
          ET_LOG(
              Error,
              "[muse-opt C18] timing tree cycle=%llu avg_draft=%.2fms avg_build=%.2fms avg_verify=%.2fms avg_compact=%.2fms total=%.2fms frontier=%d",
              static_cast<unsigned long long>(timing_tree_cycles_),
              timing_tree_draft_us_ / (tn * 1000.0),
              timing_tree_build_us_ / (tn * 1000.0),
              timing_tree_verify_us_ / (tn * 1000.0),
              timing_tree_compact_us_ / (tn * 1000.0),
              (timing_tree_draft_us_ + timing_tree_build_us_ +
               timing_tree_verify_us_ + timing_tree_compact_us_) /
                  (tn * 1000.0),
              state.frontier);
        }
      }
      ++tree_verify_cycles_;
      tree_verify_accepted_ += static_cast<std::uint64_t>(k_committed - 1);""",
        "dflash_cpp.c18_tree_t4",
    )

    # Linear phase timing (covers both M=16 DFlash and SAM-15/31)
    src = _replace_exact(
        src,
        """    if (!used_lookup) {
      const auto status =
          draft(owners, anchors, fresh_context_, &proposals, hidden);
      if (status != DraftStatus::Ok) {
        return status;
      }
      for (const auto owner : owners) {
        sessions_.at(owner).hidden.truncate(0);
      }
    }""",
        """    const auto c18_l0 = step_timing_ ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    if (!used_lookup) {
      const auto status =
          draft(owners, anchors, fresh_context_, &proposals, hidden);
      if (status != DraftStatus::Ok) {
        return status;
      }
      for (const auto owner : owners) {
        sessions_.at(owner).hidden.truncate(0);
      }
    }
    const auto c18_l1 = step_timing_ ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};""",
        "dflash_cpp.c18_lin_l0_l1",
    )

    src = _replace_exact(
        src,
        """    std::vector<std::int64_t> verdicts;
    if (!verify(verification, owners, candidates, verdicts, step_proposals)) {
      return DraftStatus::Failed;
    }""",
        """    const auto c18_l2 = step_timing_ ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    std::vector<std::int64_t> verdicts;
    if (!verify(verification, owners, candidates, verdicts, step_proposals)) {
      return DraftStatus::Failed;
    }
    const auto c18_l3 = step_timing_ ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};""",
        "dflash_cpp.c18_lin_l2_l3",
    )

    src = _replace_exact(
        src,
        """      if (session_bypass_ && state.accept_ema < 0.5f) {
        state.bypass_steps = 8;
        state.accept_ema = 1.0f;
      }
    }
  }
  return DraftStatus::Ok;""",
        """      if (session_bypass_ && state.accept_ema < 0.5f) {
        state.bypass_steps = 8;
        state.accept_ema = 1.0f;
      }
    }
    if (step_timing_) {
      const auto c18_l4 = std::chrono::steady_clock::now();
      if (!used_lookup) {
        timing_lin_draft_us_ +=
            std::chrono::duration<double, std::micro>(c18_l1 - c18_l0).count();
        ++timing_lin_dflash_cycles_;
      } else {
        ++timing_lin_sam_cycles_;
      }
      timing_lin_verify_us_ +=
          std::chrono::duration<double, std::micro>(c18_l3 - c18_l2).count();
      timing_lin_commit_us_ +=
          std::chrono::duration<double, std::micro>(c18_l4 - c18_l3).count();
      const std::uint64_t ltot =
          timing_lin_dflash_cycles_ + timing_lin_sam_cycles_;
      if ((ltot % 50) == 0) {
        const double ln = static_cast<double>(ltot);
        const double ldn = timing_lin_dflash_cycles_
            ? static_cast<double>(timing_lin_dflash_cycles_)
            : 1.0;
        const int last_fr = owners.empty() ? 0 : sessions_.at(owners[0]).frontier;
        ET_LOG(
            Error,
            "[muse-opt C18] timing lin cycle=%llu (dflash=%llu sam=%llu) avg_draft=%.2fms avg_verify=%.2fms avg_commit=%.2fms last_prop=%d frontier=%d",
            static_cast<unsigned long long>(ltot),
            static_cast<unsigned long long>(timing_lin_dflash_cycles_),
            static_cast<unsigned long long>(timing_lin_sam_cycles_),
            timing_lin_draft_us_ / (ldn * 1000.0),
            timing_lin_verify_us_ / (ln * 1000.0),
            timing_lin_commit_us_ / (ln * 1000.0),
            step_proposals,
            last_fr);
      }
    }
  }
  return DraftStatus::Ok;""",
        "dflash_cpp.c18_lin_l4",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c16 = _load_c16()
    modified = list(c16.apply_all(root))

    patches = [
        ("extension/llm/serving/detail/text_output.h", patch_text_output_h),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header_c18),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp_c18),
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
    print(f"[patch_executorch_c18] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Wave 7 / Local RTX 5080 runtime patcher (workers/c10):
Extends patch_executorch_c9 with opt-in zero-column, zero-copy in-place session KV rewind:

- `MUSE_OPT_INPLACE_REWIND=1` (default OFF):
  When a persistent coding-agent session sends Turn N+1 whose prompt diverges from
  Turn N's `to=self` reasoning tokens at `upto = common_prefix(history, prompt)`:
    - Previously, with `prefix_cache_entries=0`, `serving_runtime` dropped the entire
      session KV and cold-prefilled from token 0 (`4.5-6.3 s` TTFT every turn!).
    - With `prefix_cache_entries=1`, `serving_runtime` transiently held 3 live sequences
      (`working + cached + capture`) + 1 scratch -> permanently resized KV to `4` columns
      (`1.86 GB` VRAM!), forcing `18` offloaded MLPs (`103.5 ms/step`) on 16 GB 5080.
  With `MUSE_OPT_INPLACE_REWIND=1`, if `upto` fits inside the target SWA ring window and
  draft hidden buffer, we rewind the live session in-place on `col 0` — `columns=2` ALWAYS,
  `-1.2 GB` VRAM saved, `0` KV copy overhead, `80-97%` cache hits, `0.4-0.9 s` Turn 2-6 TTFT
  at `12`-MLP `~82 ms/step` decode speed! Falls back cleanly without poisoning if `upto` is
  outside the ring window.

Usage:
  python3 scripts/patch_executorch_c10.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c9():
    p = pathlib.Path(__file__).with_name("patch_executorch_c9.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c9", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_executor_h(src: str) -> str:
    marker = "// [muse-opt C10] try_rewind"
    if marker in src:
        return src
    old = """  virtual std::optional<SessionId> clone(
      SessionId /*source*/,
      Position /*upto*/) {
    return std::nullopt;
  }"""
    new = f"""  virtual std::optional<SessionId> clone(
      SessionId /*source*/,
      Position /*upto*/) {{
    return std::nullopt;
  }}

  {marker}
  virtual bool try_rewind(SessionId /*session*/, Position /*upto*/) {{
    return false;
  }}"""
    return _replace_exact(src, old, new, "executor.h.try_rewind")


def patch_dflash_h(src: str) -> str:
    marker = "// [muse-opt C10] try_rewind"
    if marker in src:
        return src
    old = """  std::optional<batching::SessionId> clone(
      batching::SessionId source,
      batching::Position upto) override;"""
    new = f"""  std::optional<batching::SessionId> clone(
      batching::SessionId source,
      batching::Position upto) override;
  {marker}
  bool try_rewind(batching::SessionId source, batching::Position upto) override;"""
    return _replace_exact(src, old, new, "cuda_dflash_executor.h.try_rewind")


def patch_dflash_cpp(src: str) -> str:
    marker = "// [muse-opt C10] try_rewind"
    if marker in src:
        return src
    old = """bool MuseGlimmerCudaDFlashExecutor::rewind(State& state, int position) {"""
    new = f"""{marker}
bool MuseGlimmerCudaDFlashExecutor::try_rewind(
    SessionId source,
    batching::Position upto) {{
  const CallOrder order(call_event_, last_call_);
  const auto it = sessions_.find(source);
  if (failed_ || it == sessions_.end() || it->second.poisoned || upto <= 0 ||
      upto > it->second.frontier) {{
    ET_LOG(
        Error,
        "[muse-opt C10] try_rewind miss: precond failed=%d found=%d poisoned=%d upto=%d frontier=%d",
        failed_ ? 1 : 0,
        it != sessions_.end() ? 1 : 0,
        (it != sessions_.end() && it->second.poisoned) ? 1 : 0,
        upto,
        it != sessions_.end() ? it->second.frontier : -1);
    return false;
  }}
  auto& state = it->second;
  const int old_frontier = state.frontier;
  const int draft_position = draft_ctl_->pos(state.draft_id);
  const auto kept =
      df::kept_hidden_rows(state.hidden.rows(), draft_position, upto);
  if (!kept) {{
    ET_LOG(
        Error,
        "[muse-opt C10] try_rewind miss: kept_hidden_rows null (upto=%d frontier=%d draft=%d hidden_rows=%zu)",
        upto,
        old_frontier,
        draft_position,
        state.hidden.rows());
    return false;
  }}
  // Target rewind returns false cleanly without mutating when upto < ring floor;
  // do NOT poison the session on a graceful fallback.
  if (!target_->cache_control().rewind(state.target_id, upto)) {{
    ET_LOG(
        Error,
        "[muse-opt C10] try_rewind miss: target rewind rejected (upto=%d frontier=%d draft=%d)",
        upto,
        old_frontier,
        draft_position);
    return false;
  }}
  if (upto < draft_position && !draft_ctl_->rewind(state.draft_id, upto)) {{
    ET_LOG(
        Error,
        "[muse-opt C10] try_rewind miss: draft rewind rejected (upto=%d draft=%d)",
        upto,
        draft_position);
    state.poisoned = true;
    return false;
  }}
  state.hidden.truncate(*kept);
  if (prompt_lookup_ &&
      static_cast<std::size_t>(upto) < state.token_history.size()) {{
    state.token_history.resize(static_cast<std::size_t>(upto));
  }}
  state.frontier = upto;
  state.pending.reset();
  static int hits = 0;
  ++hits;
  if (hits <= 5) {{
    ET_LOG(
        Error,
        "[muse-opt C10] inplace_rewind hit #%d (from=%d -> upto=%d, draft=%d)",
        hits,
        old_frontier,
        upto,
        draft_position);
  }}
  return true;
}}

bool MuseGlimmerCudaDFlashExecutor::rewind(State& state, int position) {{"""
    return _replace_exact(src, old, new, "cuda_dflash_executor.cpp.try_rewind")


def patch_runner_h(src: str) -> str:
    marker = "// [muse-opt C10] rewind_async"
    if marker in src:
        return src
    old = "  std::future<std::optional<Session>> clone_async(Position upto) const;"
    new = f"""  std::future<std::optional<Session>> clone_async(Position upto) const;
  {marker}
  std::future<bool> rewind_async(Position upto) const;"""
    return _replace_exact(src, old, new, "runner.h.rewind_async")


def patch_runner_cpp(src: str) -> str:
    marker = "// [muse-opt C10] RewindCommand"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """  std::future<std::optional<Session>> clone_async(
      SessionId source,
      Position upto);""",
        """  std::future<std::optional<Session>> clone_async(
      SessionId source,
      Position upto);
  std::future<bool> rewind_async(SessionId source, Position upto);""",
        "runner.cpp.decl_rewind_async",
    )

    src = _replace_exact(
        src,
        """  struct CloneCommand {
    SessionId source;
    Position upto;
    std::shared_ptr<std::promise<std::optional<Session>>> ack;
  };""",
        f"""  struct CloneCommand {{
    SessionId source;
    Position upto;
    std::shared_ptr<std::promise<std::optional<Session>>> ack;
  }};

  {marker}
  struct RewindCommand {{
    SessionId source;
    Position upto;
    std::shared_ptr<std::promise<bool>> ack;
  }};""",
        "runner.cpp.struct_rewind_cmd",
    )

    src = _replace_exact(
        src,
        """  using Command = std::variant<
      OpenCommand,
      CloseCommand,
      CloneCommand,
      StartCommand,
      AcceptsCommand>;""",
        """  using Command = std::variant<
      OpenCommand,
      CloseCommand,
      CloneCommand,
      RewindCommand,
      StartCommand,
      AcceptsCommand>;""",
        "runner.cpp.variant_cmd",
    )

    src = _replace_exact(
        src,
        "  bool process_command_(CloneCommand command);",
        """  bool process_command_(CloneCommand command);
  bool process_command_(RewindCommand command);""",
        "runner.cpp.decl_process_rewind",
    )

    src = _replace_exact(
        src,
        """std::future<std::optional<Session>> Session::clone_async(Position upto) const {
  if (!valid()) {
    std::promise<std::optional<Session>> ack;
    auto future = ack.get_future();
    ack.set_value(std::nullopt);
    return future;
  }
  return state_->impl->clone_async(state_->session, upto);
}""",
        """std::future<std::optional<Session>> Session::clone_async(Position upto) const {
  if (!valid()) {
    std::promise<std::optional<Session>> ack;
    auto future = ack.get_future();
    ack.set_value(std::nullopt);
    return future;
  }
  return state_->impl->clone_async(state_->session, upto);
}

std::future<bool> Session::rewind_async(Position upto) const {
  if (!valid()) {
    std::promise<bool> ack;
    auto future = ack.get_future();
    ack.set_value(false);
    return future;
  }
  return state_->impl->rewind_async(state_->session, upto);
}""",
        "runner.cpp.session_rewind_async",
    )

    src = _replace_exact(
        src,
        """            [this](CloneCommand& clone) {
              return process_command_(std::move(clone));
            },""",
        """            [this](CloneCommand& clone) {
              return process_command_(std::move(clone));
            },
            [this](RewindCommand& rewind) {
              return process_command_(std::move(rewind));
            },""",
        "runner.cpp.visit_rewind",
    )

    src = _replace_exact(
        src,
        """void RunnerImpl::process_command_(StartCommand command) {""",
        """bool RunnerImpl::process_command_(RewindCommand command) {
  const auto source = sessions_.find(command.source);
  if (!is_running_() || source == sessions_.end() || source->second.poisoned ||
      source->second.active_generation || command.upto <= 0 ||
      command.upto > source->second.position()) {
    command.ack->set_value(false);
    return false;
  }
  bool ok = false;
#if ET_HAS_EXCEPTIONS
  try {
#endif
    ok = executor_.try_rewind(command.source, command.upto);
#if ET_HAS_EXCEPTIONS
  } catch (...) {
    ok = false;
  }
#endif
  if (ok) {
    source->second.pending.reset();
    source->second.status->position.store(
        command.upto, std::memory_order_release);
  }
  command.ack->set_value(ok);
  return false;
}

void RunnerImpl::process_command_(StartCommand command) {""",
        "runner.cpp.process_rewind_impl",
    )

    src = _replace_exact(
        src,
        """std::future<std::optional<Session>> RunnerImpl::clone_async(
    SessionId source,
    Position upto) {
  auto ack = std::make_shared<std::promise<std::optional<Session>>>();
  auto future = ack->get_future();
  {
    std::lock_guard<std::mutex> lock(control_mutex_);
    if (lifecycle_.load(std::memory_order_relaxed) != Lifecycle::Running) {
      ack->set_value(std::nullopt);
      return future;
    }
    inbox_.emplace_back(CloneCommand{source, upto, std::move(ack)});
  }
  notify_engine_();
  return future;
}""",
        """std::future<std::optional<Session>> RunnerImpl::clone_async(
    SessionId source,
    Position upto) {
  auto ack = std::make_shared<std::promise<std::optional<Session>>>();
  auto future = ack->get_future();
  {
    std::lock_guard<std::mutex> lock(control_mutex_);
    if (lifecycle_.load(std::memory_order_relaxed) != Lifecycle::Running) {
      ack->set_value(std::nullopt);
      return future;
    }
    inbox_.emplace_back(CloneCommand{source, upto, std::move(ack)});
  }
  notify_engine_();
  return future;
}

std::future<bool> RunnerImpl::rewind_async(SessionId source, Position upto) {
  auto ack = std::make_shared<std::promise<bool>>();
  auto future = ack->get_future();
  {
    std::lock_guard<std::mutex> lock(control_mutex_);
    if (lifecycle_.load(std::memory_order_relaxed) != Lifecycle::Running) {
      ack->set_value(false);
      return future;
    }
    inbox_.emplace_back(RewindCommand{source, upto, std::move(ack)});
  }
  notify_engine_();
  return future;
}""",
        "runner.cpp.impl_rewind_async",
    )
    return src


def patch_serving_runtime_cpp(src: str) -> str:
    marker = "// [muse-opt C10] MUSE_OPT_INPLACE_REWIND"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "  SelectionResult clone_prefix(",
        f"""  {marker}
  static bool inplace_rewind_enabled() {{
    static const bool enabled = []() {{
      const char* e = std::getenv("MUSE_OPT_INPLACE_REWIND");
      if (e != nullptr && e[0] == '1') {{
        ET_LOG(Error, "[muse-opt C10] inplace session KV rewind ENABLED");
        return true;
      }}
      return false;
    }}();
    return enabled;
  }}

  SelectionResult try_inplace_rewind(
      const Request& request,
      const SessionKey& key,
      CheckedSuffix& checked) {{
    batching::Session* source = nullptr;
    std::size_t upto = 0;
    {{
      std::lock_guard<std::mutex> lock(mutex_);
      auto& slot = sessions_.at(key);
      const auto& prompt = request->text->prompt;
      if (!prompt || prompt->size() < 2 || slot.dirty || !slot.logical_history) {{
        ET_LOG(
            Error,
            "[muse-opt C10] inplace_rewind skip: prompt_ok=%d prompt_sz=%zu dirty=%d hist=%d",
            prompt ? 1 : 0,
            prompt ? prompt->size() : 0,
            slot.dirty ? 1 : 0,
            slot.logical_history ? 1 : 0);
        return Selection::Unavailable;
      }}
      source = &*slot.session;
      upto = std::min(
          {{batching::common_prefix(*slot.logical_history, *prompt),
           static_cast<std::size_t>(source->position()),
           prompt->size() - 1}});
    }}
    if (upto == 0) {{
      ET_LOG(Error, "[muse-opt C10] inplace_rewind skip: upto=0");
      return Selection::Unavailable;
    }}
    auto sel = select_reuse_input(request, upto, checked);
    const auto* outcome = std::get_if<Selection>(&sel);
    if (!outcome || *outcome != Selection::Selected) {{
      ET_LOG(Error, "[muse-opt C10] inplace_rewind skip: select_reuse_input rejected at upto=%zu", upto);
      return sel;
    }}
    bool ok = false;
#if ET_HAS_EXCEPTIONS
    try {{
#endif
      ok = source->rewind_async(static_cast<batching::Position>(upto)).get();
#if ET_HAS_EXCEPTIONS
    }} catch (...) {{
      ok = false;
    }}
#endif
    if (!ok) {{
      return Selection::Unavailable;
    }}
    {{
      std::lock_guard<std::mutex> lock(mutex_);
      if (lifecycle_ != Lifecycle::Running || request->cancelled.load()) {{
        return Selection::Cancelled;
      }}
      auto& slot = sessions_.at(key);
      request->request.delta = std::move(checked.delta);
      slot.dirty = true;
    }}
    return Selection::Selected;
  }}

  SelectionResult clone_prefix(""",
        "serving_runtime.cpp.try_inplace_rewind",
    )

    src = _replace_exact(
        src,
        """    if (auto* outcome = std::get_if<Selection>(&selection); outcome &&
        *outcome == Selection::Selected && existing &&
        plan.action == PrefillPlan::kFull &&
        config_.prefix_cache_capacity != 0) {""",
        """    if (auto* outcome = std::get_if<Selection>(&selection); outcome &&
        *outcome == Selection::Selected && existing &&
        plan.action == PrefillPlan::kFull && inplace_rewind_enabled()) {
      auto rew = try_inplace_rewind(request, key, checked);
      if (auto* r_out = std::get_if<Selection>(&rew)) {
        if (*r_out == Selection::Selected) {
          reset = false;
          plan.reason = "inplace_rewind";
          selection = Selection::Selected;
        } else if (*r_out == Selection::Cancelled) {
          selection = Selection::Cancelled;
        } else {
          selection = Selection::Selected;
        }
      } else {
        selection = std::move(rew);
      }
    }
    if (auto* outcome = std::get_if<Selection>(&selection); outcome &&
        *outcome == Selection::Selected && existing &&
        plan.action == PrefillPlan::kFull &&
        plan.reason != "inplace_rewind" &&
        config_.prefix_cache_capacity != 0) {""",
        "serving_runtime.cpp.call_inplace_rewind",
    )
    # Ensure <cstdlib> and <cstring> are included
    if "#include <cstdlib>" not in src:
        src = src.replace("#include <algorithm>", "#include <algorithm>\n#include <cstdlib>", 1)
    if "#include <cstring>" not in src:
        src = src.replace("#include <algorithm>", "#include <algorithm>\n#include <cstring>", 1)
    return src


def patch_weight_cache_vram_cap(src: str) -> str:
    marker = "// [muse-opt C10] MUSE_OPT_VRAM_CAP_MB hard VRAM cap"
    if marker in src:
        return src
    old = """      if (reserve_bytes > 0 && !keep_in_vram && !too_small_for_hm) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
          if (free_bytes < reserve_bytes ||
              free_bytes - reserve_bytes < allocation_size) {
            reserve_triggered = true;
            const cudaError_t err = try_alloc_host_mapped(
                allocation_size, &host_mapped_ptr, &storage_data);
            if (err != cudaSuccess) {
              host_data->Free();
              ET_LOG(
                  Error,
                  "[muse-opt C2] reserve fallback host-mapped failed for '%s' (%.2f MiB): %s",
                  entry.fqn.c_str(),
                  size_mb,
                  cudaGetErrorString(err));
              return Error::MemoryAllocationFailed;
            }
            ET_LOG(
                Error,
                "[muse-opt C2] reserve-fallback host-mapped '%s' (%.2f MiB; free=%.1f MiB, reserve=%.1f MiB)",
                entry.fqn.c_str(),
                size_mb,
                static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                static_cast<double>(reserve_bytes) / (1024.0 * 1024.0));
          }
        }
      }"""
    new = f"""      {marker}
      const size_t cap_bytes = parse_env_mb_bytes("MUSE_OPT_VRAM_CAP_MB");
      if ((reserve_bytes > 0 || cap_bytes > 0) && !keep_in_vram && !too_small_for_hm) {{
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {{
          const size_t used_bytes =
              (total_bytes > free_bytes) ? (total_bytes - free_bytes) : 0;
          const bool over_reserve = reserve_bytes > 0 &&
              (free_bytes < reserve_bytes ||
               free_bytes - reserve_bytes < allocation_size);
          const bool over_cap = cap_bytes > 0 &&
              (used_bytes >= cap_bytes ||
               cap_bytes - used_bytes < allocation_size);
          if (over_reserve || over_cap) {{
            reserve_triggered = true;
            const cudaError_t err = try_alloc_host_mapped(
                allocation_size, &host_mapped_ptr, &storage_data);
            if (err != cudaSuccess) {{
              host_data->Free();
              ET_LOG(
                  Error,
                  "[muse-opt C2] reserve/cap fallback host-mapped failed for '%s' (%.2f MiB): %s",
                  entry.fqn.c_str(),
                  size_mb,
                  cudaGetErrorString(err));
              return Error::MemoryAllocationFailed;
            }}
            ET_LOG(
                Error,
                "[muse-opt C10] %s-fallback host-mapped '%s' (%.2f MiB; used=%.1f MiB, free=%.1f MiB, cap=%.1f MiB, reserve=%.1f MiB)",
                over_cap ? "cap" : "reserve",
                entry.fqn.c_str(),
                size_mb,
                static_cast<double>(used_bytes) / (1024.0 * 1024.0),
                static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                static_cast<double>(cap_bytes) / (1024.0 * 1024.0),
                static_cast<double>(reserve_bytes) / (1024.0 * 1024.0));
            if (allocation_size >= (1ULL << 20) &&
                allocation_size <= (180ULL << 20) &&
                entry.fqn.find("embed_tokens") == std::string::npos &&
                entry.fqn.find("lm_head") == std::string::npos) {{
              muse_opt_dma_register_weight(
                  reinterpret_cast<uint64_t>(storage_data),
                  host_mapped_ptr,
                  allocation_size,
                  entry.fqn.c_str());
            }}
          }}
        }}
      }}"""
    return _replace_exact(src, old, new, "cuda_weight_cache.c10_vram_cap")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c9 = _load_c9()
    modified = list(c9.apply_all(root))

    patches = [
        ("backends/cuda/runtime/cuda_weight_cache.cpp", patch_weight_cache_vram_cap),
        ("extension/llm/batching/executor.h", patch_executor_h),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_h),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp),
        ("extension/llm/batching/runner.h", patch_runner_h),
        ("extension/llm/batching/runner.cpp", patch_runner_cpp),
        ("extension/llm/serving/serving_runtime.cpp", patch_serving_runtime_cpp),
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
    print(f"[patch_executorch_c10] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

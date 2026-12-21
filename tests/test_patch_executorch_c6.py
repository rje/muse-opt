"""Unit tests for scripts/patch_executorch_c6.py."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

PATCHER_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_c6.py"


def _load_c6():
    spec = importlib.util.spec_from_file_location("patch_executorch_c6", PATCHER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


SAMPLE_DFLASH_CPP = """  const auto cache_config = df::draft_cache_config(
      max_cells, max_write, max_seqs, config.max_session_tokens);
  std::shared_ptr<MuseGlimmerModelEmbeddings> embeddings;
  ET_ASSIGN_OR_RETURN(
      spec, make_cuda_preparation(*target, config, max_context, &embeddings));
  auto executor = std::unique_ptr<MuseGlimmerCudaDFlashExecutor>(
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
          static_cast<int>(top_k)));
  executor->embeddings_ = std::move(embeddings);
"""


def test_patch_dflash_fresh_context_clamp_and_idempotency():
    c6 = _load_c6()
    patched = c6.patch_dflash_fresh_context_clamp(SAMPLE_DFLASH_CPP)

    assert "// [muse-opt C6] MUSE_OPT_MAX_DRAFT_CHUNK fresh_context clamp" in patched
    assert 'std::getenv("MUSE_OPT_MAX_DRAFT_CHUNK")' in patched
    assert 'std::getenv("MUSE_OPT_MAX_PREFILL_CHUNK")' in patched
    assert "if (req >= block && req < fresh_context)" in patched
    assert "[muse-opt C6] clamped draft fresh_context %d -> %d (draft max_write stays %d)" in patched
    # draft_cache_config must remain untouched (preserves compiled KV ring-buffer ABI)
    assert "df::draft_cache_config(\n      max_cells, max_write, max_seqs, config.max_session_tokens)" in patched
    # Constructor receives clamped fresh_context, not raw max_write - temporary
    assert "          max_owners,\n          fresh_context,\n          config.max_sessions," in patched

    # Idempotent on second application
    assert c6.patch_dflash_fresh_context_clamp(patched) == patched


def test_patch_dflash_missing_anchor_raises():
    c6 = _load_c6()
    with pytest.raises(RuntimeError, match="expected exact anchor count 1"):
        c6.patch_dflash_fresh_context_clamp("int main() { return 0; }\n")

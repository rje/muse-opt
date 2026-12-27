#include "glimmer/glimmer_engine_c.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct StreamCtx {
  std::vector<int32_t> tokens;
};

static int32_t on_tok(int32_t token_id, void* user_data) {
  auto* ctx = static_cast<StreamCtx*>(user_data);
  ctx->tokens.push_back(token_id);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <aoti_cuda_blob.ptd> [max_ctx] [offload_mlps] [gen]\n", argv[0]);
    return 2;
  }
  GlimmerEngineConfig cfg = glimmer_default_config(argv[1]);
  if (argc > 2) cfg.max_ctx = std::atoi(argv[2]);
  if (argc > 3) cfg.offload_mlps = std::atoi(argv[3]);
  int gen = (argc > 4) ? std::atoi(argv[4]) : 80;
  if (argc > 5) cfg.sam_in_tree = std::atoi(argv[5]);

  char err[512] = {};
  GlimmerEngine* eng = glimmer_engine_create(&cfg, err, sizeof(err));
  if (!eng) {
    std::fprintf(stderr, "CREATE FAILED: %s\n", err);
    return 1;
  }
  uint64_t used = 0, total = 0;
  glimmer_engine_vram_info(eng, &used, &total);
  const int32_t prompt[] = {200000, 954, 7963, 323, 11698, 373};
  StreamCtx sctx;
  GlimmerStats st{};
  int32_t rc = glimmer_engine_generate(
      eng, prompt, 6, gen, 0, on_tok, &sctx, &st, err, sizeof(err));
  if (rc != 0) {
    std::fprintf(stderr, "GENERATE FAILED (%d): %s\n", rc, err);
    glimmer_engine_destroy(eng);
    return 1;
  }
  double tps = (st.generated_tokens - 1) / (st.decode_s > 1e-6 ? st.decode_s : 1e-6);
  std::printf(
      "C-API OK: load=%.2fs vram=%.2f/%.2f GiB gen=%d in %.3fs = %.1f tok/s | "
      "acc=%.2f draft=%.2fms target=%.2fms\n",
      st.load_s, used / 1e9, total / 1e9, st.generated_tokens, st.decode_s, tps,
      st.avg_accept, st.avg_draft_ms, st.avg_target_ms);
  glimmer_engine_destroy(eng);
  return 0;
}

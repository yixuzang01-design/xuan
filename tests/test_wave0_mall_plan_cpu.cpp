#include "models/h3/h3_block.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

using r9700::models::h3::H3BlockWsPlanSummary;
using r9700::models::h3::H3Config;
using r9700::models::h3::H3DiTBlock;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

} // namespace

int main() {
    H3Config cfg{};
    cfg.hidden_size = 5376;
    cfg.num_heads   = 56;
    cfg.head_dim    = 128;
    cfg.ffn_size    = 14336;
    cfg.rot_dim     = 96;
    cfg.adaln_in_dim = 2688;
    cfg.adaln_out_features = 96768;
    cfg.num_layers  = 50;

    constexpr size_t kMiB = 1024ull * 1024ull;

    // 1. 124f (S = 80k): chunked Head-Outer, 1.00x Norm1 cached, no sub-chunk split needed.
    {
        const int32_t S = 80000;
        const H3BlockWsPlanSummary s = H3DiTBlock::plan_workspace_summary(
            cfg, S, /*max_m=*/4, /*mlp_chunk_tokens=*/0, /*alloc_adaln_ws=*/true,
            /*n_modalities=*/3, /*exact_stride_cap=*/0, /*preserve_spark_mask=*/false,
            /*ctrl_active=*/false);
        std::printf(
            "[124f ctrl=false] S=%d chunked=%d ho=%d norm1_full=%d q_chunk=%d q_sub=%d slab0=%.1fMiB slab1=%.1fMiB total=%.1fMiB\n",
            S, s.chunked_attn, s.use_head_outer_1x, s.ho_cache_norm1_full,
            s.ho_q_chunk_tokens, s.ho_q_sub_chunk_tokens,
            double(s.slab0_bytes) / kMiB, double(s.slab1_bytes) / kMiB, double(s.total_bytes) / kMiB);
        require(s.chunked_attn, "124f must use chunked_attn");
        require(s.use_head_outer_1x, "124f must use head_outer_1x");
        require(s.ho_cache_norm1_full, "124f must cache full Norm1");
        require(s.ho_q_sub_chunk_tokens == s.ho_q_chunk_tokens,
                "124f must not sub-chunk below ho_q_chunk");
        require(s.total_bytes <= 6400ull * kMiB, "124f total_bytes must fit within 6400 MiB");
    }

    // 2. 243f (S = 148k): chunked Head-Outer, 1.00x Norm1 cached, no sub-chunk split needed.
    {
        const int32_t S = 148000;
        const H3BlockWsPlanSummary s = H3DiTBlock::plan_workspace_summary(
            cfg, S, /*max_m=*/4, /*mlp_chunk_tokens=*/0, /*alloc_adaln_ws=*/true,
            /*n_modalities=*/3, /*exact_stride_cap=*/0, /*preserve_spark_mask=*/false,
            /*ctrl_active=*/false);
        std::printf(
            "[243f ctrl=false] S=%d chunked=%d ho=%d norm1_full=%d q_chunk=%d q_sub=%d slab0=%.1fMiB slab1=%.1fMiB total=%.1fMiB\n",
            S, s.chunked_attn, s.use_head_outer_1x, s.ho_cache_norm1_full,
            s.ho_q_chunk_tokens, s.ho_q_sub_chunk_tokens,
            double(s.slab0_bytes) / kMiB, double(s.slab1_bytes) / kMiB, double(s.total_bytes) / kMiB);
        require(s.chunked_attn, "243f must use chunked_attn");
        require(s.use_head_outer_1x, "243f must use head_outer_1x");
        require(s.ho_cache_norm1_full, "243f must cache full Norm1");
        require(s.ho_q_sub_chunk_tokens == s.ho_q_chunk_tokens,
                "243f must not sub-chunk below ho_q_chunk");
        require(s.total_bytes <= 6400ull * kMiB, "243f total_bytes must fit within 6400 MiB");
    }

    // 3. 362f without ControlNet (S = 220k, ctrl=false): unlocks 1.00x Norm1 + MALL q_sub=36864 <= 6400 MiB.
    {
        const int32_t S = 220000;
        const H3BlockWsPlanSummary s = H3DiTBlock::plan_workspace_summary(
            cfg, S, /*max_m=*/4, /*mlp_chunk_tokens=*/0, /*alloc_adaln_ws=*/true,
            /*n_modalities=*/3, /*exact_stride_cap=*/0, /*preserve_spark_mask=*/false,
            /*ctrl_active=*/false);
        std::printf(
            "[362f ctrl=false] S=%d chunked=%d ho=%d norm1_full=%d q_chunk=%d q_sub=%d slab0=%.1fMiB slab1=%.1fMiB total=%.1fMiB\n",
            S, s.chunked_attn, s.use_head_outer_1x, s.ho_cache_norm1_full,
            s.ho_q_chunk_tokens, s.ho_q_sub_chunk_tokens,
            double(s.slab0_bytes) / kMiB, double(s.slab1_bytes) / kMiB, double(s.total_bytes) / kMiB);
        require(s.chunked_attn, "362f ctrl=false must use chunked_attn");
        require(s.use_head_outer_1x, "362f ctrl=false must use head_outer_1x");
        require(s.ho_cache_norm1_full, "362f ctrl=false must unlock 1.00x Norm1 full cache");
        require(s.ho_q_chunk_tokens == 36864,
                "362f ctrl=false must align ho_q_chunk_tokens == 36864 for 28 GiB Stage B budget");
        require(s.ho_q_sub_chunk_tokens == 36864,
                "362f ctrl=false must resolve ho_q_sub_chunk_tokens == 36864");
        require(s.total_bytes <= 5760ull * kMiB,
                "362f ctrl=false total_bytes must fit within 5760 MiB");
    }

    // 4. 362f with ControlNet (S = 220k, ctrl=true): guardrail keeps ho_cache_norm1_full=false & <= 5760 MiB.
    {
        const int32_t S = 220000;
        const H3BlockWsPlanSummary s = H3DiTBlock::plan_workspace_summary(
            cfg, S, /*max_m=*/4, /*mlp_chunk_tokens=*/0, /*alloc_adaln_ws=*/true,
            /*n_modalities=*/3, /*exact_stride_cap=*/0, /*preserve_spark_mask=*/false,
            /*ctrl_active=*/true);
        std::printf(
            "[362f ctrl=true ] S=%d chunked=%d ho=%d norm1_full=%d q_chunk=%d q_sub=%d slab0=%.1fMiB slab1=%.1fMiB total=%.1fMiB\n",
            S, s.chunked_attn, s.use_head_outer_1x, s.ho_cache_norm1_full,
            s.ho_q_chunk_tokens, s.ho_q_sub_chunk_tokens,
            double(s.slab0_bytes) / kMiB, double(s.slab1_bytes) / kMiB, double(s.total_bytes) / kMiB);
        require(s.chunked_attn, "362f ctrl=true must use chunked_attn");
        require(s.use_head_outer_1x, "362f ctrl=true must use head_outer_1x");
        require(!s.ho_cache_norm1_full,
                "362f ctrl=true must keep ho_cache_norm1_full == false guardrail");
        require(s.ho_q_sub_chunk_tokens == 36864,
                "362f ctrl=true must resolve ho_q_sub_chunk_tokens == 36864");
        require(s.total_bytes <= 5760ull * kMiB,
                "362f ctrl=true total_bytes must fit within 5760 MiB");
    }

    // 5. Direct helper boundary checks.
    require(H3DiTBlock::resolve_ho_q_sub_chunk_tokens(170000, 73216) == 73216,
            "S <= 170000 should not sub-chunk");
    require(H3DiTBlock::resolve_ho_q_sub_chunk_tokens(170001, 73216) == 36864,
            "S > 170000 with q_chunk > 36864 should sub-chunk to 36864");
    require(H3DiTBlock::resolve_ho_q_sub_chunk_tokens(220000, 32768) == 32768,
            "q_chunk <= 36864 should stay unchanged");

    std::printf("[PASS] test_wave0_mall_plan_cpu\n");
    return 0;
}

#include "models/h3/h3_block.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace r9700::models::h3 {

namespace {

constexpr int32_t kAttnBr     = 64;
constexpr int32_t kAttnBc     = 64;
constexpr int32_t kAttnD      = 128;
constexpr int32_t kStatChunks = 128;

size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

struct SparkMaskOffsets {
    size_t  exact_idx_off = 0;
    size_t  exact_cnt_off = 0;
    size_t  exact_end_off = 0;
    int32_t exact_idx_stride = 0;
};

// Mirrors attn_detail::bind_attn_workspace(..., sparse=true, exact_stride_cap) layout.
SparkMaskOffsets compute_full_spark_mask_offsets(
    int32_t S, int32_t H, int32_t D, int32_t exact_stride_cap)
{
    const size_t nq = static_cast<size_t>((S + kAttnBr - 1) / kAttnBr);
    const size_t nk = nq;
    const size_t s_pad = nq * kAttnBr;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);
    const int32_t stride = (exact_stride_cap > 0 && static_cast<size_t>(exact_stride_cap) < nk)
                               ? exact_stride_cap
                               : static_cast<int32_t>(nk);
    size_t off = 0;
    off += align256(static_cast<size_t>(kStatChunks) * h * d * sizeof(float)); // partial_ksum
    off += align256(static_cast<size_t>(kStatChunks) * h * d * sizeof(float)); // partial_vsum
    off += align256(static_cast<size_t>(kStatChunks) * h * d * sizeof(float)); // partial_vmax
    off += align256(static_cast<size_t>(kStatChunks) * h * d * sizeof(float)); // partial_vmin
    off += align256(h * d * sizeof(float));                                    // k_mean
    off += align256(h * d * sizeof(float));                                    // v_mean
    off += align256(h * d * sizeof(float));                                    // v_scale
    off += align256(h * s_pad * d * sizeof(int8_t));                           // q_i8
    off += align256(h * s_pad * sizeof(float));                                // q_scale
    off += align256(h * s_pad * d * sizeof(int8_t));                           // k_i8
    off += align256(h * nk * sizeof(float));                                   // k_scale
    off += align256(h * nk * d * static_cast<size_t>(kAttnBc) * sizeof(uint8_t)); // v_t_fp8
    off += align256(h * nq * d * sizeof(float));                               // q_blk_mean
    off += align256(h * nk * d * sizeof(float));                               // k_blk_mean
    off += align256(h * nk * d * sizeof(float));                               // v_blk_sum
    const size_t scores_stride = (nk + 7u) & ~size_t(7u);
    off += align256(h * nq * scores_stride * sizeof(uint16_t));                // spark_scores

    SparkMaskOffsets res{};
    res.exact_idx_stride = stride;
    res.exact_idx_off = off;
    off += align256(h * nq * static_cast<size_t>(stride) * sizeof(uint16_t));
    res.exact_cnt_off = off;
    off += align256(h * nq * sizeof(int32_t));
    res.exact_end_off = off;
    return res;
}

// Mirrors attn_detail::bind_attn_q_chunk_workspace(..., sparse=true, exact_stride_cap) layout.
SparkMaskOffsets compute_qchunk_spark_mask_offsets(
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D, int32_t exact_stride_cap)
{
    const size_t nq = static_cast<size_t>((S_q + kAttnBr - 1) / kAttnBr);
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t q_s_pad = nq * kAttnBr;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);
    const int32_t stride = (exact_stride_cap > 0 && static_cast<size_t>(exact_stride_cap) < nk)
                               ? exact_stride_cap
                               : static_cast<int32_t>(nk);
    size_t off = 0;
    off += align256(h * q_s_pad * d * sizeof(int8_t)); // q_i8
    off += align256(h * q_s_pad * sizeof(float));      // q_scale
    off += align256(h * nq * d * sizeof(float));       // q_blk_mean
    const size_t scores_stride = (nk + 7u) & ~size_t(7u);
    off += align256(h * nq * scores_stride * sizeof(uint16_t)); // spark_scores

    SparkMaskOffsets res{};
    res.exact_idx_stride = stride;
    res.exact_idx_off = off;
    off += align256(h * nq * static_cast<size_t>(stride) * sizeof(uint16_t));
    res.exact_cnt_off = off;
    off += align256(h * nq * sizeof(int32_t));
    res.exact_end_off = off;
    return res;
}

int32_t resolve_fc1_row_stride(int32_t ffn) noexcept {
    const int32_t raw = 2 * ffn;
    if (raw > 0 && (raw % 4096) == 0) {
        return raw + 128; // R1-3a: break 8 KiB L2/GDDR6 bank-aliasing stride (28672 -> 28800)
    }
    return raw;
}

struct BlockWsLayout {
    bool    chunked_attn = false;
    bool    use_stage_k = false;
    bool    use_head_outer_1x = false;
    bool    ho_cache_norm1_full = false;
    bool    preserve_spark_mask = false;
    int32_t chunk_s = 0;
    int32_t attn_chunk = 0;
    int32_t ho_q_chunk = 0;
    int32_t ho_q_sub_chunk = 0;
    int32_t ho_kv_micro = 0;
    int32_t ho_hm_stride_rows = 0;
    int32_t fc1_row_stride = 0;
    int32_t scale_rows = 0;
    int32_t exact_stride_cap = 0;
    int32_t chunked_spark_stride = 0;
    size_t  adaln_bytes = 0;
    size_t  one_mod_bytes = 0;
    size_t  act_scale_bytes = 0;
    size_t  ho_norm1_scale_bytes = 0;
    size_t  lora_tmp_bytes = 0;
    size_t  act_q_bytes = 0;
    size_t  mlp_act_q_bytes = 0;
    size_t  qkv_bytes = 0;
    size_t  stage_k_bytes = 0;
    size_t  kv_ws_bytes = 0;
    size_t  kv_ws_false_bytes = 0;
    size_t  ho_slack_bytes = 0;
    size_t  ho_kv_stats_aux_bytes = 0;
    size_t  ho_q_ws_bytes = 0;
    size_t  ho_norm1_q_bytes = 0;
    size_t  q_ws_bytes = 0;
    size_t  attn_ws_bytes = 0;
    size_t  attn_ws_off = 0;
    size_t  fc1_bytes = 0;
    size_t  proj_bytes = 0;
    size_t  chunked_mask_idx_bytes = 0;
    size_t  chunked_mask_cnt_bytes = 0;
    size_t  slab0_bytes = 0;
    size_t  slab1_bytes = 0;
    size_t  total_bytes = 0;
};

inline float bf16_u16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float compute_qk_norm_max_abs_prod_host(
    const SafetensorsMmap& st,
    const std::string& q_key,
    const std::string& k_key) noexcept
{
    if (!st.has(q_key) || !st.has(k_key)) return 0.0f;
    const auto& eq = st.at(q_key);
    const auto& ek = st.at(k_key);
    if (!eq.host_ptr || !ek.host_ptr) return 0.0f;
    auto read_elem = [](const SafetensorEntry& e, size_t idx) -> float {
        if (e.dtype == DType::BF16) {
            return bf16_u16_to_f32(static_cast<const uint16_t*>(e.host_ptr)[idx]);
        }
        if (e.dtype == DType::F32) {
            return static_cast<const float*>(e.host_ptr)[idx];
        }
        return 0.0f;
    };
    const size_t q_eb = dtype_bytes(eq.dtype);
    const size_t k_eb = dtype_bytes(ek.dtype);
    if (q_eb == 0 || k_eb == 0) return 0.0f;
    const size_t n = std::min(eq.nbytes() / q_eb, ek.nbytes() / k_eb);
    float max_prod = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float p = std::fabs(read_elem(eq, i) * read_elem(ek, i));
        if (p > max_prod) max_prod = p;
    }
    return max_prod;
}

BlockWsLayout compute_block_ws_layout(
    const H3Config& cfg,
    int32_t max_s,
    int32_t max_m,
    int32_t mlp_chunk_tokens,
    bool alloc_adaln_ws,
    int32_t n_modalities,
    int32_t exact_stride_cap,
    bool preserve_spark_mask,
    bool ctrl_active = false)
{
    BlockWsLayout l{};
    const int32_t resolved_chunk = H3DiTBlock::resolve_mlp_chunk_tokens(max_s, mlp_chunk_tokens);
    l.chunk_s = (resolved_chunk <= 0 || resolved_chunk >= max_s) ? max_s : resolved_chunk;
    l.chunked_attn = (max_s > H3DiTBlock::kLongSeqAttnThreshold);
    l.attn_chunk = l.chunked_attn ? H3DiTBlock::resolve_attn_chunk_tokens(max_s) : max_s;
    l.fc1_row_stride = resolve_fc1_row_stride(cfg.ffn_size);
    l.scale_rows = l.chunked_attn ? std::max(l.attn_chunk, l.chunk_s) : max_s;
    l.exact_stride_cap = std::max<int32_t>(0, exact_stride_cap);
    l.preserve_spark_mask = preserve_spark_mask;

    const size_t hidden = static_cast<size_t>(cfg.hidden_size);
    const size_t inner  = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim);
    const size_t ffn    = static_cast<size_t>(cfg.ffn_size);
    const size_t mod_rows = static_cast<size_t>(std::max<int32_t>(max_m, 1)) * static_cast<size_t>(std::max<int32_t>(n_modalities, 1));
    const bool can_slice_qkv = ((inner & 127ull) == 0ull);

    if (alloc_adaln_ws) {
        l.one_mod_bytes = align256(mod_rows * hidden * sizeof(__hip_bfloat16));
        l.adaln_bytes =
            align256(static_cast<size_t>(max_m) * static_cast<size_t>(cfg.adaln_in_dim)) +
            align256(static_cast<size_t>(max_m) * sizeof(float)) +
            align256(static_cast<size_t>(max_m) * static_cast<size_t>(cfg.adaln_out_features) * sizeof(__hip_bfloat16)) +
            6ull * l.one_mod_bytes;
    }

    auto mlp_chunk_slab_bytes = [&](int32_t cs) -> std::pair<size_t, size_t> {
        const size_t fc1_b = align256(static_cast<size_t>(cs) * static_cast<size_t>(l.fc1_row_stride) * sizeof(__hip_bfloat16));
        const size_t mq_b  = align256(static_cast<size_t>(kernels::tiled_a_padded_rows(cs)) * std::max(hidden, ffn));
        return {fc1_b, mq_b};
    };

    if (l.chunked_attn) {
        // Attention-phase act_q only needs [attn_chunk, max(hidden, inner)].
        // Separating mlp_act_q_bytes lets MLP expand chunk_s to fill existing slab0 at ZERO extra VRAM.
        l.act_q_bytes = align256(
            static_cast<size_t>(kernels::tiled_a_padded_rows(l.attn_chunk)) * std::max(hidden, inner));
        l.kv_ws_bytes = align256(kernels::attn_kv_workspace_bytes(max_s, cfg.num_heads, cfg.head_dim, true));
        l.q_ws_bytes  = align256(kernels::attn_q_chunk_workspace_bytes(
            l.attn_chunk, max_s, cfg.num_heads, cfg.head_dim, true, l.exact_stride_cap));

        // Wave 2-A: 1.00x QKV + L3-locked Head-Outer attention (default enabled for S > 96000 when
        // QKV weight slicing is supported and Spark mask preservation is not requested).
        l.use_head_outer_1x = can_slice_qkv && !l.preserve_spark_mask && (cfg.head_dim == kAttnD);

        // Legacy fallback staging (used only when Head-Outer is disabled, e.g. preserve_spark_mask).
        l.use_stage_k = !l.use_head_outer_1x && can_slice_qkv && (max_s <= 170000);
        l.stage_k_bytes = l.use_stage_k
                              ? align256(static_cast<size_t>(max_s) * inner * sizeof(__hip_bfloat16))
                              : 0ull;

        const size_t q_chunk_bytes  = align256(static_cast<size_t>(l.attn_chunk) * inner * sizeof(__hip_bfloat16));
        const size_t kv_chunk_bytes = align256(static_cast<size_t>(l.attn_chunk) * 2ull * inner * sizeof(__hip_bfloat16));
        l.qkv_bytes = can_slice_qkv
                          ? kv_chunk_bytes
                          : align256(static_cast<size_t>(l.attn_chunk) * 3ull * inner * sizeof(__hip_bfloat16));

        // Preserve ControlNet ABI floor (kLongSeqAttnChunkRows = 16384 with 3*inner + q_ws)
        const int32_t ctrl_chunk = std::min(max_s, H3DiTBlock::kLongSeqAttnChunkRows);
        const size_t ctrl_qkv_bytes = align256(static_cast<size_t>(ctrl_chunk) * 3ull * inner * sizeof(__hip_bfloat16));
        const size_t ctrl_q_ws_bytes = align256(kernels::attn_q_chunk_workspace_bytes(
            ctrl_chunk, max_s, cfg.num_heads, cfg.head_dim, true, 0));
        const size_t ctrl_slab0 = l.kv_ws_bytes + ctrl_qkv_bytes + std::max(ctrl_q_ws_bytes, l.act_q_bytes);

        l.proj_bytes = align256(static_cast<size_t>(l.attn_chunk) * hidden * sizeof(__hip_bfloat16));

        size_t attn_slab0 = 0;
        if (can_slice_qkv) {
            const size_t pass_q  = l.kv_ws_bytes + q_chunk_bytes + std::max(l.q_ws_bytes, l.act_q_bytes);
            const size_t pass_kv = l.use_stage_k
                                       ? (l.kv_ws_bytes + l.stage_k_bytes + l.act_q_bytes)
                                       : (l.kv_ws_bytes + kv_chunk_bytes + l.act_q_bytes);
            attn_slab0 = std::max(pass_q, pass_kv);
        } else {
            attn_slab0 = l.kv_ws_bytes + l.qkv_bytes + std::max(l.q_ws_bytes, l.act_q_bytes);
        }

        size_t ho_slab0 = 0;
        size_t ho_slab1 = 0;
        if (l.use_head_outer_1x) {
            const kernels::AttnKvWsOffsets ko = kernels::compute_attn_kv_ws_offsets(max_s, cfg.num_heads, cfg.head_dim);
            l.kv_ws_false_bytes = ko.kv_ws_false_end;
            l.ho_hm_stride_rows = ko.s_pad;
            l.ho_q_chunk = H3DiTBlock::resolve_ho_q_chunk_tokens(max_s, ctrl_active);
            l.ho_q_sub_chunk = H3DiTBlock::resolve_ho_q_sub_chunk_tokens(max_s, l.ho_q_chunk);
            l.ho_kv_micro = std::min<int32_t>(l.attn_chunk, 16512);
            l.ho_slack_bytes = 0;

            // Red-team Guardrail #1: k_blk_mean & v_blk_sum live in external slab1 aux buffer.
            l.ho_kv_stats_aux_bytes = align256(
                kernels::attn_kv_stats_aux_bytes(max_s, cfg.num_heads, cfg.head_dim));
            const int32_t ho_q_ws_rows = (l.ho_q_sub_chunk > 0)
                                             ? std::min(l.ho_q_chunk, l.ho_q_sub_chunk)
                                             : l.ho_q_chunk;
            l.ho_q_ws_bytes = align256(kernels::attn_q_chunk_ho_workspace_bytes(
                ho_q_ws_rows, max_s, cfg.head_dim, true, l.exact_stride_cap));
            const size_t kv_micro_row_bytes = align256(
                static_cast<size_t>(l.ho_kv_micro) * inner * sizeof(__hip_bfloat16));
            // slab1 layout in K3 Head-Outer: [ho_kv_stats_aux | max(kv_micro_row_bf16, ho_q_workspace)]
            ho_slab1 = align256(l.ho_kv_stats_aux_bytes + std::max(kv_micro_row_bytes, l.ho_q_ws_bytes));

            const size_t q_super_bytes = align256(
                static_cast<size_t>(l.ho_q_chunk) * inner * sizeof(__hip_bfloat16));
            // K3 Zero-HM-Staging + In-place Head-Outer: out_chunk_bf16 aliases q_super_bf16 (no k_hm/v_hm).
            const size_t ho_region0 = align256(ko.kv_ws_false_end + q_super_bytes);

            // Check 1.00x Norm1 full cache vs Head-Outer budget:
            // - !ctrl_active: 6,400 MiB cap (unlocks 362f 1.00x Norm1 without dead attn_slab0/ctrl_slab0 bloat)
            // -  ctrl_active: 5,760 MiB cap + hard guardrail !(ctrl_active && max_s > 150000)
            const size_t norm1_full_bytes = align256(
                static_cast<size_t>(kernels::tiled_a_padded_rows(max_s)) * hidden);
            const size_t norm1_scale_bytes = align256(static_cast<size_t>(max_s) * sizeof(float));
            const size_t slab1_est = align256(std::max(
                ho_slab1,
                align256(static_cast<size_t>(l.attn_chunk) * std::max(inner, hidden) * sizeof(__hip_bfloat16))));
            const size_t misc_est = l.adaln_bytes + align256(static_cast<size_t>(std::max(l.attn_chunk, 73216)) * 128ull * sizeof(__hip_bfloat16))
                                    + align256(static_cast<size_t>(std::max(l.attn_chunk, 73216)) * sizeof(float));
            const size_t kHoWorkspaceBudgetBytes = ctrl_active ? (5760ull << 20) : (6400ull << 20);
            const size_t eff_ctrl_slab0 = ctrl_active ? ctrl_slab0 : 0ull;
            const size_t slab0_with_full_norm1 = align256(std::max({
                ho_region0 + norm1_full_bytes,
                eff_ctrl_slab0,
                l.proj_bytes + l.act_q_bytes
            }));
            if (!(ctrl_active && max_s > 150000) &&
                slab0_with_full_norm1 + slab1_est + norm1_scale_bytes + misc_est <= kHoWorkspaceBudgetBytes) {
                // 1.00x Norm1 + 1.00x QKV (cached full norm1_q_i8)
                l.ho_cache_norm1_full = true;
                l.ho_norm1_q_bytes = norm1_full_bytes;
                l.ho_norm1_scale_bytes = norm1_scale_bytes;
                ho_slab0 = ho_region0 + norm1_full_bytes;
            } else {
                // 1.00x QKV + fused K+V micro-chunked Norm1 within budget
                l.ho_cache_norm1_full = false;
                l.ho_norm1_q_bytes = 0;
                l.ho_norm1_scale_bytes = 0;
                ho_slab0 = ho_region0 + l.act_q_bytes;
            }
        }

        const size_t eff_attn_slab0 = l.use_head_outer_1x ? 0ull : attn_slab0;
        const size_t eff_ctrl_slab0 = (l.use_head_outer_1x && !ctrl_active) ? 0ull : ctrl_slab0;
        const size_t baseline_slab0 = align256(std::max({
            eff_attn_slab0,
            ho_slab0,
            eff_ctrl_slab0,
            l.proj_bytes + l.act_q_bytes
        }));

        // W0-A / Veto #4: When auto-chunked (mlp_chunk_tokens <= 0), expand chunk_s up to 73216 tokens
        // strictly within baseline_slab0 (zero extra VRAM, safe even for non-paired LoRA fallback),
        // while enforcing tail_group_m == 0 || tail_group_m >= 16 (never 49,280 runt tail).
        if (mlp_chunk_tokens <= 0 && max_s > H3DiTBlock::kLongSeqAttnThreshold) {
            const size_t bytes_per_tok =
                static_cast<size_t>(l.fc1_row_stride) * sizeof(__hip_bfloat16) + std::max(hidden, ffn);
            int32_t max_fit = (bytes_per_tok > 0)
                                  ? static_cast<int32_t>(std::min<size_t>(baseline_slab0 / bytes_per_tok, static_cast<size_t>(max_s)))
                                  : l.chunk_s;
            max_fit = (max_fit / 128) * 128;
            if (max_fit > 73216) max_fit = 73216;
            if (max_fit > max_s) max_fit = max_s;
            while (max_fit > 16384) {
                auto [fb, mq] = mlp_chunk_slab_bytes(max_fit);
                if (fb + mq <= baseline_slab0) break;
                max_fit -= 128;
            }
            while (max_fit > 16384) {
                const int32_t gm = (max_fit + 127) / 128;
                const int32_t rem64 = gm % 64;
                if (rem64 == 0 || rem64 >= 16) break;
                max_fit -= 128;
            }
            l.chunk_s = std::max<int32_t>(16384, std::min<int32_t>(max_fit, max_s));
        }

        auto [fc1_b, mq_b] = mlp_chunk_slab_bytes(l.chunk_s);
        l.fc1_bytes = fc1_b;
        l.mlp_act_q_bytes = mq_b;
        l.scale_rows = std::max(l.attn_chunk, l.chunk_s);
        l.act_scale_bytes = align256(static_cast<size_t>(l.scale_rows) * sizeof(float));

        l.slab0_bytes = align256(std::max({
            baseline_slab0,
            l.fc1_bytes + l.mlp_act_q_bytes
        }));
        l.slab1_bytes = align256(std::max(
            ho_slab1,
            align256(static_cast<size_t>(l.attn_chunk) * std::max(inner, hidden) * sizeof(__hip_bfloat16))));

        if (l.preserve_spark_mask) {
            const int32_t nq_total = (max_s + kAttnBr - 1) / kAttnBr;
            const int32_t nk_total = (max_s + kAttnBc - 1) / kAttnBc;
            const int32_t stride = (l.exact_stride_cap > 0 && l.exact_stride_cap < nk_total)
                                       ? l.exact_stride_cap
                                       : nk_total;
            l.chunked_spark_stride = stride;
            l.chunked_mask_idx_bytes = align256(
                static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(nq_total) *
                static_cast<size_t>(stride) * sizeof(uint16_t));
            l.chunked_mask_cnt_bytes = align256(
                static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(nq_total) * sizeof(int32_t));
        }
    } else {
        l.scale_rows = max_s;
        l.act_scale_bytes = align256(static_cast<size_t>(l.scale_rows) * sizeof(float));
        l.act_q_bytes = align256(
            static_cast<size_t>(kernels::tiled_a_padded_rows(max_s)) * std::max(hidden, inner));
        l.qkv_bytes     = align256(static_cast<size_t>(max_s) * 3ull * inner * sizeof(__hip_bfloat16));
        l.attn_ws_bytes = align256(kernels::attn_workspace_bytes(
            max_s, cfg.num_heads, cfg.head_dim, true, l.exact_stride_cap));
        l.proj_bytes    = align256(static_cast<size_t>(max_s) * hidden * sizeof(__hip_bfloat16));
        l.attn_ws_off   = l.qkv_bytes;

        const size_t baseline_slab0 = align256(std::max({
            l.attn_ws_off + std::max(l.attn_ws_bytes, l.act_q_bytes),
            l.proj_bytes + l.act_q_bytes
        }));
        if (mlp_chunk_tokens <= 0 && max_s > H3DiTBlock::kLongSeqAttnThreshold) {
            const size_t bytes_per_tok =
                static_cast<size_t>(l.fc1_row_stride) * sizeof(__hip_bfloat16) + std::max(hidden, ffn);
            int32_t max_fit = (bytes_per_tok > 0)
                                  ? static_cast<int32_t>(std::min<size_t>(baseline_slab0 / bytes_per_tok, static_cast<size_t>(max_s)))
                                  : l.chunk_s;
            max_fit = (max_fit / 128) * 128;
            if (max_fit > 73216) max_fit = 73216;
            if (max_fit > max_s) max_fit = max_s;
            if (l.preserve_spark_mask) {
                const SparkMaskOffsets mo = compute_full_spark_mask_offsets(
                    max_s, cfg.num_heads, cfg.head_dim, l.exact_stride_cap);
                const size_t max_fc1 = l.qkv_bytes + mo.exact_idx_off;
                const size_t max_mq = (baseline_slab0 > l.qkv_bytes + mo.exact_end_off)
                                          ? (baseline_slab0 - (l.qkv_bytes + mo.exact_end_off))
                                          : 0ull;
                while (max_fit > 16384) {
                    auto [fb, mq] = mlp_chunk_slab_bytes(max_fit);
                    if (fb <= max_fc1 && mq <= max_mq && fb + mq <= baseline_slab0) break;
                    max_fit -= 128;
                }
            } else {
                while (max_fit > 16384) {
                    auto [fb, mq] = mlp_chunk_slab_bytes(max_fit);
                    if (fb + mq <= baseline_slab0) break;
                    max_fit -= 128;
                }
            }
            l.chunk_s = std::max<int32_t>(16384, std::min<int32_t>(max_fit, max_s));
        }

        auto [fc1_b, mq_b] = mlp_chunk_slab_bytes(l.chunk_s);
        l.fc1_bytes     = fc1_b;
        l.mlp_act_q_bytes = mq_b;

        size_t mask_guard_slab0 = 0;
        if (l.preserve_spark_mask) {
            const SparkMaskOffsets mo = compute_full_spark_mask_offsets(
                max_s, cfg.num_heads, cfg.head_dim, l.exact_stride_cap);
            if (l.fc1_bytes > l.attn_ws_off + mo.exact_idx_off) {
                l.attn_ws_off = align256(l.fc1_bytes - mo.exact_idx_off);
            }
            // Ensure mlp_act_q_i8 (at slab0_bytes - mlp_act_q_bytes) never overwrites spark_exact_idx/cnt
            mask_guard_slab0 = l.attn_ws_off + mo.exact_end_off + std::max(l.act_q_bytes, l.mlp_act_q_bytes);
        }

        l.slab0_bytes = align256(std::max({
            l.attn_ws_off + std::max(l.attn_ws_bytes, l.act_q_bytes),
            l.fc1_bytes + l.mlp_act_q_bytes,
            l.proj_bytes + l.act_q_bytes,
            mask_guard_slab0
        }));
        l.slab1_bytes = align256(static_cast<size_t>(max_s) * std::max(inner, hidden) * sizeof(__hip_bfloat16));
    }

    constexpr size_t kLoraTmpMaxCols = 128ull;
    l.lora_tmp_bytes = align256(
        static_cast<size_t>(std::max<int32_t>(l.scale_rows, 1)) * kLoraTmpMaxCols * sizeof(__hip_bfloat16));

    l.total_bytes = l.adaln_bytes + l.act_scale_bytes + l.ho_norm1_scale_bytes + l.lora_tmp_bytes +
                    l.slab0_bytes + l.slab1_bytes + l.chunked_mask_idx_bytes + l.chunked_mask_cnt_bytes;
    return l;
}

int16_t detect_convrot_group(const SafetensorsMmap& st, const std::string& quant_key, int16_t fallback) {
    if (quant_key.empty() || !st.has(quant_key)) {
        return fallback;
    }
    const auto& e = st.at(quant_key);
    if (e.nbytes() == 0 || !e.host_ptr) {
        return fallback;
    }
    const std::string s(static_cast<const char*>(e.host_ptr), e.nbytes());
    ComfyQuantInfo qi{};
    if (parse_comfy_quant(s, qi)) {
        if (qi.convrot && qi.convrot_groupsize > 0) {
            return static_cast<int16_t>(qi.convrot_groupsize);
        }
        if (!qi.convrot) {
            return 0;
        }
    }
    if (s.find("convrot_groupsize\": 64") != std::string::npos || s.find("convrot_groupsize\":64") != std::string::npos ||
        s.find("group_size\": 64") != std::string::npos || s.find("group_size\":64") != std::string::npos) {
        return 64;
    }
    if (s.find("convrot_groupsize\": 256") != std::string::npos || s.find("convrot_groupsize\":256") != std::string::npos ||
        s.find("group_size\": 256") != std::string::npos || s.find("group_size\":256") != std::string::npos) {
        return 256;
    }
    return fallback;
}

bool copy_entry_to_arena(
    const SafetensorsMmap& st,
    const std::string& key,
    StaticArena& arena,
    PinnedStagingBuffer* h2d_stage,
    PipelinedWeightStreamer* streamer,
    void** out_dev,
    hipStream_t stream,
    std::string* err)
{
    if (!st.has(key)) {
        if (err) *err = "Missing safetensors key: " + key;
        return false;
    }
    const auto& e = st.at(key);
    void* dev = arena.alloc(e.nbytes(), 256);
    if (!dev) {
        if (err) *err = "StaticArena OOM allocating " + key;
        return false;
    }
    if (streamer != nullptr) {
        WeightStreamItem item{};
        item.src_host = e.host_ptr;
        item.dst_dev = dev;
        item.nbytes = e.nbytes();
        item.repack_i8_btiled = false;
        if (!streamer->enqueue(item, err)) {
            return false;
        }
    } else {
        if (!h2d_stage || !h2d_stage->h2d(dev, e.host_ptr, e.nbytes(), stream)) {
            if (err) *err = "Pinned H2D copy failed for " + key;
            return false;
        }
    }
    *out_dev = dev;
    return true;
}

template <typename T>
void interleave_1d_gate_up_64_host(const T* src, T* dst, int32_t N) {
    const int32_t F = N >> 1;
    const int32_t G = F >> 6;
    for (int32_t g = 0; g < G; ++g) {
        std::memcpy(dst + static_cast<size_t>(2 * g) * 64,
                    src + static_cast<size_t>(g) * 64,
                    64 * sizeof(T));
        std::memcpy(dst + static_cast<size_t>(2 * g + 1) * 64,
                    src + static_cast<size_t>(G + g) * 64,
                    64 * sizeof(T));
    }
}

bool load_tiled_i8_linear(
    const SafetensorsMmap& st,
    const std::string& w_key,
    const std::string& s_key,
    const std::string& b_key,
    const std::string& q_key,
    int16_t default_group,
    StaticArena& weight_arena,
    StaticArena& scratch_arena,
    PinnedStagingBuffer* h2d_stage,
    PipelinedWeightStreamer* streamer,
    hipStream_t stream,
    bool preswizzle,
    QuantWeightView& out_view,
    std::string* err,
    bool interleave_gate_up = false,
    bool* out_interleaved = nullptr)
{
    if (!st.has(w_key) || !st.has(s_key)) {
        if (err) *err = "Missing linear weight/scale key: " + w_key;
        return false;
    }
    const auto& ew = st.at(w_key);
    if (ew.shape.size() != 2 || ew.dtype != DType::I8) {
        if (err) *err = "Expected 2D INT8 tensor for " + w_key;
        return false;
    }
    const int32_t N = static_cast<int32_t>(ew.shape[0]);
    const int32_t K = static_cast<int32_t>(ew.shape[1]);
    const auto& es = st.at(s_key);
    const bool has_bias = (!b_key.empty() && st.has(b_key));
    const SafetensorEntry* eb = has_bias ? &st.at(b_key) : nullptr;
    const bool do_interleave =
        interleave_gate_up &&
        ((N & 255) == 0) && ((K & 63) == 0) &&
        (es.nbytes() == static_cast<size_t>(N) * sizeof(float)) &&
        (!has_bias || eb->nbytes() == static_cast<size_t>(N) * sizeof(__hip_bfloat16));

    // Keep exact weight_arena allocation order (d_tiled -> d_scale -> d_bias) deterministic!
    const size_t tiled_bytes = kernels::tiled_weight_i8_bytes(N, K);
    auto* d_tiled = static_cast<int8_t*>(weight_arena.alloc(tiled_bytes, 256));
    if (!d_tiled) {
        if (err) *err = "Weight StaticArena OOM for tiled weight: " + w_key;
        return false;
    }
    void* d_scale = weight_arena.alloc(es.nbytes(), 256);
    if (!d_scale) {
        if (err) *err = "StaticArena OOM allocating " + s_key;
        return false;
    }
    void* d_bias = nullptr;
    if (has_bias) {
        d_bias = weight_arena.alloc(eb->nbytes(), 256);
        if (!d_bias) {
            if (err) *err = "StaticArena OOM allocating " + b_key;
            return false;
        }
    }

    if (do_interleave) {
        // Permute tiny 1D scale/bias [Gate_F, Up_F] -> [Gate_64, Up_64] on host so fc1 loads
        // flush-free via PipelinedWeightStreamer without any synchronous flush() stall.
        std::vector<float> h_scale_il(static_cast<size_t>(N));
        interleave_1d_gate_up_64_host(
            static_cast<const float*>(es.host_ptr), h_scale_il.data(), N);
        std::vector<uint16_t> h_bias_il;
        if (has_bias) {
            h_bias_il.resize(static_cast<size_t>(N));
            interleave_1d_gate_up_64_host(
                static_cast<const uint16_t*>(eb->host_ptr), h_bias_il.data(), N);
        }

        if (streamer != nullptr) {
            // Enqueue scale/bias BEFORE repack_i8_btiled weight item: PipelinedWeightStreamer::enqueue
            // flushes raw_batch synchronously into pinned memory at the start of the repack item,
            // ensuring h_scale_il/h_bias_il are fully consumed before returning.
            WeightStreamItem s_item{};
            s_item.src_host = h_scale_il.data();
            s_item.dst_dev = d_scale;
            s_item.nbytes = es.nbytes();
            s_item.repack_i8_btiled = false;
            if (!streamer->enqueue(s_item, err)) return false;

            if (has_bias) {
                WeightStreamItem b_item{};
                b_item.src_host = h_bias_il.data();
                b_item.dst_dev = d_bias;
                b_item.nbytes = eb->nbytes();
                b_item.repack_i8_btiled = false;
                if (!streamer->enqueue(b_item, err)) return false;
            }

            WeightStreamItem w_item{};
            w_item.src_host = ew.host_ptr;
            w_item.dst_dev = d_tiled;
            w_item.nbytes = ew.nbytes();
            w_item.repack_i8_btiled = true;
            w_item.N = N;
            w_item.K = K;
            w_item.repack_preswizzle = preswizzle;
            w_item.repack_interleaved_gate_up = true;
            if (!streamer->enqueue(w_item, err)) return false;
        } else {
            const size_t saved_scratch = scratch_arena.mark();
            auto* d_raw = static_cast<int8_t*>(scratch_arena.alloc(ew.nbytes(), 256));
            if (!d_raw) {
                if (err) *err = "Scratch StaticArena OOM staging raw weight: " + w_key;
                return false;
            }
            if (!h2d_stage || !h2d_stage->h2d(d_raw, ew.host_ptr, ew.nbytes(), stream)) {
                if (err) *err = "Pinned H2D failed for raw weight: " + w_key;
                return false;
            }
            kernels::launch_repack_weight_i8_paired_interleaved(d_raw, d_tiled, N, K, stream, preswizzle);
            if (hipStreamSynchronize(stream) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize failed repacking interleaved " + w_key;
                return false;
            }
            scratch_arena.reset(saved_scratch);
            if (!h2d_stage->h2d(d_scale, h_scale_il.data(), es.nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for " + s_key;
                return false;
            }
            if (has_bias && !h2d_stage->h2d(d_bias, h_bias_il.data(), eb->nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for " + b_key;
                return false;
            }
        }
    } else {
        if (streamer != nullptr) {
            WeightStreamItem item{};
            item.src_host = ew.host_ptr;
            item.dst_dev = d_tiled;
            item.nbytes = ew.nbytes();
            item.repack_i8_btiled = true;
            item.N = N;
            item.K = K;
            item.repack_preswizzle = preswizzle;
            if (!streamer->enqueue(item, err)) {
                return false;
            }
            WeightStreamItem s_item{};
            s_item.src_host = es.host_ptr;
            s_item.dst_dev = d_scale;
            s_item.nbytes = es.nbytes();
            s_item.repack_i8_btiled = false;
            if (!streamer->enqueue(s_item, err)) {
                return false;
            }
            if (has_bias) {
                WeightStreamItem b_item{};
                b_item.src_host = eb->host_ptr;
                b_item.dst_dev = d_bias;
                b_item.nbytes = eb->nbytes();
                b_item.repack_i8_btiled = false;
                if (!streamer->enqueue(b_item, err)) {
                    return false;
                }
            }
        } else {
            const size_t saved_scratch = scratch_arena.mark();
            auto* d_raw = static_cast<int8_t*>(scratch_arena.alloc(ew.nbytes(), 256));
            if (!d_raw) {
                if (err) *err = "Scratch StaticArena OOM staging raw weight: " + w_key;
                return false;
            }
            if (!h2d_stage || !h2d_stage->h2d(d_raw, ew.host_ptr, ew.nbytes(), stream)) {
                if (err) *err = "Pinned H2D failed for raw weight: " + w_key;
                return false;
            }
            kernels::launch_repack_weight_i8_tiled(d_raw, d_tiled, N, K, stream, preswizzle);
            if (hipStreamSynchronize(stream) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize failed repacking " + w_key;
                return false;
            }
            scratch_arena.reset(saved_scratch);
            if (!h2d_stage->h2d(d_scale, es.host_ptr, es.nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for " + s_key;
                return false;
            }
            if (has_bias && !h2d_stage->h2d(d_bias, eb->host_ptr, eb->nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for " + b_key;
                return false;
            }
        }
    }

    if (out_interleaved != nullptr) {
        *out_interleaved = do_interleave;
    }
    const int16_t group = detect_convrot_group(st, q_key, default_group);
    out_view = QuantWeightView{
        d_tiled,
        static_cast<const float*>(d_scale),
        static_cast<const __hip_bfloat16*>(d_bias),
        N,
        K,
        group,
        true,
        preswizzle
    };
    return true;
}

inline bool run_gemm_maybe_rot_lora(
    const int8_t* act_q_i8,
    const QuantWeightView& w,
    const kernels::LoraBypassView& lora,
    const H3BlockWorkspace& ws,
    __hip_bfloat16* out_bf16,
    int32_t M,
    hipStream_t compute_stream,
    const kernels::GemmFusedGatedResidualDesc* fused_res = nullptr,
    int64_t out_row_stride_elems = 0)
{
    if (lora.rot_i8_active() &&
        w.convrot_group == 256 &&
        ws.lora_tmp_bf16 != nullptr &&
        static_cast<size_t>(M) * static_cast<size_t>(lora.R_pad) <= ws.lora_tmp_elems) {
        kernels::launch_lora_stage1_rot_i8(
            act_q_i8, ws.act_scale_f32, lora, ws.lora_tmp_bf16,
            M, /*a_tiled=*/true, compute_stream, /*a_preswizzled=*/w.weight_preswizzled);
        const kernels::GemmFusedLoraDesc ldesc{
            ws.lora_tmp_bf16, lora.b_pad_bf16, lora.R_pad
        };
        kernels::launch_gemm_i8_bf16_lora(
            act_q_i8, w, ws.act_scale_f32, out_bf16,
            M, /*a_tiled=*/true, compute_stream, fused_res,
            /*a_preswizzled=*/w.weight_preswizzled, out_row_stride_elems, &ldesc);
        return true;
    }
    kernels::launch_gemm_i8_bf16(
        act_q_i8, w, ws.act_scale_f32, out_bf16,
        M, /*a_tiled=*/true, compute_stream, fused_res,
        /*a_preswizzled=*/w.weight_preswizzled, out_row_stride_elems);
    return false;
}

inline bool can_run_paired_fc1_rot_lora(
    const QuantWeightView& fc1_w,
    const kernels::LoraBypassView& fc1_lora,
    const H3BlockWorkspace& ws,
    int32_t max_chunk_rows)
{
    return fc1_lora.paired_rot_i8_active() &&
           fc1_w.convrot_group == 256 &&
           ws.lora_tmp_bf16 != nullptr &&
           static_cast<size_t>(max_chunk_rows) * static_cast<size_t>(fc1_lora.R_pad) <= ws.lora_tmp_elems;
}

inline void run_paired_swiglu_fc1(
    const int8_t* mlp_act_q,
    const QuantWeightView& fc1_w,
    const kernels::LoraBypassView& fc1_lora,
    const H3BlockWorkspace& ws,
    int32_t c_len,
    int64_t mid_stride,
    bool fc1_interleaved,
    bool nt_store_out,
    bool paired_lora_ok,
    hipStream_t compute_stream)
{
    if (paired_lora_ok) {
        kernels::launch_lora_stage1_rot_i8(
            mlp_act_q, ws.act_scale_f32, fc1_lora, ws.lora_tmp_bf16,
            c_len, /*a_tiled=*/true, compute_stream,
            /*a_preswizzled=*/fc1_w.weight_preswizzled);
        const kernels::PairedSwiGluLoraDesc ldesc{
            ws.lora_tmp_bf16,
            fc1_lora.b_gate_pad_bf16,
            fc1_lora.b_up_pad_bf16,
            fc1_lora.R_pad
        };
        kernels::launch_gemm_i8_paired_swiglu_bf16_lora(
            mlp_act_q, fc1_w, ws.act_scale_f32, ws.fc1_bf16,
            c_len, /*a_tiled=*/true, compute_stream,
            /*a_preswizzled=*/fc1_w.weight_preswizzled,
            /*out_row_stride_elems=*/mid_stride,
            /*interleaved_gate_up=*/fc1_interleaved,
            /*d_runtime_m=*/nullptr,
            /*nt_store_out=*/nt_store_out,
            &ldesc);
    } else {
        kernels::launch_gemm_i8_paired_swiglu_bf16(
            mlp_act_q, fc1_w, ws.act_scale_f32, ws.fc1_bf16,
            c_len, /*a_tiled=*/true, compute_stream,
            /*a_preswizzled=*/fc1_w.weight_preswizzled,
            /*out_row_stride_elems=*/mid_stride,
            /*interleaved_gate_up=*/fc1_interleaved,
            /*d_runtime_m=*/nullptr,
            /*nt_store_out=*/nt_store_out);
    }
}

} // namespace

H3AdaLNPacketLayout H3DiTBlock::compute_adaln_packet_layout(const H3Config& cfg) {
    H3AdaLNPacketLayout l{};
    const size_t n = static_cast<size_t>(cfg.adaln_out_features);
    const size_t k = static_cast<size_t>(cfg.adaln_in_dim);
    size_t off = 0;
    l.qdata_off   = off;
    l.qdata_bytes = n * k * sizeof(int8_t);
    off += align256(l.qdata_bytes);

    l.scale_off   = off;
    l.scale_bytes = n * sizeof(float);
    off += align256(l.scale_bytes);

    l.bias_off    = off;
    l.bias_bytes  = n * sizeof(__hip_bfloat16);
    off += align256(l.bias_bytes);

    l.total_bytes = off;
    return l;
}

bool H3DiTBlock::pack_adaln_host_packet(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    int layer_idx,
    void* dst_host_buf,
    std::string* err)
{
    if (cfg.adaln_is_pruned) {
        if (err) *err = "pack_adaln_host_packet requires unpruned adaln_proj.linear";
        return false;
    }
    const auto keys = block_keys(layer_idx);
    if (!st.has(keys.adaln_weight) || !st.has(keys.adaln_scale) || !st.has(keys.adaln_bias)) {
        if (err) *err = "Missing adaln_proj tensor keys for layer " + std::to_string(layer_idx);
        return false;
    }
    const auto layout = compute_adaln_packet_layout(cfg);
    const auto& ew = st.at(keys.adaln_weight);
    const auto& es = st.at(keys.adaln_scale);
    const auto& eb = st.at(keys.adaln_bias);
    if (ew.nbytes() != layout.qdata_bytes || es.nbytes() != layout.scale_bytes || eb.nbytes() != layout.bias_bytes) {
        if (err) *err = "AdaLN tensor byte size mismatch against H3Config";
        return false;
    }
    auto* dst = static_cast<uint8_t*>(dst_host_buf);
    std::memset(dst, 0, layout.total_bytes);
    std::memcpy(dst + layout.qdata_off, ew.host_ptr, layout.qdata_bytes);
    std::memcpy(dst + layout.scale_off, es.host_ptr, layout.scale_bytes);
    std::memcpy(dst + layout.bias_off,  eb.host_ptr, layout.bias_bytes);
    return true;
}

bool H3DiTBlock::load_weights(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    int layer_idx,
    StaticArena& weight_arena,
    StaticArena& scratch_arena,
    hipStream_t init_stream,
    std::string* err,
    bool alloc_adaln_slots,
    PinnedStagingBuffer* h2d_stage,
    PipelinedWeightStreamer* streamer,
    bool preswizzle,
    bool interleave_fc1)
{
    if (cfg.adaln_is_pruned && alloc_adaln_slots) {
        if (err) *err = "Phase 0 H3DiTBlock requires unpruned AdaLN model";
        return false;
    }
    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer* stage_ptr = nullptr;
    if (streamer != nullptr) {
        streamer->set_repack_fn(&kernels::launch_repack_weight_i8_tiled);
        streamer->set_repack_interleaved_fn(&kernels::launch_repack_weight_i8_paired_interleaved);
    } else {
        stage_ptr = h2d_stage ? h2d_stage : &local_stage;
        if (!stage_ptr->init()) {
            if (err) *err = "hipHostMalloc failed for H3DiTBlock H2D staging";
            return false;
        }
    }
    cfg_ = cfg;
    layer_idx_ = layer_idx;
    const int32_t denom = 6 * cfg.hidden_size;
    if (!cfg.adaln_is_pruned) {
        if (denom <= 0 || (cfg.adaln_out_features % denom) != 0) {
            if (err) *err = "Invalid adaln_out_features / hidden_size ratio";
            return false;
        }
        n_modalities_ = cfg.adaln_out_features / denom;
    } else {
        n_modalities_ = 3;
    }

    const auto keys = block_keys(layer_idx);

    // Keep exact weight_arena allocation order deterministic for H3LoRAFolder::resolve_block_arena_targets!
    void* p_norm1 = nullptr;
    void* p_norm2 = nullptr;
    void* p_qnorm = nullptr;
    void* p_knorm = nullptr;
    if (!copy_entry_to_arena(st, keys.norm1_weight,  weight_arena, stage_ptr, streamer, &p_norm1, init_stream, err)) return false;
    if (!copy_entry_to_arena(st, keys.norm2_weight,  weight_arena, stage_ptr, streamer, &p_norm2, init_stream, err)) return false;
    if (!copy_entry_to_arena(st, keys.q_norm_weight, weight_arena, stage_ptr, streamer, &p_qnorm, init_stream, err)) return false;
    if (!copy_entry_to_arena(st, keys.k_norm_weight, weight_arena, stage_ptr, streamer, &p_knorm, init_stream, err)) return false;
    norm1_w_  = static_cast<const __hip_bfloat16*>(p_norm1);
    norm2_w_  = static_cast<const __hip_bfloat16*>(p_norm2);
    q_norm_w_ = static_cast<const __hip_bfloat16*>(p_qnorm);
    k_norm_w_ = static_cast<const __hip_bfloat16*>(p_knorm);
    qk_norm_max_abs_prod_ = compute_qk_norm_max_abs_prod_host(st, keys.q_norm_weight, keys.k_norm_weight);

    if (!load_tiled_i8_linear(st, keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, keys.qkv_quant, 256,
                              weight_arena, scratch_arena, stage_ptr, streamer, init_stream, preswizzle, qkv_w_, err)) return false;
    if (!load_tiled_i8_linear(st, keys.out_weight, keys.out_scale, keys.out_bias, keys.out_quant, 256,
                              weight_arena, scratch_arena, stage_ptr, streamer, init_stream, preswizzle, out_w_, err)) return false;
    fc1_interleaved_ = false;
    if (!load_tiled_i8_linear(st, keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, keys.fc1_quant, 256,
                              weight_arena, scratch_arena, stage_ptr, streamer, init_stream, preswizzle, fc1_w_, err,
                              /*interleave_gate_up=*/interleave_fc1, /*out_interleaved=*/&fc1_interleaved_)) return false;
    if (!load_tiled_i8_linear(st, keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, keys.fc2_quant, 256,
                              weight_arena, scratch_arena, stage_ptr, streamer, init_stream, preswizzle, fc2_w_, err)) return false;

    if (alloc_adaln_slots) {
        // Dual-buffer row-major AdaLN slots (0 and 1) for high-BW GEMV + async H2D DMA
        adaln_layout_ = compute_adaln_packet_layout(cfg);
        const int16_t adaln_group = detect_convrot_group(st, keys.adaln_quant, 64);
        const auto& ew = st.at(keys.adaln_weight);
        const auto& es = st.at(keys.adaln_scale);
        const auto& eb = st.at(keys.adaln_bias);

        for (int s = 0; s < 2; ++s) {
            adaln_slot_base_[s] = static_cast<uint8_t*>(weight_arena.alloc(adaln_layout_.total_bytes, 256));
            if (!adaln_slot_base_[s]) {
                if (err) *err = "Weight StaticArena OOM allocating AdaLN dual slot";
                return false;
            }
            adaln_slots_[s] = QuantWeightView{
                reinterpret_cast<const int8_t*>(adaln_slot_base_[s] + adaln_layout_.qdata_off),
                reinterpret_cast<const float*>(adaln_slot_base_[s] + adaln_layout_.scale_off),
                reinterpret_cast<const __hip_bfloat16*>(adaln_slot_base_[s] + adaln_layout_.bias_off),
                cfg.adaln_out_features,
                cfg.adaln_in_dim,
                adaln_group,
                false,
                false
            };
        }

        // Populate slot 0 initially
        if (streamer != nullptr) {
            WeightStreamItem iq{ew.host_ptr, adaln_slot_base_[0] + adaln_layout_.qdata_off, adaln_layout_.qdata_bytes, false, 0, 0, false};
            WeightStreamItem is{es.host_ptr, adaln_slot_base_[0] + adaln_layout_.scale_off, adaln_layout_.scale_bytes, false, 0, 0, false};
            WeightStreamItem ib{eb.host_ptr, adaln_slot_base_[0] + adaln_layout_.bias_off,  adaln_layout_.bias_bytes,  false, 0, 0, false};
            if (!streamer->enqueue(iq, err) || !streamer->enqueue(is, err) || !streamer->enqueue(ib, err)) {
                return false;
            }
        } else {
            if (!stage_ptr->h2d(adaln_slot_base_[0] + adaln_layout_.qdata_off, ew.host_ptr, adaln_layout_.qdata_bytes, init_stream) ||
                !stage_ptr->h2d(adaln_slot_base_[0] + adaln_layout_.scale_off, es.host_ptr, adaln_layout_.scale_bytes, init_stream) ||
                !stage_ptr->h2d(adaln_slot_base_[0] + adaln_layout_.bias_off,  eb.host_ptr, adaln_layout_.bias_bytes,  init_stream)) {
                if (err) *err = "Pinned H2D failed populating initial AdaLN slot 0";
                return false;
            }
        }
        active_adaln_slot_ = 0;
    } else {
        adaln_layout_ = H3AdaLNPacketLayout{};
        adaln_slot_base_[0] = nullptr;
        adaln_slot_base_[1] = nullptr;
        adaln_slots_[0] = QuantWeightView{};
        adaln_slots_[1] = QuantWeightView{};
        active_adaln_slot_ = 0;
    }

    if (streamer == nullptr) {
        if (hipStreamSynchronize(init_stream) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed at end of load_weights";
            return false;
        }
    }
    return true;
}

bool H3DiTBlock::set_fc1_interleaved(bool enable, hipStream_t stream) {
    if (enable == fc1_interleaved_) {
        return true;
    }
    if (!fc1_w_.qdata || !fc1_w_.weight_tiled || (fc1_w_.N & 255) != 0 || (fc1_w_.K & 63) != 0) {
        return !enable;
    }
    kernels::launch_interleave_btiled_gate_up_64_inplace(
        const_cast<int8_t*>(fc1_w_.qdata), fc1_w_.N, fc1_w_.K, /*inverse=*/!enable, stream,
        const_cast<float*>(fc1_w_.scale), const_cast<__hip_bfloat16*>(fc1_w_.bias));
    fc1_interleaved_ = enable;
    return true;
}

int32_t H3DiTBlock::resolve_mlp_chunk_tokens(int32_t max_s, int32_t mlp_chunk_tokens) noexcept {
    if (max_s <= 0) return 0;
    if (mlp_chunk_tokens > 0) {
        int32_t aligned = ((mlp_chunk_tokens + 127) / 128) * 128;
        return (aligned >= max_s) ? 0 : aligned;
    }
    // Auto policy: unchunked for standard <= 48K tokens; >= 32768-token chunk baseline for long sequences
    // (further expanded up to 73216 in compute_block_ws_layout within existing slab0 budget at 0 extra VRAM).
    return (max_s > kLongSeqAttnThreshold) ? std::min<int32_t>(max_s, 32768) : 0;
}

int32_t H3DiTBlock::resolve_attn_chunk_tokens(int32_t seq_len) noexcept {
    if (seq_len <= 0) return 0;
    if (seq_len <= kLongSeqAttnThreshold) return seq_len;
    const int32_t n_chunks = (seq_len + kLongSeqBalancedChunkMax - 1) / kLongSeqBalancedChunkMax;
    const int32_t raw_chunk = (seq_len + n_chunks - 1) / n_chunks;
    int32_t balanced = ((raw_chunk + 255) / 256) * 256;
    if (balanced > kLongSeqBalancedChunkMax) balanced = kLongSeqBalancedChunkMax;
    if (balanced < 256) balanced = 256;
    return std::min(seq_len, balanced);
}

int32_t H3DiTBlock::resolve_ho_q_chunk_tokens(int32_t seq_len, bool ctrl_active) noexcept {
    if (seq_len <= 0) return 0;
    if (seq_len <= kLongSeqAttnThreshold) return seq_len;
    // Wave 2-A Plan 4B: 2 balanced Q super-chunks (e.g. 74,240 @ 243f).
    // For S > 170k (362f, S~220k), align ho_q_chunk to the 36,864 MALL sub-chunk
    // (-1,001 MiB slab0) so 1.00x Norm1 stays enabled strictly within 28 GiB Stage B budget.
    // Guardrail for S > 150k + P2-CN: cap ho_q_chunk to 65536.
    const int32_t half = (seq_len + 1) / 2;
    int32_t aligned = ((half + 255) / 256) * 256;
    if (seq_len > 170000 && aligned > 36864) {
        aligned = 36864;
    } else if (ctrl_active && seq_len > 150000 && aligned > 65536) {
        aligned = 65536;
    }
    if (aligned < 256) aligned = 256;
    return std::min(seq_len, aligned);
}

int32_t H3DiTBlock::resolve_ho_q_sub_chunk_tokens(int32_t seq_len, int32_t q_chunk_tokens) noexcept {
    if (q_chunk_tokens <= 0) return 0;
    if (seq_len > 170000 && q_chunk_tokens > 36864) {
        return 36864;
    }
    return q_chunk_tokens;
}

H3BlockWsPlanSummary H3DiTBlock::plan_workspace_summary(
    const H3Config& cfg,
    int32_t max_s,
    int32_t max_m,
    int32_t mlp_chunk_tokens,
    bool alloc_adaln_ws,
    int32_t n_modalities,
    int32_t exact_stride_cap,
    bool preserve_spark_mask,
    bool ctrl_active) noexcept
{
    const BlockWsLayout l = compute_block_ws_layout(
        cfg, max_s, max_m, mlp_chunk_tokens, alloc_adaln_ws, n_modalities,
        exact_stride_cap, preserve_spark_mask, ctrl_active);
    H3BlockWsPlanSummary s{};
    s.chunked_attn          = l.chunked_attn;
    s.use_head_outer_1x     = l.use_head_outer_1x;
    s.ho_cache_norm1_full   = l.ho_cache_norm1_full;
    s.mlp_chunk_tokens      = (l.chunk_s >= max_s) ? 0 : l.chunk_s;
    s.attn_chunk_tokens     = l.attn_chunk;
    s.ho_q_chunk_tokens     = l.ho_q_chunk;
    s.ho_q_sub_chunk_tokens = l.ho_q_sub_chunk;
    s.ho_kv_micro_chunk     = l.ho_kv_micro;
    s.slab0_bytes           = l.slab0_bytes;
    s.slab1_bytes           = l.slab1_bytes;
    s.total_bytes           = l.total_bytes;
    return s;
}

size_t H3DiTBlock::workspace_bytes(
    const H3Config& cfg,
    int32_t max_s,
    int32_t max_m,
    int32_t mlp_chunk_tokens,
    bool alloc_adaln_ws,
    int32_t n_modalities,
    int32_t exact_stride_cap,
    bool preserve_spark_mask,
    bool ctrl_active)
{
    return compute_block_ws_layout(
               cfg, max_s, max_m, mlp_chunk_tokens, alloc_adaln_ws, n_modalities,
               exact_stride_cap, preserve_spark_mask, ctrl_active)
        .total_bytes;
}

size_t H3DiTBlock::workspace_bytes(
    int32_t max_s,
    int32_t max_m,
    int32_t mlp_chunk_tokens,
    bool alloc_adaln_ws,
    int32_t exact_stride_cap,
    bool preserve_spark_mask,
    bool ctrl_active) const
{
    return workspace_bytes(
        cfg_, max_s, max_m, mlp_chunk_tokens, alloc_adaln_ws, n_modalities_,
        exact_stride_cap, preserve_spark_mask, ctrl_active);
}

bool H3DiTBlock::allocate_workspace(
    StaticArena& act_arena,
    int32_t max_s,
    int32_t max_m,
    H3BlockWorkspace& ws,
    std::string* err,
    int32_t mlp_chunk_tokens,
    bool alloc_adaln_ws,
    int32_t exact_stride_cap,
    bool preserve_spark_mask,
    bool ctrl_active) const
{
    const BlockWsLayout l = compute_block_ws_layout(
        cfg_, max_s, max_m, mlp_chunk_tokens, alloc_adaln_ws, n_modalities_,
        exact_stride_cap, preserve_spark_mask, ctrl_active);

    ws = H3BlockWorkspace{};
    ws.max_s = max_s;
    ws.max_m = max_m;
    ws.mlp_chunk_tokens = (l.chunk_s >= max_s) ? 0 : l.chunk_s;
    ws.attn_chunk_tokens = l.attn_chunk;
    ws.fc1_row_stride = l.fc1_row_stride;
    ws.exact_stride_cap = l.exact_stride_cap;
    ws.chunked_attn = l.chunked_attn;
    ws.preserve_spark_mask = l.preserve_spark_mask;
    ws.use_paired_swiglu = use_paired_swiglu_;
    ws.use_head_outer_1x = l.use_head_outer_1x;
    ws.ho_q_chunk_tokens = l.ho_q_chunk;
    ws.ho_q_sub_chunk_tokens = l.ho_q_sub_chunk;
    ws.ho_kv_micro_chunk = l.ho_kv_micro;
    ws.ho_hm_stride_rows = l.ho_hm_stride_rows;
    ws.ho_slack_bytes = l.ho_slack_bytes;
    ws.ho_slab0_bytes = l.slab0_bytes;
    ws.ho_slab1_bytes = l.slab1_bytes;
    ws.chunked_spark_stride = l.chunked_spark_stride;

    uint8_t* mod_base = nullptr;
    if (alloc_adaln_ws) {
        ws.t_q_i8 = static_cast<int8_t*>(act_arena.alloc(static_cast<size_t>(max_m) * static_cast<size_t>(cfg_.adaln_in_dim), 256));
        ws.t_scale_f32 = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * sizeof(float), 256));
        ws.adaln_raw_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_m) * static_cast<size_t>(cfg_.adaln_out_features) * sizeof(__hip_bfloat16), 256));

        mod_base = static_cast<uint8_t*>(act_arena.alloc(6 * l.one_mod_bytes, 256));
        if (mod_base) {
            ws.shift_msa = reinterpret_cast<__hip_bfloat16*>(mod_base + 0 * l.one_mod_bytes);
            ws.scale_msa = reinterpret_cast<__hip_bfloat16*>(mod_base + 1 * l.one_mod_bytes);
            ws.gate_msa  = reinterpret_cast<__hip_bfloat16*>(mod_base + 2 * l.one_mod_bytes);
            ws.shift_mlp = reinterpret_cast<__hip_bfloat16*>(mod_base + 3 * l.one_mod_bytes);
            ws.scale_mlp = reinterpret_cast<__hip_bfloat16*>(mod_base + 4 * l.one_mod_bytes);
            ws.gate_mlp  = reinterpret_cast<__hip_bfloat16*>(mod_base + 5 * l.one_mod_bytes);
        }
    }

    ws.act_scale_f32 = static_cast<float*>(act_arena.alloc(l.act_scale_bytes, 256));
    if (l.ho_norm1_scale_bytes > 0) {
        ws.ho_norm1_scale_f32 = static_cast<float*>(act_arena.alloc(l.ho_norm1_scale_bytes, 256));
    }
    ws.lora_tmp_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(l.lora_tmp_bytes, 256));
    ws.lora_tmp_elems = ws.lora_tmp_bf16 ? (l.lora_tmp_bytes / sizeof(__hip_bfloat16)) : 0ull;

    auto* slab0 = static_cast<uint8_t*>(act_arena.alloc(l.slab0_bytes, 256));
    if (slab0) {
        if (l.chunked_attn) {
            // Long-seq slab0:
            //   Legacy/ControlNet: [kv_workspace | qkv_chunk_or_stage_k | max(q_chunk_ws, act_q_i8)]
            //   Wave 2-A Head-Outer: [kv_ws(false) | slack+hm_bf16 or q_super_bf16 | norm1_q_i8 or act_q_i8]
            //   aliases [fc1_bf16 | mlp_act_q_i8] and [proj_out_bf16 | act_q_i8].
            ws.attn_workspace = slab0;
            ws.qkv_bf16       = reinterpret_cast<__hip_bfloat16*>(slab0 + l.kv_ws_bytes);
            ws.stage_k_bf16   = l.use_stage_k
                                    ? reinterpret_cast<__hip_bfloat16*>(slab0 + l.kv_ws_bytes)
                                    : nullptr;
            ws.proj_out_bf16  = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.fc1_bf16       = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.act_q_i8       = reinterpret_cast<int8_t*>(slab0 + l.slab0_bytes - l.act_q_bytes);
            ws.mlp_act_q_i8   = reinterpret_cast<int8_t*>(slab0 + l.slab0_bytes - l.mlp_act_q_bytes);
            if (l.use_head_outer_1x) {
                ws.ho_slab0_base = slab0;
                ws.ho_norm1_q_i8 = l.ho_cache_norm1_full
                                       ? reinterpret_cast<int8_t*>(slab0 + l.slab0_bytes - l.ho_norm1_q_bytes)
                                       : nullptr;
            }
        } else {
            // Standard slab0: [qkv_bf16 | attn_workspace] aliases [fc1_bf16 | mlp_act_q_i8]
            ws.qkv_bf16       = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.attn_workspace = slab0 + l.attn_ws_off;
            ws.proj_out_bf16  = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.fc1_bf16       = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.act_q_i8       = reinterpret_cast<int8_t*>(slab0 + l.slab0_bytes - l.act_q_bytes);
            ws.mlp_act_q_i8   = reinterpret_cast<int8_t*>(slab0 + l.slab0_bytes - l.mlp_act_q_bytes);
        }
    }

    auto* slab1 = static_cast<uint8_t*>(act_arena.alloc(l.slab1_bytes, 256));
    if (slab1) {
        ws.attn_out_bf16 = reinterpret_cast<__hip_bfloat16*>(slab1);
        ws.mlp_out_bf16  = reinterpret_cast<__hip_bfloat16*>(slab1);
        if (l.use_head_outer_1x) {
            ws.ho_slab1_base   = slab1;
            ws.ho_kv_stats_aux = slab1;
            ws.ho_q_workspace  = slab1 + l.ho_kv_stats_aux_bytes;
        }
    }

    if (l.chunked_attn && l.preserve_spark_mask) {
        ws.chunked_spark_exact_idx = static_cast<uint16_t*>(act_arena.alloc(l.chunked_mask_idx_bytes, 256));
        ws.chunked_spark_exact_cnt = static_cast<int32_t*>(act_arena.alloc(l.chunked_mask_cnt_bytes, 256));
    }

    const bool adaln_ok = !alloc_adaln_ws || (ws.t_q_i8 && ws.t_scale_f32 && ws.adaln_raw_bf16 && mod_base);
    const bool mask_ok = !(l.chunked_attn && l.preserve_spark_mask) ||
                         (ws.chunked_spark_exact_idx && ws.chunked_spark_exact_cnt);
    const bool ho_norm1_ok = (l.ho_norm1_scale_bytes == 0) || (ws.ho_norm1_scale_f32 != nullptr);
    if (!adaln_ok || !ws.act_scale_f32 || !ho_norm1_ok || !ws.lora_tmp_bf16 || !slab0 || !slab1 || !mask_ok) {
        if (err) *err = "Activation StaticArena OOM in allocate_workspace";
        return false;
    }
    return true;
}

bool H3DiTBlock::prefetch_adaln_async(
    const void* pinned_host_packet,
    int slot_idx,
    hipStream_t dma_stream)
{
    const int s = (slot_idx & 1);
    if (!adaln_slot_base_[s] || !pinned_host_packet || adaln_layout_.total_bytes == 0) {
        return false;
    }
    return hipMemcpyAsync(
               adaln_slot_base_[s],
               pinned_host_packet,
               adaln_layout_.total_bytes,
               hipMemcpyHostToDevice,
               dma_stream) == hipSuccess;
}

bool H3DiTBlock::forward_adaln(
    const __hip_bfloat16* t_emb_bf16,
    int32_t M,
    const H3BlockWorkspace& ws,
    hipStream_t compute_stream) const
{
    if (M <= 0 || M > ws.max_m || !ws.t_q_i8 || !ws.adaln_raw_bf16 || !ws.shift_msa) {
        return false;
    }
    const int32_t hidden = cfg_.hidden_size;
    const auto& adaln_w  = adaln_slots_[active_adaln_slot_];
    if (!adaln_w.qdata) {
        return false;
    }

    // 1. Unpruned AdaLN: SiLU + ConvRot(G=64) + Quant -> Row-major INT8 GEMV/GEMM -> 6-way BF16 split
    kernels::launch_convrot_quant_i8(
        t_emb_bf16, ws.t_q_i8, ws.t_scale_f32,
        M, cfg_.adaln_in_dim, adaln_w.convrot_group,
        /*apply_silu=*/true, /*tiled_a=*/false, compute_stream);
    kernels::launch_gemm_i8_bf16(
        ws.t_q_i8, adaln_w, ws.t_scale_f32, ws.adaln_raw_bf16,
        M, /*a_tiled=*/false, compute_stream);

    // Pure-compute BF16 6-way AdaLN split (0 SDMA contention, 1 launch instead of 6 hipMemcpy2DAsync)
    const int32_t mod_rows = M * n_modalities_;
    launch_split_adaln_6_bf16(
        ws.adaln_raw_bf16,
        ws.shift_msa, ws.scale_msa, ws.gate_msa,
        ws.shift_mlp, ws.scale_mlp, ws.gate_mlp,
        mod_rows, hidden, compute_stream);
    return true;
}

bool H3DiTBlock::forward_qkv_rope(
    const __hip_bfloat16* x_in_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    const H3BlockWorkspace& ws,
    hipStream_t compute_stream,
    int32_t q_row_start) const
{
    if (ws.chunked_attn || S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S || (q_row_start & 127) != 0) {
        return false;
    }
    const int32_t S_act    = S - q_row_start;
    const int32_t hidden   = cfg_.hidden_size;
    const int32_t H        = cfg_.num_heads;
    const int32_t D        = cfg_.head_dim;
    const int32_t inner    = H * D;
    const int32_t half_rot = cfg_.rot_dim / 2;

    const __hip_bfloat16* x_act = x_in_bf16 + static_cast<int64_t>(q_row_start) * hidden;
    __hip_bfloat16* qkv_act     = ws.qkv_bf16 + static_cast<int64_t>(q_row_start) * 3 * inner;
    const float* cos_act        = cos_f32 + static_cast<int64_t>(q_row_start) * half_rot;
    const float* sin_act        = sin_f32 + static_cast<int64_t>(q_row_start) * half_rot;

    // 2. Norm1 + Segmented AdaLN Modulation + ConvRot(G=256) + Rowwise INT8 Quant -> QKV GEMM
    kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
        x_act, norm1_w_, ws.shift_msa, ws.scale_msa,
        segments_dev, n_segments,
        ws.act_q_i8, ws.act_scale_f32,
        S_act, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
        /*tiled_a=*/true, compute_stream, /*row_offset=*/q_row_start,
        /*preswizzle_a=*/qkv_w_.weight_preswizzled);
    const bool qkv_lora_fused = run_gemm_maybe_rot_lora(
        ws.act_q_i8, qkv_w_, qkv_lora_, ws, qkv_act, S_act, compute_stream);
    if (!qkv_lora_fused && qkv_lora_.active()) {
        kernels::launch_lora_bypass_rmsnorm_mod_bf16(
            x_act, norm1_w_, ws.shift_msa, ws.scale_msa,
            segments_dev, n_segments, qkv_lora_,
            ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), qkv_act,
            S_act, cfg_.norm_eps, compute_stream, /*row_offset=*/q_row_start);
    }

    // 3. Fused Per-Head QK RMSNorm + Partial Split-Half RoPE (in-place on packed QKV)
    kernels::launch_qk_rmsnorm_rope_split_half_inplace(
        qkv_act, q_norm_w_, k_norm_w_, cos_act, sin_act,
        S_act, H, D, cfg_.rot_dim, cfg_.qk_norm_eps, compute_stream);
    return true;
}

bool H3DiTBlock::forward_attn_mlp(
    __hip_bfloat16* x_inout_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int32_t S,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    hipStream_t compute_stream,
    int32_t q_row_start,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const kernels::SparkExecOpts* spark_opts) const
{
    if (ws.chunked_attn || S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S || (q_row_start & 127) != 0) {
        return false;
    }
    const int32_t S_act  = S - q_row_start;
    const int32_t hidden = cfg_.hidden_size;
    const int32_t H      = cfg_.num_heads;
    const int32_t D      = cfg_.head_dim;
    const int32_t inner  = H * D;
    const int32_t ffn    = cfg_.ffn_size;

    kernels::SparkExecOpts eff_opts = spark_opts ? *spark_opts : kernels::SparkExecOpts{};
    if (eff_opts.exact_stride_cap <= 0 && ws.exact_stride_cap > 0) {
        eff_opts.exact_stride_cap = ws.exact_stride_cap;
    }
    if (eff_opts.reuse_exact_mask && !ws.preserve_spark_mask) {
        eff_opts.reuse_exact_mask = false;
    }

    // 4. Native gfx1201 Wave32 WMMA Attention (Dense or Spark/Sol)
    const kernels::AttnQKVDesc qkv_desc{
        ws.qkv_bf16,
        ws.qkv_bf16 + inner,
        ws.qkv_bf16 + 2 * inner,
        3 * static_cast<int64_t>(inner)
    };
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (use_spark) {
        kernels::launch_attn_spark_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, H, D, attn_scale, spark_topk, spark_sink_kv0, spark_sink_kv1,
            /*include_tail=*/true, compute_stream, q_row_start, &eff_opts);
    } else {
        kernels::launch_attn_dense_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, H, D, attn_scale, compute_stream, q_row_start, &eff_opts);
    }

    // 5. Out Projection + Fused Segmented Gated Residual 1 (on [q_row_start, S))
    const __hip_bfloat16* attn_out_act = ws.attn_out_bf16 + static_cast<int64_t>(q_row_start) * inner;
    __hip_bfloat16* x_act = x_inout_bf16 + static_cast<int64_t>(q_row_start) * hidden;

    kernels::launch_convrot_quant_i8(
        attn_out_act, ws.act_q_i8, ws.act_scale_f32,
        S_act, inner, out_w_.convrot_group,
        /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
        /*in_row_stride_elems=*/0, /*preswizzle_a=*/out_w_.weight_preswizzled);
    const kernels::GemmFusedGatedResidualDesc out_res{
        x_act, ws.gate_msa, segments_dev, n_segments, /*row_offset=*/q_row_start
    };
    const bool out_lora_fused = run_gemm_maybe_rot_lora(
        ws.act_q_i8, out_w_, out_lora_, ws, nullptr, S_act, compute_stream, &out_res);
    if (!out_lora_fused && out_lora_.active()) {
        kernels::launch_lora_bypass_plain_bf16(
            attn_out_act, out_lora_,
            reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), nullptr,
            S_act, compute_stream, 0, 0, &out_res);
    }

    // 6-7. Row-chunked (or unchunked) MLP: Norm2 + Mod + ConvRot(G=256) + Quant -> FC1 -> SwiGLU + ConvRot -> FC2 + Res2
    const int32_t chunk_s = (ws.mlp_chunk_tokens <= 0 || ws.mlp_chunk_tokens >= S_act)
                                ? S_act
                                : ws.mlp_chunk_tokens;
    const bool fc1_paired_lora_ok = can_run_paired_fc1_rot_lora(fc1_w_, fc1_lora_, ws, chunk_s);
    const bool run_paired =
        (!fc1_lora_.active() || fc1_paired_lora_ok) &&
        (use_paired_swiglu_ || ws.use_paired_swiglu) &&
        fc1_w_.weight_tiled &&
        (ffn > 0) && ((ffn & 127) == 0) &&
        ((hidden & 63) == 0) &&
        (fc1_w_.N == 2 * ffn);
    const int64_t fc1_stride = (ws.fc1_row_stride >= 2 * ffn)
                                   ? static_cast<int64_t>(ws.fc1_row_stride)
                                   : static_cast<int64_t>(2 * ffn);
    const int64_t mid_stride = ((ffn % 4096) == 0)
                                   ? static_cast<int64_t>(ffn + 128)
                                   : static_cast<int64_t>(ffn);

    int8_t* mlp_act_q = ws.mlp_act_q_i8 ? ws.mlp_act_q_i8 : ws.act_q_i8;
    for (int32_t r0 = q_row_start; r0 < S; r0 += chunk_s) {
        const int32_t c_len = std::min(chunk_s, S - r0);
        __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;

        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
            segments_dev, n_segments,
            mlp_act_q, ws.act_scale_f32,
            c_len, hidden, fc1_w_.convrot_group, cfg_.norm_eps,
            /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
            /*preswizzle_a=*/fc1_w_.weight_preswizzled);

        if (run_paired) {
            run_paired_swiglu_fc1(
                mlp_act_q, fc1_w_, fc1_lora_, ws, c_len, mid_stride,
                fc1_interleaved_, /*nt_store_out=*/(chunk_s >= 16384),
                fc1_paired_lora_ok, compute_stream);
            kernels::launch_convrot_quant_i8(
                ws.fc1_bf16, mlp_act_q, ws.act_scale_f32,
                c_len, ffn, fc2_w_.convrot_group,
                /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
                /*in_row_stride_elems=*/mid_stride,
                /*preswizzle_a=*/fc2_w_.weight_preswizzled);
        } else {
            const bool fc1_lora_fused = (!fc1_interleaved_) && run_gemm_maybe_rot_lora(
                mlp_act_q, fc1_w_, fc1_lora_, ws, ws.fc1_bf16, c_len, compute_stream, nullptr, fc1_stride);
            if (fc1_interleaved_) {
                kernels::launch_gemm_i8_bf16(
                    mlp_act_q, fc1_w_, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/true, compute_stream, nullptr,
                    /*a_preswizzled=*/fc1_w_.weight_preswizzled,
                    /*out_row_stride_elems=*/fc1_stride);
                kernels::launch_deinterleave_bf16_rows_64_inplace(
                    ws.fc1_bf16, c_len, ffn, fc1_stride, compute_stream);
            }
            if (!fc1_lora_fused && fc1_lora_.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
                    segments_dev, n_segments, fc1_lora_,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(mlp_act_q), ws.fc1_bf16,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0,
                    /*out_row_stride_elems=*/fc1_stride);
            }
            kernels::launch_fused_swiglu_convrot_quant_i8(
                ws.fc1_bf16, mlp_act_q, ws.act_scale_f32,
                c_len, ffn, fc2_w_.convrot_group,
                /*tiled_a=*/true, compute_stream,
                /*in_row_stride_elems=*/fc1_stride,
                /*preswizzle_a=*/fc2_w_.weight_preswizzled);
        }

        const kernels::GemmFusedGatedResidualDesc mlp_res{
            x_chunk, ws.gate_mlp, segments_dev, n_segments, /*row_offset=*/r0
        };
        const bool fc2_lora_fused = run_gemm_maybe_rot_lora(
            mlp_act_q, fc2_w_, fc2_lora_, ws, nullptr, c_len, compute_stream, &mlp_res);
        if (!fc2_lora_fused && fc2_lora_.active()) {
            if (run_paired) {
                kernels::launch_lora_bypass_plain_bf16(
                    ws.fc1_bf16, fc2_lora_,
                    reinterpret_cast<__hip_bfloat16*>(mlp_act_q), nullptr,
                    c_len, compute_stream, /*in_row_stride_elems=*/mid_stride, 0, &mlp_res);
            } else {
                kernels::launch_lora_bypass_swiglu_bf16(
                    ws.fc1_bf16, fc2_lora_,
                    reinterpret_cast<__hip_bfloat16*>(mlp_act_q), nullptr,
                    c_len, compute_stream, /*in_row_stride_elems=*/fc1_stride, 0, &mlp_res);
            }
        }
    }

    return true;
}

bool H3DiTBlock::forward_body_chunked_head_outer(
    __hip_bfloat16* x_inout_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    hipStream_t compute_stream,
    int32_t q_row_start,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const kernels::SparkExecOpts* spark_opts,
    int32_t q_row_end) const
{
    if (!ws.use_head_outer_1x || S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S ||
        !ws.ho_slab0_base || !ws.ho_slab1_base || !ws.ho_kv_stats_aux || !ws.ho_q_workspace) {
        return false;
    }
    const int32_t q_end_req = (q_row_end < 0 || q_row_end > S) ? S : q_row_end;
    if (q_end_req <= q_row_start) {
        return false;
    }
    const int32_t hidden   = cfg_.hidden_size;
    const int32_t H        = cfg_.num_heads;
    const int32_t D        = cfg_.head_dim;
    const int32_t inner    = H * D;
    const int32_t half_rot = cfg_.rot_dim / 2;
    if (D != kAttnD || (inner & 127) != 0) {
        return false;
    }

    const QuantWeightView w_q = slice_quant_weight_rows(qkv_w_, 0, inner);
    const QuantWeightView w_k = slice_quant_weight_rows(qkv_w_, inner, inner);
    const QuantWeightView w_v = slice_quant_weight_rows(qkv_w_, 2 * inner, inner);
    const kernels::LoraBypassView l_q = kernels::slice_lora_bypass_rows(qkv_lora_, 0, inner);
    const kernels::LoraBypassView l_k = kernels::slice_lora_bypass_rows(qkv_lora_, inner, inner);
    const kernels::LoraBypassView l_v = kernels::slice_lora_bypass_rows(qkv_lora_, 2 * inner, inner);
    if (!w_q.qdata || !w_k.qdata || !w_v.qdata) {
        return false;
    }

    const kernels::AttnKvWsOffsets ko = kernels::compute_attn_kv_ws_offsets(S, H, D);

    const int32_t kv_micro = std::max<int32_t>(
        256, (ws.ho_kv_micro_chunk > 0 ? (ws.ho_kv_micro_chunk & ~127) : 16512));
    const int32_t n_kv_chunks = (S + kv_micro - 1) / kv_micro;
    if (n_kv_chunks <= 0) {
        return false;
    }

    const int32_t q_super_cap = std::max<int32_t>(
        256, ws.ho_q_chunk_tokens > 0 ? (ws.ho_q_chunk_tokens & ~255) : resolve_ho_q_chunk_tokens(S));
    const size_t q_super_bytes = align256(
        static_cast<size_t>(std::min(S, q_super_cap)) * static_cast<size_t>(inner) * sizeof(__hip_bfloat16));

    uint8_t* slab0 = ws.ho_slab0_base;
    void* kv_workspace = slab0;
    __hip_bfloat16* q_super_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0 + ko.kv_ws_false_end);
    __hip_bfloat16* kv_row_buf = reinterpret_cast<__hip_bfloat16*>(ws.ho_q_workspace);

    const bool cache_norm1_full = (ws.ho_norm1_q_i8 != nullptr && ws.ho_norm1_scale_f32 != nullptr);
    const size_t ho_region0_end = ko.kv_ws_false_end + q_super_bytes;
    const uintptr_t slab0_lo = reinterpret_cast<uintptr_t>(slab0);
    const uintptr_t act_tail_lo = cache_norm1_full
                                      ? reinterpret_cast<uintptr_t>(ws.ho_norm1_q_i8)
                                      : reinterpret_cast<uintptr_t>(ws.act_q_i8);
    // Runtime non-overlap guard across Pass K, Pass V, and Pass Q.
    if (slab0_lo + ho_region0_end > act_tail_lo) {
        return false;
    }
    const size_t kv_row_bytes_need = align256(
        static_cast<size_t>(std::min(S, kv_micro)) * static_cast<size_t>(inner) * sizeof(__hip_bfloat16));
    const uintptr_t slab1_end = reinterpret_cast<uintptr_t>(ws.ho_slab1_base) + ws.ho_slab1_bytes;
    if (reinterpret_cast<uintptr_t>(kv_row_buf) + kv_row_bytes_need > slab1_end) {
        return false;
    }

    kernels::SparkExecOpts base_opts = spark_opts ? *spark_opts : kernels::SparkExecOpts{};
    if (base_opts.exact_stride_cap <= 0 && ws.exact_stride_cap > 0) {
        base_opts.exact_stride_cap = ws.exact_stride_cap;
    }
    base_opts.reuse_exact_mask = false;
    base_opts.kv_stats_aux_override = ws.ho_kv_stats_aux;
    // Strictly H=1 single-head L3-locked Head-Outer: measured batching (H=4/8) regressed
    // +6.3s..+8.0s by evicting single-head KV (38-54 MiB) out of 64 MiB L3.
    base_opts.ho_head_batch = 1;

    // 1. Optional 1.00x Norm1 full cache into ho_norm1_q_i8 (Case 3 243f & <= ~205k tokens)
    //    When qkv_lora_.rot_i8_active() fits in ws.lora_tmp_bf16 across all S rows, hoist
    //    Stage-1 lora_tmp_bf16 ONCE for Pass K, Pass V, and Pass Q (zero redundant Stage-1 GEMMs).
    bool qkv_lora_tmp_valid = false;
    if (cache_norm1_full) {
        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_inout_bf16, norm1_w_, ws.shift_msa, ws.scale_msa,
            segments_dev, n_segments,
            ws.ho_norm1_q_i8, ws.ho_norm1_scale_f32,
            S, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
            /*tiled_a=*/true, compute_stream, /*row_offset=*/0,
            /*preswizzle_a=*/qkv_w_.weight_preswizzled);
        if (qkv_lora_.rot_i8_active() &&
            qkv_w_.convrot_group == 256 &&
            ws.lora_tmp_bf16 != nullptr &&
            static_cast<size_t>(S) * static_cast<size_t>(qkv_lora_.R_pad) <= ws.lora_tmp_elems) {
            kernels::launch_lora_stage1_rot_i8(
                ws.ho_norm1_q_i8, ws.ho_norm1_scale_f32, qkv_lora_, ws.lora_tmp_bf16,
                S, /*a_tiled=*/true, compute_stream,
                /*a_preswizzled=*/qkv_w_.weight_preswizzled);
            qkv_lora_tmp_valid = true;
        }
    }

    auto run_proj_slice = [&](const QuantWeightView& w_slice,
                              const kernels::LoraBypassView& l_slice,
                              int32_t r0, int32_t c_len,
                              __hip_bfloat16* out_buf) {
        const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
        const int8_t* act_ptr = nullptr;
        H3BlockWorkspace sub_ws = ws;
        if (cache_norm1_full) {
            // r0 is 128-row aligned -> tiled_a offset is exact r0 * hidden bytes.
            act_ptr = ws.ho_norm1_q_i8 + static_cast<size_t>(r0) * static_cast<size_t>(hidden);
            sub_ws.act_scale_f32 = ws.ho_norm1_scale_f32 + r0;
        } else {
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_slice.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_slice.weight_preswizzled);
            act_ptr = ws.act_q_i8;
        }
        if (qkv_lora_tmp_valid) {
            const kernels::GemmFusedLoraDesc ldesc{
                ws.lora_tmp_bf16 + static_cast<size_t>(r0) * static_cast<size_t>(l_slice.R_pad),
                l_slice.b_pad_bf16,
                l_slice.R_pad
            };
            kernels::launch_gemm_i8_bf16_lora(
                act_ptr, w_slice, sub_ws.act_scale_f32, out_buf,
                c_len, /*a_tiled=*/true, compute_stream, nullptr,
                /*a_preswizzled=*/w_slice.weight_preswizzled, 0, &ldesc);
            return;
        }
        const bool lora_fused = run_gemm_maybe_rot_lora(
            act_ptr, w_slice, l_slice, sub_ws, out_buf, c_len, compute_stream);
        if (!lora_fused && l_slice.active()) {
            kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments, l_slice,
                ws.act_scale_f32, ws.lora_tmp_bf16, out_buf,
                c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
        }
    };

    if (cache_norm1_full) {
        const bool chunk_hoist_kv_lora =
            !qkv_lora_tmp_valid &&
            qkv_lora_.rot_i8_active() &&
            qkv_w_.convrot_group == 256 &&
            ws.lora_tmp_bf16 != nullptr &&
            static_cast<size_t>(std::min(kv_micro, S)) * static_cast<size_t>(qkv_lora_.R_pad) <= ws.lora_tmp_elems;
        if (chunk_hoist_kv_lora) {
            // Full-S lora_tmp didn't fit (e.g. stacked high-rank LoRA): share one Stage-1 per micro-chunk across K & V.
            for (int32_t ci = 0; ci < n_kv_chunks; ++ci) {
                const int32_t r0 = ci * kv_micro;
                const int32_t c_len = std::min(kv_micro, S - r0);
                const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
                const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;
                const int8_t* act_ptr = ws.ho_norm1_q_i8 + static_cast<size_t>(r0) * static_cast<size_t>(hidden);
                const float* scale_ptr = ws.ho_norm1_scale_f32 + r0;
                kernels::launch_lora_stage1_rot_i8(
                    act_ptr, scale_ptr, qkv_lora_, ws.lora_tmp_bf16,
                    c_len, /*a_tiled=*/true, compute_stream,
                    /*a_preswizzled=*/qkv_w_.weight_preswizzled);
                const kernels::GemmFusedLoraDesc ldesc_k{
                    ws.lora_tmp_bf16, l_k.b_pad_bf16, l_k.R_pad
                };
                kernels::launch_gemm_i8_bf16_lora(
                    act_ptr, w_k, scale_ptr, kv_row_buf,
                    c_len, /*a_tiled=*/true, compute_stream, nullptr,
                    /*a_preswizzled=*/w_k.weight_preswizzled, 0, &ldesc_k);
                kernels::launch_k_rmsnorm_rope_direct_quant_chunk(
                    kv_row_buf, static_cast<int64_t>(inner),
                    k_norm_w_, cos_chunk, sin_chunk,
                    r0, c_len, S,
                    kv_workspace, ws.ho_kv_stats_aux,
                    H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                    /*write_k_blk_mean=*/use_spark,
                    /*is_first_chunk=*/(ci == 0),
                    compute_stream);
                const kernels::GemmFusedLoraDesc ldesc_v{
                    ws.lora_tmp_bf16, l_v.b_pad_bf16, l_v.R_pad
                };
                kernels::launch_gemm_i8_bf16_lora(
                    act_ptr, w_v, scale_ptr, kv_row_buf,
                    c_len, /*a_tiled=*/true, compute_stream, nullptr,
                    /*a_preswizzled=*/w_v.weight_preswizzled, 0, &ldesc_v);
                kernels::launch_v_direct_quant_chunk(
                    kv_row_buf, static_cast<int64_t>(inner),
                    r0, c_len, S,
                    kv_workspace, ws.ho_kv_stats_aux,
                    H, D,
                    /*write_v_blk_sum=*/use_spark,
                    /*is_first_chunk=*/(ci == 0),
                    /*smooth_v=*/base_opts.smooth_v,
                    compute_stream);
            }
        } else {
            // 2. Pass K (1.00x w_k): K3 Zero-HM-Staging micro-chunked K GEMM -> direct RMSNorm+RoPE+quant into kv_workspace
            for (int32_t ci = 0; ci < n_kv_chunks; ++ci) {
                const int32_t r0 = ci * kv_micro;
                const int32_t c_len = std::min(kv_micro, S - r0);
                const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
                const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;
                run_proj_slice(w_k, l_k, r0, c_len, kv_row_buf);
                kernels::launch_k_rmsnorm_rope_direct_quant_chunk(
                    kv_row_buf, static_cast<int64_t>(inner),
                    k_norm_w_, cos_chunk, sin_chunk,
                    r0, c_len, S,
                    kv_workspace, ws.ho_kv_stats_aux,
                    H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                    /*write_k_blk_mean=*/use_spark,
                    /*is_first_chunk=*/(ci == 0),
                    compute_stream);
            }

            // 3. Pass V (1.00x w_v): K3 Zero-HM-Staging micro-chunked V GEMM -> direct quant into kv_workspace
            //    (k_blk_mean & v_blk_sum live in slab1 ho_kv_stats_aux)
            for (int32_t ci = 0; ci < n_kv_chunks; ++ci) {
                const int32_t r0 = ci * kv_micro;
                const int32_t c_len = std::min(kv_micro, S - r0);
                run_proj_slice(w_v, l_v, r0, c_len, kv_row_buf);
                kernels::launch_v_direct_quant_chunk(
                    kv_row_buf, static_cast<int64_t>(inner),
                    r0, c_len, S,
                    kv_workspace, ws.ho_kv_stats_aux,
                    H, D,
                    /*write_v_blk_sum=*/use_spark,
                    /*is_first_chunk=*/(ci == 0),
                    /*smooth_v=*/base_opts.smooth_v,
                    compute_stream);
            }
        }
    } else {
        // 2+3. Merged Pass K+V when !cache_norm1_full: run Norm1+ConvRot ONCE per micro-chunk
        //      into ws.act_q_i8 and reuse across both w_k and w_v (1.00x Norm1+ConvRot for K+V).
        //      Also hoist qkv_lora_ Stage-1 ONCE per micro-chunk across both K and V.
        for (int32_t ci = 0; ci < n_kv_chunks; ++ci) {
            const int32_t r0 = ci * kv_micro;
            const int32_t c_len = std::min(kv_micro, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_k.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_k.weight_preswizzled);
            const bool kv_shared_rot_lora =
                qkv_lora_.rot_i8_active() &&
                w_k.convrot_group == 256 &&
                w_v.convrot_group == 256 &&
                w_v.weight_preswizzled == w_k.weight_preswizzled &&
                ws.lora_tmp_bf16 != nullptr &&
                static_cast<size_t>(c_len) * static_cast<size_t>(qkv_lora_.R_pad) <= ws.lora_tmp_elems;
            if (kv_shared_rot_lora) {
                kernels::launch_lora_stage1_rot_i8(
                    ws.act_q_i8, ws.act_scale_f32, qkv_lora_, ws.lora_tmp_bf16,
                    c_len, /*a_tiled=*/true, compute_stream,
                    /*a_preswizzled=*/w_k.weight_preswizzled);
                const kernels::GemmFusedLoraDesc ldesc_k{
                    ws.lora_tmp_bf16, l_k.b_pad_bf16, l_k.R_pad
                };
                kernels::launch_gemm_i8_bf16_lora(
                    ws.act_q_i8, w_k, ws.act_scale_f32, kv_row_buf,
                    c_len, /*a_tiled=*/true, compute_stream, nullptr,
                    /*a_preswizzled=*/w_k.weight_preswizzled, 0, &ldesc_k);
                kernels::launch_k_rmsnorm_rope_direct_quant_chunk(
                    kv_row_buf, static_cast<int64_t>(inner),
                    k_norm_w_, cos_chunk, sin_chunk,
                    r0, c_len, S,
                    kv_workspace, ws.ho_kv_stats_aux,
                    H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                    /*write_k_blk_mean=*/use_spark,
                    /*is_first_chunk=*/(ci == 0),
                    compute_stream);
                const kernels::GemmFusedLoraDesc ldesc_v{
                    ws.lora_tmp_bf16, l_v.b_pad_bf16, l_v.R_pad
                };
                kernels::launch_gemm_i8_bf16_lora(
                    ws.act_q_i8, w_v, ws.act_scale_f32, kv_row_buf,
                    c_len, /*a_tiled=*/true, compute_stream, nullptr,
                    /*a_preswizzled=*/w_v.weight_preswizzled, 0, &ldesc_v);
            } else {
                const bool lk_fused = run_gemm_maybe_rot_lora(
                    ws.act_q_i8, w_k, l_k, ws, kv_row_buf, c_len, compute_stream);
                if (!lk_fused && l_k.active()) {
                    kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                        x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                        segments_dev, n_segments, l_k,
                        ws.act_scale_f32, ws.lora_tmp_bf16, kv_row_buf,
                        c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
                }
                kernels::launch_k_rmsnorm_rope_direct_quant_chunk(
                    kv_row_buf, static_cast<int64_t>(inner),
                    k_norm_w_, cos_chunk, sin_chunk,
                    r0, c_len, S,
                    kv_workspace, ws.ho_kv_stats_aux,
                    H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                    /*write_k_blk_mean=*/use_spark,
                    /*is_first_chunk=*/(ci == 0),
                    compute_stream);

                if ((!lk_fused && l_k.active()) ||
                    w_v.convrot_group != w_k.convrot_group ||
                    w_v.weight_preswizzled != w_k.weight_preswizzled) {
                    kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                        x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                        segments_dev, n_segments,
                        ws.act_q_i8, ws.act_scale_f32,
                        c_len, hidden, w_v.convrot_group, cfg_.norm_eps,
                        /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                        /*preswizzle_a=*/w_v.weight_preswizzled);
                }
                const bool lv_fused = run_gemm_maybe_rot_lora(
                    ws.act_q_i8, w_v, l_v, ws, kv_row_buf, c_len, compute_stream);
                if (!lv_fused && l_v.active()) {
                    kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                        x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                        segments_dev, n_segments, l_v,
                        ws.act_scale_f32, ws.lora_tmp_bf16, kv_row_buf,
                        c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
                }
            }
            kernels::launch_v_direct_quant_chunk(
                kv_row_buf, static_cast<int64_t>(inner),
                r0, c_len, S,
                kv_workspace, ws.ho_kv_stats_aux,
                H, D,
                /*write_v_blk_sum=*/use_spark,
                /*is_first_chunk=*/(ci == 0),
                /*smooth_v=*/base_opts.smooth_v,
                compute_stream);
        }
    }

    // 4. Pass Q (1.00x w_q, balanced super-chunks): w_q -> in-place Head-Outer L3 Attn -> OutProj + Res1
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int32_t lora_max_rows = (ws.lora_tmp_elems >= 128ull)
                                      ? static_cast<int32_t>((ws.lora_tmp_elems / 128ull) & ~size_t(127u))
                                      : kv_micro;
    const int32_t q_align = use_spark ? 64 : 128;
    const int32_t q_start_align = (use_spark && !cache_norm1_full) ? 64 : 128;
    const int32_t q_act_start = (q_row_start > 0) ? ((q_row_start / q_start_align) * q_start_align) : 0;
    const int32_t q_act_end   = (q_end_req >= S) ? S : std::min(S, ((q_end_req + q_align - 1) / q_align) * q_align);

    for (int32_t sc0 = 0; sc0 < S; sc0 += q_super_cap) {
        const int32_t sc1 = std::min(sc0 + q_super_cap, S);
        if (sc1 <= q_act_start || sc0 >= q_act_end) {
            continue;
        }
        const int32_t q0 = std::max(sc0, q_act_start);
        const int32_t q1 = std::min(sc1, q_act_end);
        const int32_t q_len = q1 - q0;
        const int32_t qb0 = q0 / kAttnBr;
        const int32_t nq_chunk = (q_len + kAttnBr - 1) / kAttnBr;
        const float* cos_chunk = cos_f32 + static_cast<int64_t>(q0) * half_rot;
        const float* sin_chunk = sin_f32 + static_cast<int64_t>(q0) * half_rot;

        // 4a. w_q into q_super_bf16 [q_len, inner]: 1-shot when full Norm1 is cached (0 redundant w_q reads)
        int32_t q_gemm_step = cache_norm1_full
                                  ? q_len
                                  : std::max<int32_t>(kv_micro, ws.attn_chunk_tokens > 0 ? (ws.attn_chunk_tokens & ~127) : kv_micro);
        if (!qkv_lora_tmp_valid && l_q.active() && lora_max_rows > 0 && q_gemm_step > lora_max_rows) {
            q_gemm_step = lora_max_rows;
        }
        for (int32_t off = 0; off < q_len; off += q_gemm_step) {
            const int32_t c_len = std::min(q_gemm_step, q_len - off);
            run_proj_slice(
                w_q, l_q, q0 + off, c_len,
                q_super_bf16 + static_cast<int64_t>(off) * inner);
        }

        // 4b. Translate global SparkExecOpts row/qb ranges into super-chunk-local coordinates
        kernels::SparkExecOpts chunk_opts = base_opts;
        chunk_opts.ho_q_sub_chunk = ws.ho_q_sub_chunk_tokens;
        if (base_opts.boundary_qb >= 0) {
            const int32_t rel_qb = base_opts.boundary_qb - qb0;
            chunk_opts.boundary_qb = (rel_qb >= 0 && rel_qb < nq_chunk) ? rel_qb : -1;
        }
        if (base_opts.dense_q_row_start >= 0 && base_opts.dense_q_row_end > base_opts.dense_q_row_start) {
            const int32_t d0 = std::max(base_opts.dense_q_row_start, q0) - q0;
            const int32_t d1 = std::min(base_opts.dense_q_row_end, q0 + q_len) - q0;
            if (d0 < d1) {
                chunk_opts.dense_q_row_start = d0;
                chunk_opts.dense_q_row_end   = d1;
            } else {
                chunk_opts.dense_q_row_start = -1;
                chunk_opts.dense_q_row_end   = -1;
            }
        }

        // 4c. Head-Outer single-head L3-locked attention IN-PLACE (out_chunk_bf16 == q_super_bf16)
        if (use_spark) {
            kernels::launch_attn_spark_wmma_qchunk_head_outer(
                q_super_bf16, static_cast<int64_t>(inner),
                q_norm_w_, cos_chunk, sin_chunk, cfg_.rot_dim, cfg_.qk_norm_eps,
                kv_workspace, ws.ho_q_workspace, q_super_bf16,
                q_len, S, H, D, attn_scale, spark_topk,
                spark_sink_kv0, spark_sink_kv1,
                /*include_tail=*/true, /*qb_diag_offset=*/qb0,
                compute_stream, &chunk_opts);
        } else {
            kernels::launch_attn_dense_wmma_qchunk_head_outer(
                q_super_bf16, static_cast<int64_t>(inner),
                q_norm_w_, cos_chunk, sin_chunk, cfg_.rot_dim, cfg_.qk_norm_eps,
                kv_workspace, ws.ho_q_workspace, q_super_bf16,
                q_len, S, H, D, attn_scale,
                compute_stream, &chunk_opts);
        }

        // 4d. OutProj + Fused Segmented Gated Residual 1 (use full attn_chunk / safe dead-prefix stride).
        int8_t* out_act_q = ws.act_q_i8;
        int32_t out_micro = std::max<int32_t>(kv_micro, ws.attn_chunk_tokens > 0 ? (ws.attn_chunk_tokens & ~127) : kv_micro);
        if (cache_norm1_full) {
            out_act_q = ws.ho_norm1_q_i8;
            const uintptr_t slab0_end = slab0_lo + ws.ho_slab0_bytes;
            const size_t ho_norm1_avail =
                (slab0_end > reinterpret_cast<uintptr_t>(ws.ho_norm1_q_i8))
                    ? static_cast<size_t>(slab0_end - reinterpret_cast<uintptr_t>(ws.ho_norm1_q_i8))
                    : 0ull;
            const bool more_q_chunks = (q0 + q_len < S);
            const size_t avail_bytes = more_q_chunks
                ? std::min<size_t>(ho_norm1_avail, static_cast<size_t>(q0 + q_len) * static_cast<size_t>(hidden))
                : ho_norm1_avail;
            const int32_t max_rows_fit = static_cast<int32_t>(
                (avail_bytes / static_cast<size_t>(inner)) & ~size_t(127u));
            if (max_rows_fit >= 128) {
                out_micro = std::min<int32_t>(out_micro, max_rows_fit);
            } else {
                out_micro = std::min<int32_t>(out_micro, std::max<int32_t>(128, static_cast<int32_t>(avail_bytes / static_cast<size_t>(inner))));
            }
        }
        if (out_lora_.active() && lora_max_rows > 0 && out_micro > lora_max_rows) {
            out_micro = lora_max_rows;
        }
        for (int32_t off = 0; off < q_len; off += out_micro) {
            const int32_t c_len = std::min(out_micro, q_len - off);
            const __hip_bfloat16* ao_ptr = q_super_bf16 + static_cast<int64_t>(off) * inner;
            __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(q0 + off) * hidden;
            kernels::launch_convrot_quant_i8(
                ao_ptr, out_act_q, ws.act_scale_f32,
                c_len, inner, out_w_.convrot_group,
                /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
                /*in_row_stride_elems=*/0, /*preswizzle_a=*/out_w_.weight_preswizzled);
            const kernels::GemmFusedGatedResidualDesc out_res{
                x_chunk, ws.gate_msa, segments_dev, n_segments, /*row_offset=*/q0 + off
            };
            const bool out_c_fused = run_gemm_maybe_rot_lora(
                out_act_q, out_w_, out_lora_, ws, nullptr, c_len, compute_stream, &out_res);
            if (!out_c_fused && out_lora_.active()) {
                kernels::launch_lora_bypass_plain_bf16(
                    ao_ptr, out_lora_,
                    ws.lora_tmp_bf16, nullptr,
                    c_len, compute_stream, 0, 0, &out_res);
            }
            if (out_lora_.active()) {
                // out_lora_ overwrote ws.lora_tmp_bf16; subsequent Q super-chunks must not reuse hoisted QKV tmp.
                qkv_lora_tmp_valid = false;
            }
        }
    }
    return true;
}

bool H3DiTBlock::forward_body_chunked(
    __hip_bfloat16* x_inout_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    hipStream_t compute_stream,
    int32_t q_row_start,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const kernels::SparkExecOpts* spark_opts,
    int32_t q_row_end) const
{
    if (!ws.chunked_attn || S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S) {
        return false;
    }
    const int32_t q_end_req = (q_row_end < 0 || q_row_end > S) ? S : q_row_end;
    if (q_end_req <= q_row_start) {
        return false;
    }
    const int32_t q_align = use_spark ? 64 : 128;
    const int32_t q_act_start = (q_row_start > 0) ? ((q_row_start / q_align) * q_align) : 0;
    const int32_t q_act_end   = (q_end_req >= S) ? S : std::min(S, ((q_end_req + q_align - 1) / q_align) * q_align);
    const int32_t hidden   = cfg_.hidden_size;
    const int32_t H        = cfg_.num_heads;
    const int32_t D        = cfg_.head_dim;
    const int32_t inner    = H * D;
    const int32_t ffn      = cfg_.ffn_size;
    const int32_t half_rot = cfg_.rot_dim / 2;

    const int32_t chunk_cap = std::max<int32_t>(
        256, ws.attn_chunk_tokens > 0 ? ws.attn_chunk_tokens : kLongSeqAttnChunkRows);
    const int32_t n_chunks = (S + chunk_cap - 1) / chunk_cap;
    if (n_chunks <= 0 || n_chunks > 128) {
        return false;
    }
    const int32_t raw_chunk = (S + n_chunks - 1) / n_chunks;
    int32_t attn_chunk = std::min(chunk_cap, ((raw_chunk + 255) / 256) * 256);
    if (attn_chunk < 256) attn_chunk = 256;

    const int32_t slots_per_chunk = std::max<int32_t>(1, 128 / n_chunks);
    void* kv_workspace = ws.attn_workspace;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    // Zero-copy weight row slicing (128-row aligned for tiled B; clean fallback if (inner & 127) != 0)
    const QuantWeightView w_q  = slice_quant_weight_rows(qkv_w_, 0, inner);
    const QuantWeightView w_k  = slice_quant_weight_rows(qkv_w_, inner, inner);
    const QuantWeightView w_v  = slice_quant_weight_rows(qkv_w_, 2 * inner, inner);
    const QuantWeightView w_kv = slice_quant_weight_rows(qkv_w_, inner, 2 * inner);
    const kernels::LoraBypassView l_q  = kernels::slice_lora_bypass_rows(qkv_lora_, 0, inner);
    const kernels::LoraBypassView l_k  = kernels::slice_lora_bypass_rows(qkv_lora_, inner, inner);
    const kernels::LoraBypassView l_v  = kernels::slice_lora_bypass_rows(qkv_lora_, 2 * inner, inner);
    const kernels::LoraBypassView l_kv = kernels::slice_lora_bypass_rows(qkv_lora_, inner, 2 * inner);
    const bool can_slice_qkv =
        (w_q.qdata != nullptr && w_k.qdata != nullptr && w_v.qdata != nullptr && w_kv.qdata != nullptr);
    const bool can_run_ho =
        ws.use_head_outer_1x &&
        can_slice_qkv &&
        (D == kAttnD) &&
        !ws.preserve_spark_mask &&
        ws.ho_slab0_base != nullptr &&
        ws.ho_slab1_base != nullptr &&
        ws.ho_kv_stats_aux != nullptr &&
        ws.ho_q_workspace != nullptr &&
        !(spark_opts && spark_opts->reuse_exact_mask);
    const bool use_stage_k = can_slice_qkv && (ws.stage_k_bf16 != nullptr);

    kernels::SparkExecOpts base_opts = spark_opts ? *spark_opts : kernels::SparkExecOpts{};
    if (base_opts.exact_stride_cap <= 0 && ws.exact_stride_cap > 0) {
        base_opts.exact_stride_cap = ws.exact_stride_cap;
    }
    const int32_t nk_runtime = (S + kAttnBc - 1) / kAttnBc;
    const int32_t runtime_stride =
        (base_opts.exact_stride_cap > 0 && base_opts.exact_stride_cap < nk_runtime)
            ? base_opts.exact_stride_cap
            : nk_runtime;
    const bool mask_cache_avail =
        use_spark && ws.preserve_spark_mask &&
        ws.chunked_spark_exact_idx != nullptr && ws.chunked_spark_exact_cnt != nullptr &&
        ws.chunked_spark_stride > 0 && (runtime_stride == ws.chunked_spark_stride);
    if (base_opts.reuse_exact_mask && !mask_cache_avail) {
        base_opts.reuse_exact_mask = false;
    }

    bool attn_done = false;
    if (can_run_ho) {
        attn_done = forward_body_chunked_head_outer(
            x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32,
            S, ws, use_spark, spark_topk, compute_stream,
            q_row_start, spark_sink_kv0, spark_sink_kv1, spark_opts, q_end_req);
    }

    if (!attn_done) {
    if (use_stage_k) {
        // Mode 1 (Case 3, <= 170k tokens): 1.33x QKV GEMM (w_v + w_k + w_v + w_q) & 1.00x K-RoPE
        __hip_bfloat16* v_chunk_buf = ws.attn_out_bf16; // slab1 [attn_chunk, inner]

        // Sub-pass 1a: V stats via w_v -> populates partial_vmax (dummy partial_ksum overwritten in 1b)
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_v.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_v.weight_preswizzled);
            const bool lv_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, w_v, l_v, ws, v_chunk_buf, c_len, compute_stream);
            if (!lv_fused && l_v.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, l_v,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), v_chunk_buf,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_attn_kv_stats_chunk(
                v_chunk_buf, v_chunk_buf, static_cast<int64_t>(inner), kv_workspace,
                c_len, H, D, ci * slots_per_chunk, slots_per_chunk, compute_stream);
        }

        // Sub-pass 1b: K GEMM into stage_k_bf16 + fused K-RMSNorm/RoPE/partial_ksum (overwrites partial_ksum)
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;
            __hip_bfloat16* k_dst = ws.stage_k_bf16 + static_cast<int64_t>(r0) * inner;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_k.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_k.weight_preswizzled);
            const bool lk_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, w_k, l_k, ws, k_dst, c_len, compute_stream);
            if (!lk_fused && l_k.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, l_k,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), k_dst,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_single_k_rmsnorm_rope_stats_chunk(
                k_dst, static_cast<int64_t>(inner), k_norm_w_, cos_chunk, sin_chunk, kv_workspace,
                c_len, H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                ci * slots_per_chunk, slots_per_chunk, compute_stream);
        }

        kernels::launch_attn_kv_reduce_stats(kv_workspace, S, H, D, n_chunks * slots_per_chunk, compute_stream);

        // Sub-pass 2: V GEMM + quantize staged K_rope & V into kv_workspace
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const __hip_bfloat16* k_src = ws.stage_k_bf16 + static_cast<int64_t>(r0) * inner;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_v.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_v.weight_preswizzled);
            const bool lv_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, w_v, l_v, ws, v_chunk_buf, c_len, compute_stream);
            if (!lv_fused && l_v.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, l_v,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), v_chunk_buf,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_attn_preprocess_kv_chunk(
                k_src, v_chunk_buf, static_cast<int64_t>(inner), kv_workspace,
                c_len, S, H, D, r0, /*write_block_stats=*/use_spark, compute_stream);
        }
    } else if (can_slice_qkv) {
        // Mode 2 (Case 4, > 170k tokens): zero-stage 1.67x QKV GEMM (w_kv + w_kv + w_q, <= 28.0 GiB VRAM)
        const int64_t kv_stride = 2 * static_cast<int64_t>(inner);

        // KV Pass 1: chunked K/V partial stats using 2*inner w_kv slice
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_kv.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_kv.weight_preswizzled);
            const bool lkv_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, w_kv, l_kv, ws, ws.qkv_bf16, c_len, compute_stream);
            if (!lkv_fused && l_kv.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, l_kv,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_attn_kv_stats_chunk(
                ws.qkv_bf16 + inner, ws.qkv_bf16 + inner, kv_stride, kv_workspace,
                c_len, H, D, ci * slots_per_chunk, slots_per_chunk, compute_stream);
            kernels::launch_single_k_rmsnorm_rope_stats_chunk(
                ws.qkv_bf16, kv_stride, k_norm_w_, cos_chunk, sin_chunk, kv_workspace,
                c_len, H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                ci * slots_per_chunk, slots_per_chunk, compute_stream);
        }

        kernels::launch_attn_kv_reduce_stats(kv_workspace, S, H, D, n_chunks * slots_per_chunk, compute_stream);

        // KV Pass 2: quantize K_i8, V_T_fp8, and optional Spark block means
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, w_kv.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_kv.weight_preswizzled);
            const bool lkv_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, w_kv, l_kv, ws, ws.qkv_bf16, c_len, compute_stream);
            if (!lkv_fused && l_kv.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, l_kv,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16, kv_stride, k_norm_w_, cos_chunk, sin_chunk,
                c_len, H, D, cfg_.rot_dim, cfg_.qk_norm_eps, compute_stream);
            kernels::launch_attn_preprocess_kv_chunk(
                ws.qkv_bf16, ws.qkv_bf16 + inner, kv_stride, kv_workspace,
                c_len, S, H, D, r0, /*write_block_stats=*/use_spark, compute_stream);
        }
    } else {
        // Fallback for non-128-multiple inner (preserves dynamic model decoupling)
        const int64_t qkv_stride = 3 * static_cast<int64_t>(inner);
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/qkv_w_.weight_preswizzled);
            const bool lqkv_fb_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, qkv_w_, qkv_lora_, ws, ws.qkv_bf16, c_len, compute_stream);
            if (!lqkv_fb_fused && qkv_lora_.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, qkv_lora_,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16 + inner, qkv_stride, k_norm_w_, cos_chunk, sin_chunk,
                c_len, H, D, cfg_.rot_dim, cfg_.qk_norm_eps, compute_stream);
            kernels::launch_attn_kv_stats_chunk(
                ws.qkv_bf16 + inner, ws.qkv_bf16 + 2 * inner, qkv_stride, kv_workspace,
                c_len, H, D, ci * slots_per_chunk, slots_per_chunk, compute_stream);
        }

        kernels::launch_attn_kv_reduce_stats(kv_workspace, S, H, D, n_chunks * slots_per_chunk, compute_stream);

        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            const float* cos_chunk = cos_f32 + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = sin_f32 + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/qkv_w_.weight_preswizzled);
            const bool lqkv_fb_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, qkv_w_, qkv_lora_, ws, ws.qkv_bf16, c_len, compute_stream);
            if (!lqkv_fb_fused && qkv_lora_.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, qkv_lora_,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0);
            }
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16 + inner, qkv_stride, k_norm_w_, cos_chunk, sin_chunk,
                c_len, H, D, cfg_.rot_dim, cfg_.qk_norm_eps, compute_stream);
            kernels::launch_attn_preprocess_kv_chunk(
                ws.qkv_bf16 + inner, ws.qkv_bf16 + 2 * inner, qkv_stride, kv_workspace,
                c_len, S, H, D, r0, /*write_block_stats=*/use_spark, compute_stream);
        }
    }

    // Q Pass 3: Q-chunked projection + fused Q-RoPE-Quant + Attention + OutProj + Res1
    const size_t q_buf_bytes = can_slice_qkv
                                   ? align256(static_cast<size_t>(attn_chunk) * static_cast<size_t>(inner) * sizeof(__hip_bfloat16))
                                   : align256(static_cast<size_t>(attn_chunk) * 3ull * static_cast<size_t>(inner) * sizeof(__hip_bfloat16));
    void* q_workspace = reinterpret_cast<uint8_t*>(ws.qkv_bf16) + q_buf_bytes;
    const int64_t q_stride = can_slice_qkv ? static_cast<int64_t>(inner) : (3 * static_cast<int64_t>(inner));
    const QuantWeightView& q_weight = can_slice_qkv ? w_q : qkv_w_;
    const int32_t nq_total = (S + kAttnBr - 1) / kAttnBr;

    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        const int32_t r0 = ci * attn_chunk;
        const int32_t r1 = std::min(r0 + attn_chunk, S);
        if (r1 <= q_act_start || r0 >= q_act_end) {
            continue;
        }
        const int32_t q0 = std::max(r0, q_act_start);
        const int32_t q1 = std::min(r1, q_act_end);
        const int32_t q_len = q1 - q0;
        __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(q0) * hidden;
        const float* cos_chunk = cos_f32 + static_cast<int64_t>(q0) * half_rot;
        const float* sin_chunk = sin_f32 + static_cast<int64_t>(q0) * half_rot;

        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
            segments_dev, n_segments,
            ws.act_q_i8, ws.act_scale_f32,
            q_len, hidden, q_weight.convrot_group, cfg_.norm_eps,
            /*tiled_a=*/true, compute_stream, /*row_offset=*/q0,
            /*preswizzle_a=*/q_weight.weight_preswizzled);
        const kernels::LoraBypassView& q_lora = can_slice_qkv ? l_q : qkv_lora_;
        const bool lq_fused = run_gemm_maybe_rot_lora(
            ws.act_q_i8, q_weight, q_lora, ws, ws.qkv_bf16, q_len, compute_stream);
        if (!lq_fused && q_lora.active()) {
            kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                x_chunk, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments, q_lora,
                ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                q_len, cfg_.norm_eps, compute_stream, /*row_offset=*/q0);
        }

        kernels::SparkExecOpts chunk_opts = base_opts;
        if (D == kAttnD) {
            kernels::launch_single_q_rmsnorm_rope_quant(
                ws.qkv_bf16, q_stride, q_norm_w_, cos_chunk, sin_chunk, q_workspace,
                q_len, S, H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                /*write_q_blk_mean=*/use_spark, compute_stream);
            chunk_opts.q_already_quantized = true;
        } else {
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16, q_stride, q_norm_w_, cos_chunk, sin_chunk,
                q_len, H, D, cfg_.rot_dim, cfg_.qk_norm_eps, compute_stream);
            chunk_opts.q_already_quantized = false;
        }

        const int32_t qb0 = q0 / kAttnBr;
        const int32_t nq_chunk = (q_len + kAttnBr - 1) / kAttnBr;
        if (base_opts.boundary_qb >= 0) {
            const int32_t rel_qb = base_opts.boundary_qb - qb0;
            chunk_opts.boundary_qb = (rel_qb >= 0 && rel_qb < nq_chunk) ? rel_qb : -1;
        }
        if (base_opts.dense_q_row_start >= 0 && base_opts.dense_q_row_end > base_opts.dense_q_row_start) {
            const int32_t d0 = std::max(base_opts.dense_q_row_start, q0) - q0;
            const int32_t d1 = std::min(base_opts.dense_q_row_end, q0 + q_len) - q0;
            if (d0 < d1) {
                chunk_opts.dense_q_row_start = d0;
                chunk_opts.dense_q_row_end   = d1;
            } else {
                chunk_opts.dense_q_row_start = -1;
                chunk_opts.dense_q_row_end   = -1;
            }
        }
        const SparkMaskOffsets qmo = mask_cache_avail
                                         ? compute_qchunk_spark_mask_offsets(
                                               q_len, S, H, D, chunk_opts.exact_stride_cap)
                                         : SparkMaskOffsets{};
        uint16_t* q_exact_idx = mask_cache_avail
                                    ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(q_workspace) + qmo.exact_idx_off)
                                    : nullptr;
        int32_t* q_exact_cnt = mask_cache_avail
                                   ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(q_workspace) + qmo.exact_cnt_off)
                                   : nullptr;

        if (mask_cache_avail && chunk_opts.reuse_exact_mask) {
            const int32_t stride = qmo.exact_idx_stride;
            if (stride > 0 && stride <= ws.chunked_spark_stride) {
                const size_t idx_row_bytes = static_cast<size_t>(nq_chunk) * static_cast<size_t>(stride) * sizeof(uint16_t);
                const size_t idx_cache_pitch = static_cast<size_t>(nq_total) * static_cast<size_t>(ws.chunked_spark_stride) * sizeof(uint16_t);
                const uint16_t* idx_src = ws.chunked_spark_exact_idx + static_cast<size_t>(qb0) * static_cast<size_t>(ws.chunked_spark_stride);
                (void)hipMemcpy2DAsync(
                    q_exact_idx, idx_row_bytes,
                    idx_src, idx_cache_pitch,
                    idx_row_bytes, static_cast<size_t>(H),
                    hipMemcpyDeviceToDevice, compute_stream);
                const size_t cnt_row_bytes = static_cast<size_t>(nq_chunk) * sizeof(int32_t);
                const size_t cnt_cache_pitch = static_cast<size_t>(nq_total) * sizeof(int32_t);
                const int32_t* cnt_src = ws.chunked_spark_exact_cnt + static_cast<size_t>(qb0);
                (void)hipMemcpy2DAsync(
                    q_exact_cnt, cnt_row_bytes,
                    cnt_src, cnt_cache_pitch,
                    cnt_row_bytes, static_cast<size_t>(H),
                    hipMemcpyDeviceToDevice, compute_stream);
            }
        }

        if (use_spark) {
            kernels::launch_attn_spark_wmma_qchunk(
                ws.qkv_bf16, q_stride, kv_workspace, q_workspace, ws.attn_out_bf16,
                q_len, S, H, D, attn_scale, spark_topk, spark_sink_kv0, spark_sink_kv1,
                /*include_tail=*/true, /*qb_diag_offset=*/qb0, compute_stream, &chunk_opts);
        } else {
            kernels::launch_attn_dense_wmma_qchunk(
                ws.qkv_bf16, q_stride, kv_workspace, q_workspace, ws.attn_out_bf16,
                q_len, S, H, D, attn_scale, compute_stream, &chunk_opts);
        }

        if (mask_cache_avail && !chunk_opts.reuse_exact_mask) {
            const int32_t stride = qmo.exact_idx_stride;
            if (stride > 0 && stride <= ws.chunked_spark_stride) {
                const size_t idx_row_bytes = static_cast<size_t>(nq_chunk) * static_cast<size_t>(stride) * sizeof(uint16_t);
                const size_t idx_cache_pitch = static_cast<size_t>(nq_total) * static_cast<size_t>(ws.chunked_spark_stride) * sizeof(uint16_t);
                uint16_t* idx_dst = ws.chunked_spark_exact_idx + static_cast<size_t>(qb0) * static_cast<size_t>(ws.chunked_spark_stride);
                (void)hipMemcpy2DAsync(
                    idx_dst, idx_cache_pitch,
                    q_exact_idx, idx_row_bytes,
                    idx_row_bytes, static_cast<size_t>(H),
                    hipMemcpyDeviceToDevice, compute_stream);
                const size_t cnt_row_bytes = static_cast<size_t>(nq_chunk) * sizeof(int32_t);
                const size_t cnt_cache_pitch = static_cast<size_t>(nq_total) * sizeof(int32_t);
                int32_t* cnt_dst = ws.chunked_spark_exact_cnt + static_cast<size_t>(qb0);
                (void)hipMemcpy2DAsync(
                    cnt_dst, cnt_cache_pitch,
                    q_exact_cnt, cnt_row_bytes,
                    cnt_row_bytes, static_cast<size_t>(H),
                    hipMemcpyDeviceToDevice, compute_stream);
            }
        }

        kernels::launch_convrot_quant_i8(
            ws.attn_out_bf16, ws.act_q_i8, ws.act_scale_f32,
            q_len, inner, out_w_.convrot_group,
            /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
            /*in_row_stride_elems=*/0, /*preswizzle_a=*/out_w_.weight_preswizzled);
        const kernels::GemmFusedGatedResidualDesc out_res{
            x_chunk, ws.gate_msa, segments_dev, n_segments, /*row_offset=*/q0
        };
        const bool out_c_fused = run_gemm_maybe_rot_lora(
            ws.act_q_i8, out_w_, out_lora_, ws, nullptr, q_len, compute_stream, &out_res);
        if (!out_c_fused && out_lora_.active()) {
            kernels::launch_lora_bypass_plain_bf16(
                ws.attn_out_bf16, out_lora_,
                reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), nullptr,
                q_len, compute_stream, 0, 0, &out_res);
        }
    }
    } // !attn_done

    // Row-chunked MLP on [q_act_start, q_act_end)
    const int32_t S_act = q_act_end - q_act_start;
    const int32_t chunk_s = (ws.mlp_chunk_tokens <= 0 || ws.mlp_chunk_tokens >= S_act)
                                ? S_act
                                : ws.mlp_chunk_tokens;
    const bool fc1_paired_lora_ok = can_run_paired_fc1_rot_lora(fc1_w_, fc1_lora_, ws, chunk_s);
    const bool run_paired =
        (!fc1_lora_.active() || fc1_paired_lora_ok) &&
        (use_paired_swiglu_ || ws.use_paired_swiglu) &&
        fc1_w_.weight_tiled &&
        (ffn > 0) && ((ffn & 127) == 0) &&
        ((hidden & 63) == 0) &&
        (fc1_w_.N == 2 * ffn);
    const int64_t fc1_stride = (ws.fc1_row_stride >= 2 * ffn)
                                   ? static_cast<int64_t>(ws.fc1_row_stride)
                                   : static_cast<int64_t>(2 * ffn);
    const int64_t mid_stride = ((ffn % 4096) == 0)
                                   ? static_cast<int64_t>(ffn + 128)
                                   : static_cast<int64_t>(ffn);

    int8_t* mlp_act_q = ws.mlp_act_q_i8 ? ws.mlp_act_q_i8 : ws.act_q_i8;
    for (int32_t r0 = q_act_start; r0 < q_act_end; r0 += chunk_s) {
        const int32_t c_len = std::min(chunk_s, q_act_end - r0);
        __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;

        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
            segments_dev, n_segments,
            mlp_act_q, ws.act_scale_f32,
            c_len, hidden, fc1_w_.convrot_group, cfg_.norm_eps,
            /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
            /*preswizzle_a=*/fc1_w_.weight_preswizzled);

        if (run_paired) {
            run_paired_swiglu_fc1(
                mlp_act_q, fc1_w_, fc1_lora_, ws, c_len, mid_stride,
                fc1_interleaved_, /*nt_store_out=*/(chunk_s >= 16384),
                fc1_paired_lora_ok, compute_stream);
            kernels::launch_convrot_quant_i8(
                ws.fc1_bf16, mlp_act_q, ws.act_scale_f32,
                c_len, ffn, fc2_w_.convrot_group,
                /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
                /*in_row_stride_elems=*/mid_stride,
                /*preswizzle_a=*/fc2_w_.weight_preswizzled);
        } else {
            const bool fc1_lora_fused = (!fc1_interleaved_) && run_gemm_maybe_rot_lora(
                mlp_act_q, fc1_w_, fc1_lora_, ws, ws.fc1_bf16, c_len, compute_stream, nullptr, fc1_stride);
            if (fc1_interleaved_) {
                kernels::launch_gemm_i8_bf16(
                    mlp_act_q, fc1_w_, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/true, compute_stream, nullptr,
                    /*a_preswizzled=*/fc1_w_.weight_preswizzled,
                    /*out_row_stride_elems=*/fc1_stride);
                kernels::launch_deinterleave_bf16_rows_64_inplace(
                    ws.fc1_bf16, c_len, ffn, fc1_stride, compute_stream);
            }
            if (!fc1_lora_fused && fc1_lora_.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
                    segments_dev, n_segments, fc1_lora_,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(mlp_act_q), ws.fc1_bf16,
                    c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0,
                    /*out_row_stride_elems=*/fc1_stride);
            }
            kernels::launch_fused_swiglu_convrot_quant_i8(
                ws.fc1_bf16, mlp_act_q, ws.act_scale_f32,
                c_len, ffn, fc2_w_.convrot_group,
                /*tiled_a=*/true, compute_stream,
                /*in_row_stride_elems=*/fc1_stride,
                /*preswizzle_a=*/fc2_w_.weight_preswizzled);
        }

        const kernels::GemmFusedGatedResidualDesc mlp_res{
            x_chunk, ws.gate_mlp, segments_dev, n_segments, /*row_offset=*/r0
        };
        const bool fc2_lora_fused = run_gemm_maybe_rot_lora(
            mlp_act_q, fc2_w_, fc2_lora_, ws, nullptr, c_len, compute_stream, &mlp_res);
        if (!fc2_lora_fused && fc2_lora_.active()) {
            if (run_paired) {
                kernels::launch_lora_bypass_plain_bf16(
                    ws.fc1_bf16, fc2_lora_,
                    reinterpret_cast<__hip_bfloat16*>(mlp_act_q), nullptr,
                    c_len, compute_stream, /*in_row_stride_elems=*/mid_stride, 0, &mlp_res);
            } else {
                kernels::launch_lora_bypass_swiglu_bf16(
                    ws.fc1_bf16, fc2_lora_,
                    reinterpret_cast<__hip_bfloat16*>(mlp_act_q), nullptr,
                    c_len, compute_stream, /*in_row_stride_elems=*/fc1_stride, 0, &mlp_res);
            }
        }
    }

    return true;
}

bool H3DiTBlock::forward_body(
    __hip_bfloat16* x_inout_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    hipStream_t compute_stream,
    int32_t q_row_start,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const kernels::SparkExecOpts* spark_opts,
    int32_t q_row_end) const
{
    if (ws.chunked_attn) {
        return forward_body_chunked(
            x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32,
            S, ws, use_spark, spark_topk, compute_stream,
            q_row_start, spark_sink_kv0, spark_sink_kv1, spark_opts, q_row_end);
    }
    if (S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S) {
        return false;
    }
    const int32_t q_end_req = (q_row_end < 0 || q_row_end > S) ? S : q_row_end;
    if (q_end_req <= q_row_start) {
        return false;
    }

    // Standard full-sequence unchunked path (q_row_start == 0 && q_end == S): wire R2-3 1-pass fused QK-RMSNorm+RoPE+Q-Quant+KV-Stats
    if (q_row_start == 0 && q_end_req == S && cfg_.head_dim == kAttnD) {
        const int32_t hidden = cfg_.hidden_size;
        const int32_t H = cfg_.num_heads;
        const int32_t D = cfg_.head_dim;

        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_inout_bf16, norm1_w_, ws.shift_msa, ws.scale_msa,
            segments_dev, n_segments,
            ws.act_q_i8, ws.act_scale_f32,
            S, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
            /*tiled_a=*/true, compute_stream, /*row_offset=*/0,
            /*preswizzle_a=*/qkv_w_.weight_preswizzled);
        const bool qkv_body_fused = run_gemm_maybe_rot_lora(
            ws.act_q_i8, qkv_w_, qkv_lora_, ws, ws.qkv_bf16, S, compute_stream);
        if (!qkv_body_fused && qkv_lora_.active()) {
            kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                x_inout_bf16, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments, qkv_lora_,
                ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                S, cfg_.norm_eps, compute_stream, /*row_offset=*/0);
        }

        kernels::launch_qk_rmsnorm_rope_quant_stats(
            ws.qkv_bf16, q_norm_w_, k_norm_w_, cos_f32, sin_f32,
            ws.attn_workspace, S, H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
            /*write_q_blk_mean=*/use_spark, compute_stream, /*q_row_start=*/0);

        kernels::SparkExecOpts fused_opts = spark_opts ? *spark_opts : kernels::SparkExecOpts{};
        fused_opts.q_already_quantized = true;
        fused_opts.kv_stats_ready = true;
        return forward_attn_mlp(
            x_inout_bf16, segments_dev, n_segments, S, ws, use_spark, spark_topk,
            compute_stream, /*q_row_start=*/0, spark_sink_kv0, spark_sink_kv1, &fused_opts);
    }

    // Unchunked active-row stripping (e.g. L49): KV always covers full [0, S), while Attn/Out/MLP skip dead rows.
    if (q_row_start > 0 || q_end_req < S) {
        const int32_t hidden = cfg_.hidden_size;
        const int32_t H      = cfg_.num_heads;
        const int32_t D      = cfg_.head_dim;
        const int32_t inner  = H * D;
        const int32_t ffn    = cfg_.ffn_size;
        const int32_t q_align = use_spark ? 64 : 128;
        const int32_t q_act_start = (q_row_start > 0) ? (q_row_start & ~127) : 0;
        const int32_t q_act_end   = (q_end_req >= S) ? S : std::min(S, ((q_end_req + q_align - 1) / q_align) * q_align);
        const int32_t S_act       = q_act_end - q_act_start;

        kernels::SparkExecOpts eff_opts = spark_opts ? *spark_opts : kernels::SparkExecOpts{};
        if (eff_opts.exact_stride_cap <= 0 && ws.exact_stride_cap > 0) {
            eff_opts.exact_stride_cap = ws.exact_stride_cap;
        }
        if (eff_opts.reuse_exact_mask && !ws.preserve_spark_mask) {
            eff_opts.reuse_exact_mask = false;
        }
        if (D == kAttnD) {
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_inout_bf16, norm1_w_, ws.shift_msa, ws.scale_msa,
                segments_dev, n_segments,
                ws.act_q_i8, ws.act_scale_f32,
                S, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/0,
                /*preswizzle_a=*/qkv_w_.weight_preswizzled);
            const bool qkv_body_fused = run_gemm_maybe_rot_lora(
                ws.act_q_i8, qkv_w_, qkv_lora_, ws, ws.qkv_bf16, S, compute_stream);
            if (!qkv_body_fused && qkv_lora_.active()) {
                kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                    x_inout_bf16, norm1_w_, ws.shift_msa, ws.scale_msa,
                    segments_dev, n_segments, qkv_lora_,
                    ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), ws.qkv_bf16,
                    S, cfg_.norm_eps, compute_stream, /*row_offset=*/0);
            }
            kernels::launch_qk_rmsnorm_rope_quant_stats(
                ws.qkv_bf16, q_norm_w_, k_norm_w_, cos_f32, sin_f32,
                ws.attn_workspace, S, H, D, cfg_.rot_dim, cfg_.qk_norm_eps,
                /*write_q_blk_mean=*/use_spark, compute_stream, /*q_row_start=*/0);
            eff_opts.q_already_quantized = true;
            eff_opts.kv_stats_ready = true;
        } else {
            if (!forward_qkv_rope(x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32, S, ws, compute_stream, 0)) {
                return false;
            }
        }

        const kernels::AttnQKVDesc qkv_desc{
            ws.qkv_bf16,
            ws.qkv_bf16 + inner,
            ws.qkv_bf16 + 2 * inner,
            3 * static_cast<int64_t>(inner)
        };
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
        if (use_spark) {
            kernels::launch_attn_spark_wmma(
                qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
                S, H, D, attn_scale, spark_topk, spark_sink_kv0, spark_sink_kv1,
                /*include_tail=*/true, compute_stream, q_act_start, &eff_opts);
        } else {
            kernels::launch_attn_dense_wmma(
                qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
                S, H, D, attn_scale, compute_stream, q_act_start, &eff_opts);
        }

        const __hip_bfloat16* attn_out_act = ws.attn_out_bf16 + static_cast<int64_t>(q_act_start) * inner;
        __hip_bfloat16* x_act = x_inout_bf16 + static_cast<int64_t>(q_act_start) * hidden;
        kernels::launch_convrot_quant_i8(
            attn_out_act, ws.act_q_i8, ws.act_scale_f32,
            S_act, inner, out_w_.convrot_group,
            /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
            /*in_row_stride_elems=*/0, /*preswizzle_a=*/out_w_.weight_preswizzled);
        const kernels::GemmFusedGatedResidualDesc out_res{
            x_act, ws.gate_msa, segments_dev, n_segments, /*row_offset=*/q_act_start
        };
        const bool out_lora_fused = run_gemm_maybe_rot_lora(
            ws.act_q_i8, out_w_, out_lora_, ws, nullptr, S_act, compute_stream, &out_res);
        if (!out_lora_fused && out_lora_.active()) {
            kernels::launch_lora_bypass_plain_bf16(
                attn_out_act, out_lora_,
                reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8), nullptr,
                S_act, compute_stream, 0, 0, &out_res);
        }

        const int32_t chunk_s = (ws.mlp_chunk_tokens <= 0 || ws.mlp_chunk_tokens >= S_act)
                                    ? S_act
                                    : ws.mlp_chunk_tokens;
        const bool fc1_paired_lora_ok = can_run_paired_fc1_rot_lora(fc1_w_, fc1_lora_, ws, chunk_s);
        const bool run_paired =
            (!fc1_lora_.active() || fc1_paired_lora_ok) &&
            (use_paired_swiglu_ || ws.use_paired_swiglu) &&
            fc1_w_.weight_tiled &&
            (ffn > 0) && ((ffn & 127) == 0) &&
            ((hidden & 63) == 0) &&
            (fc1_w_.N == 2 * ffn);
        const int64_t fc1_stride = (ws.fc1_row_stride >= 2 * ffn)
                                       ? static_cast<int64_t>(ws.fc1_row_stride)
                                       : static_cast<int64_t>(2 * ffn);
        const int64_t mid_stride = ((ffn % 4096) == 0)
                                       ? static_cast<int64_t>(ffn + 128)
                                       : static_cast<int64_t>(ffn);
        int8_t* mlp_act_q = ws.mlp_act_q_i8 ? ws.mlp_act_q_i8 : ws.act_q_i8;
        for (int32_t r0 = q_act_start; r0 < q_act_end; r0 += chunk_s) {
            const int32_t c_len = std::min(chunk_s, q_act_end - r0);
            __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
                segments_dev, n_segments,
                mlp_act_q, ws.act_scale_f32,
                c_len, hidden, fc1_w_.convrot_group, cfg_.norm_eps,
                /*tiled_a=*/true, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/fc1_w_.weight_preswizzled);
            if (run_paired) {
                run_paired_swiglu_fc1(
                    mlp_act_q, fc1_w_, fc1_lora_, ws, c_len, mid_stride,
                    fc1_interleaved_, /*nt_store_out=*/(chunk_s >= 16384),
                    fc1_paired_lora_ok, compute_stream);
                kernels::launch_convrot_quant_i8(
                    ws.fc1_bf16, mlp_act_q, ws.act_scale_f32,
                    c_len, ffn, fc2_w_.convrot_group,
                    /*apply_silu=*/false, /*tiled_a=*/true, compute_stream,
                    /*in_row_stride_elems=*/mid_stride,
                    /*preswizzle_a=*/fc2_w_.weight_preswizzled);
            } else {
                const bool fc1_lora_fused = (!fc1_interleaved_) && run_gemm_maybe_rot_lora(
                    mlp_act_q, fc1_w_, fc1_lora_, ws, ws.fc1_bf16, c_len, compute_stream, nullptr, fc1_stride);
                if (fc1_interleaved_) {
                    kernels::launch_gemm_i8_bf16(
                        mlp_act_q, fc1_w_, ws.act_scale_f32, ws.fc1_bf16,
                        c_len, /*a_tiled=*/true, compute_stream, nullptr,
                        /*a_preswizzled=*/fc1_w_.weight_preswizzled,
                        /*out_row_stride_elems=*/fc1_stride);
                    kernels::launch_deinterleave_bf16_rows_64_inplace(
                        ws.fc1_bf16, c_len, ffn, fc1_stride, compute_stream);
                }
                if (!fc1_lora_fused && fc1_lora_.active()) {
                    kernels::launch_lora_bypass_rmsnorm_mod_bf16(
                        x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
                        segments_dev, n_segments, fc1_lora_,
                        ws.act_scale_f32, reinterpret_cast<__hip_bfloat16*>(mlp_act_q), ws.fc1_bf16,
                        c_len, cfg_.norm_eps, compute_stream, /*row_offset=*/r0,
                        /*out_row_stride_elems=*/fc1_stride);
                }
                kernels::launch_fused_swiglu_convrot_quant_i8(
                    ws.fc1_bf16, mlp_act_q, ws.act_scale_f32,
                    c_len, ffn, fc2_w_.convrot_group,
                    /*tiled_a=*/true, compute_stream,
                    /*in_row_stride_elems=*/fc1_stride,
                    /*preswizzle_a=*/fc2_w_.weight_preswizzled);
            }
            const kernels::GemmFusedGatedResidualDesc mlp_res{
                x_chunk, ws.gate_mlp, segments_dev, n_segments, /*row_offset=*/r0
            };
            const bool fc2_lora_fused = run_gemm_maybe_rot_lora(
                mlp_act_q, fc2_w_, fc2_lora_, ws, nullptr, c_len, compute_stream, &mlp_res);
            if (!fc2_lora_fused && fc2_lora_.active()) {
                if (run_paired) {
                    kernels::launch_lora_bypass_plain_bf16(
                        ws.fc1_bf16, fc2_lora_,
                        reinterpret_cast<__hip_bfloat16*>(mlp_act_q), nullptr,
                        c_len, compute_stream, /*in_row_stride_elems=*/mid_stride, 0, &mlp_res);
                } else {
                    kernels::launch_lora_bypass_swiglu_bf16(
                        ws.fc1_bf16, fc2_lora_,
                        reinterpret_cast<__hip_bfloat16*>(mlp_act_q), nullptr,
                        c_len, compute_stream, /*in_row_stride_elems=*/fc1_stride, 0, &mlp_res);
                }
            }
        }
        return true;
    }

    if (!forward_qkv_rope(x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32, S, ws, compute_stream, q_row_start)) {
        return false;
    }
    return forward_attn_mlp(
        x_inout_bf16, segments_dev, n_segments, S, ws, use_spark, spark_topk,
        compute_stream, q_row_start, spark_sink_kv0, spark_sink_kv1, spark_opts);
}

bool H3DiTBlock::forward(
    __hip_bfloat16* x_inout_bf16,
    const __hip_bfloat16* t_emb_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    int32_t M,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    hipStream_t compute_stream,
    const kernels::SparkExecOpts* spark_opts) const
{
    if (!forward_adaln(t_emb_bf16, M, ws, compute_stream)) {
        return false;
    }
    return forward_body(
        x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32,
        S, ws, use_spark, spark_topk, compute_stream, 0, 0, 0, spark_opts);
}

} // namespace r9700::models::h3

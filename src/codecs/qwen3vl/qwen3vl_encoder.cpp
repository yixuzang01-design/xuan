#include "codecs/qwen3vl/qwen3vl_encoder.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sys/mman.h>
#include <unistd.h>

#ifndef R9700_QWEN3VL_CPU_ONLY
namespace r9700::app {
// Weak optional hook into persistent DMA stream 0 from h3_full_backend.cpp.
// Resolves to non-null in engine/parity builds and nullptr in standalone tests.
__attribute__((weak)) hipStream_t gpu_backend_dma_stream_0();
} // namespace r9700::app
#endif

namespace r9700::codecs::qwen3vl {
#ifndef R9700_QWEN3VL_CPU_ONLY
namespace kernels_qwen3vl {
void launch_ab_requant_tensorwise_untiled(int8_t* q_i8, float* row_scales, float* scratch_max_f32, int32_t S, int32_t K, hipStream_t stream);
void launch_ab_convrot_bf16(const __hip_bfloat16* x_in, __hip_bfloat16* x_out, int32_t S, int32_t K, int32_t gs, hipStream_t stream);
void launch_ab_dequant_i8_to_bf16(const int8_t* w_i8, const float* w_scale, __hip_bfloat16* w_bf16, int32_t N, int32_t K, bool per_chan, hipStream_t stream);
void launch_ab_vis_varlen_attn_f32(const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16, const int32_t* cu_seqlens_dev, int32_t num_seqs, int32_t max_seq_len, int32_t num_heads, int32_t head_dim, float scale, hipStream_t stream);
void launch_ab_gqa_causal_attn_f32(const __hip_bfloat16* q_bf16, const __hip_bfloat16* k_bf16, const __hip_bfloat16* v_bf16, __hip_bfloat16* out_bf16, int32_t S, int32_t num_heads, int32_t num_kv_heads, float scale, hipStream_t stream);
void launch_ab_layernorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b, __hip_bfloat16* out, int32_t N, int32_t D, float eps, hipStream_t stream);
void launch_ab_gelu_bf16(const __hip_bfloat16* x, __hip_bfloat16* out, int64_t n_elems, bool approx, hipStream_t stream);
void launch_ab_vis_qkv_rope_bf16(__hip_bfloat16* qkv_bf16, const float* cos_f32, const float* sin_f32, int32_t N, int32_t num_heads, int32_t head_dim, hipStream_t stream);
}
#endif
namespace {
inline size_t align_up_sz(size_t v, size_t a) { return (v == 0 || a <= 1) ? v : ((v + a - 1) / a) * a; }
inline size_t calc_tiled_i8_bytes(int32_t N, int32_t K, bool tiled) {
    return (N <= 0 || K <= 0) ? 0 : (tiled ? align_up_sz(N, 128) * align_up_sz(K, 64) : static_cast<size_t>(N) * K);
}
inline bool is_forbidden_quant(const Qwen3VLQuantSpec& q) {
    if (!validate_lossless_quant_tag(q.format, nullptr)) return true;
    return (q.format != "int8_tensorwise" || !q.convrot || (q.convrot_groupsize != 64 && q.convrot_groupsize != 256));
}
inline bool has_any_h3_ab_env() noexcept {
    if (!environ) return false;
    for (char** p = environ; *p != nullptr; ++p) {
        if (std::strncmp(*p, "H3_AB_", 6) == 0) {
            return true;
        }
    }
    return false;
}
#ifndef R9700_QWEN3VL_CPU_ONLY
inline bool hip_ok(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) return true;
    if (err) *err = std::string(what) + ": " + hipGetErrorString(st);
    return false;
}
#endif
} // namespace

bool Qwen3VLEncoder::open_and_probe(
    const std::string& safetensors_path, const Qwen3VLEncoderLimits& limits, std::string* err) {
    probed_ = false; limits_ = limits;
    if (std::getenv("H3_AB_BF16_GEMM") != nullptr) limits_.tile_int8_weights = false;
    if (std::getenv("H3_DISABLE_ASSET_VISION_CACHE") != nullptr) asset_vision_cache_enabled_ = false;
    if (std::getenv("H3_DISABLE_PREFIX_KV_CACHE") != nullptr) prefix_kv_cache_enabled_ = false;
    if (!st_.open(safetensors_path, err) || !probe_and_validate_qwen3vl(st_, cfg_, err)) return false;
    if (is_forbidden_quant(cfg_.quant)) { if (err) *err = "INT4 / non-int8_tensorwise ConvRot forbidden"; return false; }
    if (!plan_stage_a_ledger(st_, cfg_, limits_, ledger_, err)) return false;
    model_signature_ = std::filesystem::path(safetensors_path).filename().string() +
                       ":" + std::to_string(ledger_.safetensors_raw_bytes);
    h_vis_pos_embed_bf16_ = (limits_.max_vision_patches > 0)
        ? static_cast<const uint16_t*>(st_.at(global_keys().visual_pos_embed_weight).host_ptr)
        : nullptr;
    return (probed_ = true);
}

bool Qwen3VLEncoder::plan_stage_a_ledger(
    const SafetensorsMmap& st, const Qwen3VLConfig& cfg, const Qwen3VLEncoderLimits& limits,
    Qwen3VLStageALedger& out_ledger, std::string* err) {
    out_ledger = Qwen3VLStageALedger{};
    if (is_forbidden_quant(cfg.quant)) { if (err) *err = "Rejected forbidden quant format: " + cfg.quant.format; return false; }
    if (limits.max_seq_len <= 0 || limits.max_vision_patches < 0 || (limits.max_vision_patches % 4) != 0) {
        if (err) *err = "Invalid Qwen3VLEncoderLimits"; return false;
    }
    const auto gk = global_keys();
    if (!st.has(gk.embed_tokens_weight)) { if (err) *err = "Missing embed_tokens.weight"; return false; }
    for (const auto& k : st.keys()) out_ledger.safetensors_raw_bytes += st.at(k).nbytes();
    out_ledger.embed_tokens_bytes = align_up_sz(st.at(gk.embed_tokens_weight).nbytes(), 256);
    int32_t bound_cnt = 1;

    if (limits.max_vision_patches > 0) {
        auto add_vis = [&](const std::string& key) { out_ledger.vision_weight_bytes += align_up_sz(st.at(key).nbytes(), 256); ++bound_cnt; };
        add_vis(gk.visual_patch_embed_proj_weight); add_vis(gk.visual_patch_embed_proj_bias); add_vis(gk.visual_pos_embed_weight);
        auto add_merger = [&](const Qwen3VLMergerKeySet& mk) {
            for (const auto* k : {&mk.norm_weight, &mk.norm_bias, &mk.linear_fc1_weight, &mk.linear_fc1_bias, &mk.linear_fc2_weight, &mk.linear_fc2_bias}) add_vis(*k);
        };
        add_merger(gk.visual_merger);
        for (int32_t b = 0; b < cfg.vision.depth; ++b) {
            const auto vk = vision_block_keys(b);
            for (const auto* k : {&vk.norm1_weight, &vk.norm1_bias, &vk.norm2_weight, &vk.norm2_bias, &vk.attn_qkv_weight, &vk.attn_qkv_bias,
                                  &vk.attn_proj_weight, &vk.attn_proj_bias, &vk.mlp_fc1_weight, &vk.mlp_fc1_bias, &vk.mlp_fc2_weight, &vk.mlp_fc2_bias}) add_vis(*k);
        }
        for (int32_t m = 0; m < cfg.vision.num_deepstack_mergers; ++m) add_merger(deepstack_merger_keys(m));
    }

    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i);
        for (const auto* nk : {&lk.input_layernorm_weight, &lk.post_attention_layernorm_weight, &lk.q_norm_weight, &lk.k_norm_weight}) {
            out_ledger.lm_scale_and_norm_bytes += align_up_sz(st.at(*nk).nbytes(), 256); ++bound_cnt;
        }
        for (const auto* ql : {&lk.q_proj, &lk.k_proj, &lk.v_proj, &lk.o_proj, &lk.gate_proj, &lk.up_proj, &lk.down_proj}) {
            const auto& we = st.at(ql->weight);
            if (st.read_utf8_tensor(ql->comfy_quant).find("int4") != std::string::npos || we.dtype != DType::I8) {
                if (err) *err = "INT4 or non-I8 tensor rejected in ledger: " + ql->weight;
                return false;
            }
            out_ledger.lm_int8_weight_bytes += align_up_sz(calc_tiled_i8_bytes(we.shape[0], we.shape[1], limits.tile_int8_weights), 256);
            out_ledger.repack_staging_bytes = std::max(out_ledger.repack_staging_bytes, align_up_sz(we.nbytes(), 256));
            out_ledger.lm_scale_and_norm_bytes += align_up_sz(st.at(ql->weight_scale).nbytes(), 256);
            bound_cnt += 3;
        }
    }
    out_ledger.bound_tensor_count = bound_cnt;
    out_ledger.total_weight_bytes = out_ledger.embed_tokens_bytes + out_ledger.lm_int8_weight_bytes +
                                    out_ledger.lm_scale_and_norm_bytes + out_ledger.vision_weight_bytes;

    const size_t S = static_cast<size_t>(limits.max_seq_len), M_pad = align_up_sz(S, 128);
    const size_t max_k = static_cast<size_t>(std::max({cfg.hidden_size, cfg.q_dim, cfg.intermediate_size}));
    const size_t P = static_cast<size_t>(limits.max_vision_patches);
    const size_t ms = static_cast<size_t>(std::max(1, cfg.vision.spatial_merge_size)), P_merged = P / (ms * ms);
    const size_t patch_dim = static_cast<size_t>(cfg.vision.in_channels * cfg.vision.temporal_patch_size * cfg.vision.patch_size * cfg.vision.patch_size);
    const size_t vis_vh = static_cast<size_t>(cfg.vision.hidden_size), vis_vi = static_cast<size_t>(cfg.vision.intermediate_size);
    const size_t vis_md = static_cast<size_t>(cfg.vision.merge_hidden_size), vis_oh = static_cast<size_t>(cfg.vision.out_hidden_size);
    const size_t max_vis_w_elems = std::max({vis_vh * patch_dim, 3 * vis_vh * vis_vh, vis_vi * vis_vh, vis_md * vis_md, vis_oh * vis_md});
    const size_t max_vis_b_elems = std::max({3 * vis_vh, vis_vi, vis_md, vis_oh});
    auto sum256 = [](std::initializer_list<size_t> xs) { size_t s = 0; for (size_t x : xs) s += align_up_sz(x, 256); return s; };

    const size_t min_repack_stage_bytes = limits.tile_int8_weights
        ? std::max<size_t>(out_ledger.repack_staging_bytes, static_cast<size_t>(2) * align_up_sz(64ULL << 20, 256))
        : out_ledger.repack_staging_bytes;
    out_ledger.lm_activation_bytes = std::max(min_repack_stage_bytes, sum256({
        S * cfg.hidden_size * 4, S * cfg.hidden_size * 2, M_pad * max_k, M_pad * 4,
        S * cfg.q_dim * 2, S * cfg.kv_dim * 2, S * cfg.kv_dim * 2, S * cfg.q_dim * 2, S * cfg.hidden_size * 2,
        S * 2 * cfg.intermediate_size * 2, S * cfg.intermediate_size * 2,
        S * 4, S * 4, 3 * S * 8, S * (cfg.head_dim / 2) * 4, S * (cfg.head_dim / 2) * 4}));
    out_ledger.lm_attn_workspace_bytes = align_up_sz(S * static_cast<size_t>(cfg.num_heads) * 8, 256);
    if (limits.max_vision_patches > 0) {
        out_ledger.vision_activation_bytes = sum256({
            max_vis_w_elems * 4,
            max_vis_b_elems * 4,
            P * patch_dim * 4,
            P * vis_vh * 4,
            std::max(P * vis_vh, P_merged * vis_md) * 4,
            std::max(P * 3 * vis_vh, P_merged * vis_oh) * 4,
            std::max({P * vis_vi, P_merged * vis_md, (P * 3 * vis_vh + 1) / 2}) * 4,
            P * vis_vh * 2,
            P_merged * vis_oh * 4,
            P * static_cast<size_t>(cfg.vision.head_dim / 2) * 4,
            P * static_cast<size_t>(cfg.vision.head_dim / 2) * 4,
            (S + 1) * 4})
            + static_cast<size_t>(cfg.vision.num_deepstack_mergers) * align_up_sz(P_merged * vis_oh * 4, 256);
    } else {
        out_ledger.vision_activation_bytes = 0;
    }
    out_ledger.blas_workspace_bytes = align_up_sz(limits.blas_workspace_bytes, 256);

    size_t cursor = 0;
    for (size_t r : {out_ledger.embed_tokens_bytes, out_ledger.lm_int8_weight_bytes, out_ledger.lm_scale_and_norm_bytes,
                     out_ledger.vision_weight_bytes, out_ledger.lm_activation_bytes, out_ledger.lm_attn_workspace_bytes,
                     out_ledger.vision_activation_bytes, out_ledger.blas_workspace_bytes}) {
        if (r == 0) continue;
        cursor = align_up_sz(cursor, 256);
        out_ledger.sub_ranges.push_back(VmmSubRange{cursor, r});
        cursor += r;
    }
    out_ledger.total_requested_bytes = cursor;
    out_ledger.total_mapped_bytes = align_up_sz(cursor, VmmPool::kDefaultGranularity);
    out_ledger.within_budget = (out_ledger.total_mapped_bytes > 0 && out_ledger.total_mapped_bytes < out_ledger.budget_limit_bytes &&
                                (out_ledger.total_mapped_bytes % VmmPool::kDefaultGranularity) == 0);
    if (!out_ledger.within_budget && err) *err = "Stage A VRAM exceeds 29.0 GiB ceiling";
    return out_ledger.within_budget;
}

void Qwen3VLEncoder::advise_drop_pagecache() noexcept {
    st_.advise_file_dontneed();
}

void Qwen3VLEncoder::release_stage_a(VmmPool& pool) {
    const bool was_loaded = stage_loaded_;
    // Always 100% release transient in-VRAM PrefixKvCache so Stage A unload guarantees post_free <= +32 MiB.
    prefix_kv_cache_.release_gpu();
#ifndef R9700_QWEN3VL_CPU_ONLY
#if defined(XUAN_ARCH_GFX1100)
    lm_streamer_.release();
    d_lm_layer_bases_.clear();
#endif
    blas_.release();
    pool.release_stage();
#else
    (void)pool;
#endif
    d_embed_tokens_ = d_vis_patch_w_ = d_vis_patch_b_ = d_vis_pos_w_ = nullptr;
    d_vis_merger_ = {}; d_deepstack_mergers_.clear(); d_vis_blocks_.clear(); d_lm_layers_.clear(); d_deepstack_feats_.clear();
    d_hidden_f32_ = nullptr;
    d_norm_buf_ = d_q_ = d_k_ = d_v_ = d_attn_out_ = d_proj_out_ = d_mlp_gate_ = d_mlp_up_ = d_mlp_act_ = nullptr;
    d_quant_a_ = nullptr; d_quant_scale_ = d_rope_cos_ = d_rope_sin_ = d_vis_cos_ = d_vis_sin_ = nullptr;
    d_token_ids_ = d_vis_positions_ = d_vis_cu_seqlens_ = nullptr; d_pos_ids_3xs_ = nullptr; d_attn_workspace_ = nullptr;
    d_vis_w_f32_ = d_vis_b_f32_ = d_vis_in_f32_ = d_vis_x_f32_ = d_vis_norm_f32_ = d_vis_qkv_f32_ = d_vis_mlp_mid_f32_ = d_vis_merged_ = nullptr;
    d_vis_qkv_bf16_ = d_vis_attn_out_ = nullptr;
    stage_loaded_ = false;
    if (was_loaded && drop_pagecache_on_release_) {
        advise_drop_pagecache();
    }
}

bool Qwen3VLEncoder::load_stage_a(VmmPool& pool, hipStream_t stream, std::string* err, hipStream_t dma_stream) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    (void)dma_stream;
    if (err) *err = "load_stage_a unavailable in R9700_QWEN3VL_CPU_ONLY build";
    return false;
#else
    if (!probed_) { if (err) *err = "open_and_probe must succeed before load_stage_a"; return false; }
    release_stage_a(pool);
    st_.advise(POSIX_MADV_WILLNEED);

#if defined(XUAN_ARCH_GFX1100)
    {
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
            ledger_.total_mapped_bytes + (1536ULL << 20) > free_b) {
            auto calc_lm_layer_bytes = [&](int32_t i) -> size_t {
                const auto lk = lm_layer_keys(i);
                size_t cur = 0;
                auto add_b = [&](size_t n) { cur = align_up_sz(cur, 256) + align_up_sz(n, 256); };
                auto add_qw = [&](const Qwen3VLQuantLinearKeys& ql) {
                    const auto& we = st_.at(ql.weight);
                    add_b(calc_tiled_i8_bytes(static_cast<int32_t>(we.shape[0]), static_cast<int32_t>(we.shape[1]), limits_.tile_int8_weights));
                    add_b(st_.at(ql.weight_scale).nbytes());
                };
                add_qw(lk.q_proj); add_qw(lk.k_proj); add_qw(lk.v_proj); add_qw(lk.o_proj);
                const auto& g_we = st_.at(lk.gate_proj.weight);
                const auto& u_we = st_.at(lk.up_proj.weight);
                if (g_we.shape.size() == 2 && u_we.shape.size() == 2 && g_we.shape == u_we.shape) {
                    const size_t one_b = calc_tiled_i8_bytes(static_cast<int32_t>(g_we.shape[0]), static_cast<int32_t>(g_we.shape[1]), limits_.tile_int8_weights);
                    add_b(one_b * 2ULL);
                    add_b(st_.at(lk.gate_proj.weight_scale).nbytes() + st_.at(lk.up_proj.weight_scale).nbytes());
                } else {
                    add_qw(lk.gate_proj); add_qw(lk.up_proj);
                }
                add_qw(lk.down_proj);
                add_b(st_.at(lk.input_layernorm_weight).nbytes());
                add_b(st_.at(lk.post_attention_layernorm_weight).nbytes());
                add_b(st_.at(lk.q_norm_weight).nbytes());
                add_b(st_.at(lk.k_norm_weight).nbytes());
                return align_up_sz(cur + (64ULL << 10), 256);
            };
            size_t lm_layer_stride = 0;
            for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
                lm_layer_stride = std::max(lm_layer_stride, calc_lm_layer_bytes(i));
            }
            const size_t act_alloc_bytes = std::max<size_t>(ledger_.lm_activation_bytes, 64ULL << 20);
            const size_t non_lm_bytes = align_up_sz(
                ledger_.embed_tokens_bytes + ledger_.vision_weight_bytes + act_alloc_bytes +
                ledger_.lm_attn_workspace_bytes + ledger_.vision_activation_bytes +
                ledger_.blas_workspace_bytes + (32ULL << 20),
                VmmPool::kDefaultGranularity);
            const size_t vram_budget = (free_b > (1536ULL << 20)) ? (free_b - (1536ULL << 20)) : 0;
            const HybridBlockPlan plan = plan_hybrid_blocks(
                static_cast<uint32_t>(cfg_.num_hidden_layers),
                lm_layer_stride, vram_budget, non_lm_bytes, /*repack_scratch=*/0, /*avail_host=*/0, /*ring_slots=*/2);
            if (!plan.valid) {
                if (err) *err = "Qwen3VL BlockStreamer plan failed: " + plan.note;
                return false;
            }
            if (!pool.allocate_stage(non_lm_bytes, err)) return false;
            if (!lm_streamer_.init_unpopulated(plan, err)) {
                pool.release_stage();
                return false;
            }
            std::fprintf(stderr,
                         "[Qwen3VL-BlockStreamer] K=%u resident + %u streamed (%zu MiB/L, LM_VRAM=%zu MiB, NonLM=%zu MiB, Pinned=%zu MiB)\n",
                         plan.resident_blocks, plan.streamed_blocks,
                         plan.block_stride_bytes >> 20, plan.total_vram_bytes >> 20,
                         non_lm_bytes >> 20, plan.host_pinned_bytes >> 20);

            auto sub_raw = [&](size_t nb) -> void* { return pool.sub_alloc(align_up_sz(nb, 256), 256); };
            std::vector<WeightStreamItem> non_lm_items;
            bool alloc_ok = true;
            auto alloc_raw = [&](const std::string& k) -> const void* {
                const auto& e = st_.at(k);
                void* d = sub_raw(e.nbytes());
                if (!d) { alloc_ok = false; return nullptr; }
                WeightStreamItem item{};
                item.src_host = e.host_ptr; item.dst_dev = d; item.nbytes = e.nbytes();
                non_lm_items.push_back(item);
                return d;
            };
            auto up_bf16 = [&](const std::string& k) { return static_cast<const __hip_bfloat16*>(alloc_raw(k)); };
            const auto gk = global_keys();
            if (!(d_embed_tokens_ = up_bf16(gk.embed_tokens_weight))) {
                release_stage_a(pool);
                if (err) *err = "Stage A sub_alloc failed for embed_tokens (BlockStreamer)";
                return false;
            }
            if (limits_.max_vision_patches > 0) {
                d_vis_patch_w_ = up_bf16(gk.visual_patch_embed_proj_weight);
                d_vis_patch_b_ = up_bf16(gk.visual_patch_embed_proj_bias);
                d_vis_pos_w_ = up_bf16(gk.visual_pos_embed_weight);
                auto load_merger = [&](const Qwen3VLMergerKeySet& mk, Qwen3VLMergerDeviceViews& mv) {
                    mv.norm_w = up_bf16(mk.norm_weight); mv.norm_b = up_bf16(mk.norm_bias);
                    mv.fc1_w = up_bf16(mk.linear_fc1_weight); mv.fc1_b = up_bf16(mk.linear_fc1_bias);
                    mv.fc2_w = up_bf16(mk.linear_fc2_weight); mv.fc2_b = up_bf16(mk.linear_fc2_bias);
                };
                load_merger(gk.visual_merger, d_vis_merger_);
                d_vis_blocks_.resize(static_cast<size_t>(cfg_.vision.depth));
                for (int32_t b = 0; b < cfg_.vision.depth; ++b) {
                    const auto vk = vision_block_keys(b); auto& vb = d_vis_blocks_[b];
                    vb.norm1_w = up_bf16(vk.norm1_weight); vb.norm1_b = up_bf16(vk.norm1_bias);
                    vb.norm2_w = up_bf16(vk.norm2_weight); vb.norm2_b = up_bf16(vk.norm2_bias);
                    vb.attn_qkv_w = up_bf16(vk.attn_qkv_weight); vb.attn_qkv_b = up_bf16(vk.attn_qkv_bias);
                    vb.attn_proj_w = up_bf16(vk.attn_proj_weight); vb.attn_proj_b = up_bf16(vk.attn_proj_bias);
                    vb.mlp_fc1_w = up_bf16(vk.mlp_fc1_weight); vb.mlp_fc1_b = up_bf16(vk.mlp_fc1_bias);
                    vb.mlp_fc2_w = up_bf16(vk.mlp_fc2_weight); vb.mlp_fc2_b = up_bf16(vk.mlp_fc2_bias);
                }
                d_deepstack_mergers_.resize(static_cast<size_t>(cfg_.vision.num_deepstack_mergers));
                for (int32_t m = 0; m < cfg_.vision.num_deepstack_mergers; ++m) load_merger(deepstack_merger_keys(m), d_deepstack_mergers_[m]);
            }
            if (!alloc_ok) { release_stage_a(pool); if (err) *err = "Stage A non-LM weight sub_alloc failed"; return false; }

            const size_t S = static_cast<size_t>(limits_.max_seq_len), M_pad = align_up_sz(S, 128);
            const size_t max_k = static_cast<size_t>(std::max({cfg_.hidden_size, cfg_.q_dim, cfg_.intermediate_size}));
            const size_t P = static_cast<size_t>(limits_.max_vision_patches);
            const size_t ms = static_cast<size_t>(std::max(1, cfg_.vision.spatial_merge_size)), P_merged = P / (ms * ms);
            const size_t patch_dim = static_cast<size_t>(cfg_.vision.in_channels * cfg_.vision.temporal_patch_size * cfg_.vision.patch_size * cfg_.vision.patch_size);
            const size_t vis_vh = static_cast<size_t>(cfg_.vision.hidden_size), vis_vi = static_cast<size_t>(cfg_.vision.intermediate_size);
            const size_t vis_md = static_cast<size_t>(cfg_.vision.merge_hidden_size), vis_oh = static_cast<size_t>(cfg_.vision.out_hidden_size);
            const size_t max_vis_w_elems = std::max({vis_vh * patch_dim, 3 * vis_vh * vis_vh, vis_vi * vis_vh, vis_md * vis_md, vis_oh * vis_md});
            const size_t max_vis_b_elems = std::max({3 * vis_vh, vis_vi, vis_md, vis_oh});

            uint8_t* act_base = static_cast<uint8_t*>(sub_raw(act_alloc_bytes));
            if (!act_base) { release_stage_a(pool); if (err) *err = "Stage A activation sub_alloc failed"; return false; }
            size_t ac = 0;
            auto bump = [&](size_t nb) -> void* { ac = align_up_sz(ac, 256); void* p = act_base + ac; ac += nb; return p; };
            d_hidden_f32_ = static_cast<float*>(bump(S * cfg_.hidden_size * 4)); d_norm_buf_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.hidden_size * 2));
            d_quant_a_ = static_cast<int8_t*>(bump(M_pad * max_k)); d_quant_scale_ = static_cast<float*>(bump(M_pad * 4));
            d_q_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.q_dim * 2)); d_k_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.kv_dim * 2)); d_v_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.kv_dim * 2));
            d_attn_out_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.q_dim * 2)); d_proj_out_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.hidden_size * 2));
            d_mlp_gate_ = static_cast<__hip_bfloat16*>(bump(S * 2 * cfg_.intermediate_size * 2)); d_mlp_up_ = d_mlp_gate_ + S * cfg_.intermediate_size; d_mlp_act_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.intermediate_size * 2));
            d_token_ids_ = static_cast<int32_t*>(bump(S * 4)); d_vis_positions_ = static_cast<int32_t*>(bump(S * 4)); d_pos_ids_3xs_ = static_cast<int64_t*>(bump(3 * S * 8));
            d_rope_cos_ = static_cast<float*>(bump(S * (cfg_.head_dim / 2) * 4)); d_rope_sin_ = static_cast<float*>(bump(S * (cfg_.head_dim / 2) * 4));
            d_attn_workspace_ = sub_raw(ledger_.lm_attn_workspace_bytes);
            if (limits_.max_vision_patches > 0) {
                d_vis_w_f32_ = static_cast<float*>(sub_raw(max_vis_w_elems * 4));
                d_vis_b_f32_ = static_cast<float*>(sub_raw(max_vis_b_elems * 4));
                d_vis_in_f32_ = static_cast<float*>(sub_raw(P * patch_dim * 4));
                d_vis_x_f32_ = static_cast<float*>(sub_raw(P * vis_vh * 4));
                d_vis_norm_f32_ = static_cast<float*>(sub_raw(std::max(P * vis_vh, P_merged * vis_md) * 4));
                d_vis_qkv_f32_ = static_cast<float*>(sub_raw(std::max(P * 3 * vis_vh, P_merged * vis_oh) * 4));
                d_vis_mlp_mid_f32_ = static_cast<float*>(sub_raw(std::max({P * vis_vi, P_merged * vis_md, (P * 3 * vis_vh + 1) / 2}) * 4));
                d_vis_qkv_bf16_ = reinterpret_cast<__hip_bfloat16*>(d_vis_mlp_mid_f32_);
                d_vis_attn_out_ = static_cast<__hip_bfloat16*>(sub_raw(P * vis_vh * 2));
                d_vis_merged_ = static_cast<float*>(sub_raw(P_merged * vis_oh * 4));
                d_vis_cos_ = static_cast<float*>(sub_raw(P * static_cast<size_t>(cfg_.vision.head_dim / 2) * 4));
                d_vis_sin_ = static_cast<float*>(sub_raw(P * static_cast<size_t>(cfg_.vision.head_dim / 2) * 4));
                d_vis_cu_seqlens_ = static_cast<int32_t*>(sub_raw((S + 1) * 4));
                d_deepstack_feats_.resize(static_cast<size_t>(cfg_.vision.num_deepstack_mergers));
                for (int32_t m = 0; m < cfg_.vision.num_deepstack_mergers; ++m) d_deepstack_feats_[m] = static_cast<float*>(sub_raw(P_merged * vis_oh * 4));
            }
            if (!blas_.init(ledger_.blas_workspace_bytes, ledger_.blas_workspace_bytes ? sub_raw(ledger_.blas_workspace_bytes) : nullptr, err)) {
                release_stage_a(pool);
                return false;
            }

            hipStream_t eff_dma_stream = dma_stream;
            if (eff_dma_stream == nullptr && (&r9700::app::gpu_backend_dma_stream_0 != nullptr)) {
                eff_dma_stream = r9700::app::gpu_backend_dma_stream_0();
            }
            if (eff_dma_stream == nullptr) eff_dma_stream = stream;

            constexpr size_t kStageSlotBytes = 32ULL << 20;
            const size_t stage_slot_aligned = align_up_sz(kStageSlotBytes, 256);
            void* d_stage0 = limits_.tile_int8_weights ? static_cast<void*>(act_base) : nullptr;
            void* d_stage1 = limits_.tile_int8_weights ? static_cast<void*>(act_base + stage_slot_aligned) : nullptr;
            const size_t d_stage_cap = limits_.tile_int8_weights ? kStageSlotBytes : 0;

            PipelinedWeightStreamer streamer;
            if (!streamer.init(kStageSlotBytes, d_stage0, d_stage1, d_stage_cap, eff_dma_stream, stream, 0, err, &kernels::launch_repack_weight_i8_tiled)) {
                release_stage_a(pool);
                return false;
            }

            auto pack_lm_layer = [&](int32_t i, uint8_t* dst_base, std::vector<WeightStreamItem>& items) -> bool {
                size_t cur = 0;
                auto b_alloc = [&](size_t nb) -> void* {
                    cur = align_up_sz(cur, 256);
                    if (cur + nb > lm_layer_stride) return nullptr;
                    void* p = dst_base + cur;
                    cur += align_up_sz(nb, 256);
                    return p;
                };
                auto add_raw = [&](const std::string& k) -> const void* {
                    const auto& e = st_.at(k);
                    void* d = b_alloc(e.nbytes());
                    if (!d) return nullptr;
                    WeightStreamItem it{}; it.src_host = e.host_ptr; it.dst_dev = d; it.nbytes = e.nbytes();
                    items.push_back(it);
                    return d;
                };
                const auto lk = lm_layer_keys(i);
                auto& ly = d_lm_layers_[i];
                d_lm_layer_bases_[i] = dst_base;
                auto add_qw = [&](const Qwen3VLQuantLinearKeys& ql, QuantWeightView& qv, void* pre) -> bool {
                    const auto& we = st_.at(ql.weight);
                    qv.N = static_cast<int32_t>(we.shape[0]); qv.K = static_cast<int32_t>(we.shape[1]);
                    qv.convrot_group = static_cast<int16_t>(cfg_.quant.convrot_groupsize);
                    qv.weight_tiled = limits_.tile_int8_weights;
                    qv.weight_preswizzled = limits_.tile_int8_weights && ((qv.K & 63) == 0);
                    qv.qdata = pre ? static_cast<int8_t*>(pre) : static_cast<int8_t*>(b_alloc(calc_tiled_i8_bytes(qv.N, qv.K, qv.weight_tiled)));
                    if (!qv.qdata) return false;
                    WeightStreamItem it{};
                    it.src_host = we.host_ptr; it.dst_dev = const_cast<int8_t*>(qv.qdata); it.nbytes = we.nbytes();
                    it.repack_i8_btiled = qv.weight_tiled; it.N = qv.N; it.K = qv.K; it.repack_preswizzle = qv.weight_preswizzled;
                    items.push_back(it);
                    return true;
                };
                if (!add_qw(lk.q_proj, ly.q_proj, nullptr) || !add_qw(lk.k_proj, ly.k_proj, nullptr) ||
                    !add_qw(lk.v_proj, ly.v_proj, nullptr) || !add_qw(lk.o_proj, ly.o_proj, nullptr)) return false;
                const auto& g_we = st_.at(lk.gate_proj.weight);
                const auto& u_we = st_.at(lk.up_proj.weight);
                if (g_we.shape.size() == 2 && u_we.shape.size() == 2 && g_we.shape == u_we.shape) {
                    const size_t one_b = calc_tiled_i8_bytes(static_cast<int32_t>(g_we.shape[0]), static_cast<int32_t>(g_we.shape[1]), limits_.tile_int8_weights);
                    uint8_t* gu_base = static_cast<uint8_t*>(b_alloc(one_b * 2ULL));
                    if (!gu_base || !add_qw(lk.gate_proj, ly.gate_proj, gu_base) || !add_qw(lk.up_proj, ly.up_proj, gu_base + one_b)) return false;
                    ly.gate_up_proj = ly.gate_proj;
                    ly.gate_up_proj.N = ly.gate_proj.N + ly.up_proj.N;
                } else {
                    if (!add_qw(lk.gate_proj, ly.gate_proj, nullptr) || !add_qw(lk.up_proj, ly.up_proj, nullptr)) return false;
                }
                if (!add_qw(lk.down_proj, ly.down_proj, nullptr)) return false;

                ly.input_layernorm_w = static_cast<const __hip_bfloat16*>(add_raw(lk.input_layernorm_weight));
                ly.post_attention_layernorm_w = static_cast<const __hip_bfloat16*>(add_raw(lk.post_attention_layernorm_weight));
                ly.q_norm_w = static_cast<const __hip_bfloat16*>(add_raw(lk.q_norm_weight));
                ly.k_norm_w = static_cast<const __hip_bfloat16*>(add_raw(lk.k_norm_weight));
                ly.q_proj.scale = static_cast<const float*>(add_raw(lk.q_proj.weight_scale));
                ly.k_proj.scale = static_cast<const float*>(add_raw(lk.k_proj.weight_scale));
                ly.v_proj.scale = static_cast<const float*>(add_raw(lk.v_proj.weight_scale));
                ly.o_proj.scale = static_cast<const float*>(add_raw(lk.o_proj.weight_scale));
                const auto& gs_e = st_.at(lk.gate_proj.weight_scale);
                const auto& us_e = st_.at(lk.up_proj.weight_scale);
                if (ly.gate_up_proj.qdata != nullptr && gs_e.nbytes() == us_e.nbytes() &&
                    gs_e.nbytes() == static_cast<size_t>(ly.gate_proj.N) * sizeof(float)) {
                    uint8_t* gu_sc = static_cast<uint8_t*>(b_alloc(gs_e.nbytes() + us_e.nbytes()));
                    if (!gu_sc) return false;
                    items.push_back(WeightStreamItem{gs_e.host_ptr, gu_sc, gs_e.nbytes(), false, 0, 0, false});
                    items.push_back(WeightStreamItem{us_e.host_ptr, gu_sc + gs_e.nbytes(), us_e.nbytes(), false, 0, 0, false});
                    ly.gate_proj.scale = reinterpret_cast<const float*>(gu_sc);
                    ly.up_proj.scale = reinterpret_cast<const float*>(gu_sc + gs_e.nbytes());
                    ly.gate_up_proj.scale = ly.gate_proj.scale;
                } else {
                    ly.gate_proj.scale = static_cast<const float*>(add_raw(lk.gate_proj.weight_scale));
                    ly.up_proj.scale = static_cast<const float*>(add_raw(lk.up_proj.weight_scale));
                    ly.gate_up_proj = {};
                }
                ly.down_proj.scale = static_cast<const float*>(add_raw(lk.down_proj.weight_scale));
                return ly.input_layernorm_w && ly.post_attention_layernorm_w && ly.q_norm_w && ly.k_norm_w &&
                       ly.q_proj.scale && ly.k_proj.scale && ly.v_proj.scale && ly.o_proj.scale &&
                       ly.gate_proj.scale && ly.up_proj.scale && ly.down_proj.scale;
            };

            d_lm_layers_.assign(static_cast<size_t>(cfg_.num_hidden_layers), Qwen3VLLayerDeviceViews{});
            d_lm_layer_bases_.assign(static_cast<size_t>(cfg_.num_hidden_layers), nullptr);

            // 1. Batch-upload non-LM + resident LM layers [0..K-1] sorted by safetensors offset
            std::vector<WeightStreamItem> res_items = std::move(non_lm_items);
            for (uint32_t i = 0; i < plan.resident_blocks; ++i) {
                uint8_t* dst = static_cast<uint8_t*>(lm_streamer_.resident_block_dev_ptr(i));
                if (!pack_lm_layer(static_cast<int32_t>(i), dst, res_items)) {
                    streamer.release(); release_stage_a(pool);
                    if (err) *err = "Stage A resident LM layer pack failed";
                    return false;
                }
            }
            std::sort(res_items.begin(), res_items.end(),
                      [](const WeightStreamItem& a, const WeightStreamItem& b) noexcept {
                          return reinterpret_cast<uintptr_t>(a.src_host) < reinterpret_cast<uintptr_t>(b.src_host);
                      });
            for (const auto& it : res_items) {
                if (!streamer.enqueue(it, err)) { streamer.release(); release_stage_a(pool); return false; }
            }
            if (!streamer.flush(err)) { streamer.release(); release_stage_a(pool); return false; }

            // 2. GPU-repack each overflow LM layer [K..N-1] via slot 0 and copy D2H into pinned host ring
            uint8_t* slot0 = static_cast<uint8_t*>(lm_streamer_.slot_dev_ptr(0));
            for (uint32_t i = plan.resident_blocks; i < plan.total_blocks; ++i) {
                std::vector<WeightStreamItem> ov_items;
                if (!pack_lm_layer(static_cast<int32_t>(i), slot0, ov_items)) {
                    streamer.release(); release_stage_a(pool);
                    if (err) *err = "Stage A overflow LM layer pack failed";
                    return false;
                }
                std::sort(ov_items.begin(), ov_items.end(),
                          [](const WeightStreamItem& a, const WeightStreamItem& b) noexcept {
                              return reinterpret_cast<uintptr_t>(a.src_host) < reinterpret_cast<uintptr_t>(b.src_host);
                          });
                for (const auto& it : ov_items) {
                    if (!streamer.enqueue(it, err)) { streamer.release(); release_stage_a(pool); return false; }
                }
                if (!streamer.flush(err) ||
                    !hip_ok(hipStreamSynchronize(stream), "qwen3vl_ov_sync", err) ||
                    !hip_ok(hipMemcpy(lm_streamer_.overflow_block_host_ptr(i), slot0, lm_layer_stride, hipMemcpyDeviceToHost),
                            "qwen3vl_ov_d2h", err)) {
                    streamer.release(); release_stage_a(pool);
                    return false;
                }
            }
            streamer.release();
            return (stage_loaded_ = true);
        }
    }
#endif

    if (!pool.allocate_stage(ledger_.total_requested_bytes, err)) return false;
    auto sub_raw = [&](size_t nb) -> void* { return pool.sub_alloc(align_up_sz(nb, 256), 256); };

    std::vector<WeightStreamItem> upload_items;
    upload_items.reserve(static_cast<size_t>(ledger_.bound_tensor_count));
    bool alloc_ok = true;
    auto alloc_raw = [&](const std::string& k) -> const void* {
        const auto& e = st_.at(k);
        void* d = sub_raw(e.nbytes());
        if (!d) { alloc_ok = false; return nullptr; }
        WeightStreamItem item{};
        item.src_host = e.host_ptr;
        item.dst_dev = d;
        item.nbytes = e.nbytes();
        item.repack_i8_btiled = false;
        upload_items.push_back(item);
        return d;
    };
    auto up_bf16 = [&](const std::string& k) { return static_cast<const __hip_bfloat16*>(alloc_raw(k)); };
    auto up_f32 = [&](const std::string& k) { return static_cast<const float*>(alloc_raw(k)); };
    const auto gk = global_keys();
    if (!(d_embed_tokens_ = up_bf16(gk.embed_tokens_weight))) { if (err) *err = "Stage A sub_alloc failed for embed_tokens"; return false; }
    d_lm_layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i); auto& ly = d_lm_layers_[i];
        auto enqueue_qw = [&](const Qwen3VLQuantLinearKeys& ql, QuantWeightView& qv, void* prealloc_qdata) {
            const auto& we = st_.at(ql.weight);
            qv.N = static_cast<int32_t>(we.shape[0]); qv.K = static_cast<int32_t>(we.shape[1]);
            qv.convrot_group = static_cast<int16_t>(cfg_.quant.convrot_groupsize);
            qv.weight_tiled = limits_.tile_int8_weights;
            qv.weight_preswizzled = limits_.tile_int8_weights && ((qv.K & 63) == 0);
            qv.qdata = prealloc_qdata
                ? static_cast<int8_t*>(prealloc_qdata)
                : static_cast<int8_t*>(sub_raw(calc_tiled_i8_bytes(qv.N, qv.K, qv.weight_tiled)));
            if (!qv.qdata) { alloc_ok = false; return; }
            WeightStreamItem item{};
            item.src_host = we.host_ptr;
            item.dst_dev = const_cast<int8_t*>(qv.qdata);
            item.nbytes = we.nbytes();
            item.repack_i8_btiled = qv.weight_tiled;
            item.N = qv.N;
            item.K = qv.K;
            item.repack_preswizzle = qv.weight_preswizzled;
            upload_items.push_back(item);
        };
        enqueue_qw(lk.q_proj, ly.q_proj, nullptr);
        enqueue_qw(lk.k_proj, ly.k_proj, nullptr);
        enqueue_qw(lk.v_proj, ly.v_proj, nullptr);
        enqueue_qw(lk.o_proj, ly.o_proj, nullptr);
        // Allocate gate_proj and up_proj back-to-back in one contiguous slab for PairedSwiGLU.
        const auto& g_we = st_.at(lk.gate_proj.weight);
        const auto& u_we = st_.at(lk.up_proj.weight);
        if (g_we.shape.size() == 2 && u_we.shape.size() == 2 && g_we.shape == u_we.shape) {
            const size_t one_bytes = calc_tiled_i8_bytes(
                static_cast<int32_t>(g_we.shape[0]), static_cast<int32_t>(g_we.shape[1]), limits_.tile_int8_weights);
            uint8_t* gu_base = static_cast<uint8_t*>(sub_raw(one_bytes * 2ULL));
            if (!gu_base) { alloc_ok = false; }
            enqueue_qw(lk.gate_proj, ly.gate_proj, gu_base);
            enqueue_qw(lk.up_proj, ly.up_proj, gu_base ? (gu_base + one_bytes) : nullptr);
            if (gu_base) {
                ly.gate_up_proj = ly.gate_proj;
                ly.gate_up_proj.N = ly.gate_proj.N + ly.up_proj.N;
            }
        } else {
            enqueue_qw(lk.gate_proj, ly.gate_proj, nullptr);
            enqueue_qw(lk.up_proj, ly.up_proj, nullptr);
        }
        enqueue_qw(lk.down_proj, ly.down_proj, nullptr);
    }
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i); auto& ly = d_lm_layers_[i];
        ly.input_layernorm_w = up_bf16(lk.input_layernorm_weight); ly.post_attention_layernorm_w = up_bf16(lk.post_attention_layernorm_weight);
        ly.q_norm_w = up_bf16(lk.q_norm_weight); ly.k_norm_w = up_bf16(lk.k_norm_weight);
        ly.q_proj.scale = up_f32(lk.q_proj.weight_scale); ly.k_proj.scale = up_f32(lk.k_proj.weight_scale); ly.v_proj.scale = up_f32(lk.v_proj.weight_scale);
        ly.o_proj.scale = up_f32(lk.o_proj.weight_scale);
        // Allocate gate_proj and up_proj scales contiguously [2*F] so gate_up_proj.scale works for PairedSwiGLU.
        const auto& gs_e = st_.at(lk.gate_proj.weight_scale);
        const auto& us_e = st_.at(lk.up_proj.weight_scale);
        if (ly.gate_up_proj.qdata != nullptr && gs_e.nbytes() == us_e.nbytes() &&
            gs_e.nbytes() == static_cast<size_t>(ly.gate_proj.N) * sizeof(float)) {
            uint8_t* gu_sc = static_cast<uint8_t*>(sub_raw(gs_e.nbytes() + us_e.nbytes()));
            if (!gu_sc) {
                alloc_ok = false;
            } else {
                WeightStreamItem ig{gs_e.host_ptr, gu_sc, gs_e.nbytes(), false, 0, 0, false};
                WeightStreamItem iu{us_e.host_ptr, gu_sc + gs_e.nbytes(), us_e.nbytes(), false, 0, 0, false};
                upload_items.push_back(ig);
                upload_items.push_back(iu);
                ly.gate_proj.scale = reinterpret_cast<const float*>(gu_sc);
                ly.up_proj.scale = reinterpret_cast<const float*>(gu_sc + gs_e.nbytes());
                ly.gate_up_proj.scale = ly.gate_proj.scale;
            }
        } else {
            ly.gate_proj.scale = up_f32(lk.gate_proj.weight_scale);
            ly.up_proj.scale = up_f32(lk.up_proj.weight_scale);
            ly.gate_up_proj = {};
        }
        ly.down_proj.scale = up_f32(lk.down_proj.weight_scale);
    }
    if (limits_.max_vision_patches > 0) {
        d_vis_patch_w_ = up_bf16(gk.visual_patch_embed_proj_weight); d_vis_patch_b_ = up_bf16(gk.visual_patch_embed_proj_bias); d_vis_pos_w_ = up_bf16(gk.visual_pos_embed_weight);
        auto load_merger = [&](const Qwen3VLMergerKeySet& mk, Qwen3VLMergerDeviceViews& mv) {
            mv.norm_w = up_bf16(mk.norm_weight); mv.norm_b = up_bf16(mk.norm_bias); mv.fc1_w = up_bf16(mk.linear_fc1_weight);
            mv.fc1_b = up_bf16(mk.linear_fc1_bias); mv.fc2_w = up_bf16(mk.linear_fc2_weight); mv.fc2_b = up_bf16(mk.linear_fc2_bias);
        };
        load_merger(gk.visual_merger, d_vis_merger_);
        d_vis_blocks_.resize(static_cast<size_t>(cfg_.vision.depth));
        for (int32_t b = 0; b < cfg_.vision.depth; ++b) {
            const auto vk = vision_block_keys(b); auto& vb = d_vis_blocks_[b];
            vb.norm1_w = up_bf16(vk.norm1_weight); vb.norm1_b = up_bf16(vk.norm1_bias); vb.norm2_w = up_bf16(vk.norm2_weight); vb.norm2_b = up_bf16(vk.norm2_bias);
            vb.attn_qkv_w = up_bf16(vk.attn_qkv_weight); vb.attn_qkv_b = up_bf16(vk.attn_qkv_bias); vb.attn_proj_w = up_bf16(vk.attn_proj_weight); vb.attn_proj_b = up_bf16(vk.attn_proj_bias);
            vb.mlp_fc1_w = up_bf16(vk.mlp_fc1_weight); vb.mlp_fc1_b = up_bf16(vk.mlp_fc1_bias); vb.mlp_fc2_w = up_bf16(vk.mlp_fc2_weight); vb.mlp_fc2_b = up_bf16(vk.mlp_fc2_bias);
        }
        d_deepstack_mergers_.resize(static_cast<size_t>(cfg_.vision.num_deepstack_mergers));
        for (int32_t m = 0; m < cfg_.vision.num_deepstack_mergers; ++m) load_merger(deepstack_merger_keys(m), d_deepstack_mergers_[m]);
    }
    if (!alloc_ok) { if (err) *err = "Stage A weight sub_alloc failed"; return false; }

    const size_t S = static_cast<size_t>(limits_.max_seq_len), M_pad = align_up_sz(S, 128);
    const size_t max_k = static_cast<size_t>(std::max({cfg_.hidden_size, cfg_.q_dim, cfg_.intermediate_size}));
    const size_t P = static_cast<size_t>(limits_.max_vision_patches);
    const size_t ms = static_cast<size_t>(std::max(1, cfg_.vision.spatial_merge_size)), P_merged = P / (ms * ms);
    const size_t patch_dim = static_cast<size_t>(cfg_.vision.in_channels * cfg_.vision.temporal_patch_size * cfg_.vision.patch_size * cfg_.vision.patch_size);
    const size_t vis_vh = static_cast<size_t>(cfg_.vision.hidden_size), vis_vi = static_cast<size_t>(cfg_.vision.intermediate_size);
    const size_t vis_md = static_cast<size_t>(cfg_.vision.merge_hidden_size), vis_oh = static_cast<size_t>(cfg_.vision.out_hidden_size);
    const size_t max_vis_w_elems = std::max({vis_vh * patch_dim, 3 * vis_vh * vis_vh, vis_vi * vis_vh, vis_md * vis_md, vis_oh * vis_md});
    const size_t max_vis_b_elems = std::max({3 * vis_vh, vis_vi, vis_md, vis_oh});

    uint8_t* act_base = static_cast<uint8_t*>(sub_raw(ledger_.lm_activation_bytes));
    if (!act_base) { if (err) *err = "Stage A activation sub_alloc failed"; return false; }
    size_t ac = 0;
    auto bump = [&](size_t nb) -> void* { ac = align_up_sz(ac, 256); void* p = act_base + ac; ac += nb; return p; };
    d_hidden_f32_ = static_cast<float*>(bump(S * cfg_.hidden_size * 4)); d_norm_buf_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.hidden_size * 2));
    d_quant_a_ = static_cast<int8_t*>(bump(M_pad * max_k)); d_quant_scale_ = static_cast<float*>(bump(M_pad * 4));
    d_q_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.q_dim * 2)); d_k_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.kv_dim * 2)); d_v_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.kv_dim * 2));
    d_attn_out_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.q_dim * 2)); d_proj_out_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.hidden_size * 2));
    d_mlp_gate_ = static_cast<__hip_bfloat16*>(bump(S * 2 * cfg_.intermediate_size * 2)); d_mlp_up_ = d_mlp_gate_ + S * cfg_.intermediate_size; d_mlp_act_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.intermediate_size * 2));
    d_token_ids_ = static_cast<int32_t*>(bump(S * 4)); d_vis_positions_ = static_cast<int32_t*>(bump(S * 4)); d_pos_ids_3xs_ = static_cast<int64_t*>(bump(3 * S * 8));
    d_rope_cos_ = static_cast<float*>(bump(S * (cfg_.head_dim / 2) * 4)); d_rope_sin_ = static_cast<float*>(bump(S * (cfg_.head_dim / 2) * 4));

    d_attn_workspace_ = sub_raw(ledger_.lm_attn_workspace_bytes);
    if (limits_.max_vision_patches > 0) {
        d_vis_w_f32_ = static_cast<float*>(sub_raw(max_vis_w_elems * 4));
        d_vis_b_f32_ = static_cast<float*>(sub_raw(max_vis_b_elems * 4));
        d_vis_in_f32_ = static_cast<float*>(sub_raw(P * patch_dim * 4));
        d_vis_x_f32_ = static_cast<float*>(sub_raw(P * vis_vh * 4));
        d_vis_norm_f32_ = static_cast<float*>(sub_raw(std::max(P * vis_vh, P_merged * vis_md) * 4));
        d_vis_qkv_f32_ = static_cast<float*>(sub_raw(std::max(P * 3 * vis_vh, P_merged * vis_oh) * 4));
        d_vis_mlp_mid_f32_ = static_cast<float*>(sub_raw(std::max({P * vis_vi, P_merged * vis_md, (P * 3 * vis_vh + 1) / 2}) * 4));
        d_vis_qkv_bf16_ = reinterpret_cast<__hip_bfloat16*>(d_vis_mlp_mid_f32_);
        d_vis_attn_out_ = static_cast<__hip_bfloat16*>(sub_raw(P * vis_vh * 2));
        d_vis_merged_ = static_cast<float*>(sub_raw(P_merged * vis_oh * 4));
        d_vis_cos_ = static_cast<float*>(sub_raw(P * static_cast<size_t>(cfg_.vision.head_dim / 2) * 4));
        d_vis_sin_ = static_cast<float*>(sub_raw(P * static_cast<size_t>(cfg_.vision.head_dim / 2) * 4));
        d_vis_cu_seqlens_ = static_cast<int32_t*>(sub_raw((S + 1) * 4));
        d_deepstack_feats_.resize(static_cast<size_t>(cfg_.vision.num_deepstack_mergers));
        for (int32_t m = 0; m < cfg_.vision.num_deepstack_mergers; ++m) d_deepstack_feats_[m] = static_cast<float*>(sub_raw(P_merged * vis_oh * 4));
    }
    if (!blas_.init(ledger_.blas_workspace_bytes, ledger_.blas_workspace_bytes ? sub_raw(ledger_.blas_workspace_bytes) : nullptr, err)) return false;

    // Sort ALL weight uploads strictly by ascending safetensors physical offset (src_host)
    // to eliminate 737 backward seeks and the 22.6 GB layer 9->10 seek.
    std::sort(upload_items.begin(), upload_items.end(),
              [](const WeightStreamItem& a, const WeightStreamItem& b) noexcept {
                  return reinterpret_cast<uintptr_t>(a.src_host) < reinterpret_cast<uintptr_t>(b.src_host);
              });

    // True dual-stream H2D + Repack overlap: prefer caller dma_stream or persistent gpu_backend_dma_stream_0().
    // PipelinedWeightStreamer enforces hipEventRecord/hipStreamWaitEvent handoff across both streams.
    hipStream_t eff_dma_stream = dma_stream;
    if (eff_dma_stream == nullptr && (&r9700::app::gpu_backend_dma_stream_0 != nullptr)) {
        eff_dma_stream = r9700::app::gpu_backend_dma_stream_0();
    }
    if (eff_dma_stream == nullptr) {
        eff_dma_stream = stream;
    }

    constexpr size_t kStageSlotBytes = 32ULL << 20; // 32 MiB ping-pong slots
    const size_t stage_slot_aligned = align_up_sz(kStageSlotBytes, 256);
    void* d_stage0 = limits_.tile_int8_weights ? static_cast<void*>(act_base) : nullptr;
    void* d_stage1 = limits_.tile_int8_weights ? static_cast<void*>(act_base + stage_slot_aligned) : nullptr;
    const size_t d_stage_cap = limits_.tile_int8_weights ? kStageSlotBytes : 0;

    PipelinedWeightStreamer streamer;
    if (!streamer.init(
            kStageSlotBytes,
            d_stage0,
            d_stage1,
            d_stage_cap,
            eff_dma_stream,
            stream,
            /*cpu_threads=*/0,
            err,
            &kernels::launch_repack_weight_i8_tiled)) {
        return false;
    }
    for (const WeightStreamItem& item : upload_items) {
        if (!streamer.enqueue(item, err)) return false;
    }
    if (!streamer.flush(err)) return false;
    streamer.release();
    return (stage_loaded_ = true);
#endif
}

std::string Qwen3VLEncoder::compute_span_asset_key(const H3VisionSpanInfo& sp) const {
    AssetVisionCacheKeyInput kin{};
    kin.model_signature = model_signature_;
    kin.vision_depth = cfg_.vision.depth;
    kin.vision_hidden_size = cfg_.vision.hidden_size;
    kin.out_hidden_size = cfg_.vision.out_hidden_size;
    kin.num_deepstack = cfg_.vision.num_deepstack_mergers;
    kin.grid_t = sp.patch_data.grid_t;
    kin.grid_h = sp.patch_data.grid_h;
    kin.grid_w = sp.patch_data.grid_w;
    kin.resized_h = sp.patch_data.resized_h;
    kin.resized_w = sp.patch_data.resized_w;
    kin.merged_tokens = sp.patch_data.merged_tokens;
    kin.is_video_block = sp.is_video_block;
    kin.flatten_patches = sp.patch_data.flatten_patches.data();
    kin.flatten_patches_count = sp.patch_data.flatten_patches.size();
    kin.extra_tag = "fp32_vis_v2";
    return Qwen3VLAssetVisionCache::compute_patch_key(kin);
}

bool Qwen3VLEncoder::run_vision_span_gpu(
    const H3VisionSpanInfo& sp, int32_t merged_offset, int32_t& out_merged_tokens, hipStream_t stream, std::string* err) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    (void)sp; (void)merged_offset; (void)out_merged_tokens; (void)stream;
    if (err) *err = "run_vision_span_gpu unavailable in R9700_QWEN3VL_CPU_ONLY build";
    return false;
#else
    out_merged_tokens = 0;
    const int32_t vh = cfg_.vision.hidden_size, vi = cfg_.vision.intermediate_size, md = cfg_.vision.merge_hidden_size, oh = cfg_.vision.out_hidden_size;
    const int32_t patch_dim = cfg_.vision.in_channels * cfg_.vision.temporal_patch_size * cfg_.vision.patch_size * cfg_.vision.patch_size;
    const auto& pd = sp.patch_data;
    const int32_t flen = pd.grid_h * pd.grid_w;
    const int32_t total_patches = pd.grid_t * flen;
    if (total_patches <= 0 || total_patches > limits_.max_vision_patches) {
        if (err) *err = "Vision patches exceed Stage A limit";
        return false;
    }
    std::vector<std::array<int32_t, 3>> grids = {{pd.grid_t, pd.grid_h, pd.grid_w}};
    std::vector<int32_t> cu_seqlens = {0};
    for (int32_t t = 0; t < pd.grid_t; ++t) cu_seqlens.push_back(cu_seqlens.back() + flen);
    const int32_t max_vis_seq = flen;
    std::vector<float> h_pos_f32, h_cos, h_sin;
    cpu_ref::vision_interpolate_pos_embed_f32(h_vis_pos_embed_bf16_, cfg_.vision.num_position_embeddings, vh, cfg_.vision.spatial_merge_size, grids, h_pos_f32);
    cpu_ref::vision_rotary_cos_sin_f32(cfg_.vision.head_dim, cfg_.vision.spatial_merge_size, cfg_.vision.rope_theta, grids, h_cos, h_sin);
    if (!hip_ok(hipMemcpyAsync(d_vis_in_f32_, pd.flatten_patches.data(), pd.flatten_patches.size() * 4, hipMemcpyHostToDevice, stream), "vis_patch", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_norm_f32_, h_pos_f32.data(), h_pos_f32.size() * 4, hipMemcpyHostToDevice, stream), "vis_pos", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_cos_, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice, stream), "vis_cos", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_sin_, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice, stream), "vis_sin", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_cu_seqlens_, cu_seqlens.data(), cu_seqlens.size() * 4, hipMemcpyHostToDevice, stream), "vis_cu", err) ||
        !hip_ok(hipStreamSynchronize(stream), "vis_h2d_sync", err)) return false;

    const bool ab_bf16_vis_wmma = (std::getenv("H3_AB_BF16_VIS_WMMA") != nullptr);
    const bool ab_bf16_vis = (std::getenv("H3_AB_BF16_VIS") != nullptr);
    const bool ab_f32_vis_attn = (std::getenv("H3_AB_FP32_ATTN") != nullptr);
    __hip_bfloat16* ab_vis_x_bf = nullptr;
    __hip_bfloat16* ab_vis_o_bf = nullptr;
    struct AbVisGuard {
        __hip_bfloat16*& x; __hip_bfloat16*& o;
        ~AbVisGuard() { if (x) (void)hipFree(x); if (o) (void)hipFree(o); }
    } ab_vis_guard{ab_vis_x_bf, ab_vis_o_bf};
    if (ab_bf16_vis) {
        const size_t max_io = static_cast<size_t>(total_patches) * static_cast<size_t>(std::max({patch_dim, 3 * vh, vi, md, oh}));
        if (!hip_ok(hipMalloc(&ab_vis_x_bf, max_io * 2), "ab_vis_x", err) ||
            !hip_ok(hipMalloc(&ab_vis_o_bf, max_io * 2), "ab_vis_o", err)) return false;
    }
    auto round_vis_bf16 = [&](float* buf, int64_t n_el) {
        if (!ab_bf16_vis) return;
        kernels_qwen3vl::launch_f32_to_bf16(buf, ab_vis_x_bf, n_el, stream);
        kernels_qwen3vl::launch_bf16_to_f32(ab_vis_x_bf, buf, n_el, stream);
    };
    auto linear_f32_from_bf16_wb = [&](const float* x_f32, const __hip_bfloat16* w_bf16, const __hip_bfloat16* b_bf16,
                                       float* out_f32, int32_t M, int32_t N, int32_t K) -> bool {
        if (ab_bf16_vis) {
            kernels_qwen3vl::launch_f32_to_bf16(x_f32, ab_vis_x_bf, static_cast<int64_t>(M) * K, stream);
            if (!blas_.linear_bf16(ab_vis_x_bf, w_bf16, b_bf16, ab_vis_o_bf, M, N, K, stream, err)) return false;
            kernels_qwen3vl::launch_bf16_to_f32(ab_vis_o_bf, out_f32, static_cast<int64_t>(M) * N, stream);
            return true;
        }
        if (ab_bf16_vis_wmma) {
            kernels_qwen3vl::launch_vis_linear_bf16_wmma_f32(x_f32, w_bf16, b_bf16, out_f32, M, N, K, stream);
            return true;
        }
        // Default lossless FP32 Vision GEMM (dequantize BF16 weights -> FP32 + hipBLASLt FP32)
        // to prevent 27-layer single-BF16 drift triggering LM L43 head-44 sink flips.
        kernels_qwen3vl::launch_bf16_to_f32(w_bf16, d_vis_w_f32_, static_cast<int64_t>(N) * K, stream);
        if (b_bf16) {
            kernels_qwen3vl::launch_bf16_to_f32(b_bf16, d_vis_b_f32_, static_cast<int64_t>(N), stream);
        }
        return blas_.linear_f32(x_f32, d_vis_w_f32_, b_bf16 ? d_vis_b_f32_ : nullptr, out_f32, M, N, K, stream, err);
    };

    round_vis_bf16(d_vis_norm_f32_, static_cast<int64_t>(total_patches) * vh);
    if (!linear_f32_from_bf16_wb(d_vis_in_f32_, d_vis_patch_w_, d_vis_patch_b_, d_vis_x_f32_, total_patches, vh, patch_dim)) return false;
    kernels_qwen3vl::launch_residual_add_f32(d_vis_x_f32_, d_vis_norm_f32_, total_patches, vh, stream);
    round_vis_bf16(d_vis_x_f32_, static_cast<int64_t>(total_patches) * vh);

    const int32_t num_seqs = static_cast<int32_t>(cu_seqlens.size()) - 1, n_merged = total_patches / (md / vh);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.vision.head_dim));
    auto vis_ln = [&](const float* x_in, const __hip_bfloat16* nw, const __hip_bfloat16* nb, float* y_out, int32_t nrows, int32_t ndim) {
        kernels_qwen3vl::launch_layernorm_f32(x_in, nw, nb, y_out, nrows, ndim, cfg_.vision.norm_eps, stream);
        round_vis_bf16(y_out, static_cast<int64_t>(nrows) * ndim);
    };
    auto run_merger_gpu = [&](const Qwen3VLMergerDeviceViews& mv, int32_t norm_rows, int32_t norm_dim, float* dst_f32) -> bool {
        vis_ln(d_vis_x_f32_, mv.norm_w, mv.norm_b, d_vis_norm_f32_, norm_rows, norm_dim);
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, mv.fc1_w, mv.fc1_b, d_vis_mlp_mid_f32_, n_merged, md, md)) return false;
        kernels_qwen3vl::launch_gelu_f32(d_vis_mlp_mid_f32_, d_vis_mlp_mid_f32_, static_cast<int64_t>(n_merged) * md, false, stream);
        round_vis_bf16(d_vis_mlp_mid_f32_, static_cast<int64_t>(n_merged) * md);
        if (!linear_f32_from_bf16_wb(d_vis_mlp_mid_f32_, mv.fc2_w, mv.fc2_b, dst_f32, n_merged, oh, md)) return false;
        return true;
    };
    const size_t merged_elem_off = static_cast<size_t>(merged_offset) * static_cast<size_t>(oh);
    for (int32_t b = 0; b < cfg_.vision.depth; ++b) {
        const auto& vb = d_vis_blocks_[b];
        vis_ln(d_vis_x_f32_, vb.norm1_w, vb.norm1_b, d_vis_norm_f32_, total_patches, vh);
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, vb.attn_qkv_w, vb.attn_qkv_b, d_vis_qkv_f32_, total_patches, 3 * vh, vh)) return false;
        if (ab_f32_vis_attn) {
            kernels_qwen3vl::launch_vis_qkv_rope_f32_to_bf16(d_vis_qkv_f32_, d_vis_cos_, d_vis_sin_, d_vis_qkv_bf16_, total_patches, cfg_.vision.num_heads, cfg_.vision.head_dim, stream);
            kernels_qwen3vl::launch_ab_vis_varlen_attn_f32(d_vis_qkv_bf16_, d_vis_attn_out_, d_vis_cu_seqlens_, num_seqs, max_vis_seq, cfg_.vision.num_heads, cfg_.vision.head_dim, attn_scale, stream);
            kernels_qwen3vl::launch_bf16_to_f32(d_vis_attn_out_, d_vis_norm_f32_, static_cast<int64_t>(total_patches) * vh, stream);
        } else {
            kernels_qwen3vl::launch_vis_qkv_rope_f32_to_f16(d_vis_qkv_f32_, d_vis_cos_, d_vis_sin_, d_vis_qkv_bf16_, total_patches, cfg_.vision.num_heads, cfg_.vision.head_dim, stream);
            kernels_qwen3vl::launch_vis_varlen_attn_wmma_f16_to_f32(d_vis_qkv_bf16_, d_vis_norm_f32_, d_vis_cu_seqlens_, num_seqs, max_vis_seq, cfg_.vision.num_heads, cfg_.vision.head_dim, attn_scale, stream);
        }
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, vb.attn_proj_w, vb.attn_proj_b, d_vis_qkv_f32_, total_patches, vh, vh)) return false;
        kernels_qwen3vl::launch_residual_add_f32(d_vis_x_f32_, d_vis_qkv_f32_, total_patches, vh, stream);
        round_vis_bf16(d_vis_x_f32_, static_cast<int64_t>(total_patches) * vh);
        vis_ln(d_vis_x_f32_, vb.norm2_w, vb.norm2_b, d_vis_norm_f32_, total_patches, vh);
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, vb.mlp_fc1_w, vb.mlp_fc1_b, d_vis_mlp_mid_f32_, total_patches, vi, vh)) return false;
        kernels_qwen3vl::launch_gelu_f32(d_vis_mlp_mid_f32_, d_vis_mlp_mid_f32_, static_cast<int64_t>(total_patches) * vi, true, stream);
        round_vis_bf16(d_vis_mlp_mid_f32_, static_cast<int64_t>(total_patches) * vi);
        if (!linear_f32_from_bf16_wb(d_vis_mlp_mid_f32_, vb.mlp_fc2_w, vb.mlp_fc2_b, d_vis_norm_f32_, total_patches, vh, vi)) return false;
        kernels_qwen3vl::launch_residual_add_f32(d_vis_x_f32_, d_vis_norm_f32_, total_patches, vh, stream);
        round_vis_bf16(d_vis_x_f32_, static_cast<int64_t>(total_patches) * vh);
        for (size_t ds = 0; ds < cfg_.vision.deepstack_visual_indexes.size() && ds < d_deepstack_mergers_.size(); ++ds) {
            if (cfg_.vision.deepstack_visual_indexes[ds] == b &&
                !run_merger_gpu(d_deepstack_mergers_[ds], n_merged, md, d_deepstack_feats_[ds] + merged_elem_off)) {
                return false;
            }
        }
    }
    if (!run_merger_gpu(d_vis_merger_, total_patches, vh, d_vis_merged_ + merged_elem_off)) return false;
    out_merged_tokens = n_merged;
    return true;
#endif
}

bool Qwen3VLEncoder::run_vision_tower_gpu(
    const std::vector<H3VisionSpanInfo>& spans,
    const std::vector<std::string>& span_keys,
    int32_t& out_total_merged_tokens,
    hipStream_t stream,
    std::string* err) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    (void)spans; (void)span_keys; (void)out_total_merged_tokens; (void)stream;
    if (err) *err = "run_vision_tower_gpu unavailable in R9700_QWEN3VL_CPU_ONLY build";
    return false;
#else
    out_total_merged_tokens = 0;
    if (spans.empty()) return true;
    const int32_t oh = cfg_.vision.out_hidden_size;
    const int32_t num_ds = static_cast<int32_t>(d_deepstack_feats_.size());
    const int32_t ms = std::max(1, cfg_.vision.spatial_merge_size);
    const int32_t max_merged = limits_.max_vision_patches / (ms * ms);
    Qwen3VLAssetVisionCache* asset_cache = has_any_h3_ab_env() ? nullptr : active_asset_cache();

    int32_t merged_cursor = 0;
    for (size_t si = 0; si < spans.size(); ++si) {
        const auto& sp = spans[si];
        const int32_t expected_merged = (sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w) / (ms * ms);
        if (expected_merged <= 0 || merged_cursor + expected_merged > max_merged) {
            if (err) *err = "Vision merged tokens exceed Stage A limit";
            return false;
        }
        const std::string& key = (si < span_keys.size()) ? span_keys[si] : compute_span_asset_key(sp);
        const size_t n_el = static_cast<size_t>(expected_merged) * static_cast<size_t>(oh);
        const size_t merged_elem_off = static_cast<size_t>(merged_cursor) * static_cast<size_t>(oh);

        CachedAssetVisionFeatures cached{};
        if (asset_cache && asset_cache->get(key, cached) &&
            cached.merged_tokens == expected_merged && cached.hidden_size == oh && cached.num_deepstack == num_ds) {
            if (!hip_ok(hipMemcpyAsync(d_vis_merged_ + merged_elem_off, cached.merged_f32.data(), n_el * sizeof(float), hipMemcpyHostToDevice, stream), "asset_vis_h2d", err)) return false;
            for (int32_t d = 0; d < num_ds; ++d) {
                if (!hip_ok(hipMemcpyAsync(d_deepstack_feats_[d] + merged_elem_off, cached.deepstack_f32[d].data(), n_el * sizeof(float), hipMemcpyHostToDevice, stream), "asset_ds_h2d", err)) return false;
            }
            if (!hip_ok(hipStreamSynchronize(stream), "asset_vis_h2d_sync", err)) return false;
            merged_cursor += expected_merged;
            continue;
        }

        int32_t produced = 0;
        if (!run_vision_span_gpu(sp, merged_cursor, produced, stream, err)) return false;
        if (asset_cache && produced == expected_merged) {
            CachedAssetVisionFeatures entry{};
            entry.cache_key_hex = key;
            entry.merged_tokens = produced;
            entry.hidden_size = oh;
            entry.num_deepstack = num_ds;
            entry.merged_f32.resize(n_el);
            entry.deepstack_f32.resize(static_cast<size_t>(num_ds));
            if (!hip_ok(hipMemcpyAsync(entry.merged_f32.data(), d_vis_merged_ + merged_elem_off, n_el * sizeof(float), hipMemcpyDeviceToHost, stream), "asset_vis_d2h", err)) return false;
            for (int32_t d = 0; d < num_ds; ++d) {
                entry.deepstack_f32[d].resize(n_el);
                if (!hip_ok(hipMemcpyAsync(entry.deepstack_f32[d].data(), d_deepstack_feats_[d] + merged_elem_off, n_el * sizeof(float), hipMemcpyDeviceToHost, stream), "asset_ds_d2h", err)) return false;
            }
            if (!hip_ok(hipStreamSynchronize(stream), "asset_vis_d2h_sync", err)) return false;
            (void)asset_cache->put(entry);
        }
        merged_cursor += produced;
    }
    out_total_merged_tokens = merged_cursor;
    return true;
#endif
}

bool Qwen3VLEncoder::encode(
    const H3EncodedPrompt& prompt, Qwen3VLEncoderOutput& out, hipStream_t stream, std::string* err, bool populate_hidden_f32) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    (void)lm_rope_theta_; (void)populate_hidden_f32; if (err) *err = "encode unavailable in R9700_QWEN3VL_CPU_ONLY build"; return false;
#else
    if (!stage_loaded_) { if (err) *err = "Stage A not loaded"; return false; }
    const int32_t S = static_cast<int32_t>(prompt.expanded_token_ids.size());
    if (S <= 0 || S > limits_.max_seq_len) { if (err) *err = "Sequence length out of Stage A bounds"; return false; }
    if (!prompt.vision_spans.empty() && limits_.max_vision_patches == 0) {
        if (err) *err = "Vision spans provided to text-only Qwen3VLEncoder (max_vision_patches == 0)";
        return false;
    }
    const bool do_prof = (std::getenv("R9700_QWEN_PROFILE") != nullptr);
    enum ProfCat : int { kProfVis = 0, kProfGemm = 1, kProfConvRot = 2, kProfAttn = 3, kProfNormRope = 4, kProfOther = 5, kProfCount = 6 };
    struct ProfSpan { hipEvent_t e0; hipEvent_t e1; ProfCat cat; };
    std::vector<ProfSpan> prof_spans;
    if (do_prof) prof_spans.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 14 + 8);
    auto prof_begin = [&](ProfCat c) {
        if (!do_prof) return;
        ProfSpan sp{nullptr, nullptr, c};
        (void)hipEventCreate(&sp.e0); (void)hipEventCreate(&sp.e1);
        (void)hipEventRecord(sp.e0, stream);
        prof_spans.push_back(sp);
    };
    auto prof_end = [&]() {
        if (!do_prof || prof_spans.empty()) return;
        (void)hipEventRecord(prof_spans.back().e1, stream);
    };
    struct ProfCleanup {
        std::vector<ProfSpan>& spans;
        ~ProfCleanup() { for (auto& s : spans) { if (s.e0) (void)hipEventDestroy(s.e0); if (s.e1) (void)hipEventDestroy(s.e1); } }
    } prof_guard{prof_spans};

    const int32_t gs = cfg_.quant.convrot_groupsize;
    const bool ab_tensorwise = (std::getenv("H3_AB_TENSORWISE_ACT") != nullptr);
    const bool ab_untiled_a = ab_tensorwise || (std::getenv("H3_AB_UNTILED_A") != nullptr);
    const bool ab_bf16_res = (std::getenv("H3_AB_BF16_RES") != nullptr);
    const bool ab_bf16_gemm = (std::getenv("H3_AB_BF16_GEMM") != nullptr);
    const bool ab_f32_lm_attn = (std::getenv("H3_AB_FP32_ATTN") != nullptr);
    const bool w_per_chan = (st_.at(lm_layer_keys(0).q_proj.weight_scale).nbytes() > 4);

    // Compute per-asset vision keys upfront (shared by AssetVisionCache and PrefixKvCache).
    std::vector<std::string> span_keys;
    span_keys.reserve(prompt.vision_spans.size());
    for (const auto& sp : prompt.vision_spans) {
        span_keys.push_back(compute_span_asset_key(sp));
    }

    const bool allow_prefix_kv = prefix_kv_cache_enabled_ && !ab_bf16_gemm && !ab_tensorwise && !ab_f32_lm_attn && !ab_bf16_res
#if defined(XUAN_ARCH_GFX1100)
        && !lm_streamer_.initialized()
#endif
        ;
    const PrefixMatchResult prefix_match = allow_prefix_kv
        ? prefix_kv_cache_.match_prefix(prompt, span_keys, cfg_.num_hidden_layers, cfg_.kv_dim, cfg_.hidden_size)
        : PrefixMatchResult{};
    const int32_t prefix_len = prefix_match.prefix_len;
    const size_t total_out = static_cast<size_t>(S) * static_cast<size_t>(cfg_.hidden_size);
    out.hidden_bf16.resize(total_out);

    // 100% full causal prefix hit in transient in-VRAM PrefixKvCache -> instant D2H reuse.
    if (prefix_len == S && prefix_kv_cache_.out_bf16_ptr() != nullptr) {
        prof_begin(kProfOther);
        if (!hip_ok(hipMemcpyAsync(out.hidden_bf16.data(), prefix_kv_cache_.out_bf16_ptr(), total_out * 2, hipMemcpyDeviceToHost, stream),
                    "prefix_full_d2h", err)) {
            return false;
        }
        prof_end();
        if (!hip_ok(hipStreamSynchronize(stream), "prefix_full_sync", err)) return false;
        prefix_kv_cache_.record_hit(prefix_len);
        if (populate_hidden_f32) {
            out.hidden_f32.resize(total_out);
            const auto* u16 = reinterpret_cast<const uint16_t*>(out.hidden_bf16.data());
            for (size_t i = 0; i < total_out; ++i) out.hidden_f32[i] = cpu_ref::bf16_bits_to_f32(u16[i]);
        } else {
            out.hidden_f32.clear();
        }
        out.token_tags = prompt.token_tags.empty() ? build_minimax_token_tags(S, prompt.vision_spans) : prompt.token_tags;
        out.seq_len = S; out.hidden_size = cfg_.hidden_size;
        return true;
    }

    const int32_t q_len = S - prefix_len;
    // Align visual prefix caching to [0, last_vis_end & ~15) (16-token aligned visual prefix boundary)
    // or general prefix capped to the 4-slot LRU VRAM budget.
    const int32_t store_prefix_len = allow_prefix_kv
        ? prefix_kv_cache_.compute_store_len(prompt, cfg_.num_hidden_layers, cfg_.kv_dim, cfg_.hidden_size)
        : 0;
    const bool store_prefix_kv = allow_prefix_kv && (store_prefix_len > prefix_len) &&
                                 prefix_kv_cache_.prepare_store(
                                     cfg_.num_hidden_layers, cfg_.kv_dim, cfg_.hidden_size, store_prefix_len,
                                     nullptr, prefix_match.slot_index);

    prof_begin(kProfOther);
    if (!hip_ok(hipMemcpyAsync(d_token_ids_, prompt.expanded_token_ids.data() + prefix_len,
                               static_cast<size_t>(q_len) * 4, hipMemcpyHostToDevice, stream), "tok_h2d", err)) return false;
    kernels_qwen3vl::launch_embed_lookup_bf16_to_f32(d_embed_tokens_, d_token_ids_, d_hidden_f32_, q_len, cfg_.vocab_size, cfg_.hidden_size, stream);
    prof_end();

    // Run vision spans intersecting the uncached suffix [prefix_len, S)
    // (includes any span straddling the 16-token aligned visual prefix boundary).
    std::vector<H3VisionSpanInfo> active_spans;
    std::vector<std::string> active_span_keys;
    for (size_t si = 0; si < prompt.vision_spans.size(); ++si) {
        const auto& sp = prompt.vision_spans[si];
        if (sp.embed_start + sp.embed_size > prefix_len) {
            active_spans.push_back(sp);
            active_span_keys.push_back(span_keys[si]);
        }
    }
    int32_t total_vis_merged = 0;
    if (!active_spans.empty()) {
        prof_begin(kProfVis);
        if (!run_vision_tower_gpu(active_spans, active_span_keys, total_vis_merged, stream, err)) return false;
        prof_end();
        std::vector<int32_t> vis_pos; vis_pos.reserve(static_cast<size_t>(total_vis_merged));
        for (const auto& sp : active_spans) {
            for (int32_t k = 0; k < sp.embed_size; ++k) vis_pos.push_back((sp.embed_start - prefix_len) + k);
        }
        prof_begin(kProfOther);
        if (!hip_ok(hipMemcpyAsync(d_vis_positions_, vis_pos.data(), vis_pos.size() * 4, hipMemcpyHostToDevice, stream), "vpos_h2d", err) ||
            !hip_ok(hipStreamSynchronize(stream), "vpos_h2d_sync", err)) return false;
        kernels_qwen3vl::launch_vision_scatter_or_inject_f32(d_hidden_f32_, d_vis_merged_, d_vis_positions_, total_vis_merged, q_len, cfg_.hidden_size, false, stream);
        prof_end();
    }
    std::vector<int64_t> h_pos_slice;
    const int64_t* d_pos_ptr = nullptr;
    prof_begin(kProfNormRope);
    if (prompt.mrope_position_ids.size() == static_cast<size_t>(3 * S)) {
        if (prefix_len == 0) {
            if (!hip_ok(hipMemcpyAsync(d_pos_ids_3xs_, prompt.mrope_position_ids.data(), static_cast<size_t>(3) * S * 8, hipMemcpyHostToDevice, stream), "mrope_h2d", err)) return false;
        } else {
            h_pos_slice.resize(static_cast<size_t>(3) * static_cast<size_t>(q_len));
            for (int32_t ax = 0; ax < 3; ++ax) {
                std::memcpy(h_pos_slice.data() + static_cast<size_t>(ax) * q_len,
                            prompt.mrope_position_ids.data() + static_cast<size_t>(ax) * S + prefix_len,
                            static_cast<size_t>(q_len) * sizeof(int64_t));
            }
            if (!hip_ok(hipMemcpyAsync(d_pos_ids_3xs_, h_pos_slice.data(), h_pos_slice.size() * 8, hipMemcpyHostToDevice, stream), "mrope_slice_h2d", err)) return false;
        }
        d_pos_ptr = d_pos_ids_3xs_;
    } else if (prefix_len > 0) {
        h_pos_slice.resize(static_cast<size_t>(3) * static_cast<size_t>(q_len));
        for (int32_t ax = 0; ax < 3; ++ax) {
            for (int32_t i = 0; i < q_len; ++i) {
                h_pos_slice[static_cast<size_t>(ax) * q_len + i] = static_cast<int64_t>(prefix_len + i);
            }
        }
        if (!hip_ok(hipMemcpyAsync(d_pos_ids_3xs_, h_pos_slice.data(), h_pos_slice.size() * 8, hipMemcpyHostToDevice, stream), "mrope_1d_slice_h2d", err)) return false;
        d_pos_ptr = d_pos_ids_3xs_;
    }
    const int32_t sec0 = cfg_.mrope_section.size() > 0 ? cfg_.mrope_section[0] : (cfg_.head_dim / 2);
    const int32_t sec1 = cfg_.mrope_section.size() > 1 ? cfg_.mrope_section[1] : 0;
    const int32_t sec2 = cfg_.mrope_section.size() > 2 ? cfg_.mrope_section[2] : 0;
    kernels_qwen3vl::launch_build_mrope_cos_sin_f32(d_pos_ptr, d_rope_cos_, d_rope_sin_, q_len, cfg_.head_dim, lm_rope_theta_, sec0, sec1, sec2, true, stream);
    prof_end();
    const bool a_tiled = (!ab_untiled_a) && (q_len > 8);
    const bool a_preswizzle = a_tiled && limits_.tile_int8_weights;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    __hip_bfloat16* ab_w_bf16 = nullptr;
    __hip_bfloat16* ab_x_bf16 = nullptr;
    struct AbScratchGuard {
        __hip_bfloat16*& w; __hip_bfloat16*& x;
        ~AbScratchGuard() { if (w) (void)hipFree(w); if (x) (void)hipFree(x); }
    } ab_guard{ab_w_bf16, ab_x_bf16};
    if (ab_bf16_gemm) {
        const size_t max_k = static_cast<size_t>(std::max({cfg_.hidden_size, cfg_.q_dim, cfg_.intermediate_size}));
        const size_t max_wk = static_cast<size_t>(2) * static_cast<size_t>(cfg_.intermediate_size) * cfg_.hidden_size;
        if (!hip_ok(hipMalloc(&ab_w_bf16, max_wk * 2), "ab_w_bf16", err) ||
            !hip_ok(hipMalloc(&ab_x_bf16, static_cast<size_t>(q_len) * max_k * 2), "ab_x_bf16", err)) return false;
        std::printf("[AB] BF16_GEMM enabled (w_scale_per_chan=%d, gs=%d)\n", w_per_chan ? 1 : 0, gs);
    }
    auto round_hidden_bf16 = [&]() {
        if (!ab_bf16_res) return;
        const int64_t n_el = static_cast<int64_t>(q_len) * cfg_.hidden_size;
        kernels_qwen3vl::launch_f32_to_bf16(d_hidden_f32_, d_proj_out_, n_el, stream);
        kernels_qwen3vl::launch_bf16_to_f32(d_proj_out_, d_hidden_f32_, n_el, stream);
    };
    round_hidden_bf16();
    auto quant_act = [&](const __hip_bfloat16* x_in, int32_t K, bool preswiz) {
        if (ab_bf16_gemm) {
            kernels_qwen3vl::launch_ab_convrot_bf16(x_in, ab_x_bf16, q_len, K, gs, stream);
            return;
        }
        kernels::launch_convrot_quant_i8(x_in, d_quant_a_, d_quant_scale_, q_len, K, gs, false, a_tiled, stream, 0, preswiz);
        if (ab_tensorwise) kernels_qwen3vl::launch_ab_requant_tensorwise_untiled(d_quant_a_, d_quant_scale_, d_vis_in_f32_, q_len, K, stream);
    };
    auto run_qw_gemm = [&](const QuantWeightView& w, __hip_bfloat16* y_out, bool a_preswiz) {
        if (ab_bf16_gemm) {
            kernels_qwen3vl::launch_ab_dequant_i8_to_bf16(w.qdata, w.scale, ab_w_bf16, w.N, w.K, w_per_chan, stream);
            (void)blas_.linear_bf16(ab_x_bf16, ab_w_bf16, nullptr, y_out, q_len, w.N, w.K, stream, err);
            return;
        }
        kernels::launch_gemm_i8_bf16(d_quant_a_, w, d_quant_scale_, y_out, q_len, a_tiled, stream, nullptr, a_preswiz);
    };
    auto q_gemm = [&](const __hip_bfloat16* x_in, int32_t K, const QuantWeightView& w, __hip_bfloat16* y_out) {
        const bool cur_preswiz = a_preswizzle && w.weight_preswizzled;
        prof_begin(kProfConvRot);
        quant_act(x_in, K, cur_preswiz);
        prof_end();
        prof_begin(kProfGemm);
        run_qw_gemm(w, y_out, cur_preswiz);
        prof_end();
    };
#if defined(XUAN_ARCH_GFX1100)
    const bool use_lm_streamer = lm_streamer_.initialized() && lm_streamer_.plan().streamed_blocks > 0;
    auto rebind_lm_layer = [](Qwen3VLLayerDeviceViews& ly_ref, uint8_t*& cur_base, void* new_base) {
        uint8_t* dst = static_cast<uint8_t*>(new_base);
        if (cur_base == nullptr || dst == nullptr || dst == cur_base) return;
        const ptrdiff_t delta = dst - cur_base;
        auto sh = [delta](const auto*& p) {
            if (p != nullptr) {
                p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(
                    reinterpret_cast<const uint8_t*>(p) + delta);
            }
        };
        auto sh_qw = [&](QuantWeightView& qw) { sh(qw.qdata); sh(qw.scale); sh(qw.bias); };
        sh(ly_ref.input_layernorm_w); sh(ly_ref.post_attention_layernorm_w);
        sh(ly_ref.q_norm_w); sh(ly_ref.k_norm_w);
        sh_qw(ly_ref.q_proj); sh_qw(ly_ref.k_proj); sh_qw(ly_ref.v_proj); sh_qw(ly_ref.o_proj);
        sh_qw(ly_ref.gate_proj); sh_qw(ly_ref.up_proj); sh_qw(ly_ref.gate_up_proj); sh_qw(ly_ref.down_proj);
        cur_base = dst;
    };
    if (use_lm_streamer) {
        lm_streamer_.begin_pass(stream);
    }
#endif
    for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
#if defined(XUAN_ARCH_GFX1100)
        if (use_lm_streamer) {
            void* blk_base = lm_streamer_.acquire_block(static_cast<uint32_t>(l), stream);
            rebind_lm_layer(d_lm_layers_[l], d_lm_layer_bases_[l], blk_base);
        }
#endif
        const auto& ly = d_lm_layers_[l];
        const bool qkv_preswiz = a_preswizzle && ly.q_proj.weight_preswizzled;
        if (ab_bf16_gemm || ab_tensorwise) {
            prof_begin(kProfNormRope);
            kernels_qwen3vl::launch_rmsnorm_f32_to_bf16(d_hidden_f32_, ly.input_layernorm_w, d_norm_buf_, q_len, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
            prof_end();
            prof_begin(kProfConvRot);
            quant_act(d_norm_buf_, cfg_.hidden_size, false);
            prof_end();
        } else {
            prof_begin(kProfConvRot);
            kernels_qwen3vl::launch_rmsnorm_f32_convrot_quant_i8(d_hidden_f32_, ly.input_layernorm_w, d_quant_a_, d_quant_scale_, q_len, cfg_.hidden_size, gs, cfg_.rms_norm_eps, a_tiled, stream, qkv_preswiz);
            prof_end();
        }
        prof_begin(kProfGemm);
        run_qw_gemm(ly.q_proj, d_q_, qkv_preswiz);
        run_qw_gemm(ly.k_proj, d_k_, qkv_preswiz);
        run_qw_gemm(ly.v_proj, d_v_, qkv_preswiz);
        prof_end();
        prof_begin(kProfNormRope);
        kernels_qwen3vl::launch_qk_rmsnorm_mrope_bf16(d_q_, d_k_, ly.q_norm_w, ly.k_norm_w, d_rope_cos_, d_rope_sin_, q_len, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps, stream);
        prof_end();
        if (store_prefix_kv) {
            if (prefix_len > 0) {
                const size_t pfx_kv_bytes = static_cast<size_t>(prefix_len) * static_cast<size_t>(cfg_.kv_dim) * sizeof(uint16_t);
                if (!hip_ok(hipMemcpyAsync(prefix_kv_cache_.store_layer_k_ptr(l), prefix_kv_cache_.layer_k_ptr(l), pfx_kv_bytes, hipMemcpyDeviceToDevice, stream), "prefix_k_copy", err) ||
                    !hip_ok(hipMemcpyAsync(prefix_kv_cache_.store_layer_v_ptr(l), prefix_kv_cache_.layer_v_ptr(l), pfx_kv_bytes, hipMemcpyDeviceToDevice, stream), "prefix_v_copy", err)) {
                    return false;
                }
            }
            const int32_t new_kv_tokens = store_prefix_len - prefix_len;
            const size_t new_kv_bytes = static_cast<size_t>(new_kv_tokens) * static_cast<size_t>(cfg_.kv_dim) * sizeof(uint16_t);
            const size_t dst_off_elems = static_cast<size_t>(prefix_len) * static_cast<size_t>(cfg_.kv_dim);
            if (!hip_ok(hipMemcpyAsync(prefix_kv_cache_.store_layer_k_ptr(l) + dst_off_elems, d_k_, new_kv_bytes, hipMemcpyDeviceToDevice, stream), "prefix_k_d2d", err) ||
                !hip_ok(hipMemcpyAsync(prefix_kv_cache_.store_layer_v_ptr(l) + dst_off_elems, d_v_, new_kv_bytes, hipMemcpyDeviceToDevice, stream), "prefix_v_d2d", err)) {
                return false;
            }
        }
        prof_begin(kProfAttn);
        if (ab_f32_lm_attn)
            kernels_qwen3vl::launch_ab_gqa_causal_attn_f32(d_q_, d_k_, d_v_, d_attn_out_, q_len, cfg_.num_heads, cfg_.num_kv_heads, attn_scale, stream);
        else
            kernels_qwen3vl::launch_gqa_causal_attn_wmma_bf16(
                d_q_, d_k_, d_v_, d_attn_out_, q_len, cfg_.num_heads, cfg_.num_kv_heads, attn_scale, true, stream,
                (prefix_len > 0) ? prefix_kv_cache_.layer_k_ptr(l) : nullptr,
                (prefix_len > 0) ? prefix_kv_cache_.layer_v_ptr(l) : nullptr,
                prefix_len);
        prof_end();
        q_gemm(d_attn_out_, cfg_.q_dim, ly.o_proj, d_proj_out_);
        prof_begin(kProfOther);
        kernels_qwen3vl::launch_residual_add_bf16_to_f32(d_hidden_f32_, d_proj_out_, q_len, cfg_.hidden_size, stream);
        round_hidden_bf16();
        prof_end();
        const bool mlp_preswiz = a_preswizzle && ly.gate_proj.weight_preswizzled;
        if (ab_bf16_gemm || ab_tensorwise) {
            prof_begin(kProfNormRope);
            kernels_qwen3vl::launch_rmsnorm_f32_to_bf16(d_hidden_f32_, ly.post_attention_layernorm_w, d_norm_buf_, q_len, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
            prof_end();
            prof_begin(kProfConvRot);
            quant_act(d_norm_buf_, cfg_.hidden_size, false);
            prof_end();
        } else {
            prof_begin(kProfConvRot);
            kernels_qwen3vl::launch_rmsnorm_f32_convrot_quant_i8(d_hidden_f32_, ly.post_attention_layernorm_w, d_quant_a_, d_quant_scale_, q_len, cfg_.hidden_size, gs, cfg_.rms_norm_eps, a_tiled, stream, mlp_preswiz);
            prof_end();
        }
        // Single-GEMM concatenated gate_up_proj [2*I, H] + 0-ULP FP32 SwiGLU (+ ConvRot INT8 quant),
        // eliminating 50x d_quant_a_ rereads while preserving exact separated-GEMM numerical accuracy.
        const bool use_concat_gate_up =
            (ly.gate_up_proj.qdata != nullptr) &&
            (ly.gate_up_proj.scale != nullptr) &&
            (ly.gate_up_proj.N == 2 * cfg_.intermediate_size) &&
            (!ly.gate_up_proj.weight_tiled || (ly.gate_proj.N & 127) == 0);
        if (use_concat_gate_up) {
            prof_begin(kProfGemm);
            run_qw_gemm(ly.gate_up_proj, d_mlp_gate_, mlp_preswiz);
            prof_end();
            if (ab_bf16_gemm || ab_tensorwise) {
                prof_begin(kProfOther);
                kernels_qwen3vl::launch_swiglu_concat_bf16(d_mlp_gate_, d_mlp_act_, q_len, cfg_.intermediate_size, stream);
                prof_end();
                q_gemm(d_mlp_act_, cfg_.intermediate_size, ly.down_proj, d_proj_out_);
            } else {
                const bool down_preswiz = a_preswizzle && ly.down_proj.weight_preswizzled;
                prof_begin(kProfConvRot);
                kernels_qwen3vl::launch_swiglu_concat_convrot_quant_i8(
                    d_mlp_gate_, d_quant_a_, d_quant_scale_, q_len, cfg_.intermediate_size, gs, a_tiled, stream, down_preswiz);
                prof_end();
                prof_begin(kProfGemm);
                run_qw_gemm(ly.down_proj, d_proj_out_, down_preswiz);
                prof_end();
            }
        } else {
            prof_begin(kProfGemm);
            run_qw_gemm(ly.gate_proj, d_mlp_gate_, mlp_preswiz);
            run_qw_gemm(ly.up_proj, d_mlp_up_, mlp_preswiz);
            prof_end();
            if (ab_bf16_gemm || ab_tensorwise) {
                prof_begin(kProfOther);
                kernels_qwen3vl::launch_swiglu_bf16(d_mlp_gate_, d_mlp_up_, d_mlp_act_, q_len, cfg_.intermediate_size, stream);
                prof_end();
                q_gemm(d_mlp_act_, cfg_.intermediate_size, ly.down_proj, d_proj_out_);
            } else {
                const bool down_preswiz = a_preswizzle && ly.down_proj.weight_preswizzled;
                prof_begin(kProfConvRot);
                kernels_qwen3vl::launch_swiglu_convrot_quant_i8(d_mlp_gate_, d_mlp_up_, d_quant_a_, d_quant_scale_, q_len, cfg_.intermediate_size, gs, a_tiled, stream, down_preswiz);
                prof_end();
                prof_begin(kProfGemm);
                run_qw_gemm(ly.down_proj, d_proj_out_, down_preswiz);
                prof_end();
            }
        }
        prof_begin(kProfOther);
        kernels_qwen3vl::launch_residual_add_bf16_to_f32(d_hidden_f32_, d_proj_out_, q_len, cfg_.hidden_size, stream);
        round_hidden_bf16();
        if (total_vis_merged > 0 && static_cast<size_t>(l) < d_deepstack_feats_.size()) {
            kernels_qwen3vl::launch_vision_scatter_or_inject_f32(d_hidden_f32_, d_deepstack_feats_[l], d_vis_positions_, total_vis_merged, q_len, cfg_.hidden_size, true, stream);
            round_hidden_bf16();
        }
        prof_end();
#if defined(XUAN_ARCH_GFX1100)
        if (use_lm_streamer) {
            lm_streamer_.release_block(static_cast<uint32_t>(l), stream);
        }
#endif
    }
#if defined(XUAN_ARCH_GFX1100)
    if (use_lm_streamer) {
        lm_streamer_.end_pass(stream);
    }
#endif
    prof_begin(kProfOther);
    const size_t prefix_elems = static_cast<size_t>(prefix_len) * static_cast<size_t>(cfg_.hidden_size);
    const size_t suffix_elems = static_cast<size_t>(q_len) * static_cast<size_t>(cfg_.hidden_size);
    if (prefix_len > 0) {
        if (!hip_ok(hipMemcpyAsync(out.hidden_bf16.data(), prefix_kv_cache_.out_bf16_ptr(), prefix_elems * 2, hipMemcpyDeviceToHost, stream),
                    "prefix_out_d2h", err)) {
            return false;
        }
    }
    kernels_qwen3vl::launch_f32_to_bf16(d_hidden_f32_, d_proj_out_, static_cast<int64_t>(suffix_elems), stream);
    if (store_prefix_kv) {
        if (prefix_len > 0) {
            if (!hip_ok(hipMemcpyAsync(prefix_kv_cache_.store_out_bf16_ptr(), prefix_kv_cache_.out_bf16_ptr(), prefix_elems * 2, hipMemcpyDeviceToDevice, stream),
                        "prefix_out_copy", err)) {
                return false;
            }
        }
        const size_t new_out_elems = static_cast<size_t>(store_prefix_len - prefix_len) * static_cast<size_t>(cfg_.hidden_size);
        if (!hip_ok(hipMemcpyAsync(prefix_kv_cache_.store_out_bf16_ptr() + prefix_elems, d_proj_out_, new_out_elems * 2, hipMemcpyDeviceToDevice, stream),
                    "prefix_out_d2d", err)) {
            return false;
        }
    }
    if (!hip_ok(hipMemcpyAsync(out.hidden_bf16.data() + prefix_elems, d_proj_out_, suffix_elems * 2, hipMemcpyDeviceToHost, stream),
                "out_d2h", err)) {
        return false;
    }
    prof_end();
    if (!hip_ok(hipStreamSynchronize(stream), "encode sync", err)) return false;
    if (prefix_len > 0) {
        prefix_kv_cache_.record_hit(prefix_len);
    } else {
        prefix_kv_cache_.record_miss();
    }
    if (store_prefix_kv) {
        prefix_kv_cache_.commit_metadata(prompt, span_keys, store_prefix_len);
    }
    if (do_prof) {
        double t_ms[kProfCount] = {};
        for (const auto& sp : prof_spans) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, sp.e0, sp.e1) == hipSuccess) t_ms[sp.cat] += ms;
        }
        std::printf("[QwenProf] vision=%.1f ms | lm_gemm=%.1f ms | lm_convrot=%.1f ms | lm_attn=%.1f ms | lm_other=%.1f ms (lm_rmsnorm_rope=%.1f ms)\n",
                    t_ms[kProfVis], t_ms[kProfGemm], t_ms[kProfConvRot], t_ms[kProfAttn],
                    t_ms[kProfNormRope] + t_ms[kProfOther], t_ms[kProfNormRope]);
        std::fflush(stdout);
    }
    if (populate_hidden_f32) {
        out.hidden_f32.resize(total_out);
        const auto* u16 = reinterpret_cast<const uint16_t*>(out.hidden_bf16.data());
        for (size_t i = 0; i < total_out; ++i) out.hidden_f32[i] = cpu_ref::bf16_bits_to_f32(u16[i]);
    } else {
        out.hidden_f32.clear();
    }
    out.token_tags = prompt.token_tags.empty() ? build_minimax_token_tags(S, prompt.vision_spans) : prompt.token_tags;
    out.seq_len = S; out.hidden_size = cfg_.hidden_size;
    return true;
#endif
}

} // namespace r9700::codecs::qwen3vl

#include "codecs/video_vae/video_vae_gpu.hpp"
#include "r9700/arena.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>

namespace r9700::video_vae {
namespace {

inline size_t align256(size_t n) { return ((n + 255ULL) / 256ULL) * 256ULL; }
inline int32_t ceil_div(int32_t a, int32_t b) { return (a + b - 1) / b; }
inline int32_t py_mod_pos(int32_t a, int32_t m) {
    int32_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

inline bool check_hip(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) return true;
    if (err) {
        const char* msg = hipGetErrorString(st);
        *err = std::string(what) + ": " + (msg ? msg : "hipError");
    }
    return false;
}

bool upload_as_bf16(
    VmmPool& pool, void* scratch, size_t scratch_cap, DoublePinnedStagingBuffer& h2d_stage,
    const void* host_ptr, DType src_dtype, size_t numel,
    const __hip_bfloat16*& out_dev, hipStream_t stream, std::string* err)
{
    if (!host_ptr || numel == 0) { out_dev = nullptr; return true; }
    auto* dst = static_cast<__hip_bfloat16*>(pool.sub_alloc(numel * 2ULL, 256));
    if (!dst) { if (err) *err = "sub_alloc BF16 failed"; return false; }
    out_dev = dst;
    if (src_dtype == DType::BF16) {
        if (!h2d_stage.h2d_async(dst, host_ptr, numel * 2ULL, stream)) {
            if (err) *err = "up_bf16: pinned H2D failed";
            return false;
        }
        return true;
    }
    const size_t src_b = numel * dtype_bytes(src_dtype);
    if (src_b > scratch_cap) { if (err) *err = "upload scratch overflow"; return false; }
    if (!h2d_stage.h2d_async(scratch, host_ptr, src_b, stream)) {
        if (err) *err = "up_scr: pinned H2D failed";
        return false;
    }
    if (src_dtype == DType::F16) {
        kernels::launch_convert_f16_to_bf16(static_cast<const __half*>(scratch), dst, static_cast<int64_t>(numel), stream);
    } else if (src_dtype == DType::F32) {
        kernels::launch_convert_f32_to_bf16(static_cast<const float*>(scratch), dst, static_cast<int64_t>(numel), stream);
    } else {
        if (err) *err = "unsupported dtype";
        return false;
    }
    return true;
}

bool upload_linear(
    VmmPool& pool, void* scratch, size_t scratch_cap, DoublePinnedStagingBuffer& h2d_stage,
    const VaeLinearHostDesc& h,
    const __hip_bfloat16*& d_w, const __hip_bfloat16*& d_b, QuantWeightView& qv,
    hipStream_t stream, std::string* err,
    bool preswizzle_i8 = false,
    bool interleave_paired_64 = false)
{
    const size_t n_elem = static_cast<size_t>(h.out_features) * static_cast<size_t>(h.in_features);
    if (!upload_as_bf16(pool, scratch, scratch_cap, h2d_stage, h.bias, h.bias_dtype,
                        static_cast<size_t>(h.out_features), d_b, stream, err)) return false;
    if (h.is_quantized) {
        const size_t raw_b = n_elem * sizeof(int8_t);
        const size_t tiled_b = r9700::kernels::tiled_weight_i8_bytes(h.out_features, h.in_features);
        if (raw_b > scratch_cap) { if (err) *err = "i8 scratch overflow"; return false; }
        auto* d_q = static_cast<int8_t*>(pool.sub_alloc(tiled_b, 256));
        auto* d_s = static_cast<float*>(pool.sub_alloc(static_cast<size_t>(h.out_features) * 4ULL, 256));
        if (!d_q || !d_s) { if (err) *err = "sub_alloc i8 failed"; return false; }
        if (!h2d_stage.h2d_async(scratch, h.weight, raw_b, stream) ||
            !h2d_stage.h2d_async(d_s, h.weight_scale, static_cast<size_t>(h.out_features) * 4ULL, stream)) {
            if (err) *err = "i8.w/s: pinned H2D failed";
            return false;
        }
        const bool do_interleave = interleave_paired_64 &&
                                   ((h.out_features & 127) == 0) &&
                                   (((h.out_features >> 1) & 63) == 0) &&
                                   ((h.in_features & 63) == 0);
        if (do_interleave) {
            r9700::kernels::launch_repack_weight_i8_paired_interleaved(
                static_cast<const int8_t*>(scratch), d_q, h.out_features, h.in_features, stream, preswizzle_i8);
        } else {
            r9700::kernels::launch_repack_weight_i8_tiled(
                static_cast<const int8_t*>(scratch), d_q, h.out_features, h.in_features, stream, preswizzle_i8);
        }
        qv = QuantWeightView{d_q, d_s, d_b, h.out_features, h.in_features,
                             static_cast<int16_t>(h.convrot_groupsize), /*weight_tiled=*/true,
                             /*weight_preswizzled=*/preswizzle_i8};
        d_w = nullptr;
        return true;
    }
    qv = QuantWeightView{};
    return upload_as_bf16(pool, scratch, scratch_cap, h2d_stage, h.weight, h.weight_dtype, n_elem, d_w, stream, err);
}

} // namespace

bool stage_video_vae_decoder_gpu(
    VideoVAE& vae, VmmPool& pool, VideoVaeGpuSession& sess,
    int32_t max_chunk_t, int32_t tile_pixel_h, int32_t tile_pixel_w,
    hipStream_t stream, std::string* err)
{
    sess.vae = &vae;
    sess.pool = &pool;
    const auto& cfg = vae.config();
    const bool is_i8 = (cfg.format == VideoVaeWeightFormat::INT8_CONVROT);
    // Red-team #20 iron law: NEVER B_attn = 9 (100.02 MiB overflows 64 MiB MALL). Lock B_attn = 3 (33.34 MiB < 55 MiB).
    sess.attn_tile_batch = 3;
    // 3-State Union Slab unlocks B_tile up to 45 while staying <= 5.6 GiB standalone (and auto-downshifts if co-resident).
    const bool use_union_slab = is_i8 && (std::getenv("R9700_VAE_FFN_SUBM") == nullptr);
    int32_t tile_batch = use_union_slab ? 45 : 15;
    if (const char* env_tb = std::getenv("R9700_VAE_TILE_BATCH")) {
        int v = std::atoi(env_tb);
        if (v >= 1 && v <= 64) tile_batch = v;
    }

    sess.max_chunk_t = max_chunk_t;
    sess.max_lat_h = ceil_div(tile_pixel_h, cfg.patch_size);
    sess.max_lat_w = ceil_div(tile_pixel_w, cfg.patch_size);
    sess.max_seq = sess.max_chunk_t * sess.max_lat_h * sess.max_lat_w + cfg.num_register_tokens + 1;

    const int32_t D = cfg.decoder_dim, F = cfg.decoder_ffn_inner;
    const int32_t H = cfg.decoder_heads;
    const int32_t P_out = vae.decoder_proj_out().out_features;
    const size_t scratch_cap = std::max<size_t>(96ULL << 20, static_cast<size_t>(2 * F) * D * 2ULL);
    const size_t tile_rgb_elems = static_cast<size_t>(max_chunk_t * cfg.patch_size_t) * tile_pixel_h * tile_pixel_w * cfg.out_channels;
    const size_t blend_arena_cap = 1088ULL << 20; // FP16 spatial blend + temporal finalize up to 1088p (>62 dB U8 PSNR)
    const size_t kGran = 2ULL << 20;

    auto compute_plan = [&](int32_t tb, int32_t& out_s_pad, size_t& out_attn_ws, size_t& out_union_bytes,
                            size_t& out_act_needed, size_t& out_stage_bytes, VideoVaeVramBudget& out_budget) {
        const int32_t max_b_seq = tb * sess.max_seq;
        out_s_pad = std::max(((max_b_seq + 255) / 256) * 256,
                             r9700::kernels::tiled_a_padded_rows(max_b_seq));
        out_budget = vae.estimate_vram_budget(
            tb, max_chunk_t, tile_pixel_h, tile_pixel_w, false, 96ULL << 20);
        const size_t sp = static_cast<size_t>(out_s_pad);
        const size_t bt = static_cast<size_t>(tb);
        const size_t b_attn = static_cast<size_t>(std::min<int32_t>(tb, sess.attn_tile_batch));
        // Workspace sized strictly for B_attn <= 3 to lock Q+K+V^T inside 64 MiB MALL.
        out_attn_ws = align256(b_attn * static_cast<size_t>(sess.max_seq) * 3ULL * static_cast<size_t>(H) * 64ULL * 2ULL);
        if (use_union_slab) {
            const size_t sz_patch_in  = align256(sp * cfg.z_channels * 2ULL);
            const size_t sz_patch_emb = align256(sp * D * 2ULL);
            const size_t sz_qkv       = align256(sp * 3ULL * D * 2ULL);
            const size_t sz_attn_out  = align256(sp * D * 2ULL);
            const size_t sz_ff_mid    = align256(sp * F * 2ULL);
            const size_t sz_act_q     = align256(sp * static_cast<size_t>(std::max(D, F)));
            const size_t sz_norm      = align256(sp * D * 2ULL);
            const size_t sz_rgb_tok   = align256(sp * P_out * 2ULL);
            const size_t sz_tile_f16  = align256(bt * tile_rgb_elems * 2ULL);
            // State 0 (Pre-ViT): patch_in + patch_emb
            const size_t state0 = sz_patch_in + sz_patch_emb;
            // State 1 (Attn) & State 2 (FFN): [qkv+attn_out | ff_mid] + [act_q_i8 | attn_ws]
            const size_t off_act_q = std::max(sz_qkv + sz_attn_out, sz_ff_mid);
            const size_t state12 = off_act_q + std::max(sz_act_q, out_attn_ws);
            // State 3 (Post-ViT): norm_buf + rgb_tokens + tile_rgb_f16
            const size_t state3 = sz_norm + sz_rgb_tok + sz_tile_f16;
            out_union_bytes = std::max(state0, std::max(state12, state3));
            // Persistent activations: d_z_tile + d_x_seq + d_proj_buf + d_act_scale + d_rope_cos/sin + union_slab
            out_act_needed =
                align256(bt * static_cast<size_t>(cfg.embed_dim) * max_chunk_t * sess.max_lat_h * sess.max_lat_w * 4ULL) +
                2ULL * align256(sp * D * 2ULL) +
                align256(sp * 4ULL) +
                2ULL * align256(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL) +
                out_union_bytes;
            out_stage_bytes = ((out_budget.decoder_weights_bytes + out_act_needed + blend_arena_cap +
                                out_budget.blas_workspace_bytes + scratch_cap + (64ULL << 20) + kGran - 1ULL) / kGran) * kGran;
        } else {
            out_union_bytes = 0;
            out_act_needed =
                align256(bt * static_cast<size_t>(cfg.embed_dim) * max_chunk_t * sess.max_lat_h * sess.max_lat_w * 4ULL) +
                align256(sp * cfg.z_channels * 2ULL) +
                5ULL * align256(sp * D * 2ULL) +
                align256(sp * 3ULL * D * 2ULL) +
                align256(sp * 2ULL * F * 2ULL) +
                align256(sp * F * 2ULL) +
                align256(sp * P_out * 2ULL) +
                align256(sp * static_cast<size_t>(std::max(D, F))) + align256(sp * 4ULL) +
                out_attn_ws +
                2ULL * align256(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL) +
                align256(bt * tile_rgb_elems * 2ULL);
            const size_t min_stage_bytes = ((out_budget.decoder_weights_bytes + out_act_needed + blend_arena_cap +
                                             out_budget.blas_workspace_bytes + scratch_cap + (64ULL << 20) + kGran - 1ULL) / kGran) * kGran;
            out_stage_bytes = std::max(out_budget.vmm_aligned_bytes + blend_arena_cap, min_stage_bytes);
        }
    };

    int32_t planned_s_pad = 0;
    size_t planned_attn_ws = 0, planned_union_bytes = 0, planned_act_needed = 0, stage_bytes = 0;
    VideoVaeVramBudget budget{};
    compute_plan(tile_batch, planned_s_pad, planned_attn_ws, planned_union_bytes, planned_act_needed, stage_bytes, budget);

    // Respect standalone <= 5.6 GiB ceiling (when union slab active) and co-resident VMM free budget (never OOM 29 GiB).
    const size_t kStandaloneCap = static_cast<size_t>(5.6 * 1024.0 * 1024.0 * 1024.0);
    const size_t free_budget = pool.initialized() ? pool.free_budget_bytes() : 0;
    while (tile_batch > 1) {
        const bool over_standalone = use_union_slab && (stage_bytes > kStandaloneCap);
        const bool over_vmm = (free_budget > 0) && (stage_bytes > free_budget);
        if (!over_standalone && !over_vmm) break;
        tile_batch = std::max(1, (tile_batch * 2) / 3);
        compute_plan(tile_batch, planned_s_pad, planned_attn_ws, planned_union_bytes, planned_act_needed, stage_bytes, budget);
    }

    sess.max_tile_batch = tile_batch;
    sess.max_seq_pad = planned_s_pad;
    sess.attn_ws_bytes = planned_attn_ws;
    sess.union_slab_active = use_union_slab;

    const size_t s_pad = static_cast<size_t>(sess.max_seq_pad);
    const size_t b_tiles = static_cast<size_t>(sess.max_tile_batch);
    if (!pool.allocate_stage(stage_bytes, err)) return false;

    sess.d_z_tile = static_cast<float*>(pool.sub_alloc(
        b_tiles * static_cast<size_t>(cfg.embed_dim) * max_chunk_t * sess.max_lat_h * sess.max_lat_w * 4ULL, 256));
    sess.d_x_seq = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    sess.d_proj_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    if (is_i8) {
        sess.d_act_scale = static_cast<float*>(pool.sub_alloc(s_pad * 4ULL, 256));
    } else {
        sess.d_act_scale = nullptr;
    }
    sess.d_rope_cos = static_cast<float*>(pool.sub_alloc(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL, 256));
    sess.d_rope_sin = static_cast<float*>(pool.sub_alloc(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL, 256));
    sess.d_tile_rgb = nullptr;

    if (use_union_slab) {
        auto* slab = static_cast<uint8_t*>(pool.sub_alloc(planned_union_bytes, 256));
        if (!slab) { if (err) *err = "sub_alloc union_slab failed"; return false; }
        const size_t sz_patch_in  = align256(s_pad * cfg.z_channels * 2ULL);
        const size_t sz_qkv       = align256(s_pad * 3ULL * D * 2ULL);
        const size_t sz_attn_out  = align256(s_pad * D * 2ULL);
        const size_t sz_ff_mid    = align256(s_pad * F * 2ULL);
        const size_t sz_norm      = align256(s_pad * D * 2ULL);
        const size_t sz_rgb_tok   = align256(s_pad * P_out * 2ULL);
        const size_t off_act_q    = std::max(sz_qkv + sz_attn_out, sz_ff_mid);
        // State 0 (Pre-ViT)
        sess.d_patch_in  = reinterpret_cast<__hip_bfloat16*>(slab);
        sess.d_patch_emb = reinterpret_cast<__hip_bfloat16*>(slab + sz_patch_in);
        // State 1 (Attn) & State 2 (FFN) non-overlapping aliases
        sess.d_qkv_buf   = reinterpret_cast<__hip_bfloat16*>(slab);
        sess.d_attn_out  = reinterpret_cast<__hip_bfloat16*>(slab + sz_qkv);
        sess.d_ff_mid    = reinterpret_cast<__hip_bfloat16*>(slab);
        sess.d_ff1_buf   = sess.d_ff_mid;
        sess.d_act_q_i8  = reinterpret_cast<int8_t*>(slab + off_act_q);
        sess.d_attn_ws   = static_cast<void*>(slab + off_act_q);
        // State 3 (Post-ViT Norm -> ProjOut -> Unpatchify FP16)
        sess.d_norm_buf     = reinterpret_cast<__hip_bfloat16*>(slab);
        sess.d_rgb_tokens   = reinterpret_cast<__hip_bfloat16*>(slab + sz_norm);
        sess.d_tile_rgb_f16 = reinterpret_cast<__half*>(slab + sz_norm + sz_rgb_tok);
    } else {
        sess.d_patch_in = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * cfg.z_channels * 2ULL, 256));
        sess.d_patch_emb = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
        sess.d_norm_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
        sess.d_qkv_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * 3ULL * D * 2ULL, 256));
        sess.d_attn_out = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
        sess.d_ff1_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * 2ULL * F * 2ULL, 256));
        sess.d_ff_mid = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * F * 2ULL, 256));
        sess.d_rgb_tokens = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * P_out * 2ULL, 256));
        sess.d_act_q_i8 = is_i8 ? static_cast<int8_t*>(pool.sub_alloc(s_pad * static_cast<size_t>(std::max(D, F)), 256)) : nullptr;
        sess.d_attn_ws = pool.sub_alloc(planned_attn_ws, 256);
        sess.d_tile_rgb_f16 = static_cast<__half*>(pool.sub_alloc(b_tiles * tile_rgb_elems * 2ULL, 256));
    }
    sess.blend_arena_bytes = blend_arena_cap;
    sess.d_blend_arena = static_cast<uint8_t*>(pool.sub_alloc(blend_arena_cap, 256));

    void* blas_ws = pool.sub_alloc(budget.blas_workspace_bytes, 256);
    if (!sess.d_tile_rgb_f16 || !sess.d_blend_arena || !blas_ws || !sess.blas.init(budget.blas_workspace_bytes, blas_ws, err)) return false;

    auto pq_w = vae.host_post_quant_weight_f32();
    auto pq_b = vae.host_post_quant_bias_f32();
    auto reg_f32 = vae.host_register_tokens_f32();
    sess.d_latents_mean = static_cast<float*>(pool.sub_alloc(cfg.latents_mean.size() * 4ULL, 256));
    sess.d_latents_std = static_cast<float*>(pool.sub_alloc(cfg.latents_std.size() * 4ULL, 256));
    sess.d_post_quant_w = static_cast<float*>(pool.sub_alloc(pq_w.size() * 4ULL, 256));
    sess.d_post_quant_b = pq_b.empty() ? nullptr : static_cast<float*>(pool.sub_alloc(pq_b.size() * 4ULL, 256));
    DoublePinnedStagingBuffer h2d_stage;
    if (!h2d_stage.init()) {
        if (err) *err = "hipHostMalloc failed for VideoVAE H2D staging";
        return false;
    }
    if (!h2d_stage.h2d_async(sess.d_latents_mean, cfg.latents_mean.data(), cfg.latents_mean.size() * 4ULL, stream) ||
        !h2d_stage.h2d_async(sess.d_latents_std, cfg.latents_std.data(), cfg.latents_std.size() * 4ULL, stream) ||
        !h2d_stage.h2d_async(sess.d_post_quant_w, pq_w.data(), pq_w.size() * 4ULL, stream)) {
        if (err) *err = "VideoVAE mean/std/pq_w pinned H2D failed";
        return false;
    }
    if (sess.d_post_quant_b && !h2d_stage.h2d_async(sess.d_post_quant_b, pq_b.data(), pq_b.size() * 4ULL, stream)) {
        if (err) *err = "VideoVAE pq_b pinned H2D failed";
        return false;
    }

    void* sc = pool.sub_alloc(align256(scratch_cap), 256);
    if (!sc) { if (err) *err = "sub_alloc scratch failed"; return false; }
    QuantWeightView dq{};
    const auto& n_out = vae.decoder_norm_out();
    if (!upload_as_bf16(pool, sc, scratch_cap, h2d_stage, reg_f32.data(), DType::F32, reg_f32.size(), sess.d_reg_tokens, stream, err) ||
        !upload_linear(pool, sc, scratch_cap, h2d_stage, vae.decoder_x_embedder(), sess.d_x_emb_w, sess.d_x_emb_b, dq, stream, err) ||
        !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, n_out.weight, n_out.weight_dtype, static_cast<size_t>(n_out.dim), sess.d_norm_out_w, stream, err) ||
        !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, n_out.bias, n_out.bias_dtype, static_cast<size_t>(n_out.dim), sess.d_norm_out_b, stream, err) ||
        !upload_linear(pool, sc, scratch_cap, h2d_stage, vae.decoder_proj_out(), sess.d_proj_out_w, sess.d_proj_out_b, dq, stream, err)) return false;

    const auto& blocks = vae.decoder_blocks();
    sess.layers.assign(blocks.size(), Vit3dDeviceLayerBindings{});
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& hs = blocks[i];
        auto& dv = sess.layers[i];
        const bool can_ilv_w1 = hs.ff_w1.is_quantized &&
                                ((hs.ff_w1.out_features & 127) == 0) &&
                                (((hs.ff_w1.out_features >> 1) & 63) == 0) &&
                                ((hs.ff_w1.in_features & 63) == 0);
        dv.ff_w1_interleaved = can_ilv_w1;
        if (!upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.norm1.weight, hs.norm1.weight_dtype, static_cast<size_t>(hs.norm1.dim), dv.norm1_w, stream, err) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.attn_to_qkv, dv.qkv_bf16_w, dv.qkv_bf16_b, dv.qkv_i8, stream, err, /*preswizzle_i8=*/true, /*interleave_paired_64=*/false) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.attn_to_out, dv.out_bf16_w, dv.out_bf16_b, dv.out_i8, stream, err, /*preswizzle_i8=*/true, /*interleave_paired_64=*/false) ||
            !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.scale1, hs.scale1_dtype, static_cast<size_t>(D), dv.scale1_bf16, stream, err) ||
            !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.norm2.weight, hs.norm2.weight_dtype, static_cast<size_t>(hs.norm2.dim), dv.norm2_w, stream, err) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.ff_w1, dv.ff_w1_bf16_w, dv.ff_w1_bf16_b, dv.ff_w1_i8, stream, err, /*preswizzle_i8=*/true, /*interleave_paired_64=*/can_ilv_w1) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.ff_w2, dv.ff_w2_bf16_w, dv.ff_w2_bf16_b, dv.ff_w2_i8, stream, err, /*preswizzle_i8=*/true, /*interleave_paired_64=*/false) ||
            !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.scale2, hs.scale2_dtype, static_cast<size_t>(D), dv.scale2_bf16, stream, err)) return false;
    }
    if (!h2d_stage.flush()) {
        if (err) *err = "VideoVAE H2D staging flush failed";
        return false;
    }
    return check_hip(hipStreamSynchronize(stream), "stage_sync", err);
}

void release_video_vae_decoder_gpu(VideoVaeGpuSession& sess) {
    sess.blas.release();
    sess.layers.clear();
    if (sess.pool) sess.pool->release_stage();
    sess.vae = nullptr;
    sess.pool = nullptr;
    sess.d_latents_mean = nullptr;
    sess.d_latents_std = nullptr;
    sess.d_post_quant_w = nullptr;
    sess.d_post_quant_b = nullptr;
    sess.d_reg_tokens = nullptr;
    sess.d_x_emb_w = nullptr;
    sess.d_x_emb_b = nullptr;
    sess.d_norm_out_w = nullptr;
    sess.d_norm_out_b = nullptr;
    sess.d_proj_out_w = nullptr;
    sess.d_proj_out_b = nullptr;
    sess.max_tile_batch = 5;
    sess.max_chunk_t = 0;
    sess.max_lat_h = 0;
    sess.max_lat_w = 0;
    sess.max_seq = 0;
    sess.max_seq_pad = 0;
    sess.d_z_tile = nullptr;
    sess.d_patch_in = nullptr;
    sess.d_patch_emb = nullptr;
    sess.d_x_seq = nullptr;
    sess.d_norm_buf = nullptr;
    sess.d_qkv_buf = nullptr;
    sess.d_attn_out = nullptr;
    sess.d_ff1_buf = nullptr;
    sess.d_ff_mid = nullptr;
    sess.d_proj_buf = nullptr;
    sess.d_rgb_tokens = nullptr;
    sess.d_act_q_i8 = nullptr;
    sess.d_act_scale = nullptr;
    sess.d_rope_cos = nullptr;
    sess.d_rope_sin = nullptr;
    sess.d_tile_rgb = nullptr;
    sess.d_tile_rgb_f16 = nullptr;
    sess.d_blend_arena = nullptr;
    sess.blend_arena_bytes = 0;
    sess.d_attn_ws = nullptr;
    sess.attn_ws_bytes = 0;
    sess.union_slab_active = false;
    sess.attn_tile_batch = 3;
}

namespace {

struct VaeDecodeImplResult {
    int32_t out_num_frames = 0;
    int32_t out_height = 0;
    int32_t out_width = 0;
};

bool decode_video_vae_latents_core(
    VideoVaeGpuSession& sess,
    const float* h_z_ncthw,
    int32_t batch,
    int32_t channels,
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t max_output_frames,
    std::vector<float>* out_frames_thwc_f32,
    StreamingMp4Muxer* stream_muxer,
    VaeDecodeImplResult& res,
    hipStream_t stream,
    std::string* err,
    bool z_on_device = false)
{
    if (!sess.vae || !sess.pool || !sess.pool->has_active_stage() || !h_z_ncthw || batch != 1 || latent_t <= 0) {
        if (err) *err = "invalid decode_video_vae_latents_gpu args or inactive VmmPool stage";
        return false;
    }
    const bool u8_stream_mode = (stream_muxer != nullptr);
    if (!u8_stream_mode && !out_frames_thwc_f32) {
        if (err) *err = "decode_video_vae_latents_core requires F32 sink or StreamingMp4Muxer";
        return false;
    }
    const auto& cfg = sess.vae->config();
    const int32_t p = cfg.patch_size, pt = cfg.patch_size_t;
    res.out_height = latent_h * p;
    res.out_width = latent_w * p;
    const int32_t full_num_frames = compute_decoded_frame_count(latent_t, pt, cfg.clip_length, cfg.token_drop, false);
    res.out_num_frames = (max_output_frames > 0 && max_output_frames < full_num_frames)
                             ? max_output_frames
                             : full_num_frames;
    const int32_t out_height = res.out_height;
    const int32_t out_width = res.out_width;
    const int32_t out_num_frames = res.out_num_frames;

    const bool single_frame = (latent_t == 1);
    const int32_t frame_pre_pad = py_mod_pos(-cfg.clip_length, pt);
    const int32_t tok_chunk = ceil_div(cfg.clip_length, pt);
    int32_t tok_overlap = 0;
    int32_t num_chunks = 1;
    int32_t z_len = tok_chunk;
    if (!single_frame) {
        tok_overlap = py_mod_pos(-cfg.token_drop, tok_chunk);
        int32_t pseudo_tot = latent_t + cfg.token_drop;
        int32_t pad_tokens = py_mod_pos(-pseudo_tot, tok_chunk);
        pseudo_tot += pad_tokens;
        num_chunks = pseudo_tot / tok_chunk - (cfg.token_drop > 0 ? 1 : 0);
        if (num_chunks < 1) { pad_tokens += tok_chunk; num_chunks += 1; }
        z_len = latent_t + pad_tokens;
    }
    const int32_t chunk_dec = tok_chunk * pt;

    int32_t tile_overlap_min = cfg.tile_overlap_min;
    if (const char* ov_env = std::getenv("R9700_VAE_TILE_OVERLAP_MIN"); ov_env && *ov_env) {
        int32_t parsed = std::atoi(ov_env);
        if (parsed >= 0 && parsed < cfg.tile_size) tile_overlap_min = parsed;
    }
    const SpatialTilePlan tiles_h = plan_spatial_tiles(out_height, cfg.tile_size, tile_overlap_min, p);
    const SpatialTilePlan tiles_w = plan_spatial_tiles(out_width, cfg.tile_size, tile_overlap_min, p);
    const int32_t nh = static_cast<int32_t>(tiles_h.starts.size());
    const int32_t nw = static_cast<int32_t>(tiles_w.starts.size());
    const size_t frame_elems = static_cast<size_t>(out_height) * out_width * cfg.out_channels;
    if (!u8_stream_mode) {
        out_frames_thwc_f32->assign(static_cast<size_t>(out_num_frames) * frame_elems, 0.0f);
    }

    std::vector<float> h_z_sub;
    int32_t prev_tail_frames = 0, write_cursor = 0;
    int32_t rope_t = -1, rope_h = -1, rope_w = -1;
    double t_h2d = 0.0, t_vit = 0.0, t_d2h = 0.0, t_blend = 0.0, t_fin = 0.0;

    struct TileJob {
        int32_t py0, py_len, ly0, ly_len;
        int32_t px0, px_len, lx0, lx_len;
        std::vector<float> w_yx;
    };
    std::vector<TileJob> tile_jobs;
    tile_jobs.reserve(static_cast<size_t>(nh) * nw);
    std::vector<float> inv_wsum(static_cast<size_t>(out_height) * out_width, 0.0f);
    for (int32_t ih = 0; ih < nh; ++ih) {
        const int32_t py0 = tiles_h.starts[ih], py_len = tiles_h.lengths[ih];
        const int32_t ov_top = (ih > 0) ? tiles_h.overlaps[ih - 1] : 0;
        const int32_t ov_bot = (ih + 1 < nh) ? tiles_h.overlaps[ih] : 0;
        std::vector<float> wy(py_len, 1.0f);
        for (int32_t y = 0; y < ov_top; ++y) wy[y] = static_cast<float>(y + 1) / static_cast<float>(ov_top + 1);
        for (int32_t y = 0; y < ov_bot; ++y) wy[py_len - 1 - y] = static_cast<float>(y + 1) / static_cast<float>(ov_bot + 1);
        for (int32_t iw = 0; iw < nw; ++iw) {
            const int32_t px0 = tiles_w.starts[iw], px_len = tiles_w.lengths[iw];
            const int32_t ov_left = (iw > 0) ? tiles_w.overlaps[iw - 1] : 0;
            const int32_t ov_right = (iw + 1 < nw) ? tiles_w.overlaps[iw] : 0;
            std::vector<float> wx(px_len, 1.0f);
            for (int32_t x = 0; x < ov_left; ++x) wx[x] = static_cast<float>(x + 1) / static_cast<float>(ov_left + 1);
            for (int32_t x = 0; x < ov_right; ++x) wx[px_len - 1 - x] = static_cast<float>(x + 1) / static_cast<float>(ov_right + 1);
            TileJob job{py0, py_len, py0 / p, py_len / p, px0, px_len, px0 / p, px_len / p, {}};
            job.w_yx.resize(static_cast<size_t>(py_len) * px_len);
            for (int32_t dy = 0; dy < py_len; ++dy) {
                for (int32_t dx = 0; dx < px_len; ++dx) {
                    const float w = wy[dy] * wx[dx];
                    job.w_yx[static_cast<size_t>(dy) * px_len + dx] = w;
                    inv_wsum[static_cast<size_t>(py0 + dy) * out_width + (px0 + dx)] += w;
                }
            }
            tile_jobs.push_back(std::move(job));
        }
    }
    for (float& ws : inv_wsum) ws = 1.0f / std::max(ws, 1e-8f);

    std::vector<SpatialTileGpuDesc> h_descs(tile_jobs.size());
    std::vector<VaeTileGatherDesc> h_gather_descs(tile_jobs.size());
    std::vector<float> h_all_tile_w;
    h_all_tile_w.reserve(tile_jobs.size() * static_cast<size_t>(cfg.tile_size) * cfg.tile_size);
    for (size_t ti = 0; ti < tile_jobs.size(); ++ti) {
        h_descs[ti].py0 = tile_jobs[ti].py0;
        h_descs[ti].px0 = tile_jobs[ti].px0;
        h_descs[ti].w_offset = static_cast<int32_t>(h_all_tile_w.size());
        h_gather_descs[ti].ly0 = tile_jobs[ti].ly0;
        h_gather_descs[ti].lx0 = tile_jobs[ti].lx0;
        h_all_tile_w.insert(h_all_tile_w.end(), tile_jobs[ti].w_yx.begin(), tile_jobs[ti].w_yx.end());
    }

    const int32_t max_clip_frames = sess.max_chunk_t * pt;
    const int32_t max_tail_frames = std::max(1, max_clip_frames - chunk_dec);
    size_t ba_off = 0;
    auto ba_alloc = [&](size_t bytes) -> void* {
        size_t al = align256(bytes);
        if (ba_off + al > sess.blend_arena_bytes) return nullptr;
        void* ptr = sess.d_blend_arena + ba_off;
        ba_off += al;
        return ptr;
    };
    auto* d_descs = static_cast<SpatialTileGpuDesc*>(ba_alloc(h_descs.size() * sizeof(SpatialTileGpuDesc)));
    auto* d_gather_descs = static_cast<VaeTileGatherDesc*>(ba_alloc(h_gather_descs.size() * sizeof(VaeTileGatherDesc)));
    auto* d_cursor = static_cast<VaeChunkBatchCursor*>(ba_alloc(sizeof(VaeChunkBatchCursor)));
    auto* d_tile_w = static_cast<float*>(ba_alloc(h_all_tile_w.size() * 4ULL));
    auto* d_inv_wsum = static_cast<float*>(ba_alloc(inv_wsum.size() * 4ULL));
    auto* d_chunk_acc_f16 = static_cast<__half*>(ba_alloc(static_cast<size_t>(max_clip_frames) * frame_elems * sizeof(__half)));
    auto* d_prev_tail_f16 = static_cast<__half*>(ba_alloc(static_cast<size_t>(max_tail_frames) * frame_elems * sizeof(__half)));
    const bool yuv_stream_mode = u8_stream_mode && (stream_muxer->pixel_format() == MuxPixelFormat::Yuv420pBt709);
    const size_t u8_frame_bytes = yuv_stream_mode
        ? ((static_cast<size_t>(out_height) * static_cast<size_t>(out_width) * 3ULL) / 2ULL)
        : frame_elems;
    float* d_out_chunk_f32 = nullptr;
    uint8_t* d_out_chunk_u8[2] = {nullptr, nullptr};
    if (u8_stream_mode) {
        const size_t u8_chunk_bytes = static_cast<size_t>(std::max(chunk_dec, max_tail_frames)) * u8_frame_bytes;
        d_out_chunk_u8[0] = static_cast<uint8_t*>(ba_alloc(u8_chunk_bytes));
        d_out_chunk_u8[1] = static_cast<uint8_t*>(ba_alloc(u8_chunk_bytes));
    } else {
        d_out_chunk_f32 = static_cast<float*>(ba_alloc(static_cast<size_t>(std::max(chunk_dec, max_tail_frames)) * frame_elems * 4ULL));
    }
    if (!d_descs || !d_gather_descs || !d_cursor || !d_tile_w || !d_inv_wsum || !d_chunk_acc_f16 || !d_prev_tail_f16 ||
        (u8_stream_mode ? (!d_out_chunk_u8[0] || !d_out_chunk_u8[1]) : !d_out_chunk_f32)) {
        if (err) *err = "blend_arena sub_alloc overflow";
        return false;
    }

    const size_t z_full_bytes = static_cast<size_t>(channels) * latent_t * latent_h * latent_w * sizeof(float);
    float* d_z_full_alloc = z_on_device ? nullptr : static_cast<float*>(ba_alloc(z_full_bytes));
    const float* d_z_full = z_on_device ? h_z_ncthw : d_z_full_alloc;
    const bool use_d_z_full = (d_z_full != nullptr);

    PinnedStagingBuffer io_stage;
    if (!io_stage.init()) {
        if (err) *err = "hipHostMalloc failed for VideoVAE decode IO staging";
        return false;
    }
    {   // One-shot H2D for tile descriptors, blend weights, and (when host-resident) full latent tensor.
        auto tz0 = std::chrono::steady_clock::now();
        DoublePinnedStagingBuffer init_stage;
        if (!init_stage.init()) {
            if (err) *err = "hipHostMalloc failed for VideoVAE init H2D staging";
            return false;
        }
        if (!init_stage.h2d_async(d_descs, h_descs.data(), h_descs.size() * sizeof(SpatialTileGpuDesc), stream) ||
            !init_stage.h2d_async(d_gather_descs, h_gather_descs.data(), h_gather_descs.size() * sizeof(VaeTileGatherDesc), stream) ||
            !init_stage.h2d_async(d_tile_w, h_all_tile_w.data(), h_all_tile_w.size() * 4ULL, stream) ||
            !init_stage.h2d_async(d_inv_wsum, inv_wsum.data(), inv_wsum.size() * 4ULL, stream) ||
            (!z_on_device && d_z_full_alloc && !init_stage.h2d_async(d_z_full_alloc, h_z_ncthw, z_full_bytes, stream)) ||
            !init_stage.flush()) {
            if (err) *err = "h2d_init: pinned H2D failed";
            return false;
        }
        auto tz1 = std::chrono::steady_clock::now();
        t_h2d += std::chrono::duration<double>(tz1 - tz0).count();
    }

    // Small pinned host cursor table so per-batch cursor updates are 100% async and never stall.
    struct PinnedCursorTable {
        VaeChunkBatchCursor* ptr = nullptr;
        size_t cap = 0;
        ~PinnedCursorTable() { if (ptr) (void)hipHostFree(ptr); }
        bool init(size_t n) {
            cap = std::max<size_t>(n, 16ULL);
            return hipHostMalloc(reinterpret_cast<void**>(&ptr), cap * sizeof(VaeChunkBatchCursor), hipHostMallocDefault) == hipSuccess && ptr;
        }
    } pinned_cursors;
    const size_t max_batches = static_cast<size_t>(num_chunks) * std::max<size_t>(1ULL, tile_jobs.size());
    if (use_d_z_full && !pinned_cursors.init(max_batches)) {
        if (err) *err = "hipHostMalloc failed for VideoVAE cursor table";
        return false;
    }
    size_t cursor_slot = 0;

    const int32_t D = cfg.decoder_dim, P_out = sess.vae->decoder_proj_out().out_features;
    const int32_t max_b = std::max(1, sess.max_tile_batch);
    const bool prof = (std::getenv("R9700_VAE_PROFILE") != nullptr);
    const bool disable_graph = prof || (std::getenv("R9700_VAE_NO_GRAPH") != nullptr);

    using GraphKey = std::tuple<int32_t, int32_t, int32_t, int32_t>; // (clip_t, ly_len, lx_len, b_cur)
    struct GraphSlot {
        bool warmed = false;
        bool failed = false;
        r9700::GraphRunner runner;
    };
    std::map<GraphKey, GraphSlot> graph_cache;

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        if (write_cursor >= out_num_frames) break;
        const int32_t t0 = ci * tok_chunk;
        const int32_t clip_t = single_frame ? tok_chunk : (std::min(t0 + tok_chunk + tok_overlap, z_len) - t0);
        if (clip_t > sess.max_chunk_t) {
            if (err) *err = "decode_video_vae_latents_gpu: clip_t exceeds staged max_chunk_t";
            return false;
        }
        const int32_t clip_frames = clip_t * pt;
        const TemporalChunkFramePlan fplan = plan_temporal_chunk_frames(
            clip_frames, chunk_dec, frame_pre_pad, out_num_frames, write_cursor, single_frame);
        int32_t active_start = 0;
        int32_t active_frames = 0;
        int32_t skip_frame_start = -1;
        int32_t skip_frame_end = -1;
        if (fplan.emit_len > 0 && fplan.needed_tail_frames > 0) {
            active_start = std::min(fplan.emit_start, fplan.tail_start);
            const int32_t active_end = std::max(fplan.emit_start + fplan.emit_len, fplan.tail_start + fplan.needed_tail_frames);
            active_frames = active_end - active_start;
            if (fplan.tail_start > fplan.emit_start + fplan.emit_len) {
                skip_frame_start = fplan.emit_start + fplan.emit_len;
                skip_frame_end = fplan.tail_start;
            }
        } else if (fplan.emit_len > 0) {
            active_start = fplan.emit_start;
            active_frames = fplan.emit_len;
        } else if (fplan.needed_tail_frames > 0) {
            active_start = fplan.tail_start;
            active_frames = fplan.needed_tail_frames;
        }

        size_t t_cursor = 0;
        while (t_cursor < tile_jobs.size()) {
            const int32_t ly_len = tile_jobs[t_cursor].ly_len;
            const int32_t lx_len = tile_jobs[t_cursor].lx_len;
            const int32_t py_len = tile_jobs[t_cursor].py_len;
            const int32_t px_len = tile_jobs[t_cursor].px_len;
            int32_t b_cur = 1;
            while (b_cur < max_b && (t_cursor + static_cast<size_t>(b_cur)) < tile_jobs.size()) {
                const auto& nxt = tile_jobs[t_cursor + static_cast<size_t>(b_cur)];
                if (nxt.ly_len != ly_len || nxt.lx_len != lx_len) break;
                ++b_cur;
            }

            auto ts0 = std::chrono::steady_clock::now();
            if (use_d_z_full) {
                pinned_cursors.ptr[cursor_slot] = VaeChunkBatchCursor{t0, static_cast<int32_t>(t_cursor)};
                if (!check_hip(hipMemcpyAsync(
                        d_cursor, &pinned_cursors.ptr[cursor_slot], sizeof(VaeChunkBatchCursor),
                        hipMemcpyHostToDevice, stream), "h2d_cursor", err)) return false;
                ++cursor_slot;
            } else {
                const size_t one_z_elems = static_cast<size_t>(channels) * clip_t * ly_len * lx_len;
                h_z_sub.resize(static_cast<size_t>(b_cur) * one_z_elems);
                for (int32_t bi = 0; bi < b_cur; ++bi) {
                    const auto& jb = tile_jobs[t_cursor + static_cast<size_t>(bi)];
                    float* dst_b = h_z_sub.data() + static_cast<size_t>(bi) * one_z_elems;
                    for (int32_t c = 0; c < channels; ++c) {
                        for (int32_t dt = 0; dt < clip_t; ++dt) {
                            const int32_t src_t = std::min(t0 + dt, latent_t - 1);
                            for (int32_t dy = 0; dy < ly_len; ++dy) {
                                const float* sr = h_z_ncthw + (((static_cast<size_t>(c) * latent_t + src_t) * latent_h + (jb.ly0 + dy)) * latent_w + jb.lx0);
                                float* dr = dst_b + (((static_cast<size_t>(c) * clip_t + dt) * ly_len + dy) * lx_len);
                                std::memcpy(dr, sr, static_cast<size_t>(lx_len) * 4ULL);
                            }
                        }
                    }
                }
                if (!io_stage.h2d(sess.d_z_tile, h_z_sub.data(), h_z_sub.size() * 4ULL, stream)) {
                    if (err) *err = "h2d_z: pinned H2D failed";
                    return false;
                }
            }
            auto ts1 = std::chrono::steady_clock::now();
            t_h2d += std::chrono::duration<double>(ts1 - ts0).count();

            const int32_t np = clip_t * ly_len * lx_len;
            const int32_t seq_len = np + cfg.num_register_tokens + 1;
            const int32_t b_seq = b_cur * seq_len;
            if (rope_t != clip_t || rope_h != ly_len || rope_w != lx_len) {
                kernels::launch_build_3d_rope_cos_sin(
                    sess.d_rope_cos, sess.d_rope_sin, clip_t, ly_len, lx_len,
                    cfg.num_register_tokens + 1, cfg.rope_rot_dim, cfg.rope_theta, stream);
                rope_t = clip_t; rope_h = ly_len; rope_w = lx_len;
            }

            auto emit_vit_body = [&]() -> bool {
                if (use_d_z_full) {
                    kernels::launch_gather_denorm_post_quant_to_tokens_bf16(
                        d_z_full, d_gather_descs, d_cursor,
                        t0, static_cast<int32_t>(t_cursor),
                        sess.d_latents_mean, sess.d_latents_std,
                        sess.d_post_quant_w, sess.d_post_quant_b,
                        sess.d_patch_in, b_cur, cfg.embed_dim, cfg.z_channels,
                        latent_t, latent_h, latent_w, clip_t, ly_len, lx_len, stream);
                } else {
                    kernels::launch_denorm_post_quant_to_tokens_bf16(
                        sess.d_z_tile, sess.d_latents_mean, sess.d_latents_std,
                        sess.d_post_quant_w, sess.d_post_quant_b,
                        sess.d_patch_in, b_cur, cfg.embed_dim, cfg.z_channels, clip_t, ly_len, lx_len, stream);
                }
                if (!sess.blas.linear_bf16(sess.d_patch_in, sess.d_x_emb_w, sess.d_x_emb_b, sess.d_patch_emb, b_cur * np, D, cfg.z_channels, stream, err)) return false;
                kernels::launch_append_register_and_zero_tokens_bf16(sess.d_patch_emb, sess.d_reg_tokens, sess.d_x_seq, b_cur, np, cfg.num_register_tokens, D, stream);
                const __hip_bfloat16 *prev_res_delta = nullptr, *prev_res_scale = nullptr;
                __hip_bfloat16* block_norm_buf = (cfg.format == VideoVaeWeightFormat::INT8_CONVROT) ? nullptr : sess.d_norm_buf;
                for (int32_t l = 0; l < cfg.decoder_layers; ++l) {
                    if (!sess.vae->run_vit3d_block_gpu(l, sess.layers[static_cast<size_t>(l)],
                            sess.d_x_seq, block_norm_buf, sess.d_qkv_buf, sess.d_attn_out,
                            sess.d_ff1_buf, sess.d_ff_mid, sess.d_proj_buf,
                            sess.d_act_q_i8, sess.d_act_scale, sess.d_attn_ws,
                            sess.d_rope_cos, sess.d_rope_sin, seq_len, &sess.blas, stream, err, b_cur,
                            prev_res_delta, prev_res_scale)) return false;
                    if (cfg.format == VideoVaeWeightFormat::INT8_CONVROT) {
                        prev_res_delta = sess.d_proj_buf;
                        prev_res_scale = sess.layers[static_cast<size_t>(l)].scale2_bf16;
                    }
                }
                if (sess.d_norm_out_b) {
                    kernels::launch_layernorm_bf16(sess.d_x_seq, sess.d_norm_out_w, sess.d_norm_out_b, sess.d_norm_buf, b_seq, D, cfg.norm_eps, stream);
                } else {
                    kernels::launch_rmsnorm_bf16(sess.d_x_seq, sess.d_norm_out_w, sess.d_norm_buf, b_seq, D, cfg.norm_eps, stream);
                }
                if (!sess.blas.linear_bf16(sess.d_norm_buf, sess.d_proj_out_w, sess.d_proj_out_b, sess.d_rgb_tokens, b_seq, P_out, D, stream, err)) return false;
                return true;
            };

            const GraphKey gkey{clip_t, ly_len, lx_len, b_cur};
            auto& gslot = graph_cache[gkey];
            if (!disable_graph && gslot.runner.valid()) {
                if (!gslot.runner.launch(stream)) {
                    if (err) *err = "VideoVAE GraphRunner::launch failed";
                    return false;
                }
            } else if (!disable_graph && gslot.warmed && !gslot.failed) {
                // BlasLt heuristics for this shape were warmed on the first eager encounter.
                if (gslot.runner.begin_capture(stream)) {
                    const bool cap_ok = emit_vit_body();
                    if (cap_ok && gslot.runner.end_capture_and_instantiate(stream)) {
                        if (!gslot.runner.launch(stream)) {
                            if (err) *err = "VideoVAE GraphRunner::launch failed after capture";
                            return false;
                        }
                    } else {
                        if (!cap_ok) {
                            hipGraph_t abandoned = nullptr;
                            (void)hipStreamEndCapture(stream, &abandoned);
                            if (abandoned) (void)hipGraphDestroy(abandoned);
                        }
                        gslot.runner.reset();
                        gslot.failed = true;
                        if (!emit_vit_body()) return false;
                    }
                } else {
                    gslot.failed = true;
                    if (!emit_vit_body()) return false;
                }
            } else {
                if (!emit_vit_body()) return false;
                gslot.warmed = true;
            }

            if (active_frames > 0) {
                kernels::launch_unpatchify_finalize_rgb_thwc_f16(
                    sess.d_rgb_tokens, sess.d_tile_rgb_f16, b_cur, seq_len, clip_t, ly_len, lx_len,
                    cfg.out_channels, pt, p, false, active_start, active_frames, stream,
                    skip_frame_start, skip_frame_end);
            }

            if (prof && !check_hip(hipStreamSynchronize(stream), "sync_vit", err)) return false;
            auto ts2 = std::chrono::steady_clock::now();
            t_vit += std::chrono::duration<double>(ts2 - ts1).count();

            const bool first_batch = (t_cursor == 0);
            const bool last_batch = (t_cursor + static_cast<size_t>(b_cur) >= tile_jobs.size());
            // Skip always-discarded temporal edge frames (e.g. [0,3) and [20,23), 6/28 frames per chunk).
            if (fplan.emit_len > 0 && fplan.needed_tail_frames > 0 &&
                fplan.tail_start == fplan.emit_start + fplan.emit_len) {
                kernels::launch_blend_spatial_tiles_rgb_f16(
                    sess.d_tile_rgb_f16, d_descs + t_cursor, d_tile_w, d_inv_wsum, d_chunk_acc_f16,
                    b_cur, active_frames, py_len, px_len, out_height, out_width, first_batch, last_batch, stream,
                    fplan.emit_start - active_start, fplan.emit_start, fplan.emit_len + fplan.needed_tail_frames);
            } else {
                if (fplan.emit_len > 0) {
                    kernels::launch_blend_spatial_tiles_rgb_f16(
                        sess.d_tile_rgb_f16, d_descs + t_cursor, d_tile_w, d_inv_wsum, d_chunk_acc_f16,
                        b_cur, active_frames, py_len, px_len, out_height, out_width, first_batch, last_batch, stream,
                        fplan.emit_start - active_start, fplan.emit_start, fplan.emit_len);
                }
                if (fplan.needed_tail_frames > 0) {
                    kernels::launch_blend_spatial_tiles_rgb_f16(
                        sess.d_tile_rgb_f16, d_descs + t_cursor, d_tile_w, d_inv_wsum, d_chunk_acc_f16,
                        b_cur, active_frames, py_len, px_len, out_height, out_width, first_batch, last_batch, stream,
                        fplan.tail_start - active_start, fplan.tail_start, fplan.needed_tail_frames);
                }
            }
            if (prof && !check_hip(hipStreamSynchronize(stream), "sync_blend", err)) return false;
            auto ts4 = std::chrono::steady_clock::now();
            t_blend += std::chrono::duration<double>(ts4 - ts2).count();
            t_cursor += static_cast<size_t>(b_cur);
        }

        auto tf0 = std::chrono::steady_clock::now();
        int32_t emit_len = 0;
        auto finalize_and_emit = [&](const __half* src_acc, const __half* src_tail, int32_t len, int32_t pre_pad, int32_t tail_cnt) -> bool {
            if (len <= 0) return true;
            if (u8_stream_mode) {
                const int slot = stream_muxer->current_slot();
                if (!stream_muxer->wait_slot_d2h_on_stream(stream, err)) return false;
                if (yuv_stream_mode) {
                    kernels::launch_finalize_chunk_rgb_f16_to_yuv420p_bt709(
                        src_acc, src_tail, d_out_chunk_u8[slot], out_height, out_width, len, pre_pad, tail_cnt, stream);
                } else {
                    kernels::launch_finalize_chunk_rgb_f16_to_u8(
                        src_acc, src_tail, d_out_chunk_u8[slot], out_height, out_width, len, pre_pad, tail_cnt, stream);
                }
                if (!stream_muxer->submit_gpu_chunk_u8(d_out_chunk_u8[slot], len, stream, err)) return false;
            } else {
                kernels::launch_finalize_chunk_rgb_f16_to_f32(
                    src_acc, src_tail, d_out_chunk_f32, out_height, out_width, len, pre_pad, tail_cnt, stream);
            }
            return true;
        };

        if (single_frame) {
            emit_len = fplan.emit_len;
            if (!finalize_and_emit(d_chunk_acc_f16, nullptr, emit_len, fplan.emit_start, 0)) return false;
            prev_tail_frames = 0;
        } else {
            emit_len = fplan.emit_len;
            if (!finalize_and_emit(d_chunk_acc_f16, d_prev_tail_f16, emit_len, fplan.emit_start, prev_tail_frames)) return false;
            prev_tail_frames = fplan.prev_tail_frames;
            if (fplan.needed_tail_frames > 0) {
                if (!check_hip(hipMemcpyAsync(
                        d_prev_tail_f16, d_chunk_acc_f16 + static_cast<size_t>(fplan.tail_start) * frame_elems,
                        static_cast<size_t>(fplan.needed_tail_frames) * frame_elems * sizeof(__half),
                        hipMemcpyDeviceToDevice, stream), "d2d_tail", err)) return false;
            }
        }
        if (prof && !check_hip(hipStreamSynchronize(stream), "sync_fin", err)) return false;
        auto tf1 = std::chrono::steady_clock::now();
        t_fin += std::chrono::duration<double>(tf1 - tf0).count();
        if (emit_len > 0) {
            if (!u8_stream_mode) {
                float* dst_f = out_frames_thwc_f32->data() + static_cast<size_t>(write_cursor) * frame_elems;
                if (!io_stage.d2h(dst_f, d_out_chunk_f32, static_cast<size_t>(emit_len) * frame_elems * 4ULL, stream)) {
                    if (err) *err = "d2h_out: pinned D2H failed";
                    return false;
                }
            }
            write_cursor += emit_len;
        }
        if (prof && !check_hip(hipStreamSynchronize(stream), "sync_d2h", err)) return false;
        auto tf2 = std::chrono::steady_clock::now();
        t_d2h += std::chrono::duration<double>(tf2 - tf1).count();
    }

    const int32_t rem_tail = std::max(0, std::min(prev_tail_frames, out_num_frames - write_cursor));
    if (rem_tail > 0) {
        auto tf0 = std::chrono::steady_clock::now();
        if (u8_stream_mode) {
            const int slot = stream_muxer->current_slot();
            if (!stream_muxer->wait_slot_d2h_on_stream(stream, err)) return false;
            if (yuv_stream_mode) {
                kernels::launch_finalize_chunk_rgb_f16_to_yuv420p_bt709(
                    d_prev_tail_f16, nullptr, d_out_chunk_u8[slot], out_height, out_width, rem_tail, 0, 0, stream);
            } else {
                kernels::launch_finalize_chunk_rgb_f16_to_u8(
                    d_prev_tail_f16, nullptr, d_out_chunk_u8[slot], out_height, out_width, rem_tail, 0, 0, stream);
            }
            if (!stream_muxer->submit_gpu_chunk_u8(d_out_chunk_u8[slot], rem_tail, stream, err)) return false;
        } else {
            kernels::launch_finalize_chunk_rgb_f16_to_f32(
                d_prev_tail_f16, nullptr, d_out_chunk_f32, out_height, out_width, rem_tail, 0, 0, stream);
            float* dst_f = out_frames_thwc_f32->data() + static_cast<size_t>(write_cursor) * frame_elems;
            if (!io_stage.d2h(dst_f, d_out_chunk_f32, static_cast<size_t>(rem_tail) * frame_elems * 4ULL, stream)) {
                if (err) *err = "d2h_tail: pinned D2H failed";
                return false;
            }
        }
        write_cursor += rem_tail;
        auto tf1 = std::chrono::steady_clock::now();
        t_d2h += std::chrono::duration<double>(tf1 - tf0).count();
    }

    if (!check_hip(hipStreamSynchronize(stream), "sync_final", err)) return false;
    if (u8_stream_mode && !stream_muxer->wait_all_d2h(err)) return false;
    graph_cache.clear();
    std::printf("    [Profile] H2D=%.3fs | ViT+Unpatch=%.3fs | D2H=%.3fs | TileBlend=%.3fs | Finalize=%.3fs (nh=%d, nw=%d, chunks=%d, u8_stream=%d, z_full=%d)\n",
                t_h2d, t_vit, t_d2h, t_blend, t_fin, nh, nw, num_chunks, u8_stream_mode ? 1 : 0, use_d_z_full ? 1 : 0);
    return true;
}

} // namespace

bool decode_video_vae_latents_gpu(
    VideoVaeGpuSession& sess, const float* h_z_ncthw,
    int32_t batch, int32_t channels, int32_t latent_t, int32_t latent_h, int32_t latent_w,
    std::vector<float>& out_frames_thwc_f32,
    int32_t& out_num_frames, int32_t& out_height, int32_t& out_width,
    hipStream_t stream, std::string* err)
{
    VaeDecodeImplResult res{};
    if (!decode_video_vae_latents_core(
            sess, h_z_ncthw, batch, channels, latent_t, latent_h, latent_w,
            0, &out_frames_thwc_f32, nullptr, res, stream, err)) {
        return false;
    }
    out_num_frames = res.out_num_frames;
    out_height = res.out_height;
    out_width = res.out_width;
    return true;
}

bool decode_video_vae_latents_u8_stream_gpu(
    VideoVaeGpuSession& sess, const float* h_z_ncthw,
    int32_t batch, int32_t channels, int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t max_output_frames,
    StreamingMp4Muxer& muxer,
    int32_t& out_num_frames, int32_t& out_height, int32_t& out_width,
    hipStream_t stream, std::string* err,
    bool z_on_device)
{
    VaeDecodeImplResult res{};
    if (!decode_video_vae_latents_core(
            sess, h_z_ncthw, batch, channels, latent_t, latent_h, latent_w,
            max_output_frames, nullptr, &muxer, res, stream, err, z_on_device)) {
        return false;
    }
    out_num_frames = res.out_num_frames;
    out_height = res.out_height;
    out_width = res.out_width;
    return true;
}

} // namespace r9700::video_vae

#include "codecs/image_vae/h3_image_vae.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>

namespace r9700::image_vae {

namespace detail {
std::vector<float> unpack_tensor_f32(const void* data, DType dt, size_t count);

static size_t align256_local(size_t n) { return (n + 255ULL) & ~255ULL; }

static inline int32_t reflect_coord_local(int32_t idx, int32_t len) noexcept {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
    }
    return idx;
}

static std::vector<float> extract_conv_active_2d_f32(const ImageConvHostDesc& d) {
    const int32_t Co = d.out_channels;
    const int32_t Ci = d.in_channels;
    const int32_t kt = std::max(1, d.k_t);
    const int32_t kh = std::max(1, d.k_h);
    const int32_t kw = std::max(1, d.k_w);
    const size_t kk = static_cast<size_t>(kh) * kw;
    const auto w_raw = unpack_tensor_f32(
        d.weight, d.weight_dtype, static_cast<size_t>(Co) * Ci * kt * kk);
    std::vector<float> w2d(static_cast<size_t>(Co) * Ci * kk, 0.0f);
    const int32_t ti = kt - 1;
    for (int32_t co = 0; co < Co; ++co) {
        for (int32_t ci = 0; ci < Ci; ++ci) {
            const float* src = w_raw.data() + ((static_cast<size_t>(co) * Ci + ci) * kt + ti) * kk;
            float* dst = w2d.data() + (static_cast<size_t>(co) * Ci + ci) * kk;
            std::memcpy(dst, src, kk * sizeof(float));
        }
    }
    return w2d;
}

static std::vector<float> groupnorm_silu_chw_mt(
    const std::vector<float>& x,
    int32_t C,
    int32_t H,
    int32_t W,
    const ImageNormHostDesc& d,
    float eps,
    int32_t num_threads)
{
    const int32_t G = std::gcd(C, std::max(1, d.num_groups));
    const int32_t cpg = C / G;
    const size_t hw = static_cast<size_t>(H) * W;
    const size_t gsz = static_cast<size_t>(cpg) * hw;
    const auto w = unpack_tensor_f32(d.weight, d.weight_dtype, static_cast<size_t>(C));
    const auto b = d.bias ? unpack_tensor_f32(d.bias, d.bias_dtype, static_cast<size_t>(C))
                          : std::vector<float>(static_cast<size_t>(C), 0.0f);
    std::vector<float> y(x.size(), 0.0f);

    auto worker = [&](int32_t g_begin, int32_t g_end) {
        for (int32_t g = g_begin; g < g_end; ++g) {
            const size_t base = static_cast<size_t>(g) * gsz;
            double mean = 0.0;
            for (size_t i = 0; i < gsz; ++i) mean += static_cast<double>(x[base + i]);
            mean /= static_cast<double>(gsz);
            double var = 0.0;
            for (size_t i = 0; i < gsz; ++i) {
                const double df = static_cast<double>(x[base + i]) - mean;
                var += df * df;
            }
            const float mean_f = static_cast<float>(mean);
            const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(gsz) + static_cast<double>(eps)));
            for (int32_t c = 0; c < cpg; ++c) {
                const int32_t ch = g * cpg + c;
                const float wc = w[static_cast<size_t>(ch)] * inv;
                const float bc = b[static_cast<size_t>(ch)];
                const float* x_c = x.data() + static_cast<size_t>(ch) * hw;
                float* y_c = y.data() + static_cast<size_t>(ch) * hw;
                for (size_t p = 0; p < hw; ++p) {
                    const float v = (x_c[p] - mean_f) * wc + bc;
                    y_c[p] = v / (1.0f + std::exp(-v));
                }
            }
        }
    };

    const int32_t nt = std::min(std::max(1, num_threads), G);
    if (nt <= 1) {
        worker(0, G);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        for (int32_t t = 0; t < nt; ++t) {
            const int32_t g0 = (G * t) / nt;
            const int32_t g1 = (G * (t + 1)) / nt;
            if (g0 < g1) threads.emplace_back(worker, g0, g1);
        }
        for (auto& th : threads) th.join();
    }
    return y;
}

static std::vector<float> causal_conv_t1_chw_mt(
    const std::vector<float>& x,
    int32_t H,
    int32_t W,
    const ImageConvHostDesc& d,
    int32_t num_threads)
{
    const int32_t Ci = d.in_channels;
    const int32_t Co = d.out_channels;
    const int32_t kh = std::max(1, d.k_h);
    const int32_t kw = std::max(1, d.k_w);
    const int32_t sh = std::max(1, d.stride_h);
    const int32_t sw = std::max(1, d.stride_w);
    const int32_t pad_top = (sh == 2) ? 0 : (kh / 2);
    const int32_t pad_bot = (sh == 2) ? 1 : (kh / 2);
    const int32_t pad_left = (sw == 2) ? 0 : (kw / 2);
    const int32_t pad_right = (sw == 2) ? 1 : (kw / 2);
    const int32_t Oh = (H + pad_top + pad_bot - kh) / sh + 1;
    const int32_t Ow = (W + pad_left + pad_right - kw) / sw + 1;
    const size_t M = static_cast<size_t>(Oh) * Ow;
    const size_t K = static_cast<size_t>(Ci) * kh * kw;

    const auto w2d = extract_conv_active_2d_f32(d);
    const auto b = d.bias ? unpack_tensor_f32(d.bias, d.bias_dtype, static_cast<size_t>(Co))
                          : std::vector<float>(static_cast<size_t>(Co), 0.0f);
    std::vector<float> y(static_cast<size_t>(Co) * M, 0.0f);

    // Fast path for 1x1 stride-1 conv (nin_shortcut / quant_conv): no im2col copy needed.
    const bool is_1x1 = (kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_top == 0 && pad_left == 0);
    std::vector<float> col;
    if (!is_1x1) {
        col.resize(K * M);
        const size_t hw = static_cast<size_t>(H) * W;
        auto build_col = [&](int32_t ci_begin, int32_t ci_end) {
            for (int32_t ci = ci_begin; ci < ci_end; ++ci) {
                const float* x_ci = x.data() + static_cast<size_t>(ci) * hw;
                for (int32_t ky = 0; ky < kh; ++ky) {
                    for (int32_t kx = 0; kx < kw; ++kx) {
                        float* dst = col.data() + ((static_cast<size_t>(ci) * kh + ky) * kw + kx) * M;
                        for (int32_t oy = 0; oy < Oh; ++oy) {
                            const int32_t iy = reflect_coord_local(oy * sh - pad_top + ky, H);
                            const float* x_row = x_ci + static_cast<size_t>(iy) * W;
                            float* dst_row = dst + static_cast<size_t>(oy) * Ow;
                            for (int32_t ox = 0; ox < Ow; ++ox) {
                                const int32_t ix = reflect_coord_local(ox * sw - pad_left + kx, W);
                                dst_row[ox] = x_row[ix];
                            }
                        }
                    }
                }
            }
        };
        const int32_t nt_col = std::min(std::max(1, num_threads), Ci);
        if (nt_col <= 1) {
            build_col(0, Ci);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(nt_col));
            for (int32_t t = 0; t < nt_col; ++t) {
                const int32_t c0 = (Ci * t) / nt_col;
                const int32_t c1 = (Ci * (t + 1)) / nt_col;
                if (c0 < c1) threads.emplace_back(build_col, c0, c1);
            }
            for (auto& th : threads) th.join();
        }
    }

    const float* B_km = is_1x1 ? x.data() : col.data();

    // Compute Y[Co, M] = W[Co, K] @ B[K, M] + bias[Co] using cache-blocked vectorizable inner loop.
    auto gemm_worker = [&](int32_t co_begin, int32_t co_end) {
        for (int32_t co = co_begin; co < co_end; ++co) {
            float* y_co = y.data() + static_cast<size_t>(co) * M;
            const float bias_co = b[static_cast<size_t>(co)];
            std::fill(y_co, y_co + M, bias_co);
            const float* w_co = w2d.data() + static_cast<size_t>(co) * K;
            for (size_t k = 0; k < K; ++k) {
                const float wk = w_co[k];
                const float* b_row = B_km + k * M;
                for (size_t m = 0; m < M; ++m) {
                    y_co[m] += wk * b_row[m];
                }
            }
        }
    };

    const int32_t nt = std::min(std::max(1, num_threads), Co);
    if (nt <= 1) {
        gemm_worker(0, Co);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        for (int32_t t = 0; t < nt; ++t) {
            const int32_t c0 = (Co * t) / nt;
            const int32_t c1 = (Co * (t + 1)) / nt;
            if (c0 < c1) threads.emplace_back(gemm_worker, c0, c1);
        }
        for (auto& th : threads) th.join();
    }
    return y;
}

} // namespace detail

bool composite_masked_rgb24_exact(
    const uint8_t* decoded_rgb24,
    const uint8_t* canvas_rgb24,
    const float* mask_px_hw,
    int32_t height,
    int32_t width,
    uint8_t* out_rgb24,
    r9700::models::h3::H3MaskCompositeMetrics* out_metrics)
{
    if (!decoded_rgb24 || !canvas_rgb24 || !mask_px_hw || !out_rgb24 || height <= 0 || width <= 0) {
        return false;
    }
    const int64_t total_px = static_cast<int64_t>(height) * static_cast<int64_t>(width);
    int64_t protected_px = 0;
    int64_t active_px = 0;
    int64_t feather_px = 0;
    int64_t protected_abs_sum = 0;
    int32_t protected_max_diff = 0;

    for (int64_t i = 0; i < total_px; ++i) {
        const float m = mask_px_hw[i];
        const size_t off = static_cast<size_t>(i) * 3u;
        if (!(m > 0.0f)) {
            // Bit-exact raw 3-byte copy from canvas_rgb24 (m <= 0.0f or NaN).
            const uint8_t r = canvas_rgb24[off + 0];
            const uint8_t g = canvas_rgb24[off + 1];
            const uint8_t b = canvas_rgb24[off + 2];
            out_rgb24[off + 0] = r;
            out_rgb24[off + 1] = g;
            out_rgb24[off + 2] = b;
            const int32_t dr = std::abs(static_cast<int32_t>(out_rgb24[off + 0]) - static_cast<int32_t>(r));
            const int32_t dg = std::abs(static_cast<int32_t>(out_rgb24[off + 1]) - static_cast<int32_t>(g));
            const int32_t db = std::abs(static_cast<int32_t>(out_rgb24[off + 2]) - static_cast<int32_t>(b));
            protected_abs_sum += dr + dg + db;
            protected_max_diff = std::max({protected_max_diff, dr, dg, db});
            ++protected_px;
        } else if (m >= 1.0f) {
            out_rgb24[off + 0] = decoded_rgb24[off + 0];
            out_rgb24[off + 1] = decoded_rgb24[off + 1];
            out_rgb24[off + 2] = decoded_rgb24[off + 2];
            ++active_px;
        } else {
            const float inv_m = 1.0f - m;
            for (size_t c = 0; c < 3u; ++c) {
                const float dec = static_cast<float>(decoded_rgb24[off + c]);
                const float can = static_cast<float>(canvas_rgb24[off + c]);
                const long q = std::clamp(std::lround(m * dec + inv_m * can), 0L, 255L);
                out_rgb24[off + c] = static_cast<uint8_t>(q);
            }
            ++feather_px;
        }
    }

    if (out_metrics) {
        out_metrics->total_pixels = total_px;
        out_metrics->protected_pixels = protected_px;
        out_metrics->active_pixels = active_px;
        out_metrics->feather_pixels = feather_px;
        out_metrics->protected_mae = (protected_px > 0)
            ? (static_cast<double>(protected_abs_sum) / static_cast<double>(protected_px * 3))
            : 0.0;
        out_metrics->protected_max_abs_diff = protected_max_diff;
    }
    return true;
}

bool composite_masked_rgb24_exact(
    const uint8_t* decoded_rgb24,
    const uint8_t* canvas_rgb24,
    const float* mask_px_hw,
    int32_t height,
    int32_t width,
    std::vector<uint8_t>& out_rgb24,
    r9700::models::h3::H3MaskCompositeMetrics* out_metrics)
{
    if (height <= 0 || width <= 0) return false;
    out_rgb24.resize(static_cast<size_t>(height) * static_cast<size_t>(width) * 3u);
    return composite_masked_rgb24_exact(
        decoded_rgb24, canvas_rgb24, mask_px_hw, height, width, out_rgb24.data(), out_metrics);
}

H3ImageVAE::~H3ImageVAE() { release_gpu(nullptr); }

void H3ImageVAE::release_encoder_gpu(VmmPool* pool) {
#ifndef R9700_H3_IMAGE_VAE_CPU_ONLY
    if (!gpu_staged_) {
        blas_ctx_.release();
        if (pinned_staging_) {
            (void)hipHostFree(pinned_staging_);
            pinned_staging_ = nullptr;
            pinned_staging_bytes_ = 0;
        }
        if (pool) pool->release_stage();
    }
#else
    (void)pool;
#endif
    enc_gpu_staged_ = false;
    staged_enc_tile_h_ = 0;
    staged_enc_tile_w_ = 0;
    d_enc_conv_in_ = {};
    d_enc_levels_.clear();
    d_enc_norm_out_ = {};
    d_enc_conv_out_ = {};
    d_enc_quant_conv_ = {};
    d_enc_h_ = d_enc_r_ = d_enc_tmp_ = nullptr;
    d_enc_col_bf16_ = nullptr;
    d_enc_feat_elems_ = 0;
    d_enc_col_elems_ = 0;
}

void H3ImageVAE::release_gpu(VmmPool* pool) {
#ifndef R9700_H3_IMAGE_VAE_CPU_ONLY
    blas_ctx_.release();
    if (pinned_staging_) {
        (void)hipHostFree(pinned_staging_);
        pinned_staging_ = nullptr;
        pinned_staging_bytes_ = 0;
    }
    if (pool) {
        if (staged_uses_aperture_) {
            pool->release_aperture(staged_aperture_);
        } else if (staged_owns_pool_stage_) {
            pool->release_stage();
        }
    }
#else
    (void)pool;
#endif
    gpu_staged_ = false;
    staged_owns_pool_stage_ = true;
    staged_uses_aperture_ = false;
    staged_aperture_ = VmmAperture::Transient;
    staged_tile_batch_ = 1;
    staged_pool_base_ = nullptr;
    staged_max_h_ = staged_max_w_ = staged_max_s_ = 0;
    d_blocks_.clear();
    d_latents_mean_ = d_latents_std_ = d_post_quant_w_ = d_post_quant_b_ = nullptr;
    d_register_tokens_ = d_x_embed_w_ = d_x_embed_b_ = nullptr;
    d_norm_out_w_ = d_norm_out_b_ = d_proj_out_w_ = d_proj_out_b_ = nullptr;
    d_z_in_ = d_rope_cos_ = d_rope_sin_ = d_tile_raw_ = nullptr;
    d_blend_tmp_a_ = d_blend_tmp_b_ = d_left_tail_ = d_strip_ = d_new_strip_ = d_canvas_ = d_out_chw_01_ = nullptr;
    d_patch_in_ = d_patch_emb_ = d_x_seq_ = d_norm_buf_ = d_qkv_buf_ = nullptr;
    d_attn_out_ = d_ff1_buf_ = d_ff_mid_buf_ = d_proj_buf_ = d_unpatch_tok_ = nullptr;
    d_out_rgb24_ = nullptr;
    enc_gpu_staged_ = false;
    staged_enc_tile_h_ = staged_enc_tile_w_ = 0;
    d_enc_conv_in_ = {};
    d_enc_levels_.clear();
    d_enc_norm_out_ = {};
    d_enc_conv_out_ = {};
    d_enc_quant_conv_ = {};
    d_enc_h_ = d_enc_r_ = d_enc_tmp_ = nullptr;
    d_enc_col_bf16_ = nullptr;
    d_enc_feat_elems_ = d_enc_col_elems_ = 0;
}

H3ImageVaeVramBudget H3ImageVAE::estimate_encoder_vram_budget(
    int32_t max_tile_h,
    int32_t max_tile_w) const
{
    H3ImageVaeVramBudget b{};
    if (enc_levels_.empty()) return b;
    const int32_t ratio = 1 << std::max(0, cfg_.encoder_num_downsamples);
    const int32_t th = std::max(ratio, max_tile_h);
    const int32_t tw = std::max(ratio, max_tile_w);

    size_t w_bytes = 0;
    auto add_conv_w = [&](const ImageConvHostDesc& c) {
        const size_t k = static_cast<size_t>(std::max(1, c.in_channels)) *
                         static_cast<size_t>(std::max(1, c.k_h)) *
                         static_cast<size_t>(std::max(1, c.k_w));
        w_bytes += detail::align256_local(static_cast<size_t>(std::max(1, c.out_channels)) * k * 2ULL);
        if (c.bias) w_bytes += detail::align256_local(static_cast<size_t>(std::max(1, c.out_channels)) * 4ULL);
    };
    auto add_norm_w = [&](const ImageNormHostDesc& n) {
        w_bytes += detail::align256_local(static_cast<size_t>(std::max(1, n.dim)) * 4ULL) * 2ULL;
    };

    size_t max_feat = static_cast<size_t>(std::max(1, cfg_.encoder_in_channels)) * th * tw;
    size_t max_col = 0;
    auto account_conv_act = [&](const ImageConvHostDesc& c, int32_t cur_h, int32_t cur_w) {
        const int32_t kh = std::max(1, c.k_h), kw = std::max(1, c.k_w);
        const int32_t sh = std::max(1, c.stride_h), sw = std::max(1, c.stride_w);
        const int32_t pt = (sh == 2) ? 0 : (kh / 2), pb = (sh == 2) ? 1 : (kh / 2);
        const int32_t pl = (sw == 2) ? 0 : (kw / 2), pr = (sw == 2) ? 1 : (kw / 2);
        const int32_t oh = std::max(1, (cur_h + pt + pb - kh) / sh + 1);
        const int32_t ow = std::max(1, (cur_w + pl + pr - kw) / sw + 1);
        const size_t k = static_cast<size_t>(std::max(1, c.in_channels)) * kh * kw;
        const size_t m = static_cast<size_t>(oh) * ow;
        max_col = std::max(max_col, k * m);
        max_feat = std::max(max_feat, static_cast<size_t>(std::max(1, c.out_channels)) * m);
    };

    int32_t ch = th, cw = tw;
    add_conv_w(enc_conv_in_);
    account_conv_act(enc_conv_in_, ch, cw);
    for (const auto& lv : enc_levels_) {
        for (const auto& rb : lv.blocks) {
            add_norm_w(rb.norm1);
            add_conv_w(rb.conv1);
            account_conv_act(rb.conv1, ch, cw);
            add_norm_w(rb.norm2);
            add_conv_w(rb.conv2);
            account_conv_act(rb.conv2, ch, cw);
            if (rb.has_nin_shortcut) {
                add_conv_w(rb.nin_shortcut);
                account_conv_act(rb.nin_shortcut, ch, cw);
            }
        }
        if (lv.has_downsample) {
            add_conv_w(lv.downsample_conv);
            account_conv_act(lv.downsample_conv, ch, cw);
            ch = std::max(1, ch / 2);
            cw = std::max(1, cw / 2);
        }
    }
    add_norm_w(enc_norm_out_);
    add_conv_w(enc_conv_out_);
    account_conv_act(enc_conv_out_, ch, cw);
    add_conv_w(quant_conv_);
    account_conv_act(quant_conv_, ch, cw);

    b.decoder_weights_bytes = w_bytes;
    b.activation_bytes = detail::align256_local(max_feat * 4ULL) * 3ULL + detail::align256_local(max_col * 2ULL);
    b.tile_canvas_bytes = 0;
    b.blas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;
    b.total_requested_bytes = b.decoder_weights_bytes + b.activation_bytes + b.blas_workspace_bytes
        + (4ULL * 1024ULL * 1024ULL);
    constexpr size_t kGran = 2ULL * 1024ULL * 1024ULL;
    b.vmm_aligned_bytes = (b.total_requested_bytes + kGran - 1) & ~(kGran - 1);
    return b;
}

bool H3ImageVAE::encode_single_tile_moments_cpu_mt(
    const float* norm_img_chw,
    int32_t tile_h,
    int32_t tile_w,
    std::vector<float>& out_moments_chw,
    int32_t num_threads,
    std::string* err) const
{
    if (enc_levels_.empty() || tile_h <= 0 || tile_w <= 0) {
        if (err) *err = "Encoder not initialized.";
        return false;
    }
    int32_t cc = cfg_.encoder_in_channels;
    int32_t ch = tile_h;
    int32_t cw = tile_w;
    std::vector<float> h = detail::causal_conv_t1_chw_mt(
        std::vector<float>(norm_img_chw, norm_img_chw + static_cast<size_t>(cc) * ch * cw),
        ch, cw, enc_conv_in_, num_threads);
    cc = enc_conv_in_.out_channels;
    for (const auto& lv : enc_levels_) {
        for (const auto& rb : lv.blocks) {
            auto r = detail::causal_conv_t1_chw_mt(
                detail::groupnorm_silu_chw_mt(h, cc, ch, cw, rb.norm1, cfg_.norm_eps, num_threads),
                ch, cw, rb.conv1, num_threads);
            r = detail::causal_conv_t1_chw_mt(
                detail::groupnorm_silu_chw_mt(r, rb.conv1.out_channels, ch, cw, rb.norm2, cfg_.norm_eps, num_threads),
                ch, cw, rb.conv2, num_threads);
            const auto sc = rb.has_nin_shortcut
                ? detail::causal_conv_t1_chw_mt(h, ch, cw, rb.nin_shortcut, num_threads)
                : h;
            h.resize(r.size());
            for (size_t i = 0; i < r.size(); ++i) h[i] = sc[i] + r[i];
            cc = rb.conv2.out_channels;
        }
        if (lv.has_downsample) {
            h = detail::causal_conv_t1_chw_mt(h, ch, cw, lv.downsample_conv, num_threads);
            cc = lv.downsample_conv.out_channels;
            ch /= 2;
            cw /= 2;
        }
    }
    h = detail::causal_conv_t1_chw_mt(
        detail::groupnorm_silu_chw_mt(h, cc, ch, cw, enc_norm_out_, cfg_.norm_eps, num_threads),
        ch, cw, enc_conv_out_, num_threads);
    out_moments_chw = detail::causal_conv_t1_chw_mt(h, ch, cw, quant_conv_, num_threads);
    return true;
}

bool H3ImageVAE::encode_chw_cpu_mt(
    const float* image_chw,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latents_nchw,
    bool input_in_zero_one,
    bool sample_posterior,
    const float* custom_noise_nchw,
    bool enable_tiling,
    std::string* err) const
{
    const int32_t ratio = 1 << cfg_.encoder_num_downsamples;
    if (!image_chw || height <= 0 || width <= 0 || height % ratio != 0 || width % ratio != 0) {
        if (err) *err = "Invalid image shape for H3ImageVAE encode.";
        return false;
    }
    const int32_t Cin = cfg_.encoder_in_channels;
    const int32_t E = cfg_.embed_dim;
    const int32_t lh = height / ratio;
    const int32_t lw = width / ratio;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);

    std::vector<float> norm_in(static_cast<size_t>(Cin) * hw);
    for (int32_t c = 0; c < Cin; ++c) {
        const float mean_c = (c < 3) ? kImagenetMean[static_cast<size_t>(c)] : 0.5f;
        const float std_c = (c < 3) ? kImagenetStd[static_cast<size_t>(c)] : 0.5f;
        const float inv_std = 1.0f / std_c;
        const float* src_c = image_chw + static_cast<size_t>(c) * hw;
        float* dst_c = norm_in.data() + static_cast<size_t>(c) * hw;
        for (size_t p = 0; p < hw; ++p) {
            const float u01 = input_in_zero_one ? src_c[p] : (src_c[p] * 0.5f + 0.5f);
            dst_c[p] = (u01 - mean_c) * inv_std;
        }
    }

    // Respect Discipline B: leave at least 2 CPU cores free (max 12 worker threads on 16-thread host).
    const int32_t hw_conc = static_cast<int32_t>(std::thread::hardware_concurrency());
    const int32_t max_threads = std::clamp(hw_conc > 2 ? (hw_conc - 2) : 1, 1, 12);

    std::vector<float> moments;
    if (!enable_tiling || !cfg_.tiling || (height <= cfg_.tile_size && width <= cfg_.tile_size)) {
        if (!encode_single_tile_moments_cpu_mt(norm_in.data(), height, width, moments, max_threads, err)) {
            return false;
        }
    } else {
        const auto yp = split_spatial_tiles_1d(height, cfg_.tile_size, cfg_.tile_overlap_min, ratio);
        const auto xp = split_spatial_tiles_1d(width, cfg_.tile_size, cfg_.tile_overlap_min, ratio);
        TileAxisPlan lyp = yp, lxp = xp;
        for (auto* pl : {&lyp, &lxp}) {
            for (auto& v : pl->start_idx) v /= ratio;
            for (auto& v : pl->tile_len) v /= ratio;
            for (auto& v : pl->overlaps) v /= ratio;
        }
        const size_t ny = yp.tile_len.size();
        const size_t nx = xp.tile_len.size();
        const size_t n_tiles = ny * nx;
        std::vector<std::vector<std::vector<float>>> grid(ny, std::vector<std::vector<float>>(nx));

        const int32_t tile_workers = std::min<int32_t>(max_threads, static_cast<int32_t>(n_tiles));
        const int32_t inner_threads = std::max<int32_t>(1, max_threads / std::max<int32_t>(1, tile_workers));
        std::atomic<size_t> next_idx{0};
        std::atomic<bool> failed{false};
        std::string first_err;

        auto run_tiles = [&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tiles) break;
                const size_t iy = idx / nx;
                const size_t ix = idx % nx;
                const int32_t y0 = yp.start_idx[iy], x0 = xp.start_idx[ix];
                const int32_t th = yp.tile_len[iy], tw = xp.tile_len[ix];
                std::vector<float> sub(static_cast<size_t>(Cin) * th * tw);
                for (int32_t c = 0; c < Cin; ++c) {
                    for (int32_t y = 0; y < th; ++y) {
                        const float* src_row = norm_in.data() + (static_cast<size_t>(c) * height + (y0 + y)) * width + x0;
                        float* dst_row = sub.data() + (static_cast<size_t>(c) * th + y) * tw;
                        std::memcpy(dst_row, src_row, static_cast<size_t>(tw) * sizeof(float));
                    }
                }
                std::string local_err;
                if (!encode_single_tile_moments_cpu_mt(sub.data(), th, tw, grid[iy][ix], inner_threads, &local_err)) {
                    bool expected = false;
                    if (failed.compare_exchange_strong(expected, true)) {
                        first_err = local_err;
                    }
                    break;
                }
            }
        };

        if (tile_workers <= 1) {
            run_tiles();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(tile_workers));
            for (int32_t t = 0; t < tile_workers; ++t) threads.emplace_back(run_tiles);
            for (auto& th : threads) th.join();
        }
        if (failed.load()) {
            if (err) *err = first_err.empty() ? "Tiled CPU encode failed." : first_err;
            return false;
        }
        moments = stitch_decoded_tiles_2d_cpu(grid, 2 * E, lh, lw, lyp, lxp);
    }

    const size_t lhw = static_cast<size_t>(lh) * lw;
    out_latents_nchw.resize(static_cast<size_t>(E) * lhw);
    std::mt19937_64 rng(kImageEncodeSeed);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (int32_t c = 0; c < E; ++c) {
        const float mean_c = cfg_.latents_mean[static_cast<size_t>(c)];
        const float inv_std = 1.0f / cfg_.latents_std[static_cast<size_t>(c)];
        for (size_t i = 0; i < lhw; ++i) {
            const float mn = moments[static_cast<size_t>(c) * lhw + i];
            const float lv = std::clamp(moments[static_cast<size_t>(E + c) * lhw + i], -30.0f, 20.0f);
            const float z = mn + (sample_posterior
                ? std::exp(0.5f * lv) * (custom_noise_nchw ? custom_noise_nchw[static_cast<size_t>(c) * lhw + i] : ndist(rng))
                : 0.0f);
            out_latents_nchw[static_cast<size_t>(c) * lhw + i] = (z - mean_c) * inv_std;
        }
    }
    return true;
}

bool H3ImageVAE::encode_chw_auto(
    const float* image_chw,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latents_nchw,
    bool input_in_zero_one,
    VmmPool* pool,
    hipStream_t stream,
    bool sample_posterior,
    const float* custom_noise_nchw,
    bool enable_tiling,
    std::string* err)
{
    if (!image_chw || height <= 0 || width <= 0) {
        if (err) *err = "Invalid image input to encode_chw_auto.";
        return false;
    }
#ifndef R9700_H3_IMAGE_VAE_CPU_ONLY
    if (enc_gpu_staged_) {
        return encode_gpu(
            image_chw, height, width, out_latents_nchw,
            input_in_zero_one, sample_posterior, custom_noise_nchw, enable_tiling, stream, err);
    }
    if (pool && !gpu_staged_) {
        const int32_t tile_cap_h = std::min(height, cfg_.tile_size);
        const int32_t tile_cap_w = std::min(width, cfg_.tile_size);
        std::string stage_err;
        if (stage_encoder_to_vmm(*pool, tile_cap_h, tile_cap_w, stream, &stage_err)) {
            const bool ok = encode_gpu(
                image_chw, height, width, out_latents_nchw,
                input_in_zero_one, sample_posterior, custom_noise_nchw, enable_tiling, stream, err);
            release_encoder_gpu(pool);
            return ok;
        }
    }
#else
    (void)pool;
    (void)stream;
#endif
    return encode_chw_cpu_mt(
        image_chw, height, width, out_latents_nchw,
        input_in_zero_one, sample_posterior, custom_noise_nchw, enable_tiling, err);
}

bool H3ImageVAE::encode_rgb24_auto(
    const uint8_t* rgb24_hwc,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latents_nchw,
    VmmPool* pool,
    hipStream_t stream,
    bool sample_posterior,
    const float* custom_noise_nchw,
    bool enable_tiling,
    std::string* err)
{
    if (!rgb24_hwc || height <= 0 || width <= 0) {
        if (err) *err = "Invalid RGB24 input to encode_rgb24_auto.";
        return false;
    }
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    std::vector<float> chw_01(3u * hw);
    constexpr float kInv255 = 1.0f / 255.0f;
    float* dst_r = chw_01.data();
    float* dst_g = chw_01.data() + hw;
    float* dst_b = chw_01.data() + 2u * hw;
    for (size_t i = 0; i < hw; ++i) {
        dst_r[i] = static_cast<float>(rgb24_hwc[i * 3u + 0u]) * kInv255;
        dst_g[i] = static_cast<float>(rgb24_hwc[i * 3u + 1u]) * kInv255;
        dst_b[i] = static_cast<float>(rgb24_hwc[i * 3u + 2u]) * kInv255;
    }
    return encode_chw_auto(
        chw_01.data(), height, width, out_latents_nchw,
        /*input_in_zero_one=*/true, pool, stream, sample_posterior, custom_noise_nchw, enable_tiling, err);
}

#ifdef R9700_H3_IMAGE_VAE_CPU_ONLY

bool H3ImageVAE::stage_to_vmm(VmmPool&, int32_t, int32_t, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU staging disabled.";
    return false;
}
bool H3ImageVAE::stage_to_vmm_aperture(VmmPool&, VmmAperture, int32_t, int32_t, int32_t, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU staging disabled.";
    return false;
}
bool H3ImageVAE::stage_to_external_memory(void*, size_t, int32_t, int32_t, int32_t, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU staging disabled.";
    return false;
}
bool H3ImageVAE::decode_single_tile_gpu(int32_t, int32_t, int32_t, int32_t, const float*, int32_t, int32_t, float*, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU decode disabled.";
    return false;
}
bool H3ImageVAE::decode_gpu(const float*, bool, int32_t, int32_t, std::vector<uint8_t>*, std::vector<float>*, bool, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU decode disabled.";
    return false;
}
bool H3ImageVAE::stage_encoder_to_vmm(VmmPool&, int32_t, int32_t, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU encoder staging disabled.";
    return false;
}
bool H3ImageVAE::encode_single_tile_moments_gpu(const float*, int32_t, int32_t, std::vector<float>&, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU encode disabled.";
    return false;
}
bool H3ImageVAE::encode_gpu(const float*, int32_t, int32_t, std::vector<float>&, bool, bool, const float*, bool, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU encode disabled.";
    return false;
}

#else

namespace detail {
std::vector<float> unpack_tensor_f32(const void* data, DType dt, size_t count);

static bool ensure_pinned_staging(void*& pinned_staging, size_t& pinned_staging_bytes, std::string* err) {
    if (pinned_staging != nullptr && pinned_staging_bytes >= kPinnedStagingBytes) {
        return true;
    }
    if (pinned_staging != nullptr) {
        (void)hipHostFree(pinned_staging);
        pinned_staging = nullptr;
        pinned_staging_bytes = 0;
    }
    if (hipHostMalloc(&pinned_staging, kPinnedStagingBytes, hipHostMallocDefault) != hipSuccess || !pinned_staging) {
        pinned_staging = nullptr;
        pinned_staging_bytes = 0;
        if (err) *err = "hipHostMalloc failed for 32 MiB pinned staging.";
        return false;
    }
    pinned_staging_bytes = kPinnedStagingBytes;
    return true;
}

static bool copy_h2d_pinned(
    void* dst_dev,
    const void* src_host,
    size_t nbytes,
    void* pinned_staging,
    size_t pinned_staging_bytes,
    hipStream_t stream,
    std::string* err)
{
    if (nbytes == 0) return true;
    if (!dst_dev || !src_host || !pinned_staging || pinned_staging_bytes == 0) {
        if (err) *err = "copy_h2d_pinned: invalid pointer or uninitialized pinned staging buffer.";
        return false;
    }
    for (size_t off = 0; off < nbytes;) {
        const size_t chunk = std::min(nbytes - off, pinned_staging_bytes);
        std::memcpy(pinned_staging, static_cast<const uint8_t*>(src_host) + off, chunk);
        if (hipMemcpyAsync(static_cast<uint8_t*>(dst_dev) + off, pinned_staging, chunk,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            if (err) *err = "hipMemcpyAsync H2D failed via pinned staging.";
            return false;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed after pinned H2D copy.";
            return false;
        }
        off += chunk;
    }
    return true;
}

static bool copy_d2h_pinned(
    void* dst_host,
    const void* src_dev,
    size_t nbytes,
    void* pinned_staging,
    size_t pinned_staging_bytes,
    hipStream_t stream,
    std::string* err)
{
    if (nbytes == 0) return true;
    if (!dst_host || !src_dev || !pinned_staging || pinned_staging_bytes == 0) {
        if (err) *err = "copy_d2h_pinned: invalid pointer or uninitialized pinned staging buffer.";
        return false;
    }
    for (size_t off = 0; off < nbytes;) {
        const size_t chunk = std::min(nbytes - off, pinned_staging_bytes);
        if (hipMemcpyAsync(pinned_staging, static_cast<const uint8_t*>(src_dev) + off, chunk,
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            if (err) *err = "hipMemcpyAsync D2H failed via pinned staging.";
            return false;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed after pinned D2H copy.";
            return false;
        }
        std::memcpy(static_cast<uint8_t*>(dst_host) + off, pinned_staging, chunk);
        off += chunk;
    }
    return true;
}
} // namespace detail

bool H3ImageVAE::stage_to_external_memory(
    void* base_ptr,
    size_t capacity_bytes,
    int32_t max_pixel_h,
    int32_t max_pixel_w,
    int32_t max_tile_batch,
    hipStream_t stream,
    std::string* err)
{
    if (cfg_.decoder_layers <= 0 || cfg_.patch_size <= 0 || max_pixel_h <= 0 || max_pixel_w <= 0 ||
        (max_pixel_h % cfg_.patch_size) != 0 || (max_pixel_w % cfg_.patch_size) != 0) {
        if (err) *err = "H3ImageVAE not loaded or invalid max_pixel dimensions before staging.";
        return false;
    }
    if (!base_ptr || capacity_bytes == 0) {
        if (err) *err = "H3ImageVAE::stage_to_external_memory requires non-null base_ptr and capacity.";
        return false;
    }
    const int32_t eff_tile_batch = std::max<int32_t>(1, max_tile_batch);
    const auto budget = estimate_vram_budget(max_pixel_h, max_pixel_w, eff_tile_batch);
    if (capacity_bytes < budget.total_requested_bytes) {
        if (err) *err = "H3ImageVAE external VRAM capacity is smaller than required budget.";
        return false;
    }
    release_gpu(nullptr);
    staged_owns_pool_stage_ = false;
    staged_uses_aperture_ = false;

    if (!detail::ensure_pinned_staging(pinned_staging_, pinned_staging_bytes_, err)) {
        release_gpu(nullptr);
        return false;
    }

    uint8_t* const ext_base = static_cast<uint8_t*>(base_ptr);
    size_t ext_offset = 0;
    auto bump_alloc = [&](size_t nbytes, size_t align = 256) -> void* {
        const size_t aligned = (ext_offset + align - 1ULL) & ~(align - 1ULL);
        if (aligned + nbytes > capacity_bytes) return nullptr;
        ext_offset = aligned + nbytes;
        return ext_base + aligned;
    };

    auto fail_stage = [&](const std::string& msg) -> bool {
        release_gpu(nullptr);
        if (err) *err = msg;
        return false;
    };

    // Sub-allocate BLAS workspace up front and reuse it as bounded conversion scratch during weight staging.
    void* blas_ws = bump_alloc(budget.blas_workspace_bytes, 256);
    if (!blas_ws || budget.blas_workspace_bytes == 0) {
        return fail_stage("Sub-allocation failed for H3ImageVAE BLAS workspace.");
    }

    auto upload_raw = [&](const void* src, void* dst, size_t nbytes) -> bool {
        return detail::copy_h2d_pinned(dst, src, nbytes, pinned_staging_, pinned_staging_bytes_, stream, err);
    };

    bool stage_ok = true;
    auto stage_f32 = [&](const std::vector<float>& v, const char* name) -> float* {
        if (!stage_ok || v.empty()) {
            if (v.empty()) stage_ok = false;
            return nullptr;
        }
        float* p = static_cast<float*>(bump_alloc(v.size() * sizeof(float), 256));
        if (!p || !upload_raw(v.data(), p, v.size() * sizeof(float))) {
            if (stage_ok && err) *err = std::string("Failed staging F32 tensor: ") + name;
            stage_ok = false;
            return nullptr;
        }
        return p;
    };

    auto stage_bf16 = [&](const void* src, DType dt, size_t count, bool optional_tensor, const char* name) -> __hip_bfloat16* {
        if (!stage_ok) return nullptr;
        if (!src || count == 0) {
            if (!optional_tensor) {
                if (err) *err = std::string("Missing required weight tensor: ") + name;
                stage_ok = false;
            }
            return nullptr;
        }
        auto* dst = static_cast<__hip_bfloat16*>(bump_alloc(count * sizeof(__hip_bfloat16), 256));
        if (!dst) {
            if (err) *err = std::string("VmmPool::sub_alloc exhausted staging tensor: ") + name;
            stage_ok = false;
            return nullptr;
        }
        if (dt == DType::BF16) {
            if (!upload_raw(src, dst, count * sizeof(__hip_bfloat16))) {
                if (err) *err = std::string("H2D failed for BF16 tensor: ") + name;
                stage_ok = false;
                return nullptr;
            }
        } else if (dt == DType::F16) {
            const size_t max_elems = budget.blas_workspace_bytes / sizeof(__half);
            for (size_t off = 0; off < count; off += max_elems) {
                const size_t cur = std::min(count - off, max_elems);
                if (!upload_raw(static_cast<const uint16_t*>(src) + off, blas_ws, cur * sizeof(__half))) {
                    if (err) *err = std::string("H2D failed for F16 tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
                kernels::launch_convert_f16_to_bf16(
                    static_cast<const __half*>(blas_ws), dst + off, static_cast<int64_t>(cur), stream);
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    if (err) *err = std::string("F16->BF16 kernel failed for tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
            }
        } else {
            auto f32 = detail::unpack_tensor_f32(src, dt, count);
            const size_t max_elems = budget.blas_workspace_bytes / sizeof(float);
            for (size_t off = 0; off < count; off += max_elems) {
                const size_t cur = std::min(count - off, max_elems);
                if (!upload_raw(f32.data() + off, blas_ws, cur * sizeof(float))) {
                    if (err) *err = std::string("H2D failed for unpacked F32 tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
                kernels::launch_convert_f32_to_bf16(
                    static_cast<const float*>(blas_ws), dst + off, static_cast<int64_t>(cur), stream);
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    if (err) *err = std::string("F32->BF16 kernel failed for tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
            }
        }
        return dst;
    };

    d_latents_mean_ = stage_f32(cfg_.latents_mean, "latents_mean");
    d_latents_std_ = stage_f32(cfg_.latents_std, "latents_std");
    d_post_quant_w_ = stage_f32(
        detail::unpack_tensor_f32(post_quant_conv_.weight, post_quant_conv_.weight_dtype,
                                  static_cast<size_t>(cfg_.z_channels) * cfg_.embed_dim),
        "post_quant_conv.weight");
    d_post_quant_b_ = stage_f32(
        post_quant_conv_.bias
            ? detail::unpack_tensor_f32(post_quant_conv_.bias, post_quant_conv_.bias_dtype, cfg_.z_channels)
            : std::vector<float>(cfg_.z_channels, 0.0f),
        "post_quant_conv.bias");

    const size_t D = cfg_.decoder_dim, F = cfg_.decoder_ffn_inner, PO = dec_proj_out_.out_features;
    d_register_tokens_ = stage_bf16(
        dec_register_tokens_, dec_register_dtype_,
        static_cast<size_t>(cfg_.num_register_tokens) * D,
        cfg_.num_register_tokens == 0, "decoder.register_tokens");
    d_x_embed_w_ = stage_bf16(
        dec_x_embedder_.weight, dec_x_embedder_.weight_dtype,
        D * dec_x_embedder_.in_features, false, "decoder.x_embedder.weight");
    d_x_embed_b_ = stage_bf16(
        dec_x_embedder_.bias, dec_x_embedder_.bias_dtype, D, true, "decoder.x_embedder.bias");

    d_blocks_.resize(cfg_.decoder_layers);
    for (int32_t i = 0; i < cfg_.decoder_layers && stage_ok; ++i) {
        const auto& src = dec_blocks_[i];
        auto& dst = d_blocks_[i];
        dst.norm1_w = stage_bf16(src.norm1.weight, src.norm1.weight_dtype, D, false, "block.norm1.weight");
        dst.qkv_w = stage_bf16(src.attn_to_qkv.weight, src.attn_to_qkv.weight_dtype, 3 * D * D, false, "block.qkv.weight");
        dst.qkv_b = stage_bf16(src.attn_to_qkv.bias, src.attn_to_qkv.bias_dtype, 3 * D, true, "block.qkv.bias");
        dst.out_w = stage_bf16(src.attn_to_out.weight, src.attn_to_out.weight_dtype, D * D, false, "block.out.weight");
        dst.out_b = stage_bf16(src.attn_to_out.bias, src.attn_to_out.bias_dtype, D, true, "block.out.bias");
        dst.scale1 = stage_bf16(src.scale1, src.scale1_dtype, D, true, "block.scale1");
        dst.norm2_w = stage_bf16(src.norm2.weight, src.norm2.weight_dtype, D, false, "block.norm2.weight");
        dst.ff_w1_w = stage_bf16(src.ff_w1.weight, src.ff_w1.weight_dtype, 2 * F * D, false, "block.ff_w1.weight");
        dst.ff_w1_b = stage_bf16(src.ff_w1.bias, src.ff_w1.bias_dtype, 2 * F, true, "block.ff_w1.bias");
        dst.ff_w2_w = stage_bf16(src.ff_w2.weight, src.ff_w2.weight_dtype, D * F, false, "block.ff_w2.weight");
        dst.ff_w2_b = stage_bf16(src.ff_w2.bias, src.ff_w2.bias_dtype, D, true, "block.ff_w2.bias");
        dst.scale2 = stage_bf16(src.scale2, src.scale2_dtype, D, true, "block.scale2");
    }
    d_norm_out_w_ = stage_bf16(dec_norm_out_.weight, dec_norm_out_.weight_dtype, D, false, "decoder.norm_out.weight");
    d_norm_out_b_ = stage_bf16(dec_norm_out_.bias, dec_norm_out_.bias_dtype, D, true, "decoder.norm_out.bias");
    d_proj_out_w_ = stage_bf16(dec_proj_out_.weight, dec_proj_out_.weight_dtype, PO * D, false, "decoder.proj_out.weight");
    d_proj_out_b_ = stage_bf16(dec_proj_out_.bias, dec_proj_out_.bias_dtype, PO, true, "decoder.proj_out.bias");
    if (!stage_ok) {
        std::string saved = err ? *err : std::string();
        release_gpu(nullptr);
        if (err) *err = saved.empty() ? "Failed staging H3ImageVAE weights." : saved;
        return false;
    }

    // Bound ViT activation sequence length strictly to tile size (<= 1029 tokens at 512px/16 + 5 suffix)
    // scaled by eff_tile_batch for B_tile row-batched decoding.
    const size_t P = static_cast<size_t>(std::max<int32_t>(1, cfg_.patch_size));
    const size_t max_lh = static_cast<size_t>(max_pixel_h) / P;
    const size_t max_lw = static_cast<size_t>(max_pixel_w) / P;
    const size_t tile_px_cap = static_cast<size_t>(
        std::clamp<int32_t>(std::max<int32_t>(cfg_.tile_size, 512), static_cast<int32_t>(P), 512));
    const size_t tlh = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(max_pixel_h), tile_px_cap) / P);
    const size_t tlw = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(max_pixel_w), tile_px_cap) / P);
    const size_t S = tlh * tlw + static_cast<size_t>(cfg_.num_register_tokens) + 1ULL;
    const size_t M = static_cast<size_t>(eff_tile_batch) * S;

    auto sub_checked = [&](size_t nbytes, const char* label) -> void* {
        if (!stage_ok) return nullptr;
        void* ptr = bump_alloc(std::max<size_t>(nbytes, 16), 256);
        if (!ptr) {
            if (err) *err = std::string("Sub-allocator returned nullptr for ") + label;
            stage_ok = false;
        }
        return ptr;
    };

    d_z_in_ = static_cast<float*>(sub_checked(max_lh * max_lw * cfg_.embed_dim * sizeof(float), "d_z_in_"));
    d_patch_in_ = static_cast<__hip_bfloat16*>(sub_checked(M * cfg_.z_channels * sizeof(__hip_bfloat16), "d_patch_in_"));
    d_patch_emb_ = static_cast<__hip_bfloat16*>(sub_checked(M * D * sizeof(__hip_bfloat16), "d_patch_emb_"));
    d_x_seq_ = static_cast<__hip_bfloat16*>(sub_checked(M * D * sizeof(__hip_bfloat16), "d_x_seq_"));
    d_norm_buf_ = static_cast<__hip_bfloat16*>(sub_checked(M * D * sizeof(__hip_bfloat16), "d_norm_buf_"));
    d_qkv_buf_ = static_cast<__hip_bfloat16*>(sub_checked(M * 3 * D * sizeof(__hip_bfloat16), "d_qkv_buf_"));
    d_attn_out_ = static_cast<__hip_bfloat16*>(sub_checked(M * D * sizeof(__hip_bfloat16), "d_attn_out_"));
    d_ff1_buf_ = static_cast<__hip_bfloat16*>(sub_checked(M * 2 * F * sizeof(__hip_bfloat16), "d_ff1_buf_"));
    d_ff_mid_buf_ = static_cast<__hip_bfloat16*>(sub_checked(M * F * sizeof(__hip_bfloat16), "d_ff_mid_buf_"));
    d_proj_buf_ = static_cast<__hip_bfloat16*>(sub_checked(M * D * sizeof(__hip_bfloat16), "d_proj_buf_"));
    d_unpatch_tok_ = static_cast<__hip_bfloat16*>(sub_checked(M * PO * sizeof(__hip_bfloat16), "d_unpatch_tok_"));
    d_rope_cos_ = static_cast<float*>(sub_checked(S * (cfg_.rope_rot_dim / 2) * sizeof(float), "d_rope_cos_"));
    d_rope_sin_ = static_cast<float*>(sub_checked(S * (cfg_.rope_rot_dim / 2) * sizeof(float), "d_rope_sin_"));

    // Reconciled canvas buffers matching estimate_vram_budget:
    // 1x tile [3, tile_px_cap, tile_px_cap], 2x strip [3, tile_px_cap, max_w], 3x full [3, max_h, max_w], 1x RGB24.
    const size_t tile_chw = 3ULL * (tlh * P) * (tlw * P);
    const size_t strip_chw = 3ULL * (tlh * P) * static_cast<size_t>(max_pixel_w);
    const size_t full_chw = 3ULL * static_cast<size_t>(max_pixel_h) * static_cast<size_t>(max_pixel_w);
    d_tile_raw_ = static_cast<float*>(sub_checked(tile_chw * sizeof(float), "d_tile_raw_"));
    d_strip_ = static_cast<float*>(sub_checked(strip_chw * sizeof(float), "d_strip_"));
    d_new_strip_ = static_cast<float*>(sub_checked(strip_chw * sizeof(float), "d_new_strip_"));
    d_canvas_ = static_cast<float*>(sub_checked(full_chw * sizeof(float), "d_canvas_"));
    d_blend_tmp_a_ = static_cast<float*>(sub_checked(full_chw * sizeof(float), "d_blend_tmp_a_"));
    d_out_chw_01_ = static_cast<float*>(sub_checked(full_chw * sizeof(float), "d_out_chw_01_"));
    d_out_rgb24_ = static_cast<uint8_t*>(sub_checked(full_chw, "d_out_rgb24_"));

    if (!stage_ok) {
        std::string saved = err ? *err : std::string();
        release_gpu(nullptr);
        if (err) *err = saved.empty() ? "Sub-allocation failed during H3ImageVAE staging." : saved;
        return false;
    }

    if (!blas_ctx_.init(budget.blas_workspace_bytes, blas_ws, err)) {
        std::string saved = err ? *err : std::string();
        release_gpu(nullptr);
        if (err && !saved.empty()) *err = saved;
        return false;
    }
    staged_pool_base_ = base_ptr;
    staged_max_h_ = max_pixel_h;
    staged_max_w_ = max_pixel_w;
    staged_max_s_ = static_cast<int32_t>(S);
    staged_tile_batch_ = eff_tile_batch;
    staged_owns_pool_stage_ = false;
    staged_uses_aperture_ = false;
    gpu_staged_ = true;
    return true;
}

bool H3ImageVAE::stage_to_vmm_aperture(
    VmmPool& pool,
    VmmAperture aperture,
    int32_t max_pixel_h,
    int32_t max_pixel_w,
    int32_t max_tile_batch,
    hipStream_t stream,
    std::string* err)
{
    if (cfg_.decoder_layers <= 0 || cfg_.patch_size <= 0 || max_pixel_h <= 0 || max_pixel_w <= 0 ||
        (max_pixel_h % cfg_.patch_size) != 0 || (max_pixel_w % cfg_.patch_size) != 0) {
        if (err) *err = "H3ImageVAE not loaded or invalid max_pixel dimensions before stage_to_vmm_aperture.";
        return false;
    }
    release_gpu(&pool);
    const int32_t eff_tile_batch = std::max<int32_t>(1, max_tile_batch);
    const auto budget = estimate_vram_budget(max_pixel_h, max_pixel_w, eff_tile_batch);
    void* base = pool.allocate_aperture(aperture, budget.vmm_aligned_bytes, err);
    if (!base) return false;
    if (!stage_to_external_memory(base, pool.aperture_mapped_bytes(aperture), max_pixel_h, max_pixel_w, eff_tile_batch, stream, err)) {
        pool.release_aperture(aperture);
        return false;
    }
    staged_owns_pool_stage_ = true;
    staged_uses_aperture_ = true;
    staged_aperture_ = aperture;
    return true;
}

bool H3ImageVAE::stage_to_vmm(VmmPool& pool, int32_t max_pixel_h, int32_t max_pixel_w, hipStream_t stream, std::string* err) {
    if (cfg_.decoder_layers <= 0 || cfg_.patch_size <= 0 || max_pixel_h <= 0 || max_pixel_w <= 0 ||
        (max_pixel_h % cfg_.patch_size) != 0 || (max_pixel_w % cfg_.patch_size) != 0) {
        if (err) *err = "H3ImageVAE not loaded or invalid max_pixel dimensions before stage_to_vmm.";
        return false;
    }
    release_gpu(&pool);
    constexpr int32_t kDefaultTileBatch = 10;
    const auto budget = estimate_vram_budget(max_pixel_h, max_pixel_w, kDefaultTileBatch);
    void* base = pool.allocate_stage(budget.vmm_aligned_bytes, err);
    if (!base) return false;
    if (!stage_to_external_memory(base, pool.stage_mapped_bytes(), max_pixel_h, max_pixel_w, kDefaultTileBatch, stream, err)) {
        pool.release_stage();
        return false;
    }
    staged_owns_pool_stage_ = true;
    staged_uses_aperture_ = false;
    return true;
}

bool H3ImageVAE::decode_single_tile_gpu(
    int32_t y0_lh, int32_t x0_lw, int32_t tile_lh, int32_t tile_lw,
    const float* d_z_full, int32_t full_lh, int32_t full_lw,
    float* d_tile_raw_chw, hipStream_t stream, std::string* err) {
    const int32_t D = cfg_.decoder_dim, F = cfg_.decoder_ffn_inner, H = cfg_.decoder_heads;
    const int32_t np = tile_lh * tile_lw, n_suf = cfg_.num_register_tokens + 1, S = np + n_suf;
    if (S > staged_max_s_) {
        if (err) *err = "H3ImageVAE tile sequence length exceeds bounded S_max.";
        return false;
    }
    kernels::launch_extract_denorm_post_quant_2d_bf16(
        d_z_full, d_latents_mean_, d_latents_std_, d_post_quant_w_, d_post_quant_b_,
        d_patch_in_, 1, cfg_.embed_dim, cfg_.z_channels, full_lh, full_lw, y0_lh, x0_lw, tile_lh, tile_lw, stream);
    if (!blas_ctx_.linear_bf16(d_patch_in_, d_x_embed_w_, d_x_embed_b_, d_patch_emb_, np, D, dec_x_embedder_.in_features, stream, err)) return false;
    kernels::launch_append_register_and_zero_tokens_bf16(d_patch_emb_, d_register_tokens_, d_x_seq_, 1, np, cfg_.num_register_tokens, D, stream);
    kernels::launch_build_2d_rope_cos_sin(d_rope_cos_, d_rope_sin_, tile_lh, tile_lw, n_suf, cfg_.rope_rot_dim, cfg_.rope_theta, stream);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.decoder_head_dim));
    for (const auto& b : d_blocks_) {
        kernels::launch_rmsnorm_bf16(d_x_seq_, b.norm1_w, d_norm_buf_, S, D, cfg_.norm_eps, stream);
        if (!blas_ctx_.linear_bf16(d_norm_buf_, b.qkv_w, b.qkv_b, d_qkv_buf_, S, 3 * D, D, stream, err)) return false;
        kernels::launch_qk_unit_rmsnorm_2d_rope_bf16(d_qkv_buf_, d_rope_cos_, d_rope_sin_, 1, S, H, cfg_.decoder_head_dim, cfg_.rope_rot_dim, cfg_.norm_eps, stream);
        kernels::launch_image_vit_flash_attn_d64_wmma_bf16(d_qkv_buf_, d_attn_out_, 1, S, H, scale, stream);
        if (!blas_ctx_.linear_bf16(d_attn_out_, b.out_w, b.out_b, d_proj_buf_, S, D, D, stream, err)) return false;
        kernels::launch_scaled_residual_add_bf16(d_x_seq_, d_proj_buf_, b.scale1, S, D, stream);
        kernels::launch_rmsnorm_bf16(d_x_seq_, b.norm2_w, d_norm_buf_, S, D, cfg_.norm_eps, stream);
        if (!blas_ctx_.linear_bf16(d_norm_buf_, b.ff_w1_w, b.ff_w1_b, d_ff1_buf_, S, 2 * F, D, stream, err)) return false;
        kernels::launch_swiglu_bf16(d_ff1_buf_, d_ff_mid_buf_, S, F, stream);
        if (!blas_ctx_.linear_bf16(d_ff_mid_buf_, b.ff_w2_w, b.ff_w2_b, d_proj_buf_, S, D, F, stream, err)) return false;
        kernels::launch_scaled_residual_add_bf16(d_x_seq_, d_proj_buf_, b.scale2, S, D, stream);
    }
    kernels::launch_layernorm_bf16(d_x_seq_, d_norm_out_w_, d_norm_out_b_, d_norm_buf_, np, D, cfg_.norm_eps, stream);
    if (!blas_ctx_.linear_bf16(d_norm_buf_, d_proj_out_w_, d_proj_out_b_, d_unpatch_tok_, np, dec_proj_out_.out_features, D, stream, err)) return false;
    kernels::launch_unpatchify_2d_chw_f32(d_unpatch_tok_, d_tile_raw_chw, 1, np, tile_lh, tile_lw, cfg_.out_channels, cfg_.patch_size, stream);
    return true;
}

bool H3ImageVAE::decode_gpu(
    const float* host_or_dev_latents_nchw, bool latents_on_device, int32_t latent_h, int32_t latent_w,
    std::vector<uint8_t>* out_rgb24_hwc, std::vector<float>* out_float_chw_01,
    bool enable_tiling, hipStream_t stream, std::string* err) {
    const int32_t P = cfg_.patch_size, full_h = latent_h * P, full_w = latent_w * P;
    if (!gpu_staged_ || !host_or_dev_latents_nchw || latent_h <= 0 || latent_w <= 0 ||
        full_h > staged_max_h_ || full_w > staged_max_w_) {
        if (err) *err = "GPU workspace not staged or resolution exceeds staged bounds.";
        return false;
    }
    const float* d_z = latents_on_device ? host_or_dev_latents_nchw : d_z_in_;
    if (!latents_on_device) {
        if (!detail::ensure_pinned_staging(pinned_staging_, pinned_staging_bytes_, err)) return false;
        const size_t zb = static_cast<size_t>(cfg_.embed_dim) * latent_h * latent_w * sizeof(float);
        if (!detail::copy_h2d_pinned(d_z_in_, host_or_dev_latents_nchw, zb,
                                     pinned_staging_, pinned_staging_bytes_, stream, err)) {
            return false;
        }
    }
    const int32_t full_seq = latent_h * latent_w + cfg_.num_register_tokens + 1;
    const bool can_untiled = (full_seq <= staged_max_s_);
    if ((!enable_tiling && can_untiled) || (full_h <= cfg_.tile_size && full_w <= cfg_.tile_size && can_untiled)) {
        if (!decode_single_tile_gpu(0, 0, latent_h, latent_w, d_z, latent_h, latent_w, d_canvas_, stream, err)) return false;
    } else {
        const auto yp = split_spatial_tiles_1d(full_h, cfg_.tile_size, cfg_.tile_overlap_min, P);
        const auto xp = split_spatial_tiles_1d(full_w, cfg_.tile_size, cfg_.tile_overlap_min, P);
        const size_t ny = yp.start_idx.size();
        const size_t nx = xp.start_idx.size();
        struct TileJob { size_t iy; size_t ix; int32_t y0_l; int32_t x0_l; int32_t th; int32_t tw; };
        std::vector<TileJob> jobs;
        jobs.reserve(ny * nx);
        for (size_t iy = 0; iy < ny; ++iy) {
            const int32_t th = yp.tile_len[iy], y0_l = yp.start_idx[iy] / P;
            for (size_t ix = 0; ix < nx; ++ix) {
                jobs.push_back(TileJob{iy, ix, y0_l, xp.start_idx[ix] / P, th, xp.tile_len[ix]});
            }
        }

        const int32_t D = cfg_.decoder_dim, F = cfg_.decoder_ffn_inner, H = cfg_.decoder_heads;
        const int32_t PO = dec_proj_out_.out_features;
        const int32_t n_suf = cfg_.num_register_tokens + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.decoder_head_dim));
        const int32_t max_b = std::max<int32_t>(1, staged_tile_batch_);

        int32_t canvas_h = 0;
        int32_t cur_w = 0;
        for (size_t j0 = 0; j0 < jobs.size();) {
            const int32_t th = jobs[j0].th;
            const int32_t tw = jobs[j0].tw;
            const int32_t tile_lh = th / P;
            const int32_t tile_lw = tw / P;
            const int32_t np = tile_lh * tile_lw;
            const int32_t S = np + n_suf;
            if (S > staged_max_s_) {
                if (err) *err = "H3ImageVAE tile sequence length exceeds bounded S_max.";
                return false;
            }
            size_t j1 = j0 + 1;
            while (j1 < jobs.size() &&
                   static_cast<int32_t>(j1 - j0) < max_b &&
                   jobs[j1].th == th && jobs[j1].tw == tw) {
                ++j1;
            }
            const int32_t B_tile = static_cast<int32_t>(j1 - j0);

            if (B_tile == 1) {
                if (!decode_single_tile_gpu(jobs[j0].y0_l, jobs[j0].x0_l, tile_lh, tile_lw, d_z, latent_h, latent_w, d_tile_raw_, stream, err)) return false;
                const size_t iy = jobs[j0].iy, ix = jobs[j0].ix;
                if (ix == 0) {
                    kernels::launch_copy_subrect_chw_f32(d_tile_raw_, d_strip_, 3, th, tw, 0, 0, th, tw, 0, 0, th, tw, stream);
                    cur_w = tw;
                } else {
                    const int32_t ov = xp.overlaps[ix - 1], nw = cur_w + tw - ov;
                    kernels::launch_feather_blend_2d_chw_f32(d_strip_, d_tile_raw_, d_new_strip_, 3, th, cur_w, th, tw, th, nw, ov, 1, stream);
                    std::swap(d_strip_, d_new_strip_);
                    cur_w = nw;
                }
                if (ix + 1 == nx) {
                    if (iy == 0) {
                        kernels::launch_copy_subrect_chw_f32(d_strip_, d_canvas_, 3, th, full_w, 0, 0, th, full_w, 0, 0, th, full_w, stream);
                        canvas_h = th;
                    } else {
                        const int32_t ov = yp.overlaps[iy - 1], nh = canvas_h + th - ov;
                        kernels::launch_feather_blend_2d_chw_f32(d_canvas_, d_strip_, d_blend_tmp_a_, 3, canvas_h, full_w, th, full_w, nh, full_w, ov, 0, stream);
                        std::swap(d_canvas_, d_blend_tmp_a_);
                        canvas_h = nh;
                    }
                }
            } else {
                // Batched ViT decode for B_tile = min(nh*nw, staged_tile_batch_) tiles sharing (th, tw).
                const int32_t M_tot = B_tile * S;
                for (int32_t bi = 0; bi < B_tile; ++bi) {
                    const auto& jb = jobs[j0 + static_cast<size_t>(bi)];
                    kernels::launch_extract_denorm_post_quant_2d_bf16(
                        d_z, d_latents_mean_, d_latents_std_, d_post_quant_w_, d_post_quant_b_,
                        d_patch_in_ + static_cast<size_t>(bi) * np * cfg_.z_channels,
                        1, cfg_.embed_dim, cfg_.z_channels, latent_h, latent_w,
                        jb.y0_l, jb.x0_l, tile_lh, tile_lw, stream);
                }
                if (!blas_ctx_.linear_bf16(d_patch_in_, d_x_embed_w_, d_x_embed_b_, d_patch_emb_, B_tile * np, D, dec_x_embedder_.in_features, stream, err)) return false;
                kernels::launch_append_register_and_zero_tokens_bf16(d_patch_emb_, d_register_tokens_, d_x_seq_, B_tile, np, cfg_.num_register_tokens, D, stream);
                kernels::launch_build_2d_rope_cos_sin(d_rope_cos_, d_rope_sin_, tile_lh, tile_lw, n_suf, cfg_.rope_rot_dim, cfg_.rope_theta, stream);
                for (const auto& b : d_blocks_) {
                    kernels::launch_rmsnorm_bf16(d_x_seq_, b.norm1_w, d_norm_buf_, M_tot, D, cfg_.norm_eps, stream);
                    if (!blas_ctx_.linear_bf16(d_norm_buf_, b.qkv_w, b.qkv_b, d_qkv_buf_, M_tot, 3 * D, D, stream, err)) return false;
                    kernels::launch_qk_unit_rmsnorm_2d_rope_bf16(d_qkv_buf_, d_rope_cos_, d_rope_sin_, B_tile, S, H, cfg_.decoder_head_dim, cfg_.rope_rot_dim, cfg_.norm_eps, stream);
                    kernels::launch_image_vit_flash_attn_d64_wmma_bf16(d_qkv_buf_, d_attn_out_, B_tile, S, H, scale, stream);
                    if (!blas_ctx_.linear_bf16(d_attn_out_, b.out_w, b.out_b, d_proj_buf_, M_tot, D, D, stream, err)) return false;
                    kernels::launch_scaled_residual_add_bf16(d_x_seq_, d_proj_buf_, b.scale1, M_tot, D, stream);
                    kernels::launch_rmsnorm_bf16(d_x_seq_, b.norm2_w, d_norm_buf_, M_tot, D, cfg_.norm_eps, stream);
                    if (!blas_ctx_.linear_bf16(d_norm_buf_, b.ff_w1_w, b.ff_w1_b, d_ff1_buf_, M_tot, 2 * F, D, stream, err)) return false;
                    kernels::launch_swiglu_bf16(d_ff1_buf_, d_ff_mid_buf_, M_tot, F, stream);
                    if (!blas_ctx_.linear_bf16(d_ff_mid_buf_, b.ff_w2_w, b.ff_w2_b, d_proj_buf_, M_tot, D, F, stream, err)) return false;
                    kernels::launch_scaled_residual_add_bf16(d_x_seq_, d_proj_buf_, b.scale2, M_tot, D, stream);
                }
                kernels::launch_layernorm_bf16(d_x_seq_, d_norm_out_w_, d_norm_out_b_, d_norm_buf_, M_tot, D, cfg_.norm_eps, stream);
                if (!blas_ctx_.linear_bf16(d_norm_buf_, d_proj_out_w_, d_proj_out_b_, d_unpatch_tok_, M_tot, PO, D, stream, err)) return false;
                // Unpatchify & feather-blend each decoded tile in exact sequential row/col order.
                for (int32_t bi = 0; bi < B_tile; ++bi) {
                    const auto& jb = jobs[j0 + static_cast<size_t>(bi)];
                    kernels::launch_unpatchify_2d_chw_f32(
                        d_unpatch_tok_ + static_cast<size_t>(bi) * S * PO,
                        d_tile_raw_, 1, S, tile_lh, tile_lw, cfg_.out_channels, P, stream);
                    if (jb.ix == 0) {
                        kernels::launch_copy_subrect_chw_f32(d_tile_raw_, d_strip_, 3, th, tw, 0, 0, th, tw, 0, 0, th, tw, stream);
                        cur_w = tw;
                    } else {
                        const int32_t ov = xp.overlaps[jb.ix - 1], nw = cur_w + tw - ov;
                        kernels::launch_feather_blend_2d_chw_f32(d_strip_, d_tile_raw_, d_new_strip_, 3, th, cur_w, th, tw, th, nw, ov, 1, stream);
                        std::swap(d_strip_, d_new_strip_);
                        cur_w = nw;
                    }
                    if (jb.ix + 1 == nx) {
                        if (jb.iy == 0) {
                            kernels::launch_copy_subrect_chw_f32(d_strip_, d_canvas_, 3, th, full_w, 0, 0, th, full_w, 0, 0, th, full_w, stream);
                            canvas_h = th;
                        } else {
                            const int32_t ov = yp.overlaps[jb.iy - 1], nh = canvas_h + th - ov;
                            kernels::launch_feather_blend_2d_chw_f32(d_canvas_, d_strip_, d_blend_tmp_a_, 3, canvas_h, full_w, th, full_w, nh, full_w, ov, 0, stream);
                            std::swap(d_canvas_, d_blend_tmp_a_);
                            canvas_h = nh;
                        }
                    }
                }
            }
            j0 = j1;
        }
    }
    kernels::launch_finalize_imagenet_to_rgb24(d_canvas_, out_float_chw_01 ? d_out_chw_01_ : nullptr, out_rgb24_hwc ? d_out_rgb24_ : nullptr, 1, full_h, full_w, stream);
    const size_t n_px = static_cast<size_t>(full_h) * full_w * 3;
    if (out_float_chw_01 || out_rgb24_hwc) {
        if (!detail::ensure_pinned_staging(pinned_staging_, pinned_staging_bytes_, err)) return false;
    }
    if (out_float_chw_01) {
        out_float_chw_01->resize(n_px);
        if (!detail::copy_d2h_pinned(out_float_chw_01->data(), d_out_chw_01_, n_px * sizeof(float),
                                     pinned_staging_, pinned_staging_bytes_, stream, err)) {
            return false;
        }
    }
    if (out_rgb24_hwc) {
        out_rgb24_hwc->resize(n_px);
        if (!detail::copy_d2h_pinned(out_rgb24_hwc->data(), d_out_rgb24_, n_px,
                                     pinned_staging_, pinned_staging_bytes_, stream, err)) {
            return false;
        }
    }
    if (!out_float_chw_01 && !out_rgb24_hwc) {
        if (hipStreamSynchronize(stream) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed in H3ImageVAE::decode_gpu.";
            return false;
        }
    }
    return true;
}

bool H3ImageVAE::stage_encoder_to_vmm(
    VmmPool& pool,
    int32_t max_tile_h,
    int32_t max_tile_w,
    hipStream_t stream,
    std::string* err)
{
    const int32_t ratio = 1 << std::max(0, cfg_.encoder_num_downsamples);
    if (enc_levels_.empty() || max_tile_h <= 0 || max_tile_w <= 0 ||
        (max_tile_h % ratio) != 0 || (max_tile_w % ratio) != 0) {
        if (err) *err = "H3ImageVAE encoder not loaded or invalid max_tile dimensions.";
        return false;
    }
    release_gpu(&pool);

    const auto budget = estimate_encoder_vram_budget(max_tile_h, max_tile_w);
    if (!pool.allocate_stage(budget.vmm_aligned_bytes, err)) return false;
    if (!detail::ensure_pinned_staging(pinned_staging_, pinned_staging_bytes_, err)) {
        release_gpu(&pool);
        return false;
    }

    auto fail_stage = [&](const std::string& msg) -> bool {
        release_gpu(&pool);
        if (err) *err = msg;
        return false;
    };

    void* blas_ws = pool.sub_alloc(budget.blas_workspace_bytes, 256);
    if (!blas_ws) return fail_stage("VmmPool::sub_alloc failed for encoder BLAS workspace.");

    auto upload_raw = [&](const void* src, void* dst, size_t nbytes) -> bool {
        return detail::copy_h2d_pinned(dst, src, nbytes, pinned_staging_, pinned_staging_bytes_, stream, err);
    };

    bool stage_ok = true;
    auto stage_f32_vec = [&](const std::vector<float>& v, const char* label) -> float* {
        if (!stage_ok || v.empty()) return nullptr;
        auto* dst = static_cast<float*>(pool.sub_alloc(v.size() * sizeof(float), 256));
        if (!dst || !upload_raw(v.data(), dst, v.size() * sizeof(float))) {
            if (err) *err = std::string("Failed staging encoder FP32 tensor: ") + label;
            stage_ok = false;
            return nullptr;
        }
        return dst;
    };

    auto stage_f32_to_bf16 = [&](const std::vector<float>& v, const char* label) -> __hip_bfloat16* {
        if (!stage_ok || v.empty()) return nullptr;
        auto* dst = static_cast<__hip_bfloat16*>(pool.sub_alloc(v.size() * sizeof(__hip_bfloat16), 256));
        if (!dst) {
            if (err) *err = std::string("VmmPool::sub_alloc failed for encoder BF16 tensor: ") + label;
            stage_ok = false;
            return nullptr;
        }
        const size_t max_chunk_elems = std::min(pinned_staging_bytes_, budget.blas_workspace_bytes) / sizeof(float);
        for (size_t off = 0; off < v.size(); off += max_chunk_elems) {
            const size_t cur = std::min(v.size() - off, max_chunk_elems);
            if (!upload_raw(v.data() + off, blas_ws, cur * sizeof(float))) {
                if (err) *err = std::string("H2D failed for encoder tensor: ") + label;
                stage_ok = false;
                return nullptr;
            }
            kernels::launch_convert_f32_to_bf16(static_cast<const float*>(blas_ws), dst + off, static_cast<int64_t>(cur), stream);
            if (hipStreamSynchronize(stream) != hipSuccess) {
                if (err) *err = std::string("F32->BF16 failed for encoder tensor: ") + label;
                stage_ok = false;
                return nullptr;
            }
        }
        return dst;
    };

    auto stage_norm = [&](const ImageNormHostDesc& src, const char* label) -> ImageNormDeviceDesc {
        ImageNormDeviceDesc dst{};
        dst.dim = src.dim;
        dst.num_groups = src.num_groups;
        dst.eps = cfg_.norm_eps;
        if (src.dim > 0) {
            dst.weight = stage_f32_vec(detail::unpack_tensor_f32(src.weight, src.weight_dtype, static_cast<size_t>(src.dim)), label);
            dst.bias = src.bias
                ? stage_f32_vec(detail::unpack_tensor_f32(src.bias, src.bias_dtype, static_cast<size_t>(src.dim)), label)
                : nullptr;
        }
        return dst;
    };

    auto stage_conv = [&](const ImageConvHostDesc& src, const char* label) -> ImageConvDeviceDesc {
        ImageConvDeviceDesc dst{};
        dst.in_channels = src.in_channels;
        dst.out_channels = src.out_channels;
        dst.k_h = std::max(1, src.k_h);
        dst.k_w = std::max(1, src.k_w);
        dst.stride_h = std::max(1, src.stride_h);
        dst.stride_w = std::max(1, src.stride_w);
        const auto w2d = detail::extract_conv_active_2d_f32(src);
        dst.weight_2d = stage_f32_to_bf16(w2d, label);
        if (src.bias && src.out_channels > 0) {
            dst.bias = stage_f32_vec(
                detail::unpack_tensor_f32(src.bias, src.bias_dtype, static_cast<size_t>(src.out_channels)), label);
        }
        return dst;
    };

    size_t max_feat = static_cast<size_t>(std::max(1, cfg_.encoder_in_channels)) * max_tile_h * max_tile_w;
    size_t max_col = 0;
    auto track_conv = [&](const ImageConvHostDesc& c, int32_t cur_h, int32_t cur_w) {
        const int32_t kh = std::max(1, c.k_h), kw = std::max(1, c.k_w);
        const int32_t sh = std::max(1, c.stride_h), sw = std::max(1, c.stride_w);
        const int32_t pt = (sh == 2) ? 0 : (kh / 2), pb = (sh == 2) ? 1 : (kh / 2);
        const int32_t pl = (sw == 2) ? 0 : (kw / 2), pr = (sw == 2) ? 1 : (kw / 2);
        const int32_t oh = std::max(1, (cur_h + pt + pb - kh) / sh + 1);
        const int32_t ow = std::max(1, (cur_w + pl + pr - kw) / sw + 1);
        const size_t k = static_cast<size_t>(std::max(1, c.in_channels)) * kh * kw;
        const size_t m = static_cast<size_t>(oh) * ow;
        max_col = std::max(max_col, k * m);
        max_feat = std::max(max_feat, static_cast<size_t>(std::max(1, c.out_channels)) * m);
    };

    int32_t ch = max_tile_h, cw = max_tile_w;
    d_enc_conv_in_ = stage_conv(enc_conv_in_, "encoder.conv_in");
    track_conv(enc_conv_in_, ch, cw);
    d_enc_levels_.resize(enc_levels_.size());
    for (size_t li = 0; li < enc_levels_.size() && stage_ok; ++li) {
        const auto& src_lv = enc_levels_[li];
        auto& dst_lv = d_enc_levels_[li];
        dst_lv.blocks.resize(src_lv.blocks.size());
        for (size_t bi = 0; bi < src_lv.blocks.size() && stage_ok; ++bi) {
            const auto& srb = src_lv.blocks[bi];
            auto& drb = dst_lv.blocks[bi];
            drb.norm1 = stage_norm(srb.norm1, "encoder.down.norm1");
            drb.conv1 = stage_conv(srb.conv1, "encoder.down.conv1");
            track_conv(srb.conv1, ch, cw);
            drb.norm2 = stage_norm(srb.norm2, "encoder.down.norm2");
            drb.conv2 = stage_conv(srb.conv2, "encoder.down.conv2");
            track_conv(srb.conv2, ch, cw);
            drb.has_nin_shortcut = srb.has_nin_shortcut;
            if (srb.has_nin_shortcut) {
                drb.nin_shortcut = stage_conv(srb.nin_shortcut, "encoder.down.nin_shortcut");
                track_conv(srb.nin_shortcut, ch, cw);
            }
        }
        dst_lv.has_downsample = src_lv.has_downsample;
        if (src_lv.has_downsample && stage_ok) {
            dst_lv.downsample_conv = stage_conv(src_lv.downsample_conv, "encoder.down.downsample");
            track_conv(src_lv.downsample_conv, ch, cw);
            ch = std::max(1, ch / 2);
            cw = std::max(1, cw / 2);
        }
    }
    d_enc_norm_out_ = stage_norm(enc_norm_out_, "encoder.norm_out");
    d_enc_conv_out_ = stage_conv(enc_conv_out_, "encoder.conv_out");
    track_conv(enc_conv_out_, ch, cw);
    d_enc_quant_conv_ = stage_conv(quant_conv_, "quant_conv");
    track_conv(quant_conv_, ch, cw);

    if (!stage_ok) {
        std::string saved = err ? *err : std::string();
        release_gpu(&pool);
        if (err) *err = saved.empty() ? "Failed staging H3ImageVAE encoder weights." : saved;
        return false;
    }

    d_enc_h_ = static_cast<float*>(pool.sub_alloc(std::max<size_t>(max_feat, 16) * sizeof(float), 256));
    d_enc_r_ = static_cast<float*>(pool.sub_alloc(std::max<size_t>(max_feat, 16) * sizeof(float), 256));
    d_enc_tmp_ = static_cast<float*>(pool.sub_alloc(std::max<size_t>(max_feat, 16) * sizeof(float), 256));
    d_enc_col_bf16_ = static_cast<__hip_bfloat16*>(pool.sub_alloc(std::max<size_t>(max_col, 16) * sizeof(__hip_bfloat16), 256));
    if (!d_enc_h_ || !d_enc_r_ || !d_enc_tmp_ || !d_enc_col_bf16_) {
        return fail_stage("VmmPool::sub_alloc failed for encoder activation buffers.");
    }

    if (!blas_ctx_.init(budget.blas_workspace_bytes, blas_ws, err)) {
        std::string saved = err ? *err : std::string();
        release_gpu(&pool);
        if (err && !saved.empty()) *err = saved;
        return false;
    }

    d_enc_feat_elems_ = max_feat;
    d_enc_col_elems_ = max_col;
    staged_enc_tile_h_ = max_tile_h;
    staged_enc_tile_w_ = max_tile_w;
    enc_gpu_staged_ = true;
    return true;
}

bool H3ImageVAE::encode_single_tile_moments_gpu(
    const float* norm_img_chw,
    int32_t tile_h,
    int32_t tile_w,
    std::vector<float>& out_moments_chw,
    hipStream_t stream,
    std::string* err)
{
    if (!enc_gpu_staged_ || !norm_img_chw || tile_h <= 0 || tile_w <= 0 ||
        tile_h > staged_enc_tile_h_ || tile_w > staged_enc_tile_w_) {
        if (err) *err = "H3ImageVAE encoder not staged or tile exceeds staged bounds.";
        return false;
    }

    auto run_conv = [&](const ImageConvDeviceDesc& conv,
                        const float* d_in,
                        int32_t in_h,
                        int32_t in_w,
                        float* d_out,
                        const float* d_residual,
                        int32_t& out_h,
                        int32_t& out_w) -> bool {
        const int32_t pad_top = (conv.stride_h == 2) ? 0 : (conv.k_h / 2);
        const int32_t pad_bot = (conv.stride_h == 2) ? 1 : (conv.k_h / 2);
        const int32_t pad_left = (conv.stride_w == 2) ? 0 : (conv.k_w / 2);
        const int32_t pad_right = (conv.stride_w == 2) ? 1 : (conv.k_w / 2);
        out_h = (in_h + pad_top + pad_bot - conv.k_h) / conv.stride_h + 1;
        out_w = (in_w + pad_left + pad_right - conv.k_w) / conv.stride_w + 1;
        const int32_t K = conv.in_channels * conv.k_h * conv.k_w;
        const int32_t M = out_h * out_w;
        if (static_cast<size_t>(K) * M > d_enc_col_elems_ ||
            static_cast<size_t>(conv.out_channels) * M > d_enc_feat_elems_) {
            if (err) *err = "Encoder tile workspace overflow.";
            return false;
        }
        kernels::launch_im2col_reflect_chw_f32_to_bf16(
            d_in, d_enc_col_bf16_, conv.in_channels, in_h, in_w,
            conv.k_h, conv.k_w, conv.stride_h, conv.stride_w,
            pad_top, pad_left, out_h, out_w, stream);
        if (!blas_ctx_.gemm(
                conv.weight_2d, DType::BF16,
                d_enc_col_bf16_, DType::BF16,
                /*b_transposed=*/false,
                d_out, DType::F32,
                conv.out_channels, M, K,
                1.0f, 0.0f, nullptr, stream, err)) {
            return false;
        }
        if (conv.bias != nullptr || d_residual != nullptr) {
            kernels::launch_add_bias_residual_chw_f32(d_out, conv.bias, d_residual, conv.out_channels, M, stream);
        }
        return true;
    };

    if (!detail::ensure_pinned_staging(pinned_staging_, pinned_staging_bytes_, err)) return false;
    const size_t in_bytes = static_cast<size_t>(cfg_.encoder_in_channels) * tile_h * tile_w * sizeof(float);
    if (!detail::copy_h2d_pinned(d_enc_tmp_, norm_img_chw, in_bytes,
                                 pinned_staging_, pinned_staging_bytes_, stream, err)) {
        return false;
    }

    int32_t ch = tile_h, cw = tile_w;
    if (!run_conv(d_enc_conv_in_, d_enc_tmp_, ch, cw, d_enc_h_, nullptr, ch, cw)) return false;
    int32_t cc = d_enc_conv_in_.out_channels;

    for (const auto& lv : d_enc_levels_) {
        for (const auto& rb : lv.blocks) {
            const int32_t g1 = std::gcd(cc, std::max(1, rb.norm1.num_groups));
            kernels::launch_groupnorm_silu_chw_f32(
                d_enc_h_, rb.norm1.weight, rb.norm1.bias, d_enc_tmp_, cc, ch, cw, g1, rb.norm1.eps, stream);
            int32_t oh = ch, ow = cw;
            if (!run_conv(rb.conv1, d_enc_tmp_, ch, cw, d_enc_r_, nullptr, oh, ow)) return false;
            const int32_t c1 = rb.conv1.out_channels;
            const int32_t g2 = std::gcd(c1, std::max(1, rb.norm2.num_groups));
            kernels::launch_groupnorm_silu_chw_f32(
                d_enc_r_, rb.norm2.weight, rb.norm2.bias, d_enc_tmp_, c1, oh, ow, g2, rb.norm2.eps, stream);
            if (rb.has_nin_shortcut) {
                // Compute conv2 into d_enc_r_, then shortcut into d_enc_tmp_ + d_enc_r_ -> d_enc_h_.
                if (!run_conv(rb.conv2, d_enc_tmp_, oh, ow, d_enc_r_, nullptr, oh, ow)) return false;
                if (!run_conv(rb.nin_shortcut, d_enc_h_, ch, cw, d_enc_tmp_, d_enc_r_, oh, ow)) return false;
                std::swap(d_enc_h_, d_enc_tmp_);
            } else {
                if (!run_conv(rb.conv2, d_enc_tmp_, oh, ow, d_enc_r_, d_enc_h_, oh, ow)) return false;
                std::swap(d_enc_h_, d_enc_r_);
            }
            cc = rb.conv2.out_channels;
            ch = oh;
            cw = ow;
        }
        if (lv.has_downsample) {
            int32_t oh = ch, ow = cw;
            if (!run_conv(lv.downsample_conv, d_enc_h_, ch, cw, d_enc_tmp_, nullptr, oh, ow)) return false;
            std::swap(d_enc_h_, d_enc_tmp_);
            cc = lv.downsample_conv.out_channels;
            ch = oh;
            cw = ow;
        }
    }

    const int32_t g_out = std::gcd(cc, std::max(1, d_enc_norm_out_.num_groups));
    kernels::launch_groupnorm_silu_chw_f32(
        d_enc_h_, d_enc_norm_out_.weight, d_enc_norm_out_.bias, d_enc_tmp_, cc, ch, cw, g_out, d_enc_norm_out_.eps, stream);
    int32_t oh = ch, ow = cw;
    if (!run_conv(d_enc_conv_out_, d_enc_tmp_, ch, cw, d_enc_h_, nullptr, oh, ow)) return false;
    if (!run_conv(d_enc_quant_conv_, d_enc_h_, oh, ow, d_enc_tmp_, nullptr, oh, ow)) return false;

    const size_t out_elems = static_cast<size_t>(d_enc_quant_conv_.out_channels) * oh * ow;
    out_moments_chw.resize(out_elems);
    if (!detail::copy_d2h_pinned(out_moments_chw.data(), d_enc_tmp_, out_elems * sizeof(float),
                                 pinned_staging_, pinned_staging_bytes_, stream, err)) {
        return false;
    }
    return true;
}

bool H3ImageVAE::encode_gpu(
    const float* image_chw,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latents_nchw,
    bool input_in_zero_one,
    bool sample_posterior,
    const float* custom_noise_nchw,
    bool enable_tiling,
    hipStream_t stream,
    std::string* err)
{
    if (!enc_gpu_staged_) {
        if (err) *err = "H3ImageVAE encoder is not staged to VMM.";
        return false;
    }
    const int32_t ratio = 1 << cfg_.encoder_num_downsamples;
    if (!image_chw || height <= 0 || width <= 0 || (height % ratio) != 0 || (width % ratio) != 0) {
        if (err) *err = "Invalid image shape for H3ImageVAE::encode_gpu.";
        return false;
    }
    const int32_t Cin = cfg_.encoder_in_channels;
    const int32_t E = cfg_.embed_dim;
    const int32_t lh = height / ratio;
    const int32_t lw = width / ratio;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);

    std::vector<float> norm_in(static_cast<size_t>(Cin) * hw);
    for (int32_t c = 0; c < Cin; ++c) {
        const float mean_c = (c < 3) ? kImagenetMean[static_cast<size_t>(c)] : 0.5f;
        const float inv_std = 1.0f / ((c < 3) ? kImagenetStd[static_cast<size_t>(c)] : 0.5f);
        const float* src_c = image_chw + static_cast<size_t>(c) * hw;
        float* dst_c = norm_in.data() + static_cast<size_t>(c) * hw;
        for (size_t p = 0; p < hw; ++p) {
            const float u01 = input_in_zero_one ? src_c[p] : (src_c[p] * 0.5f + 0.5f);
            dst_c[p] = (u01 - mean_c) * inv_std;
        }
    }

    std::vector<float> moments;
    const bool can_single = (height <= staged_enc_tile_h_ && width <= staged_enc_tile_w_);
    if ((!enable_tiling && can_single) || (height <= cfg_.tile_size && width <= cfg_.tile_size && can_single)) {
        if (!encode_single_tile_moments_gpu(norm_in.data(), height, width, moments, stream, err)) return false;
    } else {
        const int32_t eff_tile_h = std::min(cfg_.tile_size, staged_enc_tile_h_);
        const int32_t eff_tile_w = std::min(cfg_.tile_size, staged_enc_tile_w_);
        const int32_t eff_ov_h = std::min(cfg_.tile_overlap_min, std::max(ratio, eff_tile_h / 4));
        const int32_t eff_ov_w = std::min(cfg_.tile_overlap_min, std::max(ratio, eff_tile_w / 4));
        const auto yp = split_spatial_tiles_1d(height, eff_tile_h, eff_ov_h, ratio);
        const auto xp = split_spatial_tiles_1d(width, eff_tile_w, eff_ov_w, ratio);
        TileAxisPlan lyp = yp, lxp = xp;
        for (auto* pl : {&lyp, &lxp}) {
            for (auto& v : pl->start_idx) v /= ratio;
            for (auto& v : pl->tile_len) v /= ratio;
            for (auto& v : pl->overlaps) v /= ratio;
        }
        std::vector<std::vector<std::vector<float>>> grid(
            yp.tile_len.size(), std::vector<std::vector<float>>(xp.tile_len.size()));
        for (size_t iy = 0; iy < yp.tile_len.size(); ++iy) {
            for (size_t ix = 0; ix < xp.tile_len.size(); ++ix) {
                const int32_t y0 = yp.start_idx[iy], x0 = xp.start_idx[ix];
                const int32_t th = yp.tile_len[iy], tw = xp.tile_len[ix];
                std::vector<float> sub(static_cast<size_t>(Cin) * th * tw);
                for (int32_t c = 0; c < Cin; ++c) {
                    for (int32_t y = 0; y < th; ++y) {
                        const float* src_row = norm_in.data() + (static_cast<size_t>(c) * height + (y0 + y)) * width + x0;
                        float* dst_row = sub.data() + (static_cast<size_t>(c) * th + y) * tw;
                        std::memcpy(dst_row, src_row, static_cast<size_t>(tw) * sizeof(float));
                    }
                }
                if (!encode_single_tile_moments_gpu(sub.data(), th, tw, grid[iy][ix], stream, err)) return false;
            }
        }
        moments = stitch_decoded_tiles_2d_cpu(grid, 2 * E, lh, lw, lyp, lxp);
    }

    const size_t lhw = static_cast<size_t>(lh) * lw;
    out_latents_nchw.resize(static_cast<size_t>(E) * lhw);
    std::mt19937_64 rng(kImageEncodeSeed);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (int32_t c = 0; c < E; ++c) {
        const float mean_c = cfg_.latents_mean[static_cast<size_t>(c)];
        const float inv_std = 1.0f / cfg_.latents_std[static_cast<size_t>(c)];
        for (size_t i = 0; i < lhw; ++i) {
            const float mn = moments[static_cast<size_t>(c) * lhw + i];
            const float lv = std::clamp(moments[static_cast<size_t>(E + c) * lhw + i], -30.0f, 20.0f);
            const float z = mn + (sample_posterior
                ? std::exp(0.5f * lv) * (custom_noise_nchw ? custom_noise_nchw[static_cast<size_t>(c) * lhw + i] : ndist(rng))
                : 0.0f);
            out_latents_nchw[static_cast<size_t>(c) * lhw + i] = (z - mean_c) * inv_std;
        }
    }
    return true;
}

#endif
} // namespace r9700::image_vae

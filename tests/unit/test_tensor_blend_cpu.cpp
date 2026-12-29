#include "kernels/tensor_blend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void check_near(float got, float expected, float tol, const std::string& msg) {
    if (!std::isfinite(got) || std::fabs(got - expected) > tol) {
        std::cerr << "[FAIL] " << msg << " got=" << got << " expected=" << expected
                  << " tol=" << tol << "\n";
        ++g_failures;
    }
}

void test_lerp_mask_basic_and_clamp() {
    const std::vector<float> a = {10.0f, -4.0f, 3.0f, 8.0f, 5.0f, 2.0f, 7.0f};
    const std::vector<float> b = {-2.0f,  6.0f, 9.0f, 0.0f, 1.0f, 4.0f, -3.0f};
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> mask = {0.0f, 1.0f, 0.25f, -0.5f, 1.75f, 0.5f, qnan};
    std::vector<float> out(a.size(), -999.0f);

    r9700::kernels::tensor_lerp_mask_fp32_cpu(
        a.data(), b.data(), mask.data(), out.data(),
        static_cast<int64_t>(a.size()), static_cast<int64_t>(mask.size()));

    check_near(out[0], -2.0f, 1e-6f, "lerp m=0 -> b");
    check_near(out[1], -4.0f, 1e-6f, "lerp m=1 -> a");
    check_near(out[2], 0.25f * 3.0f + 0.75f * 9.0f, 1e-6f, "lerp m=0.25");
    check_near(out[3], 0.0f, 1e-6f, "lerp m=-0.5 clamped to 0 -> b");
    check_near(out[4], 5.0f, 1e-6f, "lerp m=1.75 clamped to 1 -> a");
    check_near(out[5], 3.0f, 1e-6f, "lerp m=0.5");
    check_near(out[6], -3.0f, 1e-6f, "lerp m=NaN clamped to 0 -> b");
}

void test_lerp_mask_broadcast_and_inplace() {
    // Scalar broadcast (mask_numel == 1)
    const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    const std::vector<float> b = {11.0f, 12.0f, 13.0f, 14.0f, 15.0f};
    const float m_scalar = 0.2f;
    std::vector<float> out(a.size(), 0.0f);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(
        a.data(), b.data(), &m_scalar, out.data(),
        static_cast<int64_t>(a.size()), 1);
    for (size_t i = 0; i < a.size(); ++i) {
        check_near(out[i], 0.2f * a[i] + 0.8f * b[i], 1e-6f,
                   "lerp scalar broadcast idx=" + std::to_string(i));
    }

    // Dividing broadcast: numel=24, mask_numel=6
    constexpr int64_t kN = 24;
    constexpr int64_t kM = 6;
    std::vector<float> a2(kN), b2(kN), out2(kN, 0.0f);
    const std::vector<float> mask2 = {-1.0f, 0.0f, 0.25f, 0.5f, 1.0f, 2.5f};
    for (int64_t i = 0; i < kN; ++i) {
        a2[static_cast<size_t>(i)] = static_cast<float>(i) * 1.5f;
        b2[static_cast<size_t>(i)] = -static_cast<float>(i) * 0.5f + 3.0f;
    }
    r9700::kernels::tensor_lerp_mask_fp32_cpu(
        a2.data(), b2.data(), mask2.data(), out2.data(), kN, kM);
    for (int64_t i = 0; i < kN; ++i) {
        const float mc = std::clamp(mask2[static_cast<size_t>(i % kM)], 0.0f, 1.0f);
        const float exp_v = mc * a2[static_cast<size_t>(i)] + (1.0f - mc) * b2[static_cast<size_t>(i)];
        check_near(out2[static_cast<size_t>(i)], exp_v, 1e-6f,
                   "lerp dividing broadcast idx=" + std::to_string(i));
    }

    // Non-dividing broadcast: numel=10, mask_numel=3
    std::vector<float> out3(10, 0.0f);
    const std::vector<float> mask3 = {0.1f, 0.6f, 0.9f};
    r9700::kernels::tensor_lerp_mask_fp32_cpu(
        a2.data(), b2.data(), mask3.data(), out3.data(), 10, 3);
    for (int64_t i = 0; i < 10; ++i) {
        const float mc = mask3[static_cast<size_t>(i % 3)];
        const float exp_v = mc * a2[static_cast<size_t>(i)] + (1.0f - mc) * b2[static_cast<size_t>(i)];
        check_near(out3[static_cast<size_t>(i)], exp_v, 1e-6f,
                   "lerp non-dividing broadcast idx=" + std::to_string(i));
    }

    // In-place aliasing (out == a)
    std::vector<float> inplace = a2;
    r9700::kernels::tensor_lerp_mask_fp32_cpu(
        inplace.data(), b2.data(), mask2.data(), inplace.data(), kN, kM);
    for (int64_t i = 0; i < kN; ++i) {
        check_near(inplace[static_cast<size_t>(i)], out2[static_cast<size_t>(i)], 1e-6f,
                   "lerp inplace idx=" + std::to_string(i));
    }
}

void test_lerp_mask_zero_and_null_safety() {
    std::vector<float> sentinel = {42.0f, -7.0f};
    const std::vector<float> dummy = {1.0f, 2.0f};
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 0, 2);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), -3, 2);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 2, 0);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(nullptr, dummy.data(), dummy.data(), sentinel.data(), 2, 2);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), nullptr, dummy.data(), sentinel.data(), 2, 2);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), nullptr, sentinel.data(), 2, 2);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), nullptr, 2, 2);
    check_true(sentinel[0] == 42.0f && sentinel[1] == -7.0f, "lerp zero/null safety preserves sentinel");
}

void test_temporal_blend() {
    constexpr int32_t C = 4;
    constexpr int32_t T = 5;
    constexpr int64_t S = 7;
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T) * static_cast<size_t>(S);
    std::vector<float> prev(total), next(total), out(total, -123.0f);
    const std::vector<float> weights = {0.0f, 0.25f, 0.5f, 0.8f, 1.0f};

    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < T; ++t) {
            for (int64_t s = 0; s < S; ++s) {
                const size_t idx = static_cast<size_t>((static_cast<int64_t>(c) * T + t) * S + s);
                prev[idx] = 100.0f * c + 10.0f * t + static_cast<float>(s);
                next[idx] = -50.0f * c + 3.0f * t - 2.0f * static_cast<float>(s) + 1.0f;
            }
        }
    }

    r9700::kernels::tensor_temporal_blend_fp32_cpu(
        prev.data(), next.data(), weights.data(), out.data(), C, T, S);

    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < T; ++t) {
            const float w = weights[static_cast<size_t>(t)];
            for (int64_t s = 0; s < S; ++s) {
                const size_t idx = static_cast<size_t>((static_cast<int64_t>(c) * T + t) * S + s);
                const float expected = (1.0f - w) * prev[idx] + w * next[idx];
                check_near(out[idx], expected, 1e-5f,
                           "temporal blend c=" + std::to_string(c) +
                           " t=" + std::to_string(t) + " s=" + std::to_string(s));
            }
        }
    }

    // Boundary zero/null safety
    std::vector<float> sentinel = {9.0f, -4.0f};
    r9700::kernels::tensor_temporal_blend_fp32_cpu(prev.data(), next.data(), weights.data(), sentinel.data(), 0, T, S);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(prev.data(), next.data(), weights.data(), sentinel.data(), C, 0, S);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(prev.data(), next.data(), weights.data(), sentinel.data(), C, T, 0);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(prev.data(), next.data(), weights.data(), sentinel.data(), -1, T, S);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(nullptr, next.data(), weights.data(), sentinel.data(), C, T, S);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(prev.data(), next.data(), nullptr, sentinel.data(), C, T, S);
    check_true(sentinel[0] == 9.0f && sentinel[1] == -4.0f, "temporal blend zero/null safety");
}

void test_gaussian_feather_radius0_and_constants() {
    const std::vector<float> src = {-0.5f, 0.0f, 0.25f, 0.75f, 1.0f, 1.8f};
    std::vector<float> dst(src.size(), -1.0f);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src.data(), dst.data(), 2, 3, 0, 2.0f, false);
    const std::vector<float> expected = {0.0f, 0.0f, 0.25f, 0.75f, 1.0f, 1.0f};
    for (size_t i = 0; i < src.size(); ++i) {
        check_near(dst[i], expected[i], 0.0f, "gaussian radius=0 clamp idx=" + std::to_string(i));
    }
    // Negative radius treated as radius=0
    std::fill(dst.begin(), dst.end(), -1.0f);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src.data(), dst.data(), 2, 3, -4, 2.0f, true);
    for (size_t i = 0; i < src.size(); ++i) {
        check_near(dst[i], expected[i], 0.0f, "gaussian radius<0 clamp idx=" + std::to_string(i));
    }

    // Constant field invariance
    constexpr int32_t H = 8, W = 11;
    const std::vector<float> const_in(static_cast<size_t>(H * W), 0.37f);
    std::vector<float> const_out(static_cast<size_t>(H * W), 0.0f);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(const_in.data(), const_out.data(), H, W, 3, 1.5f, false);
    for (size_t i = 0; i < const_out.size(); ++i) {
        check_near(const_out[i], 0.37f, 1e-6f, "gaussian constant field idx=" + std::to_string(i));
    }
}

void test_gaussian_feather_matches_naive_2d() {
    constexpr int32_t H = 9;
    constexpr int32_t W = 13;
    constexpr int32_t R = 3;
    constexpr float kSigma = 1.4f;
    std::vector<float> src(static_cast<size_t>(H * W), 0.0f);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const float v = std::sin(0.7f * y + 0.3f * x) * 0.6f + 0.5f;
            src[static_cast<size_t>(y * W + x)] = v; // intentionally includes values outside [0, 1]
        }
    }

    std::vector<float> got(static_cast<size_t>(H * W), 0.0f);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src.data(), got.data(), H, W, R, kSigma, false);

    // Direct non-separable 2D Gaussian convolution oracle
    const float inv_2s2 = 1.0f / (2.0f * kSigma * kSigma);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            double sum = 0.0;
            double wsum = 0.0;
            for (int32_t dy = -R; dy <= R; ++dy) {
                const int32_t sy = std::clamp(y + dy, 0, H - 1);
                for (int32_t dx = -R; dx <= R; ++dx) {
                    const int32_t sx = std::clamp(x + dx, 0, W - 1);
                    const double w = std::exp(-static_cast<double>(dx * dx + dy * dy) * inv_2s2);
                    const double val = std::clamp(src[static_cast<size_t>(sy * W + sx)], 0.0f, 1.0f);
                    sum += w * val;
                    wsum += w;
                }
            }
            const float expected = std::clamp(static_cast<float>(sum / wsum), 0.0f, 1.0f);
            check_near(got[static_cast<size_t>(y * W + x)], expected, 1e-5f,
                       "gaussian vs 2D oracle y=" + std::to_string(y) + " x=" + std::to_string(x));
        }
    }
}

void test_gaussian_feather_preserve_zero_guard() {
    constexpr int32_t H = 11;
    constexpr int32_t W = 11;
    constexpr int32_t R = 2;
    constexpr float kSigma = 1.2f;
    std::vector<float> src(static_cast<size_t>(H * W), 0.0f);

    // Solid 5x5 square of 1.0f in center, with one 0.0f hole at (5,5) and a negative value at (2,5)
    for (int32_t y = 3; y <= 7; ++y) {
        for (int32_t x = 3; x <= 7; ++x) {
            src[static_cast<size_t>(y * W + x)] = 1.0f;
        }
    }
    src[static_cast<size_t>(5 * W + 5)] = 0.0f;   // interior zero hole
    src[static_cast<size_t>(2 * W + 5)] = -0.25f; // negative zero-guarded border pixel

    std::vector<float> unguarded(static_cast<size_t>(H * W), -1.0f);
    std::vector<float> guarded(static_cast<size_t>(H * W), -1.0f);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src.data(), unguarded.data(), H, W, R, kSigma, false);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src.data(), guarded.data(), H, W, R, kSigma, true);

    // Unguarded hole & border bleed must be strictly > 0
    check_true(unguarded[static_cast<size_t>(5 * W + 5)] > 0.1f, "unguarded interior zero hole bleeds > 0");
    check_true(unguarded[static_cast<size_t>(2 * W + 5)] > 0.01f, "unguarded negative border bleeds > 0");

    // Guarded: EVERY pixel with src <= 0.0f MUST be strictly 0.0f
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            if (src[idx] <= 0.0f) {
                check_true(guarded[idx] == 0.0f,
                           "preserve_zero_guard strict 0.0f at y=" + std::to_string(y) +
                           " x=" + std::to_string(x));
            } else {
                check_near(guarded[idx], unguarded[idx], 0.0f,
                           "preserve_zero_guard matches unguarded on positive src y=" +
                           std::to_string(y) + " x=" + std::to_string(x));
                check_true(guarded[idx] > 0.0f && guarded[idx] <= 1.0f,
                           "guarded positive pixel stays in (0, 1]");
            }
        }
    }

    // In-place aliasing with preserve_zero_guard
    std::vector<float> inplace = src;
    r9700::kernels::gaussian_feather_2d_fp32_cpu(inplace.data(), inplace.data(), H, W, R, kSigma, true);
    for (size_t i = 0; i < guarded.size(); ++i) {
        check_near(inplace[i], guarded[i], 0.0f, "gaussian inplace matches out-of-place idx=" + std::to_string(i));
    }
}

void test_gaussian_feather_edge_cases() {
    // sigma <= 0 fallback & radius > dim
    const std::vector<float> src1 = {0.0f, 1.0f, 0.0f};
    std::vector<float> dst1(3, -1.0f);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src1.data(), dst1.data(), 1, 3, 5, 0.0f, false);
    for (size_t i = 0; i < 3; ++i) {
        check_true(std::isfinite(dst1[i]) && dst1[i] >= 0.0f && dst1[i] <= 1.0f,
                   "gaussian 1x3 sigma=0 finite in [0,1]");
    }
    check_near(dst1[0], dst1[2], 1e-6f, "gaussian 1x3 symmetry");

    // 1x1 shape
    const float one = 0.6f;
    float out_one = -1.0f;
    r9700::kernels::gaussian_feather_2d_fp32_cpu(&one, &out_one, 1, 1, 4, 1.5f, true);
    check_near(out_one, 0.6f, 1e-6f, "gaussian 1x1 invariance");

    // Zero / negative dimensions & null safety
    std::vector<float> sentinel = {3.14f, -2.71f};
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src1.data(), sentinel.data(), 0, 3, 2, 1.0f, false);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src1.data(), sentinel.data(), 3, 0, 2, 1.0f, false);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src1.data(), sentinel.data(), -2, 3, 2, 1.0f, false);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(nullptr, sentinel.data(), 1, 3, 2, 1.0f, false);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(src1.data(), nullptr, 1, 3, 2, 1.0f, false);
    check_true(sentinel[0] == 3.14f && sentinel[1] == -2.71f, "gaussian zero/null safety");
}

} // namespace

int main() {
    test_lerp_mask_basic_and_clamp();
    test_lerp_mask_broadcast_and_inplace();
    test_lerp_mask_zero_and_null_safety();
    test_temporal_blend();
    test_gaussian_feather_radius0_and_constants();
    test_gaussian_feather_matches_naive_2d();
    test_gaussian_feather_preserve_zero_guard();
    test_gaussian_feather_edge_cases();

    if (g_failures != 0) {
        std::cerr << "[TEST_TENSOR_BLEND_CPU] FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[TEST_TENSOR_BLEND_CPU] ALL PASS\n";
    return 0;
}

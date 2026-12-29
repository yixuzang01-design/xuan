#include "kernels/tensor_blend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        const float _a = (actual);                                             \
        const float _e = (expected);                                           \
        if (!(std::fabs(_a - _e) <= (tol))) {                                  \
            std::fprintf(stderr,                                               \
                         "[FAIL] %s:%d: %s (actual=%.8g expected=%.8g tol=%.3g)\n", \
                         __FILE__, __LINE__, (msg), _a, _e, (tol));            \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

float clamp01_ref(float x) {
    if (!(x > 0.0f)) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return x;
}

// Independent naive 2D (non-separable) Gaussian reference for verifying separability.
std::vector<float> naive_gaussian_2d_ref(
    const std::vector<float>& src,
    int32_t H,
    int32_t W,
    int32_t radius,
    float sigma,
    bool preserve_zero_guard)
{
    std::vector<float> dst(static_cast<size_t>(H) * static_cast<size_t>(W), 0.0f);
    if (radius <= 0) {
        for (size_t i = 0; i < src.size(); ++i) dst[i] = clamp01_ref(src[i]);
        return dst;
    }
    const float eff_sigma = (sigma > 0.0f)
        ? sigma
        : std::fmax(static_cast<float>(radius) / 3.0f, 1e-3f);
    const double inv_2s2 = 1.0 / (2.0 * static_cast<double>(eff_sigma) * static_cast<double>(eff_sigma));

    std::vector<double> w1d(static_cast<size_t>(2 * radius + 1), 0.0);
    double sum1d = 0.0;
    for (int32_t d = -radius; d <= radius; ++d) {
        const double w = std::exp(-static_cast<double>(d * d) * inv_2s2);
        w1d[static_cast<size_t>(d + radius)] = w;
        sum1d += w;
    }
    const double inv_sum2d = 1.0 / (sum1d * sum1d);

    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            if (preserve_zero_guard && src[idx] <= 0.0f) {
                dst[idx] = 0.0f;
                continue;
            }
            double acc = 0.0;
            for (int32_t dy = -radius; dy <= radius; ++dy) {
                const int32_t yy = std::min(std::max(y + dy, 0), H - 1);
                const double wy = w1d[static_cast<size_t>(dy + radius)];
                for (int32_t dx = -radius; dx <= radius; ++dx) {
                    const int32_t xx = std::min(std::max(x + dx, 0), W - 1);
                    const double wx = w1d[static_cast<size_t>(dx + radius)];
                    const float sv = clamp01_ref(
                        src[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)]);
                    acc += (wy * wx) * static_cast<double>(sv);
                }
            }
            dst[idx] = clamp01_ref(static_cast<float>(acc * inv_sum2d));
        }
    }
    return dst;
}

void test_lerp_mask_same_and_clamp() {
    const std::vector<float> a = {10.0f, -4.0f, 3.5f, 8.0f, 1.0f, 2.0f, 5.0f, 7.0f};
    const std::vector<float> b = {2.0f,   6.0f, 1.5f, 0.0f, 9.0f, 4.0f, 1.0f, 3.0f};
    const std::vector<float> mask = {
        0.0f, 1.0f, 0.5f, 0.25f, -0.5f, 1.75f, -0.0f, std::numeric_limits<float>::quiet_NaN()
    };
    std::vector<float> out(a.size(), -999.0f);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(
        a.data(), b.data(), mask.data(), out.data(),
        static_cast<int64_t>(a.size()), static_cast<int64_t>(mask.size()));

    for (size_t i = 0; i < a.size(); ++i) {
        const float m = clamp01_ref(mask[i]);
        const float expected = m * a[i] + (1.0f - m) * b[i];
        CHECK_NEAR(out[i], expected, 1e-6f, "lerp same-shape mismatch");
    }
    // Explicit clamp checks
    CHECK_NEAR(out[4], b[4], 1e-6f, "negative mask must clamp to 0");
    CHECK_NEAR(out[5], a[5], 1e-6f, "mask>1 must clamp to 1");
    CHECK_NEAR(out[7], b[7], 1e-6f, "NaN mask must clamp to 0");
}

void test_lerp_mask_broadcast() {
    // 1. Scalar broadcast (mask_numel == 1)
    {
        constexpr int64_t N = 19;
        std::vector<float> a(N), b(N), out(N, 0.0f);
        for (int64_t i = 0; i < N; ++i) {
            a[static_cast<size_t>(i)] = static_cast<float>(i) * 0.5f - 3.0f;
            b[static_cast<size_t>(i)] = static_cast<float>(N - i) * 0.25f;
        }
        const float m = 0.3f;
        r9700::kernels::tensor_lerp_mask_fp32_cpu(a.data(), b.data(), &m, out.data(), N, 1);
        for (int64_t i = 0; i < N; ++i) {
            const float exp = m * a[static_cast<size_t>(i)] + (1.0f - m) * b[static_cast<size_t>(i)];
            CHECK_NEAR(out[static_cast<size_t>(i)], exp, 1e-6f, "scalar broadcast lerp mismatch");
        }
    }

    // 2. Divisible broadcast: [C=4, spatial=17] with mask_numel=17
    {
        constexpr int64_t C = 4;
        constexpr int64_t S = 17;
        constexpr int64_t N = C * S;
        std::vector<float> a(N), b(N), mask(S), out(N, 0.0f);
        for (int64_t i = 0; i < N; ++i) {
            a[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.37f);
            b[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.21f);
        }
        for (int64_t s = 0; s < S; ++s) {
            // Include out-of-range values to test broadcast clamping
            mask[static_cast<size_t>(s)] = -0.2f + 1.4f * static_cast<float>(s) / static_cast<float>(S - 1);
        }
        r9700::kernels::tensor_lerp_mask_fp32_cpu(a.data(), b.data(), mask.data(), out.data(), N, S);
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t s = 0; s < S; ++s) {
                const size_t idx = static_cast<size_t>(c * S + s);
                const float m = clamp01_ref(mask[static_cast<size_t>(s)]);
                const float exp = m * a[idx] + (1.0f - m) * b[idx];
                CHECK_NEAR(out[idx], exp, 1e-6f, "divisible broadcast lerp mismatch");
            }
        }

        // Verify in-place out == a matches out-of-place
        std::vector<float> a_inplace = a;
        r9700::kernels::tensor_lerp_mask_fp32_cpu(
            a_inplace.data(), b.data(), mask.data(), a_inplace.data(), N, S);
        for (int64_t i = 0; i < N; ++i) {
            CHECK_NEAR(a_inplace[static_cast<size_t>(i)], out[static_cast<size_t>(i)], 0.0f,
                       "in-place lerp mismatch");
        }
    }

    // 3. Non-dividing wraparound (numel % mask_numel != 0)
    {
        constexpr int64_t N = 23;
        constexpr int64_t M = 5;
        std::vector<float> a(N, 2.0f), b(N, -2.0f), out(N, 0.0f);
        const std::vector<float> mask = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
        r9700::kernels::tensor_lerp_mask_fp32_cpu(a.data(), b.data(), mask.data(), out.data(), N, M);
        for (int64_t i = 0; i < N; ++i) {
            const float m = mask[static_cast<size_t>(i % M)];
            const float exp = m * 2.0f + (1.0f - m) * (-2.0f);
            CHECK_NEAR(out[static_cast<size_t>(i)], exp, 1e-6f, "modulo broadcast lerp mismatch");
        }
    }
}

void test_temporal_blend_cosine() {
    constexpr int32_t C = 4;
    constexpr int32_t T = 9;
    constexpr int64_t S = 37;
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T) * static_cast<size_t>(S);

    std::vector<float> prev(total), next(total), out(total, -123.0f);
    for (size_t i = 0; i < total; ++i) {
        prev[i] = static_cast<float>((i * 13) % 97) * 0.05f - 2.0f;
        next[i] = static_cast<float>((i * 29) % 89) * 0.07f + 1.0f;
    }

    // Cosine ramp with exact endpoints w[0]=0, w[T-1]=1
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> weights_t(static_cast<size_t>(T), 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        const double frac = static_cast<double>(t) / static_cast<double>(T - 1);
        weights_t[static_cast<size_t>(t)] = static_cast<float>(0.5 * (1.0 - std::cos(kPi * frac)));
    }
    weights_t[0] = 0.0f;
    weights_t[static_cast<size_t>(T - 1)] = 1.0f;

    r9700::kernels::tensor_temporal_blend_fp32_cpu(
        prev.data(), next.data(), weights_t.data(), out.data(), C, T, S);

    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < T; ++t) {
            const float w = weights_t[static_cast<size_t>(t)];
            for (int64_t s = 0; s < S; ++s) {
                const size_t idx = static_cast<size_t>((static_cast<int64_t>(c) * T + t) * S + s);
                const float exp = (1.0f - w) * prev[idx] + w * next[idx];
                CHECK_NEAR(out[idx], exp, 1e-6f, "temporal cosine blend mismatch");
                if (t == 0) {
                    CHECK_NEAR(out[idx], prev[idx], 1e-6f, "temporal t=0 must match prev");
                }
                if (t == T - 1) {
                    CHECK_NEAR(out[idx], next[idx], 1e-6f, "temporal t=T-1 must match next");
                }
            }
        }
    }
    // Midpoint t=4 has w=0.5
    CHECK_NEAR(weights_t[4], 0.5f, 1e-6f, "cosine midpoint weight must be 0.5");
}

void test_gaussian_feather_radius0() {
    constexpr int32_t H = 8;
    constexpr int32_t W = 10;
    std::vector<float> src(static_cast<size_t>(H * W));
    for (int32_t i = 0; i < H * W; ++i) {
        src[static_cast<size_t>(i)] = -0.3f + 1.6f * static_cast<float>(i) / static_cast<float>(H * W - 1);
    }
    src[0] = -0.0f;
    src[1] = 0.0f;
    src[2] = std::numeric_limits<float>::quiet_NaN();

    for (bool guard : {false, true}) {
        for (int32_t radius : {0, -5}) {
            std::vector<float> dst(src.size(), -7.0f);
            r9700::kernels::gaussian_feather_2d_fp32_cpu(
                src.data(), dst.data(), H, W, radius, 0.0f, guard);
            for (size_t i = 0; i < src.size(); ++i) {
                const float exp = clamp01_ref(src[i]);
                CHECK_NEAR(dst[i], exp, 0.0f, "radius<=0 must copy clamped to [0,1]");
                if (src[i] <= 0.0f) {
                    CHECK(dst[i] == 0.0f && !std::signbit(dst[i]), "radius<=0 zero must be +0.0f");
                }
            }
        }
    }
}

void test_gaussian_feather_radii_and_zero_guard() {
    constexpr int32_t H = 48;
    constexpr int32_t W = 64;
    std::vector<float> src(static_cast<size_t>(H * W), 0.0f);
    // Symmetric centered active rectangle [14..33] x [18..45]
    for (int32_t y = 14; y < 34; ++y) {
        for (int32_t x = 18; x < 46; ++x) {
            src[static_cast<size_t>(y * W + x)] = 1.0f;
        }
    }
    // Carve a symmetric zero/negative hole in the center [22..25] x [30..33]
    for (int32_t y = 22; y < 26; ++y) {
        for (int32_t x = 30; x < 34; ++x) {
            src[static_cast<size_t>(y * W + x)] = (x == 30) ? -0.25f : 0.0f;
        }
    }
    // Put a -0.0f pixel right on the outer boundary of the active rectangle
    src[static_cast<size_t>(13 * W + 32)] = -0.0f;

    // 1. Constant mask preservation check for radius=4 and radius=16
    for (int32_t radius : {4, 16}) {
        for (float val : {0.0f, 0.37f, 1.0f}) {
            std::vector<float> flat(static_cast<size_t>(H * W), val);
            std::vector<float> out(flat.size(), -1.0f);
            r9700::kernels::gaussian_feather_2d_fp32_cpu(
                flat.data(), out.data(), H, W, radius, 0.0f, false);
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK_NEAR(out[i], val, 1e-5f, "constant mask must remain constant");
            }
        }
    }

    // 2. Compare radius=4 and radius=16 (with auto sigma and explicit sigma) against naive 2D ref
    std::vector<float> out_r4_noguard, out_r16_noguard;
    for (int32_t radius : {4, 16}) {
        const float sigma = (radius == 4) ? 1.5f : 0.0f; // test both explicit and auto sigma
        for (bool guard : {false, true}) {
            std::vector<float> dst(src.size(), -1.0f);
            r9700::kernels::gaussian_feather_2d_fp32_cpu(
                src.data(), dst.data(), H, W, radius, sigma, guard);
            const std::vector<float> ref = naive_gaussian_2d_ref(src, H, W, radius, sigma, guard);

            float max_diff = 0.0f;
            int32_t leaked_zeros = 0;
            int32_t positive_outside = 0;
            int32_t softened_inside = 0;

            for (int32_t y = 0; y < H; ++y) {
                for (int32_t x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y * W + x);
                    CHECK(dst[idx] >= 0.0f && dst[idx] <= 1.0f, "feathered output out of [0,1]");
                    const float d = std::fabs(dst[idx] - ref[idx]);
                    if (d > max_diff) max_diff = d;

                    if (src[idx] <= 0.0f) {
                        if (guard) {
                            if (!(dst[idx] == 0.0f && !std::signbit(dst[idx]))) {
                                ++leaked_zeros;
                            }
                        } else if (dst[idx] > 1e-6f) {
                            ++positive_outside;
                        }
                    } else {
                        if (dst[idx] > 0.0f && dst[idx] < 0.99f) {
                            ++softened_inside;
                        }
                    }
                }
            }

            CHECK(max_diff <= 1e-5f, "separable gaussian differs from naive 2D reference");
            if (guard) {
                CHECK(leaked_zeros == 0, "preserve_zero_guard failed: src<=0 leaked non-zero");
                CHECK(softened_inside > 0, "preserve_zero_guard must still soften interior boundary");
            } else {
                CHECK(positive_outside > 0, "unguarded feathering must bleed into adjacent zeros");
            }

            // In-place (src == dst) must match out-of-place bit-for-bit
            std::vector<float> inplace = src;
            r9700::kernels::gaussian_feather_2d_fp32_cpu(
                inplace.data(), inplace.data(), H, W, radius, sigma, guard);
            for (size_t i = 0; i < dst.size(); ++i) {
                CHECK(inplace[i] == dst[i], "in-place gaussian feather mismatch");
            }

            if (!guard && radius == 4) out_r4_noguard = dst;
            if (!guard && radius == 16) out_r16_noguard = dst;
        }
    }

    // 3. Wider radius=16 must spread further into exterior than radius=4
    const size_t far_idx = static_cast<size_t>(24 * W + 10); // 8 px outside left edge x=18
    CHECK(out_r16_noguard[far_idx] > out_r4_noguard[far_idx] + 1e-3f,
          "radius=16 should feather further than radius=4");

    // 4. Exact 2D symmetry check on a clean symmetric mask
    {
        std::vector<float> sym(static_cast<size_t>(H * W), 0.0f);
        for (int32_t y = 16; y < 32; ++y) {
            for (int32_t x = 20; x < 44; ++x) {
                sym[static_cast<size_t>(y * W + x)] = 1.0f;
            }
        }
        std::vector<float> dst(sym.size(), 0.0f);
        r9700::kernels::gaussian_feather_2d_fp32_cpu(
            sym.data(), dst.data(), H, W, 16, 4.0f, true);
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < W; ++x) {
                const float v = dst[static_cast<size_t>(y * W + x)];
                const float vx = dst[static_cast<size_t>(y * W + (W - 1 - x))];
                const float vy = dst[static_cast<size_t>((H - 1 - y) * W + x)];
                CHECK_NEAR(v, vx, 1e-6f, "horizontal symmetry violated");
                CHECK_NEAR(v, vy, 1e-6f, "vertical symmetry violated");
            }
        }
    }
}

void test_boundary_and_edge_cases() {
    // Sentinel buffer must remain untouched on invalid/zero-size calls
    constexpr float kSentinel = 42.5f;
    std::vector<float> sentinel(8, kSentinel);
    const std::vector<float> dummy(8, 1.0f);

    // Lerp invalid inputs
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 0, 1);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), -4, 1);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 4, 0);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(nullptr, dummy.data(), dummy.data(), sentinel.data(), 4, 1);
    r9700::kernels::tensor_lerp_mask_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), nullptr, 4, 1);

    // Temporal blend invalid inputs
    r9700::kernels::tensor_temporal_blend_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 0, 2, 2);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 2, 0, 2);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(dummy.data(), dummy.data(), dummy.data(), sentinel.data(), 2, 2, 0);
    r9700::kernels::tensor_temporal_blend_fp32_cpu(nullptr, dummy.data(), dummy.data(), sentinel.data(), 1, 1, 1);

    // Gaussian feather invalid inputs
    r9700::kernels::gaussian_feather_2d_fp32_cpu(dummy.data(), sentinel.data(), 0, 4, 4, 1.0f, true);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(dummy.data(), sentinel.data(), 4, 0, 4, 1.0f, true);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(nullptr, sentinel.data(), 2, 2, 4, 1.0f, true);
    r9700::kernels::gaussian_feather_2d_fp32_cpu(dummy.data(), nullptr, 2, 2, 4, 1.0f, true);

    for (float v : sentinel) {
        CHECK(v == kSentinel, "invalid call modified output sentinel");
    }

    // 1x1 mask with large radius (radius > max(H, W))
    {
        const float src1 = 0.6f;
        float dst1 = -1.0f;
        r9700::kernels::gaussian_feather_2d_fp32_cpu(&src1, &dst1, 1, 1, 16, 4.0f, true);
        CHECK_NEAR(dst1, 0.6f, 1e-5f, "1x1 positive mask must preserve value");

        const float src0 = 0.0f;
        r9700::kernels::gaussian_feather_2d_fp32_cpu(&src0, &dst1, 1, 1, 16, 4.0f, true);
        CHECK(dst1 == 0.0f && !std::signbit(dst1), "1x1 zero mask must stay +0.0f");
    }

    // Thin 1x7 and 7x1 strips with radius=16 > length (heavy edge clamping)
    {
        const std::vector<float> strip = {0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f};
        std::vector<float> dst_h(7, -1.0f), dst_v(7, -1.0f);
        r9700::kernels::gaussian_feather_2d_fp32_cpu(strip.data(), dst_h.data(), 1, 7, 16, 3.0f, true);
        r9700::kernels::gaussian_feather_2d_fp32_cpu(strip.data(), dst_v.data(), 7, 1, 16, 3.0f, true);
        const std::vector<float> ref_h = naive_gaussian_2d_ref(strip, 1, 7, 16, 3.0f, true);
        for (size_t i = 0; i < 7; ++i) {
            CHECK_NEAR(dst_h[i], ref_h[i], 1e-5f, "1x7 strip feather mismatch");
            CHECK_NEAR(dst_h[i], dst_v[i], 1e-6f, "1x7 vs 7x1 transpose mismatch");
            if (strip[i] <= 0.0f) {
                CHECK(dst_h[i] == 0.0f, "strip zero guard violated");
            }
        }
    }
}

} // namespace

int main() {
    test_lerp_mask_same_and_clamp();
    test_lerp_mask_broadcast();
    test_temporal_blend_cosine();
    test_gaussian_feather_radius0();
    test_gaussian_feather_radii_and_zero_guard();
    test_boundary_and_edge_cases();

    if (g_failures == 0) {
        std::printf("[PASS] test_tensor_blend_cpu: all 6 test suites passed (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_tensor_blend_cpu: %d failure(s)\n", g_failures);
    return 1;
}

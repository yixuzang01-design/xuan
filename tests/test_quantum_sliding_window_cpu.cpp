#include "app/h3_twopass_orchestrator.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace r9700::app;

int g_failures = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                            \
    do {                                                                                  \
        const double _a = static_cast<double>(actual);                                    \
        const double _e = static_cast<double>(expected);                                  \
        if (!(std::fabs(_a - _e) <= static_cast<double>(tol))) {                          \
            std::fprintf(stderr,                                                          \
                         "[FAIL] %s:%d: %s (got %.8g, expected %.8g, tol %.3g)\n",        \
                         __FILE__, __LINE__, (msg), _a, _e, static_cast<double>(tol));    \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

void verify_partition_of_unity(
    const std::vector<TemporalSlidingWindow>& windows,
    int32_t total_t,
    const char* label) {
    CHECK(!windows.empty(), label);
    std::vector<double> wsum(static_cast<size_t>(total_t), 0.0);
    for (const auto& w : windows) {
        CHECK(w.t_start >= 0 && w.t_end <= total_t && w.valid_len() > 0, label);
        CHECK(static_cast<int32_t>(w.weights.size()) == w.valid_len(), label);
        for (int32_t lt = 0; lt < w.valid_len(); ++lt) {
            const float wt = w.weights[static_cast<size_t>(lt)];
            CHECK(std::isfinite(wt) && wt >= 0.0f && wt <= 1.0f + 1e-6f, label);
            wsum[static_cast<size_t>(w.t_start + lt)] += static_cast<double>(wt);
        }
    }
    for (int32_t t = 0; t < total_t; ++t) {
        CHECK_NEAR(wsum[static_cast<size_t>(t)], 1.0, 1e-5, label);
    }
}

void test_period5_av_locked_stride() {
    CHECK(!is_period5_av_locked_stride(-15), "negative stride rejected");
    CHECK(!is_period5_av_locked_stride(0), "zero stride rejected");
    CHECK(!is_period5_av_locked_stride(42), "stride=42 not period-5 locked");
    CHECK(!is_period5_av_locked_stride(50), "stride=50 not period-5 locked");
    CHECK(is_period5_av_locked_stride(15), "stride=15 period-5 locked");
    CHECK(is_period5_av_locked_stride(30), "stride=30 period-5 locked");
    CHECK(is_period5_av_locked_stride(45), "stride=45 period-5 locked");
    CHECK(is_period5_av_locked_stride(60), "stride=60 period-5 locked");
}

void test_481f_track_a_4w_parity() {
    constexpr int32_t kT481 = 142;
    const auto legacy = build_long_take_b2_windows(kT481, kLongTakeB2WindowLatentT, kLongTakeB2OverlapLatentT);
    B2SlidingWindowPlanConfig cfg{};
    cfg.window_t = kLongTakeB2WindowLatentT;
    cfg.overlap_t = kLongTakeB2OverlapLatentT;
    cfg.enforce_period5_lock = false;
    cfg.allow_362f_windowed = false;
    std::string err;
    const auto v2 = build_long_take_b2_windows_v2(kT481, cfg, &err);
    CHECK(err.empty(), "481f Track A 4W err empty");
    CHECK(v2.size() == 4, "481f Track A 4W count == 4");
    CHECK(v2.size() == legacy.size(), "481f Track A 4W matches legacy count");
    if (v2.size() == 4 && legacy.size() == 4) {
        const int32_t exp_starts[4] = {0, 42, 84, 126};
        const int32_t exp_ends[4] = {57, 99, 141, 142};
        for (size_t i = 0; i < 4; ++i) {
            CHECK(v2[i].t_start == exp_starts[i] && v2[i].t_end == exp_ends[i], "481f 4W exact bounds");
            CHECK(v2[i].t_start == legacy[i].t_start && v2[i].t_end == legacy[i].t_end, "481f 4W matches legacy bounds");
            CHECK(v2[i].weights.size() == legacy[i].weights.size(), "481f 4W weights size match");
            for (size_t j = 0; j < v2[i].weights.size(); ++j) {
                CHECK_NEAR(v2[i].weights[j], legacy[i].weights[j], 1e-7, "481f 4W bit-exact weights");
            }
        }
    }
    verify_partition_of_unity(v2, kT481, "481f Track A 4W PoU");
}

void test_481f_track_a_plus_3w_locked() {
    constexpr int32_t kT481 = 142;
    B2SlidingWindowPlanConfig cfg{};
    cfg.window_t = kLongTakeB2WindowLatentT;        // 57
    cfg.overlap_t = kLongTakeB2OverlapLockedT;      // 12 -> stride=45 (45 % 15 == 0)
    cfg.enforce_period5_lock = true;
    cfg.allow_362f_windowed = false;
    std::string err;
    const auto w = build_long_take_b2_windows_v2(kT481, cfg, &err);
    CHECK(err.empty(), "481f 3W-Locked err empty");
    CHECK(w.size() == 3, "481f 3W-Locked count == 3");
    if (w.size() == 3) {
        CHECK(w[0].t_start == 0 && w[0].t_end == 57, "3W-Locked w0=[0,57)");
        CHECK(w[1].t_start == 45 && w[1].t_end == 102, "3W-Locked w1=[45,102)");
        CHECK(w[2].t_start == 90 && w[2].t_end == 142, "3W-Locked w2=[90,142)");
        for (size_t i = 0; i < w.size(); ++i) {
            CHECK((w[i].t_start % 15) == 0, "3W-Locked t_start multiple of 15");
        }
    }
    verify_partition_of_unity(w, kT481, "481f 3W-Locked PoU");
}

void test_362f_default_and_windowed() {
    constexpr int32_t kT362 = 107;
    {
        B2SlidingWindowPlanConfig cfg{};
        cfg.window_t = kLongTakeB2WindowLatentT;
        cfg.overlap_t = kLongTakeB2OverlapLatentT;
        cfg.allow_362f_windowed = false;
        std::string err;
        const auto w = build_long_take_b2_windows_v2(kT362, cfg, &err);
        CHECK(err.empty(), "362f default err empty");
        CHECK(w.size() == 1 && w[0].t_start == 0 && w[0].t_end == kT362, "362f default single global window");
        verify_partition_of_unity(w, kT362, "362f default PoU");
    }
    {
        B2SlidingWindowPlanConfig cfg{};
        cfg.window_t = kLongTakeB2Window362fLatentT;    // 62
        cfg.overlap_t = kLongTakeB2Overlap362fLatentT;  // 17 -> stride=45
        cfg.enforce_period5_lock = true;
        cfg.allow_362f_windowed = true;
        std::string err;
        const auto w = build_long_take_b2_windows_v2(kT362, cfg, &err);
        CHECK(err.empty(), "362f --b2-windowed-362f err empty");
        CHECK(w.size() == 2, "362f --b2-windowed-362f count == 2");
        if (w.size() == 2) {
            CHECK(w[0].t_start == 0 && w[0].t_end == 62, "362f w0=[0,62)");
            CHECK(w[1].t_start == 45 && w[1].t_end == 107, "362f w1=[45,107)");
            CHECK(w[0].valid_len() == 62 && w[1].valid_len() == 62, "362f equal window length 62");
            CHECK((w[1].t_start - w[0].t_start) == 45, "362f stride == 45");
        }
        verify_partition_of_unity(w, kT362, "362f --b2-windowed-362f PoU");
    }
}

void test_period5_lock_and_veto21_guards() {
    constexpr int32_t kT481 = 142;
    // Red-team Veto #21: O=7 must be rejected when enforce_period5_lock=true (even if stride % 15 == 0)
    {
        B2SlidingWindowPlanConfig cfg{};
        cfg.window_t = 52;
        cfg.overlap_t = kLongTakeB2OverlapDraftT; // 7 -> stride=45, but O < 12 forbidden in Track A+
        cfg.enforce_period5_lock = true;
        std::string err;
        const auto w = build_long_take_b2_windows_v2(kT481, cfg, &err);
        CHECK(w.empty() && !err.empty(), "Veto #21 rejects O=7 under enforce_period5_lock");
    }
    // Standard W=57, O=7 (stride=50) must also be rejected when enforce_period5_lock=true
    {
        B2SlidingWindowPlanConfig cfg{};
        cfg.window_t = kLongTakeB2WindowLatentT;
        cfg.overlap_t = kLongTakeB2OverlapDraftT; // 7
        cfg.enforce_period5_lock = true;
        std::string err;
        const auto w = build_long_take_b2_windows_v2(kT481, cfg, &err);
        CHECK(w.empty() && !err.empty(), "Veto #21 rejects W=57,O=7 under enforce_period5_lock");
    }
    // Non-period5 stride (W=57, O=15 -> stride=42) must be rejected when enforce_period5_lock=true
    {
        B2SlidingWindowPlanConfig cfg{};
        cfg.window_t = kLongTakeB2WindowLatentT;
        cfg.overlap_t = kLongTakeB2OverlapLatentT; // 15 -> stride=42
        cfg.enforce_period5_lock = true;
        std::string err;
        const auto w = build_long_take_b2_windows_v2(kT481, cfg, &err);
        CHECK(w.empty() && !err.empty(), "enforce_period5_lock rejects stride=42");
    }
    // Draft-only O=7 with enforce_period5_lock=false is allowed
    {
        B2SlidingWindowPlanConfig cfg{};
        cfg.window_t = kLongTakeB2WindowLatentT;
        cfg.overlap_t = kLongTakeB2OverlapDraftT; // 7 -> stride=50
        cfg.enforce_period5_lock = false;
        std::string err;
        const auto w = build_long_take_b2_windows_v2(kT481, cfg, &err);
        CHECK(err.empty() && w.size() == 3, "Draft O=7 allowed when enforce_period5_lock=false");
        verify_partition_of_unity(w, kT481, "Draft O=7 PoU");
    }
}

void test_blend_multidiffusion_accuracy_and_device_equivalence() {
    constexpr int32_t C = 4;
    constexpr int32_t T = 142;
    constexpr int32_t H = 3;
    constexpr int32_t W = 5;
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t total_numel = static_cast<size_t>(C) * static_cast<size_t>(T) * hw;

    B2SlidingWindowPlanConfig cfg{};
    cfg.window_t = kLongTakeB2WindowLatentT;
    cfg.overlap_t = kLongTakeB2OverlapLockedT; // 3W-Locked: [0,57), [45,102), [90,142)
    cfg.enforce_period5_lock = true;
    std::string err;
    const auto windows = build_long_take_b2_windows_v2(T, cfg, &err);
    CHECK(err.empty() && windows.size() == 3, "blend test 3W-Locked plan");

    // 1. Exact reconstruction of global smooth field via slice -> blend
    std::vector<float> ref_global(total_numel, 0.0f);
    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < T; ++t) {
            for (size_t p = 0; p < hw; ++p) {
                const size_t idx = (static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)) * hw + p;
                ref_global[idx] = static_cast<float>(c) * 1.25f + std::sin(0.07f * static_cast<float>(t)) - 0.1f * static_cast<float>(p);
            }
        }
    }

    std::vector<std::vector<float>> win_bufs(windows.size());
    std::vector<const float*> win_ptrs(windows.size(), nullptr);
    for (size_t m = 0; m < windows.size(); ++m) {
        const int32_t wlen = windows[m].valid_len();
        win_bufs[m].resize(static_cast<size_t>(C) * static_cast<size_t>(wlen) * hw);
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t lt = 0; lt < wlen; ++lt) {
                for (size_t p = 0; p < hw; ++p) {
                    const size_t src = (static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(windows[m].t_start + lt)) * hw + p;
                    const size_t dst = (static_cast<size_t>(c) * static_cast<size_t>(wlen) + static_cast<size_t>(lt)) * hw + p;
                    win_bufs[m][dst] = ref_global[src];
                }
            }
        }
        win_ptrs[m] = win_bufs[m].data();
    }

    std::vector<float> blended(total_numel, -999.0f);
    CHECK(blend_multidiffusion_velocities(windows, win_ptrs, blended.data(), C, T, H, W, &err), "blend exact field");
    for (size_t i = 0; i < total_numel; ++i) {
        CHECK_NEAR(blended[i], ref_global[i], 1e-5, "exact global field reconstruction");
    }

    // 2. Distinct per-window values: verify analytical Raised-Cosine blend & GPU-primitive accumulation equivalence
    for (size_t m = 0; m < windows.size(); ++m) {
        const float val = static_cast<float>(m + 1) * 10.0f;
        std::fill(win_bufs[m].begin(), win_bufs[m].end(), val);
    }
    CHECK(blend_multidiffusion_velocities(windows, win_ptrs, blended.data(), C, T, H, W, &err), "blend distinct windows");

    // Simulate device primitives: weighted_accum + normalize
    std::vector<float> sim_accum(total_numel, 0.0f);
    std::vector<float> inv_w_sum(static_cast<size_t>(T), 0.0f);
    for (const auto& w : windows) {
        for (int32_t lt = 0; lt < w.valid_len(); ++lt) {
            inv_w_sum[static_cast<size_t>(w.t_start + lt)] += w.weights[static_cast<size_t>(lt)];
        }
    }
    for (int32_t t = 0; t < T; ++t) {
        inv_w_sum[static_cast<size_t>(t)] = 1.0f / inv_w_sum[static_cast<size_t>(t)];
    }
    for (size_t m = 0; m < windows.size(); ++m) {
        const auto& w = windows[m];
        const int32_t wlen = w.valid_len();
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t lt = 0; lt < wlen; ++lt) {
                const float wt = w.weights[static_cast<size_t>(lt)];
                for (size_t p = 0; p < hw; ++p) {
                    const size_t src = (static_cast<size_t>(c) * static_cast<size_t>(wlen) + static_cast<size_t>(lt)) * hw + p;
                    const size_t dst = (static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(w.t_start + lt)) * hw + p;
                    sim_accum[dst] += wt * win_bufs[m][src];
                }
            }
        }
    }
    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < T; ++t) {
            const float iw = inv_w_sum[static_cast<size_t>(t)];
            for (size_t p = 0; p < hw; ++p) {
                const size_t dst = (static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)) * hw + p;
                sim_accum[dst] *= iw;
            }
        }
    }

    for (size_t i = 0; i < total_numel; ++i) {
        CHECK_NEAR(sim_accum[i], blended[i], 1e-5, "device accum+norm matches blend_multidiffusion_velocities");
    }
    // Verify monotonic transition across overlap [45, 57) from 10.0 to 20.0
    for (int32_t t = 45; t < 56; ++t) {
        const float v0 = blended[static_cast<size_t>(t) * hw];
        const float v1 = blended[static_cast<size_t>(t + 1) * hw];
        CHECK(v0 >= 10.0f - 1e-5f && v1 <= 20.0f + 1e-5f && v1 > v0, "monotonic overlap ramp [45,57)");
    }
}

} // namespace

int main() {
    test_period5_av_locked_stride();
    test_481f_track_a_4w_parity();
    test_481f_track_a_plus_3w_locked();
    test_362f_default_and_windowed();
    test_period5_lock_and_veto21_guards();
    test_blend_multidiffusion_accuracy_and_device_equivalence();
    if (g_failures == 0) {
        std::printf("[PASS] test_quantum_sliding_window_cpu: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_quantum_sliding_window_cpu: %d failures\n", g_failures);
    return 1;
}

#include "models/h3/h3_image_pipeline.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace r9700::models::h3;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool near_f32(float a, float b, float tol = 1e-6f) {
    return std::fabs(a - b) <= tol;
}

void test_default_6step_pdd_schedule() {
    H3PddScheduleConfig cfg{};
    cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    cfg.steps = 6;
    cfg.denoise = 1.0f;
    cfg.enable_dynamic_shift = false;

    H3PddSchedule sched;
    std::string err;
    CHECK(build_h3_pdd_image_schedule(cfg, 1920, 1088, sched, &err));
    CHECK(err.empty());
    CHECK(sched.full_steps == 6);
    CHECK(sched.active_steps == 6);
    CHECK(sched.start_step_index == 0);
    CHECK(!sched.dynamic_shift_applied);
    CHECK(sched.applied_shift == 1.0f);
    CHECK(sched.token_count == (1920 / 32) * (1088 / 32)); // 60 * 34 = 2040
    CHECK(sched.sigmas.size() == 7);
    for (size_t i = 0; i < 7; ++i) {
        CHECK(sched.sigmas[i] == kH3ImageDefaultPddSigmas[i]); // 0-ULP exact default preservation
    }
    CHECK(sched.steps.size() == 6);
    for (int32_t i = 0; i < 6; ++i) {
        const auto& st = sched.steps[static_cast<size_t>(i)];
        CHECK(st.step == i);
        CHECK(st.full_step_index == i);
        CHECK(st.pdd_head_start == i);
        CHECK(st.pdd_head_stop == i + 1);
        CHECK(st.dt > 0.0f);
        CHECK(near_f32(st.dt, st.sigma - st.sigma_next, 1e-7f));
    }
    // Verify reusable H3TimestepSchedule populated cleanly
    CHECK(sched.timestep_schedule.sigmas_v == sched.sigmas);
    CHECK(sched.timestep_schedule.step_maps.size() == 6);
    CHECK(!sched.timestep_schedule.unique_t.empty());
    for (const auto& sm : sched.timestep_schedule.step_maps) {
        CHECK(sm.idx_v >= 0);
        CHECK(sm.idx_vcond >= 0);
        CHECK(sm.t_a == AUDIO_COND_TIMESTEP);
        CHECK(sm.idx_a >= 0);
    }
}

void test_dynamic_resolution_shift() {
    H3PddScheduleConfig cfg{};
    cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    cfg.steps = 6;
    cfg.denoise = 1.0f;
    cfg.enable_dynamic_shift = true;
    cfg.mu_base = 1.0f;
    cfg.mu_max = 3.0f;
    cfg.ref_tokens_min = 1024;
    cfg.ref_tokens_max = 4096;

    // 1024x1024 => N_tok = 32 * 32 = 1024 => mu == mu_base == 1.0
    int32_t tok_low = 0;
    const float mu_low = compute_h3_image_dynamic_shift(cfg, 1024, 1024, &tok_low);
    CHECK(tok_low == 1024);
    CHECK(near_f32(mu_low, 1.0f, 1e-6f));

    // 2048x2048 => N_tok = 64 * 64 = 4096 => mu == mu_max == 3.0
    int32_t tok_hi = 0;
    const float mu_hi = compute_h3_image_dynamic_shift(cfg, 2048, 2048, &tok_hi);
    CHECK(tok_hi == 4096);
    CHECK(near_f32(mu_hi, 3.0f, 1e-6f));

    // 1920x1088 => N_tok = 60 * 34 = 2040 => mu = 1 + 2 * (2040 - 1024) / 3072
    H3PddSchedule sched;
    std::string err;
    CHECK(build_h3_pdd_image_schedule(cfg, 1920, 1088, sched, &err));
    CHECK(sched.dynamic_shift_applied);
    const float expected_mu = 1.0f + 2.0f * (2040.0f - 1024.0f) / 3072.0f;
    CHECK(near_f32(sched.applied_shift, expected_mu, 1e-5f));
    CHECK(sched.sigmas.front() == 1.0f);
    CHECK(sched.sigmas.back() == 0.0f);
    for (size_t i = 1; i < 6; ++i) {
        const float expected_s = time_snr_shift_f32(sched.applied_shift, kH3ImageDefaultPddSigmas[i]);
        CHECK(sched.sigmas[i] == expected_s);
        CHECK(sched.sigmas[i] > kH3ImageDefaultPddSigmas[i]); // mu > 1 shifts sigmas upward
        CHECK(sched.sigmas[i] < sched.sigmas[i - 1]);
    }
    // Head bank mapping remains 1-to-1 even under shift
    for (int32_t i = 0; i < 6; ++i) {
        CHECK(sched.steps[static_cast<size_t>(i)].pdd_head_start == i);
        CHECK(sched.steps[static_cast<size_t>(i)].pdd_head_stop == i + 1);
    }
}

void test_partial_denoise_truncation() {
    H3PddScheduleConfig cfg{};
    cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    cfg.steps = 6;
    cfg.denoise = 0.5f;
    cfg.enable_dynamic_shift = false;

    H3PddSchedule sched;
    std::string err;
    CHECK(build_h3_pdd_image_schedule(cfg, 1024, 1024, sched, &err));
    CHECK(sched.start_step_index == 3);
    CHECK(sched.active_steps == 3);
    CHECK(sched.sigmas.size() == 4);
    CHECK(sched.t_start == kH3ImageDefaultPddSigmas[3]); // 0.75f
    CHECK(sched.sigmas[0] == kH3ImageDefaultPddSigmas[3]);
    CHECK(sched.sigmas[1] == kH3ImageDefaultPddSigmas[4]);
    CHECK(sched.sigmas[2] == kH3ImageDefaultPddSigmas[5]);
    CHECK(sched.sigmas[3] == 0.0f);
    CHECK(sched.steps.size() == 3);
    for (int32_t i = 0; i < 3; ++i) {
        const auto& st = sched.steps[static_cast<size_t>(i)];
        CHECK(st.step == i);
        CHECK(st.full_step_index == 3 + i);
        CHECK(st.pdd_head_start == 3 + i);
        CHECK(st.pdd_head_stop == 4 + i);
    }
    CHECK(sched.timestep_schedule.step_maps.size() == 3);

    // Invalid denoise must fail
    cfg.denoise = 0.0f;
    CHECK(!build_h3_pdd_image_schedule(cfg, 1024, 1024, sched, &err));
    cfg.denoise = 1.2f;
    CHECK(!build_h3_pdd_image_schedule(cfg, 1024, 1024, sched, &err));
}

void test_pdd_head_bank_composition_0ulp() {
    constexpr int32_t P = 6;
    constexpr int32_t D = 4; // video_patch_dim
    constexpr int32_t H = 3; // hidden_size
    constexpr size_t W_ELEMS = static_cast<size_t>(D) * static_cast<size_t>(H);

    std::vector<float> full_w(static_cast<size_t>(P) * W_ELEMS);
    std::vector<float> full_b(static_cast<size_t>(P) * static_cast<size_t>(D));
    for (int32_t k = 0; k < P; ++k) {
        for (size_t e = 0; e < W_ELEMS; ++e) {
            full_w[static_cast<size_t>(k) * W_ELEMS + e] =
                static_cast<float>((k + 1) * 0.25 - static_cast<double>(e) * 0.0625);
        }
        for (int32_t d = 0; d < D; ++d) {
            full_b[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                static_cast<float>((k + 1) * 0.125 + d * 0.5);
        }
    }

    std::vector<float> out_w, out_b;
    std::string err;

    // 1. Single step 0 -> 1: exact 0-ULP copy of rows[0], brows[0]
    CHECK(compute_pdd_step_head_weights_f32(
        full_w.data(), full_b.data(), P, D, H, kH3ImageDefaultPddSigmas, 0, 1, out_w, out_b, &err));
    for (size_t e = 0; e < W_ELEMS; ++e) {
        CHECK(out_w[e] == full_w[e]);
    }
    for (int32_t d = 0; d < D; ++d) {
        CHECK(out_b[static_cast<size_t>(d)] == full_b[static_cast<size_t>(d)]);
    }

    // 2. Single steps s -> s+1 for s in 1..5: exact 0-ULP rows[0] + rows[s]
    for (int32_t s = 1; s < P; ++s) {
        CHECK(compute_pdd_step_head_weights_f32(
            full_w.data(), full_b.data(), P, D, H, kH3ImageDefaultPddSigmas, s, s + 1, out_w, out_b, &err));
        for (size_t e = 0; e < W_ELEMS; ++e) {
            const float ref = full_w[e] + full_w[static_cast<size_t>(s) * W_ELEMS + e];
            CHECK(out_w[e] == ref);
        }
        for (int32_t d = 0; d < D; ++d) {
            const float ref = full_b[static_cast<size_t>(d)] +
                              full_b[static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d)];
            CHECK(out_b[static_cast<size_t>(d)] == ref);
        }
    }

    // 3. Multi-step merge [0, 3) (includes base head 0 which adds 0 offset, plus weighted offsets 1 and 2)
    CHECK(compute_pdd_step_head_weights_f32(
        full_w.data(), full_b.data(), P, D, H, kH3ImageDefaultPddSigmas, 0, 3, out_w, out_b, &err));
    {
        const double dt0 = static_cast<double>(kH3ImageDefaultPddSigmas[0]) - static_cast<double>(kH3ImageDefaultPddSigmas[1]);
        const double dt1 = static_cast<double>(kH3ImageDefaultPddSigmas[1]) - static_cast<double>(kH3ImageDefaultPddSigmas[2]);
        const double dt2 = static_cast<double>(kH3ImageDefaultPddSigmas[2]) - static_cast<double>(kH3ImageDefaultPddSigmas[3]);
        const double dt_sum = dt0 + dt1 + dt2;
        const float w1 = static_cast<float>(dt1 / dt_sum);
        const float w2 = static_cast<float>(dt2 / dt_sum);
        for (size_t e = 0; e < W_ELEMS; ++e) {
            const float delta = w1 * full_w[1 * W_ELEMS + e] + w2 * full_w[2 * W_ELEMS + e];
            const float ref = full_w[e] + delta;
            CHECK(out_w[e] == ref);
        }
        for (int32_t d = 0; d < D; ++d) {
            const float delta = w1 * full_b[1 * D + d] + w2 * full_b[2 * D + d];
            const float ref = full_b[d] + delta;
            CHECK(out_b[static_cast<size_t>(d)] == ref);
        }
    }

    // 4. Multi-step merge [2, 5) (offsets 2, 3, 4)
    CHECK(compute_pdd_step_head_weights_f32(
        full_w.data(), full_b.data(), P, D, H, kH3ImageDefaultPddSigmas, 2, 5, out_w, out_b, &err));
    {
        const double dt2 = static_cast<double>(kH3ImageDefaultPddSigmas[2]) - static_cast<double>(kH3ImageDefaultPddSigmas[3]);
        const double dt3 = static_cast<double>(kH3ImageDefaultPddSigmas[3]) - static_cast<double>(kH3ImageDefaultPddSigmas[4]);
        const double dt4 = static_cast<double>(kH3ImageDefaultPddSigmas[4]) - static_cast<double>(kH3ImageDefaultPddSigmas[5]);
        const double dt_sum = dt2 + dt3 + dt4;
        const float w2 = static_cast<float>(dt2 / dt_sum);
        const float w3 = static_cast<float>(dt3 / dt_sum);
        const float w4 = static_cast<float>(dt4 / dt_sum);
        for (size_t e = 0; e < W_ELEMS; ++e) {
            const float delta = w2 * full_w[2 * W_ELEMS + e] +
                                w3 * full_w[3 * W_ELEMS + e] +
                                w4 * full_w[4 * W_ELEMS + e];
            const float ref = full_w[e] + delta;
            CHECK(out_w[e] == ref);
        }
    }

    // 5. 3-step schedule auto-merges PDD head intervals (0,2), (2,4), (4,6)
    H3PddScheduleConfig scfg{};
    scfg.steps = 3;
    scfg.enable_dynamic_shift = false;
    H3PddSchedule s3;
    CHECK(build_h3_pdd_image_schedule(scfg, 1024, 1024, s3, &err));
    CHECK(s3.steps.size() == 3);
    CHECK(s3.steps[0].pdd_head_start == 0 && s3.steps[0].pdd_head_stop == 2);
    CHECK(s3.steps[1].pdd_head_start == 2 && s3.steps[1].pdd_head_stop == 4);
    CHECK(s3.steps[2].pdd_head_start == 4 && s3.steps[2].pdd_head_stop == 6);
}

void test_ref_packed_layout_0_to_3() {
    const int32_t text_len = 24;
    const int32_t target_h = 68;  // 1088 / 16 -> patched 34
    const int32_t target_w = 120; // 1920 / 16 -> patched 60 -> 2040 tokens
    const int32_t target_toks = (target_h / 2) * (target_w / 2);

    for (int32_t n_refs = 0; n_refs <= 3; ++n_refs) {
        std::vector<std::pair<int32_t, int32_t>> refs;
        int32_t expected_ref_toks = 0;
        for (int32_t r = 0; r < n_refs; ++r) {
            const int32_t rh = 32 + r * 4;
            const int32_t rw = 40 + r * 4;
            refs.emplace_back(rh, rw);
            expected_ref_toks += (rh / 2) * (rw / 2);
        }

        H3PackedLayout layout;
        std::string err;
        CHECK(build_h3_image_ref_packed_layout(text_len, refs, target_h, target_w, layout, {}, &err));
        CHECK(err.empty());
        CHECK(layout.seq_len == text_len + expected_ref_toks + target_toks);
        CHECK(layout.position_ids.size() == static_cast<size_t>(layout.seq_len) * 3U);
        CHECK(static_cast<int32_t>(layout.segments.size()) == 2 + n_refs);

        // Verify zero audio segments & exact ordering [Text | CondVideo_0..R-1 | Video]
        CHECK(layout.segments.front().kind_code == static_cast<int32_t>(H3SegmentKind::Text));
        CHECK(layout.segments.front().start == 0 && layout.segments.front().stop == text_len);
        for (int32_t r = 0; r < n_refs; ++r) {
            const auto& seg = layout.segments[static_cast<size_t>(1 + r)];
            CHECK(seg.kind_code == static_cast<int32_t>(H3SegmentKind::CondVideo));
            CHECK(seg.sub_index == r);
            const double expected_t = static_cast<double>(text_len + r);
            for (int32_t tok = seg.start; tok < seg.stop; ++tok) {
                CHECK(layout.position_ids[static_cast<size_t>(tok) * 3U] == expected_t);
            }
        }
        const auto& vseg = layout.segments.back();
        CHECK(vseg.kind_code == static_cast<int32_t>(H3SegmentKind::Video));
        CHECK(vseg.stop - vseg.start == target_toks);
        const double target_t = static_cast<double>(text_len + n_refs);
        for (int32_t tok = vseg.start; tok < vseg.stop; ++tok) {
            CHECK(layout.position_ids[static_cast<size_t>(tok) * 3U] == target_t);
        }
        for (const auto& seg : layout.segments) {
            CHECK(seg.kind_code != static_cast<int32_t>(H3SegmentKind::Audio));
            CHECK(seg.kind_code != static_cast<int32_t>(H3SegmentKind::RefAudio));
        }
    }

    // > 3 refs must be rejected
    std::vector<std::pair<int32_t, int32_t>> four_refs(4, {32, 32});
    H3PackedLayout bad;
    std::string err;
    CHECK(!build_h3_image_ref_packed_layout(text_len, four_refs, target_h, target_w, bad, {}, &err));
    CHECK(!err.empty());
}

void test_mask_downsample_dilate_and_blend() {
    // 8x8 latent grid <-> 128x128 pixel grid (16x spatial compression)
    constexpr int32_t LH = 8, LW = 8;
    constexpr int32_t IH = LH * 16, IW = LW * 16;
    std::vector<float> px_mask(static_cast<size_t>(IH) * static_cast<size_t>(IW), 0.0f);

    // Paint exact 2x2 latent core at ly in [3, 4], lx in [3, 4]
    for (int32_t py = 3 * 16; py < 5 * 16; ++py) {
        for (int32_t px = 3 * 16; px < 5 * 16; ++px) {
            px_mask[static_cast<size_t>(py) * static_cast<size_t>(IW) + static_cast<size_t>(px)] = 1.0f;
        }
    }

    std::vector<float> mask_no_dilate;
    std::string err;
    CHECK(downsample_and_dilate_mask_to_latent(px_mask.data(), IH, IW, LH, LW, 0, mask_no_dilate, &err));
    CHECK(mask_no_dilate.size() == LH * LW);
    for (int32_t ly = 0; ly < LH; ++ly) {
        for (int32_t lx = 0; lx < LW; ++lx) {
            const bool in_core = (ly >= 3 && ly <= 4 && lx >= 3 && lx <= 4);
            const float v = mask_no_dilate[static_cast<size_t>(ly * LW + lx)];
            CHECK(v == (in_core ? 1.0f : 0.0f));
        }
    }

    // Soft dilate by 1 latent cell
    std::vector<float> mask_dilated;
    CHECK(downsample_and_dilate_mask_to_latent(px_mask.data(), IH, IW, LH, LW, 1, mask_dilated, &err));
    CHECK(mask_dilated[3 * LW + 3] == 1.0f);               // Core stays 1.0
    CHECK(near_f32(mask_dilated[2 * LW + 3], 0.5f, 1e-6f)); // 4-neighbor (d=1): 1 - 1/2 = 0.5
    CHECK(mask_dilated[2 * LW + 2] > 0.2f && mask_dilated[2 * LW + 2] < 0.4f); // Diag (d=sqrt(2))
    CHECK(mask_dilated[0 * LW + 0] == 0.0f);               // Far outside stays strictly 0.0
    CHECK(mask_dilated[7 * LW + 7] == 0.0f);

    // Synchronized trajectory blend across 4 channels
    constexpr int32_t C = 4;
    constexpr size_t HW = LH * LW;
    std::vector<float> z_pred(C * HW), z0(C * HW), eps0(C * HW), z_out(C * HW, 0.0f);
    for (size_t i = 0; i < C * HW; ++i) {
        z_pred[i] = 2.0f + 0.01f * static_cast<float>(i);
        z0[i] = -1.5f + 0.02f * static_cast<float>(i);
        eps0[i] = 0.75f - 0.005f * static_cast<float>(i);
    }

    const float sigma_next = 0.53277391f;
    CHECK(blend_inpaint_latent_step_cpu(
        z_pred.data(), z0.data(), eps0.data(), mask_dilated.data(), C, LH, LW, sigma_next, z_out.data(), &err));

    for (int32_t c = 0; c < C; ++c) {
        for (size_t s = 0; s < HW; ++s) {
            const size_t idx = static_cast<size_t>(c) * HW + s;
            const float m = mask_dilated[s];
            const float z_orig = (1.0f - sigma_next) * z0[idx] + sigma_next * eps0[idx];
            if (m == 0.0f) {
                CHECK(z_out[idx] == z_orig);
            } else if (m == 1.0f) {
                CHECK(z_out[idx] == z_pred[idx]);
            } else {
                const float expected = m * z_pred[idx] + (1.0f - m) * z_orig;
                CHECK(near_f32(z_out[idx], expected, 1e-6f));
            }
        }
    }

    // Final step sigma_next == 0.0f must lock M==0 pixels to exact z0 (0-ULP)
    CHECK(blend_inpaint_latent_step_cpu(
        z_pred.data(), z0.data(), eps0.data(), mask_dilated.data(), C, LH, LW, 0.0f, z_out.data(), &err));
    for (int32_t c = 0; c < C; ++c) {
        CHECK(z_out[static_cast<size_t>(c) * HW + 0] == z0[static_cast<size_t>(c) * HW + 0]);
        CHECK(z_out[static_cast<size_t>(c) * HW + (3 * LW + 3)] == z_pred[static_cast<size_t>(c) * HW + (3 * LW + 3)]);
    }
}

void test_quant_redline_and_real_checkpoint_probe() {
    // Forbidden INT4 / W4A8 checkpoint path must be rejected immediately
    H3ImageCheckpointInfo bad_info;
    std::string err;
    CHECK(!probe_h3_image_checkpoint("/tmp/fake_minimax_h3_image_w4a8.safetensors", bad_info, &err));
    CHECK(err.find("w4a8") != std::string::npos);
    err.clear();
    CHECK(!probe_h3_image_checkpoint("/tmp/fake_int4_model.safetensors", bad_info, &err));
    CHECK(err.find("int4") != std::string::npos);

    // Real read-only checkpoint probe if present on host
    const std::string real_path =
        "/home/xblerw/ComfyUI/models/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors";
    if (std::filesystem::exists(real_path)) {
        H3ImageCheckpointInfo info;
        err.clear();
        CHECK(probe_h3_image_checkpoint(real_path, info, &err));
        CHECK(err.empty());
        CHECK(info.is_valid_h3_image());
        CHECK(info.pdd_steps == 6);
        CHECK(info.num_layers == 50);
        CHECK(info.hidden_size == 5376);
        CHECK(info.video_patch_dim == 96);
        CHECK(info.latent_channels == 24);
        CHECK(info.video_out_rows == 576);
        CHECK(info.pdd_head_count == 6);
        CHECK(!info.has_audio_branch);
        CHECK(info.adaln_is_pruned);
        CHECK(info.adaln_out_features == 96768);
        CHECK(info.is_int8_quantized);
        CHECK(info.is_convrot);
        CHECK(info.pdd_sigmas.size() == 7);
        for (size_t i = 0; i < 7; ++i) {
            CHECK(near_f32(info.pdd_sigmas[i], kH3ImageDefaultPddSigmas[i], 1e-6f));
        }
        std::cout << "[INFO] Real H3-Image checkpoint probe OK: layers=" << info.num_layers
                  << " hidden=" << info.hidden_size
                  << " pdd_steps=" << info.pdd_steps
                  << " pdd_heads=" << info.pdd_head_count
                  << " adaln_out=" << info.adaln_out_features << "\n";
    } else {
        std::cout << "[INFO] Real H3-Image checkpoint not present; skipping host file probe\n";
    }
}

} // namespace

int main() {
    test_default_6step_pdd_schedule();
    test_dynamic_resolution_shift();
    test_partial_denoise_truncation();
    test_pdd_head_bank_composition_0ulp();
    test_ref_packed_layout_0_to_3();
    test_mask_downsample_dilate_and_blend();
    test_quant_redline_and_real_checkpoint_probe();

    if (g_failures > 0) {
        std::cerr << "FAILED with " << g_failures << " assertion(s).\n";
        return 1;
    }
    std::cout << "ALL test_pdd_schedule CHECKS PASSED!\n";
    return 0;
}

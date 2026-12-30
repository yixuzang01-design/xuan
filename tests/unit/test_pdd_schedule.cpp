#include "codecs/qwen3vl/h3_ref_image_packer.hpp"
#include "models/h3/h3_image_pipeline.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace r9700::models::h3;

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool near_f32(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

bool near_f64(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

// Build a minimal valid synthetic H3-Image safetensors JSON header for negative/edge testing.
std::string make_synthetic_header(
    int32_t hidden,
    int32_t adaln_out,
    int32_t final_video_out_rows,
    int32_t pdd_steps,
    const std::string& extra_tensors,
    const std::string& block0_weight_dtype = "I8")
{
    std::string js = "{";
    js += "\"__metadata__\":{\"config\":\"{\\\"transformer\\\":{\\\"pdd_steps\\\":" + std::to_string(pdd_steps) +
          ",\\\"pdd_sigmas\\\":[1.0,0.9675236940383911,0.8875485062599182,0.75,0.5327739119529724,0.23200887441635132,0.0]}}\"},";
    js += "\"adaln_t_table\":{\"dtype\":\"F32\",\"shape\":[1025,8],\"data_offsets\":[0,32800]},";
    js += "\"condition_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(hidden) + ",5120],\"data_offsets\":[32800,32800]},";
    js += "\"video_patch_proj.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(hidden) + ",96],\"data_offsets\":[32800,32800]},";
    js += "\"rope.inv_freq\":{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[32800,32800]},";
    js += "\"final_layer.video_out.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(final_video_out_rows) + "," + std::to_string(hidden) + "],\"data_offsets\":[32800,32800]},";
    js += "\"final_layer.video_out.bias\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(final_video_out_rows) + "],\"data_offsets\":[32800,32800]},";
    js += "\"blocks.0.norm1.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(hidden) + "],\"data_offsets\":[32800,32800]},";
    js += "\"blocks.0.attn.q_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[32800,32800]},";
    js += "\"blocks.0.attn.out_proj.weight\":{\"dtype\":\"" + block0_weight_dtype + "\",\"shape\":[" + std::to_string(hidden) + ",7168],\"data_offsets\":[32800,32800]},";
    js += "\"blocks.0.mlp.fc2.weight\":{\"dtype\":\"" + block0_weight_dtype + "\",\"shape\":[" + std::to_string(hidden) + ",14336],\"data_offsets\":[32800,32800]},";
    js += "\"blocks.0.adaln_proj.linear.weight\":{\"dtype\":\"F16\",\"shape\":[" + std::to_string(adaln_out) + ",8],\"data_offsets\":[32800,32800]},";
    js += "\"blocks.49.norm1.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(hidden) + "],\"data_offsets\":[32800,32800]}";
    if (!extra_tensors.empty()) {
        js += "," + extra_tensors;
    }
    js += "}";
    return js;
}

void test_checkpoint_probe() {
    const std::string real_path =
        "/home/xblerw/ComfyUI/models/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors";
    if (std::filesystem::exists(real_path)) {
        H3ImageCheckpointProbe probe{};
        std::string err;
        const bool ok = H3ImageCheckpointProbe::probe_file(real_path, probe, &err);
        if (!ok) {
            std::cerr << "[FAIL] real checkpoint probe error: " << err << "\n";
        }
        CHECK(ok);
        CHECK(probe.header_bytes > 1000 && probe.header_bytes < 1024 * 1024);
        CHECK(probe.num_layers == 50);
        CHECK(probe.token_refiner_num_layers == 2);
        CHECK(probe.hidden_size == 5376);
        CHECK(probe.num_heads == 56);
        CHECK(probe.head_dim == 128);
        CHECK(probe.ffn_size == 14336);
        CHECK(probe.text_dim == 5120);
        CHECK(probe.video_patch_dim == 96);
        CHECK(probe.latents_dim == 24);
        CHECK(probe.rope_inv_freq_len == 16);
        CHECK(probe.rot_dim == 96);
        CHECK(probe.pdd_steps == 6);
        CHECK(probe.pdd_sigmas.size() == 7);
        CHECK(probe.final_video_out_rows == 576);
        CHECK(probe.final_video_out_cols == 5376);
        CHECK(probe.adaln_out_features == 96768);
        CHECK(probe.adaln_modalities == 3);
        CHECK(probe.adaln_in_dim == 8);
        CHECK(probe.adaln_curve_grid == 1025);
        CHECK(probe.adaln_uses_curve_basis);
        CHECK(!probe.adaln_is_pruned);
        CHECK(!probe.has_audio_stream);
        CHECK(probe.is_int8_quantized);
        CHECK(!probe.has_forbidden_quant);
        for (size_t i = 0; i < kH3ImageDefaultPddSigmas.size(); ++i) {
            CHECK(near_f32(probe.pdd_sigmas[i], kH3ImageDefaultPddSigmas[i], 1e-6f));
        }
        std::cout << "[PASS] Real H3-Image header-only probe: layers=" << probe.num_layers
                  << " hidden=" << probe.hidden_size << " heads=" << probe.num_heads
                  << " adaln_out=" << probe.adaln_out_features
                  << " pdd_steps=" << probe.pdd_steps
                  << " header_bytes=" << probe.header_bytes << "\n";
    } else {
        std::cout << "[SKIP] Real H3-Image checkpoint not present at " << real_path << "\n";
    }

    // Synthetic valid probe
    {
        H3ImageCheckpointProbe probe{};
        std::string err;
        const std::string js = make_synthetic_header(5376, 96768, 576, 6, "");
        CHECK(H3ImageCheckpointProbe::probe_header_json(js, "minimax_h3_image_int8.safetensors", probe, &err));
        CHECK(!probe.adaln_is_pruned && probe.pdd_steps == 6 && !probe.has_audio_stream);
    }

    // Reject INT4 / W4A8 path & dtype
    {
        H3ImageCheckpointProbe probe{};
        std::string err;
        const std::string js = make_synthetic_header(5376, 96768, 576, 6, "");
        CHECK(!H3ImageCheckpointProbe::probe_header_json(js, "minimax_h3_image_w4a8.safetensors", probe, &err));
        CHECK(probe.has_forbidden_quant);

        const std::string js_i4 = make_synthetic_header(5376, 96768, 576, 6, "", "I4");
        CHECK(!H3ImageCheckpointProbe::probe_header_json(js_i4, "minimax_h3_image_clean.safetensors", probe, &err));
        CHECK(probe.has_forbidden_quant);
    }

    // Reject audio stream presence
    {
        H3ImageCheckpointProbe probe{};
        std::string err;
        const std::string js = make_synthetic_header(
            5376, 96768, 576, 6,
            "\"final_layer.audio_out.weight\":{\"dtype\":\"F32\",\"shape\":[32,5376],\"data_offsets\":[32800,32800]}");
        CHECK(!H3ImageCheckpointProbe::probe_header_json(js, "minimax_h3_image.safetensors", probe, &err));
        CHECK(probe.has_audio_stream);
    }

    // Reject pruned AdaLN output features (2 modalities = 64512 instead of 96768)
    {
        H3ImageCheckpointProbe probe{};
        std::string err;
        const std::string js = make_synthetic_header(5376, 64512, 576, 6, "");
        CHECK(!H3ImageCheckpointProbe::probe_header_json(js, "minimax_h3_image.safetensors", probe, &err));
        CHECK(probe.adaln_is_pruned);
    }

    // Reject pdd_steps mismatch against final_layer.video_out rows
    {
        H3ImageCheckpointProbe probe{};
        std::string err;
        const std::string js = make_synthetic_header(5376, 96768, 384, 6, "");
        CHECK(!H3ImageCheckpointProbe::probe_header_json(js, "minimax_h3_image.safetensors", probe, &err));
    }

    std::cout << "[PASS] Checkpoint probe negative redlines (INT4/W4A8, audio_out, pruned AdaLN, PDD mismatch)\n";
}

void test_pdd_schedule_and_head_blend() {
    // 1) Exact 6-step PDD grid hit (enable_dynamic_shift = false)
    {
        H3PddScheduleConfig cfg{};
        cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
        cfg.steps = 6;
        cfg.denoise = 1.0f;
        cfg.enable_dynamic_shift = false;

        std::vector<float> sigmas;
        std::vector<PddHeadBlendWeights> spans;
        std::string err;
        CHECK(build_h3_pdd_schedule(cfg, 68, 120, sigmas, spans, &err));
        CHECK(sigmas.size() == 7);
        CHECK(spans.size() == 6);
        for (size_t i = 0; i < 7; ++i) {
            CHECK(near_f32(sigmas[i], kH3ImageDefaultPddSigmas[i], 1e-7f));
        }
        for (int32_t i = 0; i < 6; ++i) {
            CHECK(spans[static_cast<size_t>(i)].start == i);
            CHECK(spans[static_cast<size_t>(i)].stop == i + 1);
            CHECK(spans[static_cast<size_t>(i)].block_weights.size() == 6);
            CHECK(near_f32(spans[static_cast<size_t>(i)].block_weights[0], 1.0f, 1e-7f));
            for (int32_t k = 1; k < 6; ++k) {
                const float expected = (k == i) ? 1.0f : 0.0f;
                CHECK(near_f32(spans[static_cast<size_t>(i)].block_weights[static_cast<size_t>(k)], expected, 1e-7f));
            }
        }
    }

    // 2) Multi-interval _pdd_head blending math (3 steps over 6-head bank -> spans [0,2), [2,4), [4,6))
    {
        H3PddScheduleConfig cfg{};
        cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
        cfg.steps = 3;
        cfg.denoise = 1.0f;
        cfg.enable_dynamic_shift = false;

        std::vector<float> sigmas;
        std::vector<PddHeadBlendWeights> spans;
        std::string err;
        CHECK(build_h3_pdd_schedule(cfg, 64, 64, sigmas, spans, &err));
        CHECK(sigmas.size() == 4);
        CHECK(near_f32(sigmas[0], kH3ImageDefaultPddSigmas[0], 1e-6f));
        CHECK(near_f32(sigmas[1], kH3ImageDefaultPddSigmas[2], 1e-6f));
        CHECK(near_f32(sigmas[2], kH3ImageDefaultPddSigmas[4], 1e-6f));
        CHECK(near_f32(sigmas[3], 0.0f, 1e-7f));

        // Span 0: [0, 2): dt0 = g[0]-g[1], dt1 = g[1]-g[2], w1 = dt1 / (dt0 + dt1)
        const double dt0 = double(kH3ImageDefaultPddSigmas[0]) - double(kH3ImageDefaultPddSigmas[1]);
        const double dt1 = double(kH3ImageDefaultPddSigmas[1]) - double(kH3ImageDefaultPddSigmas[2]);
        const float exp_w1 = static_cast<float>(dt1 / (dt0 + dt1));
        CHECK(spans[0].start == 0 && spans[0].stop == 2);
        CHECK(near_f32(spans[0].block_weights[0], 1.0f, 1e-7f));
        CHECK(near_f32(spans[0].block_weights[1], exp_w1, 1e-6f));
        CHECK(near_f32(spans[0].block_weights[2], 0.0f, 1e-7f));

        // Span 1: [2, 4): dt2 = g[2]-g[3], dt3 = g[3]-g[4]
        const double dt2 = double(kH3ImageDefaultPddSigmas[2]) - double(kH3ImageDefaultPddSigmas[3]);
        const double dt3 = double(kH3ImageDefaultPddSigmas[3]) - double(kH3ImageDefaultPddSigmas[4]);
        const float exp_w2 = static_cast<float>(dt2 / (dt2 + dt3));
        const float exp_w3 = static_cast<float>(dt3 / (dt2 + dt3));
        CHECK(spans[1].start == 2 && spans[1].stop == 4);
        CHECK(near_f32(spans[1].block_weights[0], 1.0f, 1e-7f));
        CHECK(near_f32(spans[1].block_weights[2], exp_w2, 1e-6f));
        CHECK(near_f32(spans[1].block_weights[3], exp_w3, 1e-6f));
        CHECK(near_f32(spans[1].block_weights[2] + spans[1].block_weights[3], 1.0f, 1e-6f));

        // Verify blend_pdd_head_weights_f32 against explicit formula
        constexpr int32_t P = 6;
        constexpr int32_t O = 4;
        constexpr int32_t I = 3;
        std::vector<float> w_bank(P * O * I);
        std::vector<float> b_bank(P * O);
        for (int32_t p = 0; p < P; ++p) {
            for (int32_t o = 0; o < O; ++o) {
                b_bank[static_cast<size_t>(p * O + o)] = static_cast<float>((p + 1) * 10 + o);
                for (int32_t c = 0; c < I; ++c) {
                    w_bank[static_cast<size_t>((p * O + o) * I + c)] = static_cast<float>((p + 1) * 0.5f + o * 0.1f - c * 0.03f);
                }
            }
        }
        std::vector<float> w_out(O * I, 0.0f);
        std::vector<float> b_out(O, 0.0f);
        CHECK(blend_pdd_head_weights_f32(w_bank.data(), b_bank.data(), P, O, I, spans[1], w_out.data(), b_out.data(), &err));
        for (int32_t o = 0; o < O; ++o) {
            const float exp_b = b_bank[static_cast<size_t>(0 * O + o)] +
                                exp_w2 * b_bank[static_cast<size_t>(2 * O + o)] +
                                exp_w3 * b_bank[static_cast<size_t>(3 * O + o)];
            CHECK(near_f32(b_out[static_cast<size_t>(o)], exp_b, 1e-5f));
            for (int32_t c = 0; c < I; ++c) {
                const float exp_w = w_bank[static_cast<size_t>((0 * O + o) * I + c)] +
                                    exp_w2 * w_bank[static_cast<size_t>((2 * O + o) * I + c)] +
                                    exp_w3 * w_bank[static_cast<size_t>((3 * O + o) * I + c)];
                CHECK(near_f32(w_out[static_cast<size_t>(o * I + c)], exp_w, 1e-5f));
            }
        }
    }

    // 3) Dynamic resolution shift
    {
        H3PddScheduleConfig cfg{};
        cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
        cfg.steps = 6;
        cfg.denoise = 1.0f;
        cfg.enable_dynamic_shift = true;
        cfg.mu_base = 1.0f;
        cfg.mu_max = 3.0f;
        cfg.ref_tokens_min = 1024;
        cfg.ref_tokens_max = 4096;

        // 1024x1024 => latent 64x64 => 32x32 = 1024 tokens => mu = 1.0
        CHECK(near_f32(compute_h3_dynamic_shift_mu(cfg, 64, 64), 1.0f, 1e-6f));
        // 2048x2048 => latent 128x128 => 64x64 = 4096 tokens => mu = 3.0
        CHECK(near_f32(compute_h3_dynamic_shift_mu(cfg, 128, 128), 3.0f, 1e-6f));
        // 1920x1088 => latent 120x68 => 60x34 = 2040 tokens => mu = 1 + 2*(2040-1024)/3072
        const float exp_mu_1080p = 1.0f + 2.0f * (2040.0f - 1024.0f) / 3072.0f;
        CHECK(near_f32(compute_h3_dynamic_shift_mu(cfg, 68, 120), exp_mu_1080p, 1e-6f));

        std::vector<float> sig_base, sig_hi;
        std::vector<PddHeadBlendWeights> sp_base, sp_hi;
        std::string err;
        CHECK(build_h3_pdd_schedule(cfg, 64, 64, sig_base, sp_base, &err));
        CHECK(build_h3_pdd_schedule(cfg, 128, 128, sig_hi, sp_hi, &err));
        CHECK(near_f32(sig_hi.front(), 1.0f, 1e-6f));
        CHECK(near_f32(sig_hi.back(), 0.0f, 1e-7f));
        for (size_t i = 1; i + 1 < sig_hi.size(); ++i) {
            CHECK(sig_hi[i] > sig_base[i]); // mu=3 shifts interior sigmas upward
            CHECK(sig_hi[i] < sig_hi[i - 1]);
            CHECK(near_f32(sig_hi[i], apply_flow_time_shift_f32(kH3ImageDefaultPddSigmas[i], 3.0f), 1e-6f));
        }
    }

    // 4) --denoise truncation
    {
        H3PddScheduleConfig cfg{};
        cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
        cfg.steps = 6;
        cfg.enable_dynamic_shift = false;

        // Exact midpoint denoise = 0.5 -> starts at index 3 (sigma = 0.75), 3 steps to 0.0
        cfg.denoise = 0.5f;
        std::vector<float> sig_half;
        std::vector<PddHeadBlendWeights> sp_half;
        std::string err;
        CHECK(build_h3_pdd_schedule(cfg, 64, 64, sig_half, sp_half, &err));
        CHECK(sig_half.size() == 4);
        CHECK(near_f32(sig_half[0], 0.75f, 1e-6f));
        CHECK(near_f32(sig_half[1], kH3ImageDefaultPddSigmas[4], 1e-6f));
        CHECK(near_f32(sig_half[2], kH3ImageDefaultPddSigmas[5], 1e-6f));
        CHECK(near_f32(sig_half[3], 0.0f, 1e-7f));
        CHECK(sp_half.size() == 3);
        CHECK(sp_half[0].start == 3 && sp_half[0].stop == 4);
        CHECK(sp_half[2].start == 5 && sp_half[2].stop == 6);

        // Fractional denoise = 0.65 -> pos_from_top = 0.35 * 6 = 2.1 -> between grid[2] and grid[3]
        cfg.denoise = 0.65f;
        std::vector<float> sig_frac;
        std::vector<PddHeadBlendWeights> sp_frac;
        CHECK(build_h3_pdd_schedule(cfg, 64, 64, sig_frac, sp_frac, &err));
        CHECK(sig_frac.size() == 5);
        CHECK(sig_frac[0] < kH3ImageDefaultPddSigmas[2] && sig_frac[0] > kH3ImageDefaultPddSigmas[3]);
        CHECK(near_f32(sig_frac.back(), 0.0f, 1e-7f));
        for (size_t i = 1; i < sig_frac.size(); ++i) {
            CHECK(sig_frac[i] < sig_frac[i - 1]);
        }

        // Invalid denoise rejected
        cfg.denoise = 0.0f;
        CHECK(!build_h3_pdd_schedule(cfg, 64, 64, sig_frac, sp_frac, &err));
        cfg.denoise = 1.25f;
        CHECK(!build_h3_pdd_schedule(cfg, 64, 64, sig_frac, sp_frac, &err));
        // Non-32px-aligned target latent dims (odd latent_h or latent_w) rejected
        cfg.denoise = 1.0f;
        CHECK(!build_h3_pdd_schedule(cfg, 67, 64, sig_frac, sp_frac, &err));
        CHECK(!build_h3_pdd_schedule(cfg, 64, 65, sig_frac, sp_frac, &err));
    }

    std::cout << "[PASS] 6-step PDD schedule, _pdd_head blending, dynamic shift, and --denoise truncation\n";
}

void test_ref_packed_layout() {
    // Test 0..3 reference images & reject 4
    for (int32_t k = 0; k <= 3; ++k) {
        std::vector<std::pair<int32_t, int32_t>> refs;
        for (int32_t r = 0; r < k; ++r) {
            // Mix square and rectangular, plus an odd height to verify even-padding.
            if (r == 0) refs.emplace_back(16, 16);
            else if (r == 1) refs.emplace_back(13, 20); // pads to 14x20 -> 7*10 = 70 tokens
            else refs.emplace_back(8, 12);             // 4*6 = 24 tokens
        }
        const int32_t text_len = 25;
        const int32_t tgt_h = 34; // 17
        const int32_t tgt_w = 60; // 30 -> 510 tokens

        H3ImageRefLayout layout{};
        std::string err;
        CHECK(build_h3_image_ref_layout(text_len, tgt_h, tgt_w, refs, layout, &err));
        CHECK(layout.num_refs == k);
        CHECK(layout.target_latent_t == 1);
        CHECK(layout.segments.size() == static_cast<size_t>(k + 2));
        CHECK(layout.target_segment_index == k + 1);
        CHECK(layout.segments.front().kind == H3ImageSegmentKind::Text);
        CHECK(layout.segments.back().kind == H3ImageSegmentKind::TargetImage);
        CHECK(layout.position_ids.size() == static_cast<size_t>(layout.total_tokens));

        // Verify contiguous coverage & segment offsets
        int32_t expected_row = 0;
        for (const auto& seg : layout.segments) {
            CHECK(seg.start == expected_row);
            CHECK(seg.stop > seg.start);
            expected_row = seg.stop;
        }
        CHECK(expected_row == layout.total_tokens);

        // Verify text position_ids: (i, 0, 0)
        for (int32_t i = 0; i < text_len; ++i) {
            CHECK(near_f64(layout.position_ids[static_cast<size_t>(i)][0], static_cast<double>(i)));
            CHECK(near_f64(layout.position_ids[static_cast<size_t>(i)][1], 0.0));
            CHECK(near_f64(layout.position_ids[static_cast<size_t>(i)][2], 0.0));
        }

        // Verify each ref image has t = text_len + r and target has t = text_len + k
        for (int32_t r = 0; r < k; ++r) {
            const auto& seg = layout.segments[static_cast<size_t>(1 + r)];
            CHECK(seg.kind == H3ImageSegmentKind::RefImage);
            CHECK(seg.sub_index == r);
            CHECK(seg.modality_tag == 0);
            CHECK(near_f64(seg.t_origin, static_cast<double>(text_len + r)));
            for (int32_t p = seg.start; p < seg.stop; ++p) {
                CHECK(near_f64(layout.position_ids[static_cast<size_t>(p)][0], static_cast<double>(text_len + r)));
            }
        }
        const auto& tseg = layout.segments.back();
        CHECK(near_f64(tseg.t_origin, static_cast<double>(text_len + k)));
        for (int32_t p = tseg.start; p < tseg.stop; ++p) {
            CHECK(near_f64(layout.position_ids[static_cast<size_t>(p)][0], static_cast<double>(text_len + k)));
        }

        // Verify img_pos / img_update flags
        const int32_t vis_tokens = layout.total_tokens - text_len;
        CHECK(static_cast<int32_t>(layout.img_pos.size()) == vis_tokens);
        CHECK(static_cast<int32_t>(layout.img_update.size()) == vis_tokens);
        for (int32_t j = 0; j < vis_tokens; ++j) {
            const int32_t row_idx = layout.img_pos[static_cast<size_t>(j)];
            CHECK(row_idx == text_len + j);
            const uint8_t exp_upd = (row_idx >= tseg.start) ? 1 : 0;
            CHECK(layout.img_update[static_cast<size_t>(j)] == exp_upd);
        }

        // Verify step timesteps & ref anchoring at max(t_target, 0.999f)
        H3ImageStepTimesteps ts_mid{};
        CHECK(build_h3_image_step_timesteps(layout, 0.75f, ts_mid, &err));
        CHECK(near_f32(ts_mid.t_target, 0.25f, 1e-6f));
        CHECK(near_f32(ts_mid.t_ref, 0.999f, 1e-6f));
        if (k == 0) {
            CHECK(ts_mid.unique_t.size() == 1);
            CHECK(ts_mid.mod_segments.size() == 2);
            CHECK(ts_mid.mod_segments[0].mod_row == 1); // text: 0*3 + 1
            CHECK(ts_mid.mod_segments[1].mod_row == 0); // target: 0*3 + 0
        } else {
            CHECK(ts_mid.unique_t.size() == 2);
            CHECK(ts_mid.idx_target == 0 && ts_mid.idx_ref == 1);
            CHECK(ts_mid.mod_segments[0].mod_row == 1); // text: 0*3 + 1
            for (int32_t r = 0; r < k; ++r) {
                CHECK(ts_mid.mod_segments[static_cast<size_t>(1 + r)].mod_row == 3); // ref: 1*3 + 0
            }
            CHECK(ts_mid.mod_segments.back().mod_row == 0); // target: 0*3 + 0
        }

        // When t_target > 0.999 (sigma = 0.0005), ref follows t_target = 0.9995 (1 unique timestep)
        H3ImageStepTimesteps ts_late{};
        CHECK(build_h3_image_step_timesteps(layout, 0.0005f, ts_late, &err));
        CHECK(near_f32(ts_late.t_ref, 0.9995f, 1e-6f));
        CHECK(ts_late.unique_t.size() == 1);
    }

    // Reject 4 reference images and non-32px-aligned target latent dims
    {
        H3ImageRefLayout layout{};
        std::string err;
        std::vector<std::pair<int32_t, int32_t>> four_refs = {{16, 16}, {16, 16}, {16, 16}, {16, 16}};
        CHECK(!build_h3_image_ref_layout(16, 32, 32, four_refs, layout, &err));
        CHECK(!build_h3_image_ref_layout(16, 33, 60, {}, layout, &err));
        CHECK(!build_h3_image_ref_layout(16, 34, 61, {}, layout, &err));
    }

    std::cout << "[PASS] 0..3 --ref PackedLayout offsets, 3D RoPE position IDs, and t_ref=max(t, 0.999) anchoring\n";
}

void test_latent_mask_inpainter() {
    // 1) Area downsampling & 1-cell soft dilation
    constexpr int32_t px_h = 64;
    constexpr int32_t px_w = 64;
    constexpr int32_t lat_h = 8;
    constexpr int32_t lat_w = 8;
    // Active square in pixels [24..40) x [24..40) => exact latent cells [3..5) x [3..5)
    std::vector<float> m_px(static_cast<size_t>(px_h * px_w), 0.0f);
    for (int32_t y = 24; y < 40; ++y) {
        for (int32_t x = 24; x < 40; ++x) {
            m_px[static_cast<size_t>(y * px_w + x)] = 1.0f;
        }
    }

    std::vector<float> m_area, m_dil;
    std::string err;
    CHECK(H3LatentMaskInpainter::downsample_mask_area_soft_dilate(m_px.data(), px_h, px_w, lat_h, lat_w, 0, m_area, &err));
    CHECK(H3LatentMaskInpainter::downsample_mask_area_soft_dilate(m_px.data(), px_h, px_w, lat_h, lat_w, 1, m_dil, &err));
    CHECK(m_area.size() == static_cast<size_t>(lat_h * lat_w));
    CHECK(m_dil.size() == static_cast<size_t>(lat_h * lat_w));

    for (int32_t y = 0; y < lat_h; ++y) {
        for (int32_t x = 0; x < lat_w; ++x) {
            const size_t idx = static_cast<size_t>(y * lat_w + x);
            const bool inside = (y >= 3 && y < 5 && x >= 3 && x < 5);
            const bool ring1 = !inside && (y >= 2 && y <= 5 && x >= 2 && x <= 5);
            CHECK(near_f32(m_area[idx], inside ? 1.0f : 0.0f, 1e-6f));
            CHECK(m_dil[idx] >= m_area[idx] - 1e-7f);
            if (inside) {
                CHECK(near_f32(m_dil[idx], 1.0f, 1e-6f));
            } else if (ring1) {
                CHECK(m_dil[idx] > 0.0f && m_dil[idx] < 1.0f);
            } else {
                // Beyond 1-cell dilation radius: strictly 0.0
                CHECK(m_dil[idx] == 0.0f);
            }
        }
    }

    // 2) Synchronous homologous-noise trajectory blend across multiple steps
    constexpr int32_t C = 4;
    const size_t hw = static_cast<size_t>(lat_h * lat_w);
    const size_t total = static_cast<size_t>(C) * hw;
    std::vector<float> z_clean(total), eps_0(total), z_pred(total);
    for (size_t i = 0; i < total; ++i) {
        z_clean[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.13));
        eps_0[i] = static_cast<float>(std::cos(static_cast<double>(i) * 0.29));
        z_pred[i] = static_cast<float>(2.5 + 0.01 * static_cast<double>(i % 17));
    }

    H3LatentMaskInpainter inpainter;
    CHECK(inpainter.initialize(m_px.data(), px_h, px_w, C, lat_h, lat_w, 1, z_clean.data(), eps_0.data(), &err));
    CHECK(inpainter.initialized());

    // Initial latent at sigma_start = 0.75
    std::vector<float> z_init;
    CHECK(inpainter.build_initial_latent(0.75f, z_init, &err));
    for (size_t i = 0; i < total; ++i) {
        const float exp_init = 0.25f * z_clean[i] + 0.75f * eps_0[i];
        CHECK(near_f32(z_init[i], exp_init, 1e-6f));
    }

    // Intermediate step (sigma_next = 0.53277391f) + final step (sigma_next = 0.0f), testing in-place execution
    for (float sigma_next : {0.53277391f, 0.23200887f, 0.0f}) {
        std::vector<float> z_inplace = z_pred;
        CHECK(inpainter.step(z_inplace.data(), sigma_next, z_inplace.data(), &err));
        for (int32_t c = 0; c < C; ++c) {
            for (size_t p = 0; p < hw; ++p) {
                const size_t idx = static_cast<size_t>(c) * hw + p;
                const float m = inpainter.latent_mask()[p];
                const float z_orig = (1.0f - sigma_next) * z_clean[idx] + sigma_next * eps_0[idx];
                const float exp_val = m * z_pred[idx] + (1.0f - m) * z_orig;
                CHECK(near_f32(z_inplace[idx], exp_val, 1e-6f));
                if (m == 0.0f && sigma_next == 0.0f) {
                    // Exact protected latent recovery at final step
                    CHECK(z_inplace[idx] == z_clean[idx]);
                }
                if (m == 1.0f) {
                    CHECK(z_inplace[idx] == z_pred[idx]);
                }
            }
        }
    }

    // Vector overload parity check
    std::vector<float> z_vec_out;
    CHECK(H3LatentMaskInpainter::apply_latent_mask_step(z_pred, z_clean, eps_0, m_dil, 0.25f, z_vec_out, &err));
    CHECK(z_vec_out.size() == total);

    // Reject non-32px-aligned pixel mask dimensions (e.g., 1080x1920)
    {
        std::vector<float> bad_m_px(static_cast<size_t>(36 * 64), 0.0f);
        std::vector<float> bad_out;
        CHECK(!H3LatentMaskInpainter::downsample_mask_area_soft_dilate(bad_m_px.data(), 36, 64, 2, 4, 1, bad_out, &err));
    }

    std::cout << "[PASS] H3LatentMaskInpainter area downsample, 1-cell soft dilation, and homologous-noise trajectory\n";
}

void test_ref_image_packer_grid32() {
    using namespace r9700::codecs::qwen3vl;
    std::vector<uint8_t> rgb(static_cast<size_t>(100 * 150 * 3), 128u);
    H3RefImageRawInput in{};
    in.rgb24_hwc = rgb.data();
    in.height = 100;
    in.width = 150;
    // Default spec must use qwen_patch_grid=32 (patch_size=16 * spatial_merge_size=2)
    CHECK(in.spec.qwen_patch_grid == 32);
    PackedRefImages packed{};
    std::string err;
    CHECK(H3RefImagePacker::pack("a photo of <Picture 1>", {in}, packed, H3RefPackOptions{}, &err));
    CHECK(packed.qwen_refs.size() == 1);
    CHECK(packed.qwen_refs[0].qwen_patch_grid == 32);
    CHECK(packed.qwen_refs[0].patch_size == 16);
    CHECK(packed.qwen_refs[0].spatial_merge_size == 2);
    CHECK((packed.qwen_refs[0].resized_h % 32) == 0 && (packed.qwen_refs[0].resized_w % 32) == 0);

    // Explicit <= 0 grid must fall back to 32 (patch_size=16)
    in.spec.qwen_patch_grid = 0;
    CHECK(H3RefImagePacker::pack("a photo of <Picture 1>", {in}, packed, H3RefPackOptions{}, &err));
    CHECK(packed.qwen_refs[0].qwen_patch_grid == 32);
    CHECK(packed.qwen_refs[0].patch_size == 16);
    std::cout << "[PASS] H3RefImagePacker default 32px grid (patch=16, merge=2) verified\n";
}

} // namespace

int main() {
    test_checkpoint_probe();
    test_pdd_schedule_and_head_blend();
    test_ref_packed_layout();
    test_latent_mask_inpainter();
    test_ref_image_packer_grid32();
    if (g_failures != 0) {
        std::cerr << "[FAILED] total failures = " << g_failures << "\n";
        return 1;
    }
    std::cout << "[ALL PASS] test_pdd_schedule\n";
    return 0;
}

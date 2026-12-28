#include "app/h3_parity_cli_args.hpp"
#include "app/h3_server_parity_api.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors_writer.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace r9700;
using namespace r9700::app;
using namespace r9700::models::h3;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " — " << (msg)     \
                      << "\n";                                                            \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

bool require_real_models() {
    const char* v = std::getenv("H3_REQUIRE_REAL_MODELS");
    return v != nullptr && std::string_view(v) == "1";
}

struct FakeTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string raw;
};

bool pwrite_all(int fd, const void* buf, size_t len, off_t offset) {
    const char* p = static_cast<const char*>(buf);
    size_t rem = len;
    while (rem > 0) {
        const ssize_t n = ::pwrite(fd, p, rem, offset);
        if (n <= 0) return false;
        p += n;
        rem -= static_cast<size_t>(n);
        offset += n;
    }
    return true;
}

bool write_fake_st(const fs::path& path, const std::string& meta_json, const std::vector<FakeTensorSpec>& ts) {
    std::string hdr = "{";
    bool first = true;
    if (!meta_json.empty()) {
        hdr += "\"__metadata__\":{" + meta_json + "}";
        first = false;
    }
    uint64_t off = 0;
    std::vector<std::pair<uint64_t, std::string>> patches;
    for (const auto& t : ts) {
        if (!first) hdr += ",";
        first = false;
        uint64_t nb = t.raw.size();
        if (nb == 0) {
            nb = (t.dtype == "I8" || t.dtype == "U8") ? 1ULL : ((t.dtype == "BF16" || t.dtype == "F16") ? 2ULL : 4ULL);
            for (int64_t d : t.shape) nb *= static_cast<uint64_t>(d);
        }
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(t.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
        if (!t.raw.empty()) patches.emplace_back(off, t.raw);
        off += nb;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    const uint64_t data_base = 8 + hlen;
    const uint64_t total_size = data_base + off;

    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = pwrite_all(fd, &hlen, 8, 0) &&
              pwrite_all(fd, hdr.data(), hdr.size(), 8) &&
              (::ftruncate(fd, static_cast<off_t>(total_size)) == 0);
    for (const auto& [poff, bytes] : patches) {
        if (!ok) break;
        ok = pwrite_all(fd, bytes.data(), bytes.size(), static_cast<off_t>(data_base + poff));
    }
    ::close(fd);
    return ok;
}

std::vector<FakeTensorSpec> make_union20_tensors(bool curve_adaln, int32_t num_blocks) {
    std::vector<FakeTensorSpec> ts;
    ts.push_back({"control_proj_in.weight", "F32", {5376, 196}, ""});
    ts.push_back({"control_proj_in.bias", "F32", {5376}, ""});
    for (int32_t i = 0; i < num_blocks; ++i) {
        const std::string b = "control_blocks." + std::to_string(i) + ".";
        if (i == 0) {
            ts.push_back({b + "before_proj.weight", "BF16", {5376, 5376}, ""});
            ts.push_back({b + "before_proj.bias", "BF16", {5376}, ""});
        }
        ts.push_back({b + "after_proj.weight", "BF16", {5376, 5376}, ""});
        ts.push_back({b + "after_proj.bias", "BF16", {5376}, ""});
        ts.push_back({b + "attn.qkv_proj.weight", "BF16", {21504, 5376}, ""});
        ts.push_back({b + "attn.out_proj.weight", "BF16", {5376, 7168}, ""});
        ts.push_back({b + "attn.q_norm.weight", "BF16", {128}, ""});
        ts.push_back({b + "attn.k_norm.weight", "BF16", {128}, ""});
        ts.push_back({b + "mlp.fc1.weight", "BF16", {28672, 5376}, ""});
        ts.push_back({b + "mlp.fc2.weight", "BF16", {5376, 14336}, ""});
        if (curve_adaln) {
            ts.push_back({b + "adaln_proj.linear.weight", "BF16", {96768, 8}, ""});
        } else {
            ts.push_back({b + "adaln_proj.linear.weight", "BF16", {96768, 2688}, ""});
            ts.push_back({b + "adaln_proj.linear.bias", "BF16", {96768}, ""});
        }
    }
    return ts;
}

bool test_real_124key_checkpoint_probe() {
    const fs::path real_cn = fs::path(r9700::default_models_dir()) /
                             "model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors";
    if (!fs::exists(real_cn)) {
        if (require_real_models()) {
            CHECK(false, "H3_REQUIRE_REAL_MODELS=1 set, but ControlNet checkpoint missing: " + real_cn.string());
        }
        std::cout << "[SKIP] real 124-key ControlNet checkpoint not found at " << real_cn.string() << "\n";
        return true;
    }
    H3FunControlNetSchema s{};
    std::string err;
    CHECK(validate_h3_fun_controlnet_union20(real_cn.string(), s, &err), "real Union 2.0 validation failed: " + err);
    CHECK(s.num_tensors == 124, "expected 124 tensors, got " + std::to_string(s.num_tensors));
    CHECK(s.num_control_blocks == 10, "expected 10 blocks");
    const std::vector<int32_t> expected_places = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45};
    CHECK(s.injection_layers == expected_places, "unexpected control_blocks_places");
    CHECK(s.control_proj_in_dtype == DType::F32, "control_proj_in must be F32");
    CHECK(s.control_proj_in_shape == std::vector<int64_t>({5376, 196}), "control_proj_in shape mismatch");
    CHECK(s.adaln_in_dim == 2688 && s.time_embed_dim == 2688 && s.adaln_out_features == 96768, "AdaLN dim mismatch");
    CHECK(s.hidden_size == 5376 && s.num_attention_heads == 56 && s.attention_head_dim == 128, "transformer dim mismatch");
    CHECK(s.fc1_swiglu_swapped, "expected fc1_swiglu_swapped == true");
    CHECK(s.inpaint_post_norm, "expected inpaint_post_norm == true");
    CHECK(!s.use_adaln_curves, "expected use_adaln_curves == false");
    CHECK(s.first_block_has_before_proj && s.all_blocks_have_after_proj, "before/after proj flags wrong");
    std::cout << "[PASS] Real 124-key Union 2.0 probe verified (" << s.converted_from << ")\n";
    return true;
}

bool test_synthetic_schema_and_rejections(const fs::path& scratch) {
    const std::string meta_ok =
        "\"control_blocks_places\":\"[0, 5, 10, 15, 20, 25, 30, 35, 40, 45]\","
        "\"inpaint_masked_pixel_mode\":\"post_norm\","
        "\"fc1_swiglu_swapped\":\"true\","
        "\"converted_from\":\"alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0\"";
    const fs::path good_p = scratch / "synth_union20.safetensors";
    CHECK(write_fake_st(good_p, meta_ok, make_union20_tensors(false, 10)), "write synth union20");
    H3FunControlNetSchema good_s{};
    std::string err;
    CHECK(validate_h3_fun_controlnet_union20(good_p.string(), good_s, &err), "synth union20 failed: " + err);
    CHECK(good_s.adaln_in_dim == 2688 && good_s.adaln_out_features == 96768 && good_s.num_attention_heads == 56, "synth dims");

    // Reject [96768, 8] pruned curve patch
    const fs::path curve_shape_p = scratch / "synth_curve_shape.safetensors";
    CHECK(write_fake_st(curve_shape_p, meta_ok, make_union20_tensors(true, 10)), "write curve shape");
    H3FunControlNetSchema bad_s{};
    CHECK(!validate_h3_fun_controlnet_union20(curve_shape_p.string(), bad_s, &err), "must reject [96768, 8] curve patch");

    // Reject metadata minimax_h3_fun_controlnet = adaln_basis
    const fs::path curve_meta_p = scratch / "synth_curve_meta.safetensors";
    const std::string meta_curve = meta_ok + ",\"minimax_h3_fun_controlnet\":\"adaln_basis\"";
    CHECK(write_fake_st(curve_meta_p, meta_curve, make_union20_tensors(false, 10)), "write curve meta");
    CHECK(!validate_h3_fun_controlnet_union20(curve_meta_p.string(), bad_s, &err), "must reject adaln_basis metadata");

    // Reject INT4 / AWQ / GPTQ in path and metadata
    const fs::path int4_p = scratch / "controlnet_int4_union20.safetensors";
    CHECK(write_fake_st(int4_p, meta_ok, make_union20_tensors(false, 10)), "write int4 path");
    CHECK(!validate_h3_fun_controlnet_union20(int4_p.string(), bad_s, &err), "must reject int4 path");

    const fs::path meta_awq_p = scratch / "synth_awq_meta.safetensors";
    CHECK(write_fake_st(meta_awq_p, meta_ok + ",\"quant\":\"awq\"", make_union20_tensors(false, 10)), "write awq meta");
    CHECK(!validate_h3_fun_controlnet_union20(meta_awq_p.string(), bad_s, &err), "must reject awq metadata");

    // Plan validation must also reject curve patch when real file exists on disk
    H3FullModeSpec sp{};
    sp.mode = H3GenerationMode::T2VA;
    sp.width = 960; sp.height = 544; sp.length = 22;
    sp.controlnet.enabled = true;
    sp.controlnet.model_patch_path = curve_shape_p.string();
    sp.controlnet.strength = 0.70f;
    sp.controlnet.start_percent = 0.0f;
    sp.controlnet.end_percent = 0.40f;
    H3ValidatedModePlan plan{};
    CHECK(!validate_h3_full_mode_spec(sp, plan, &err), "validate_h3_full_mode_spec must reject curve patch on disk");

    sp.controlnet.model_patch_path = good_p.string();
    CHECK(validate_h3_full_mode_spec(sp, plan, &err), "validate_h3_full_mode_spec should accept valid union20: " + err);
    std::cout << "[PASS] Synthetic Union 2.0 validation + curve [96768,8] / adaln_basis / INT4 / AWQ rejections verified\n";
    return true;
}

bool test_ieee754_sigma_step_gating() {
    const float s_start = percent_to_h3_sigma(0.0f, 12.0f);
    const float s_end = percent_to_h3_sigma(0.40f, 12.0f);
    const float s_one = percent_to_h3_sigma(1.0f, 12.0f);
    CHECK(s_start == 1.0f, "sigma_start must be 1.0f");
    CHECK(s_one == 0.0f, "sigma at 1.0 must be 0.0f");
    const uint32_t end_bits = std::bit_cast<uint32_t>(s_end);
    CHECK(end_bits == 0x3f7286bdU, "sigma_end at (0.40, shift=12) must be exact 0x3f7286bd (0.94736844f)");

    auto check_schedule = [&](int32_t steps, int32_t expected_active_last) -> bool {
        const std::vector<float> sigs = build_simple_sigmas(steps, 1.0f, 12.0f);
        const auto mask = compute_controlnet_active_steps(sigs, 12.0f, 0.0f, 0.40f, 0.70f);
        CHECK(mask.size() == static_cast<size_t>(steps), "mask size mismatch");
        for (int32_t s = 0; s < steps; ++s) {
            const uint8_t exp = (s <= expected_active_last) ? 1 : 0;
            CHECK(mask[static_cast<size_t>(s)] == exp,
                  "step " + std::to_string(s) + "/" + std::to_string(steps) + " active mismatch");
        }
        // strength == 0.0 short-circuit
        const auto zero_mask = compute_controlnet_active_steps(sigs, 12.0f, 0.0f, 0.40f, 0.0f);
        CHECK(zero_mask.size() == static_cast<size_t>(steps), "zero mask size mismatch");
        for (uint8_t b : zero_mask) CHECK(b == 0, "strength=0 must produce all-zero mask");
        return true;
    };
    if (!check_schedule(25, 9)) return false; // 0..9 active (10/25)
    if (!check_schedule(20, 7)) return false; // 0..7 active (8/20)
    if (!check_schedule(8, 3)) return false;  // 0..3 active (4/8)

    // Full plan short-circuit with strength == 0.0 and start == end allowed
    H3FullModeSpec sp{};
    sp.mode = H3GenerationMode::T2VA; sp.width = 960; sp.height = 544; sp.length = 22; sp.steps = 25;
    sp.controlnet.enabled = true; sp.controlnet.strength = 0.0f;
    sp.controlnet.start_percent = 0.40f; sp.controlnet.end_percent = 0.40f;
    H3ValidatedModePlan plan{};
    std::string err;
    CHECK(validate_h3_full_mode_spec(sp, plan, &err), "strength=0 short-circuit failed: " + err);
    CHECK(!plan.controlnet_active && plan.controlnet_active_steps.size() == 25, "strength=0 must deactivate controlnet");
    for (uint8_t b : plan.controlnet_active_steps) CHECK(b == 0, "strength=0 step mask must be 0");
    std::cout << "[PASS] IEEE-754 sigma_v step gating (0x3f7286bd, 0..9/25, 0..7/20, 0..3/8, strength=0) verified\n";
    return true;
}

bool test_pass2_lora_non_inheritance_and_stage_c_residency() {
    std::vector<std::string> args = {
        "--mode", "t2va", "--twopass",
        "--width", "960", "--height", "544", "--frames", "22",
        "--steps", "25", "--dense-steps", "5",
        "--lora", "combat_action.safetensors:0.85",
        "--controlnet", "synth://union20.safetensors",
        "--control-video", "synth://depth.mp4",
        "--control-mode", "depth",
        "--control-strength", "0.70",
        "--control-start", "0.0", "--control-end", "0.40",
        "--spark-topk-schedule", "cosine:0.20:0.10",
        "--pass2-spark-topk-schedule", "cosine:0.20:0.11",
        "--spark-layer-mask-reuse", "2",
        "--no-prompt-cache", "--keep-qwen-pagecache"
    };
    FullModeExecutionPlan plan{};
    std::string err;
    CHECK(parse_and_plan_parity_cli(args, plan, &err), "CLI plan failed: " + err);
    CHECK(plan.is_twopass && plan.validated.twopass_plan.has_value(), "expected twopass");
    const auto& tp = *plan.validated.twopass_plan;
    // CRITICAL BUG FIX: Pass-1 LoRA must NOT leak into Pass 2 when --pass2-lora is omitted
    CHECK(plan.validated.loras.size() == 1, "expected 1 Pass-1 LoRA");
    CHECK(tp.stage2_loras.empty(), "Pass-1 LoRA leaked into Pass 2!");
    CHECK(tp.requires_lora_refold_before_b2, "expected LoRA refold before B2 when Pass-1 LoRA != Pass-2 LoRA");

    // Pass-1 ControlNet active on 0..9 / 25; Pass-2 ControlNet inactive by default
    CHECK(plan.validated.controlnet_active, "Pass-1 ControlNet should be active");
    CHECK(plan.validated.controlnet_active_steps.size() == 25, "Pass-1 step mask size");
    int active_s1 = 0; for (uint8_t b : plan.validated.controlnet_active_steps) active_s1 += b;
    CHECK(active_s1 == 10, "expected 10/25 active ControlNet steps in Pass 1");
    CHECK(tp.stage2_controlnet_active_steps.size() == 4, "Pass-2 step mask size");
    for (uint8_t b : tp.stage2_controlnet_active_steps) CHECK(b == 0, "Pass-2 ControlNet must default OFF");

    // Stage C persistent DiT residency
    CHECK(tp.vram_stages.size() == 5, "expected 5 VRAM stages");
    const auto& st_c = tp.vram_stages[2];
    CHECK(st_c.stage == H3PipelineStageId::StageC_LatentUpscale3D, "stage 2 must be Stage C");
    CHECK(st_c.resident_modules == std::vector<std::string>({"h3_dit_int8", "upscaler_3d"}),
          "Stage C must keep h3_dit_int8 + upscaler_3d resident");
    CHECK(st_c.estimated_peak_mib >= 23000.0 && st_c.estimated_peak_mib <= 25000.0 && tp.max_peak_vram_mib <= 32768.0,
          "Stage C peak should be ~23900 MiB within 32GB budget");

    // R2 Track B cosine schedule verification
    CHECK(plan.validated.spark_layer_mask_reuse == 2 && tp.stage2_spark_layer_mask_reuse == 2, "mask reuse=2");
    CHECK(plan.validated.spark_topk_per_step.size() == 25, "spark schedule len 25");
    for (int i = 0; i < 5; ++i) CHECK(std::fabs(plan.validated.spark_topk_per_step[i] - 0.20f) < 1e-6f, "dense steps must hold rho_max");
    CHECK(std::fabs(plan.validated.spark_topk_per_step[5] - 0.20f) < 1e-6f, "first spark step = rho_max");
    CHECK(std::fabs(plan.validated.spark_topk_per_step[24] - 0.10f) < 1e-6f, "last spark step = rho_min");
    CHECK(tp.stage2_spark_topk_per_step.size() == 4, "stage2 spark schedule len 4");
    CHECK(std::fabs(tp.stage2_spark_topk_per_step[0] - 0.20f) < 1e-6f, "s2 dense step = 0.20");
    CHECK(std::fabs(tp.stage2_spark_topk_per_step[3] - 0.11f) < 1e-6f, "s2 final step = 0.11");
    CHECK(plan.request.no_prompt_cache && plan.request.keep_qwen_pagecache, "R3 prompt cache flags");

    // Reject invalid --spark-layer-mask-reuse 3 and invalid --control-mode
    FullModeExecutionPlan bad_plan{};
    CHECK(!parse_and_plan_parity_cli(std::vector<std::string>{"--spark-layer-mask-reuse", "3"}, bad_plan, &err),
          "must reject spark-layer-mask-reuse=3");
    CHECK(!parse_and_plan_parity_cli(std::vector<std::string>{"--controlnet", "synth://u.safetensors", "--control-mode", "inpaint", "--control-video", "synth://v.mp4"}, bad_plan, &err),
          "inpaint mode without --control-inpaint-mask must fail");
    CHECK(!parse_and_plan_parity_cli(std::vector<std::string>{"--controlnet", "synth://u.safetensors"}, bad_plan, &err),
          "--controlnet without --control-video/--control-image must fail when strength > 0");

    std::cout << "[PASS] Pass-2 LoRA isolation, Stage C DiT residency, R2 Track B cosine schedule & R3 flags verified\n";
    return true;
}

bool test_http_confinement(const fs::path& scratch) {
    const fs::path models_dir = scratch / "models";
    const fs::path patches_dir = models_dir / "model_patches";
    const fs::path input_dir = scratch / "inputs";
    const fs::path out_dir = scratch / "outputs";
    const fs::path outside_dir = scratch / "outside";
    fs::create_directories(patches_dir);
    fs::create_directories(input_dir);
    fs::create_directories(out_dir);
    fs::create_directories(outside_dir);

    const std::string meta_ok =
        "\"control_blocks_places\":\"[0, 5, 10, 15, 20, 25, 30, 35, 40, 45]\","
        "\"inpaint_masked_pixel_mode\":\"post_norm\",\"fc1_swiglu_swapped\":\"true\"";
    const fs::path good_patch = patches_dir / "MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors";
    CHECK(write_fake_st(good_patch, meta_ok, make_union20_tensors(false, 10)), "write patch");
    const fs::path outside_patch = outside_dir / "evil_patch.safetensors";
    CHECK(write_fake_st(outside_patch, meta_ok, make_union20_tensors(false, 10)), "write outside patch");
    const fs::path symlink_patch = patches_dir / "link_patch.safetensors";
    fs::create_symlink(outside_patch, symlink_patch);

    const fs::path good_vid = input_dir / "depth.mp4";
    const fs::path outside_vid = outside_dir / "leak.mp4";
    { std::ofstream(good_vid) << "dummy"; std::ofstream(outside_vid) << "dummy"; }

    ServerParityApiConfig cfg{};
    cfg.models_dir = models_dir.string();
    cfg.input_dir = input_dir.string();
    cfg.out_dir = out_dir.string();
    cfg.bridge_config.probe_weights_on_disk = false;
    cfg.bridge_config.synthetic.allow_synthetic_weights = true;
    cfg.bridge_config.synthetic.allow_synthetic_media = false; // live server strict mode
    H3ServerParityApi api(cfg);

    // Capabilities must discover controlnet_union20
    const auto caps = api.probe_capabilities();
    bool found_cn = false;
    for (const auto& a : caps.assets) {
        if (a.role == "controlnet_union20" && a.exists) found_cn = true;
    }
    CHECK(found_cn, "probe_capabilities must discover controlnet_union20");

    // Valid confined HTTP request passes /v1/h3/plan
    const std::string ok_json =
        "{\"mode\":\"t2va\",\"width\":960,\"height\":544,\"frames\":22,\"steps\":20,"
        "\"controlnet_path\":\"MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors\","
        "\"control_video\":\"depth.mp4\",\"control_mode\":\"depth\","
        "\"control_strength\":0.7,\"control_start\":0.0,\"control_end\":0.4,"
        "\"prompt_cache_dir\":\"cache_sub\"}";
    const auto r_ok = api.handle("POST", "/v1/h3/plan", ok_json);
    CHECK(r_ok.status_code == 200, "valid confined ControlNet HTTP plan failed: " + r_ok.body);

    // Escape attempts must return 400
    const std::vector<std::pair<std::string, std::string>> bad_cases = {
        {"dotdot_patch", "{\"controlnet_path\":\"../outside/evil_patch.safetensors\",\"control_video\":\"depth.mp4\"}"},
        {"outside_patch", "{\"controlnet_path\":\"" + outside_patch.string() + "\",\"control_video\":\"depth.mp4\"}"},
        {"symlink_patch", "{\"controlnet_path\":\"link_patch.safetensors\",\"control_video\":\"depth.mp4\"}"},
        {"outside_video", "{\"controlnet_path\":\"MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors\",\"control_video\":\"" + outside_vid.string() + "\"}"},
        {"dotdot_cache", "{\"prompt_cache_dir\":\"../outside\"}"},
        {"outside_cache", "{\"prompt_cache_dir\":\"" + outside_dir.string() + "\"}"},
    };
    for (const auto& [name, body] : bad_cases) {
        const auto resp = api.handle("POST", "/v1/h3/plan", body);
        CHECK(resp.status_code == 400, "HTTP confinement failed to reject " + name + ": " + resp.body);
    }
    std::cout << "[PASS] HTTP ControlNet & prompt_cache_dir path confinement verified\n";
    return true;
}

bool test_pass2_controlnet_cli_json_and_gating() {
    std::string err;

    // 1. Pass-2 ControlNet enabled WITHOUT --pass2-control-* -> <0 inheritance from Pass-1
    {
        std::vector<std::string> args = {
            "--mode", "t2va", "--twopass",
            "--width", "960", "--height", "544", "--frames", "22",
            "--steps", "20", "--dense-steps", "4",
            "--pass2-steps", "4", "--pass2-denoise", "0.65", "--pass2-dense-steps", "1",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth_544p.mp4",
            "--control-mode", "depth",
            "--control-strength", "0.70",
            "--control-start", "0.0", "--control-end", "0.40",
            "--pass2-controlnet", "1"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "inherited pass2-controlnet CLI failed: " + err);
        CHECK(plan.request.pass2_controlnet, "pass2_controlnet must be true");
        CHECK(plan.request.pass2_control_video_path.empty(), "pass2_control_video_path empty when omitted");
        CHECK(plan.request.pass2_control_strength < 0.0f, "pass2_control_strength defaults <0");
        CHECK(plan.request.pass2_control_start < 0.0f, "pass2_control_start defaults <0");
        CHECK(plan.request.pass2_control_end < 0.0f, "pass2_control_end defaults <0");
        CHECK(plan.request.effective_pass2_control_video_path() == "synth://depth_544p.mp4",
              "effective_pass2_control_video_path inherits Pass-1");
        CHECK(std::fabs(plan.request.effective_pass2_control_strength() - 0.70f) < 1e-6f,
              "effective_pass2_control_strength inherits Pass-1");
        CHECK(std::fabs(plan.request.effective_pass2_control_start() - 0.0f) < 1e-6f,
              "effective_pass2_control_start inherits Pass-1");
        CHECK(std::fabs(plan.request.effective_pass2_control_end() - 0.40f) < 1e-6f,
              "effective_pass2_control_end inherits Pass-1");

        CHECK(plan.validated.twopass_plan.has_value(), "expected twopass_plan");
        const auto& tp = *plan.validated.twopass_plan;
        CHECK(std::fabs(tp.stage2_controlnet_strength - 0.70f) < 1e-6f, "stage2_controlnet_strength inherited");
        CHECK(std::fabs(tp.stage2_controlnet_start_percent - 0.0f) < 1e-6f, "stage2_controlnet_start inherited");
        CHECK(std::fabs(tp.stage2_controlnet_end_percent - 0.40f) < 1e-6f, "stage2_controlnet_end inherited");
        // pass2_denoise=0.65, 4 steps -> pct = {0.35, 0.5125, 0.675, 0.8375}. Inherited [0.0, 0.40] => {1,0,0,0}.
        CHECK(tp.stage2_controlnet_active_steps == std::vector<uint8_t>({1, 0, 0, 0}),
              "pass2_denoise=0.65 with inherited [0.0, 0.40] must activate only step 0");
    }

    // 2. Independent Pass-2 ControlNet CLI overrides with pass2_denoise=0.65 (starts at pct=0.35)
    {
        std::vector<std::string> args = {
            "--mode", "t2va", "--twopass",
            "--width", "960", "--height", "544", "--frames", "124",
            "--steps", "20", "--dense-steps", "4",
            "--pass2-steps", "4", "--pass2-denoise", "0.65", "--pass2-dense-steps", "1",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth_544p.mp4",
            "--control-strength", "0.70", "--control-start", "0.0", "--control-end", "0.40",
            "--pass2-controlnet", "1",
            "--pass2-control-video", "synth://depth_1088p.mp4",
            "--pass2-control-strength", "0.55",
            "--pass2-control-start", "0.35",
            "--pass2-control-end", "0.70"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "custom pass2-controlnet CLI failed: " + err);
        CHECK(plan.request.pass2_control_video_path == "synth://depth_1088p.mp4", "pass2_control_video parsed");
        CHECK(plan.request.effective_pass2_control_video_path() == "synth://depth_1088p.mp4", "effective pass2 video");
        CHECK(std::fabs(plan.request.effective_pass2_control_strength() - 0.55f) < 1e-6f, "pass2 strength");
        CHECK(std::fabs(plan.request.effective_pass2_control_start() - 0.35f) < 1e-6f, "pass2 start");
        CHECK(std::fabs(plan.request.effective_pass2_control_end() - 0.70f) < 1e-6f, "pass2 end");
        const auto& tp = *plan.validated.twopass_plan;
        CHECK(std::fabs(tp.stage2_controlnet_strength - 0.55f) < 1e-6f, "tp.stage2_controlnet_strength == 0.55");
        CHECK(std::fabs(tp.stage2_controlnet_start_percent - 0.35f) < 1e-6f, "tp.stage2_controlnet_start == 0.35");
        CHECK(std::fabs(tp.stage2_controlnet_end_percent - 0.70f) < 1e-6f, "tp.stage2_controlnet_end == 0.70");
        // pct = {0.35, 0.5125, 0.675, 0.8375} against [0.35, 0.70] => {1, 1, 1, 0}
        CHECK(tp.stage2_controlnet_active_steps == std::vector<uint8_t>({1, 1, 1, 0}),
              "pass2_denoise=0.65 with custom [0.35, 0.70] must activate steps 0,1,2");
        CHECK(tp.max_peak_vram_mib <= 32768.0, "1088p pass2-controlnet VRAM estimate must stay <= 32768 MiB");
    }

    // 3. Delayed Pass-2 window [0.50, 0.85] skips step 0 (pct=0.35) and activates steps 1,2,3
    {
        std::vector<std::string> args = {
            "--mode", "t2va", "--twopass",
            "--width", "960", "--height", "544", "--frames", "22",
            "--pass2-steps", "4", "--pass2-denoise", "0.65",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth_544p.mp4",
            "--control-strength", "0.70", "--control-start", "0.0", "--control-end", "0.40",
            "--pass2-controlnet", "1",
            "--pass2-control-start", "0.50", "--pass2-control-end", "0.85"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "delayed pass2 window CLI failed: " + err);
        const auto& tp = *plan.validated.twopass_plan;
        CHECK(tp.stage2_controlnet_active_steps == std::vector<uint8_t>({0, 1, 1, 1}),
              "pass2_denoise=0.65 with [0.50, 0.85] must activate steps 1,2,3");
    }

    // 4. Pass-2 strength=0.0 disables Pass-2 ControlNet while keeping Pass-1 active
    {
        std::vector<std::string> args = {
            "--mode", "t2va", "--twopass",
            "--width", "960", "--height", "544", "--frames", "22",
            "--steps", "20", "--pass2-steps", "4", "--pass2-denoise", "0.65",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth_544p.mp4",
            "--control-strength", "0.70", "--control-start", "0.0", "--control-end", "0.40",
            "--pass2-controlnet", "1", "--pass2-control-strength", "0.0"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "pass2 strength=0 CLI failed: " + err);
        CHECK(plan.validated.controlnet_active, "Pass-1 ControlNet remains active");
        const auto& tp = *plan.validated.twopass_plan;
        CHECK(tp.stage2_controlnet_active_steps == std::vector<uint8_t>({0, 0, 0, 0}),
              "pass2 strength=0 must produce all-zero stage2_controlnet_active_steps");
    }

    // 5. Server JSON parsing for Pass-2 ControlNet fields
    {
        const std::string json_body =
            "{\"mode\":\"t2va\",\"twopass\":true,\"width\":960,\"height\":544,\"frames\":22,"
            "\"steps\":20,\"pass2_steps\":4,\"pass2_denoise\":0.65,"
            "\"controlnet_path\":\"synth://union20.safetensors\","
            "\"control_video\":\"synth://depth_544p.mp4\","
            "\"control_strength\":0.7,\"control_start\":0.0,\"control_end\":0.4,"
            "\"pass2_controlnet\":true,"
            "\"pass2_control_video\":\"synth://depth_1088p.mp4\","
            "\"pass2_control_strength\":0.6,"
            "\"pass2_control_start\":0.35,"
            "\"pass2_control_end\":0.7}";
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_server_parity_json(json_body, plan, &err, false),
              "JSON pass2-controlnet parse failed: " + err);
        CHECK(plan.request.pass2_controlnet, "JSON pass2_controlnet");
        CHECK(plan.request.pass2_control_video_path == "synth://depth_1088p.mp4", "JSON pass2_control_video");
        CHECK(std::fabs(plan.request.pass2_control_strength - 0.6f) < 1e-6f, "JSON pass2_control_strength");
        CHECK(std::fabs(plan.request.pass2_control_start - 0.35f) < 1e-6f, "JSON pass2_control_start");
        CHECK(std::fabs(plan.request.pass2_control_end - 0.70f) < 1e-6f, "JSON pass2_control_end");
        const auto& tp = *plan.validated.twopass_plan;
        CHECK(tp.stage2_controlnet_active_steps == std::vector<uint8_t>({1, 1, 1, 0}),
              "JSON pass2-controlnet active steps mismatch");
    }

    // 6. Invalid Pass-2 ControlNet range & value rejections
    {
        const std::vector<std::string> base = {
            "--mode", "t2va", "--twopass",
            "--width", "960", "--height", "544", "--frames", "22",
            "--pass2-steps", "4", "--pass2-denoise", "0.65",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth_544p.mp4",
            "--control-strength", "0.70", "--control-start", "0.0", "--control-end", "0.40",
            "--pass2-controlnet", "1"
        };
        auto expect_reject = [&](const std::string& label, const std::vector<std::string>& extra) -> bool {
            std::vector<std::string> args = base;
            args.insert(args.end(), extra.begin(), extra.end());
            FullModeExecutionPlan bad_plan{};
            std::string bad_err;
            CHECK(!parse_and_plan_parity_cli(args, bad_plan, &bad_err),
                  "must reject invalid pass2 controlnet case: " + label);
            return true;
        };
        if (!expect_reject("negative strength", {"--pass2-control-strength", "-0.1"})) return false;
        if (!expect_reject("excessive strength", {"--pass2-control-strength", "12.0"})) return false;
        if (!expect_reject("start < 0", {"--pass2-control-start", "-0.05"})) return false;
        if (!expect_reject("start > 1", {"--pass2-control-start", "1.05"})) return false;
        if (!expect_reject("end < 0", {"--pass2-control-end", "-0.05"})) return false;
        if (!expect_reject("end > 1", {"--pass2-control-end", "1.05"})) return false;
        if (!expect_reject("explicit start > end", {"--pass2-control-start", "0.75", "--pass2-control-end", "0.45"})) return false;
        if (!expect_reject("explicit start > inherited end", {"--pass2-control-start", "0.55"})) return false;

        // Direct H3FullModeSpec rejection via validate_h3_full_mode_spec
        H3FullModeSpec sp{};
        sp.mode = H3GenerationMode::T2VA;
        sp.width = 960; sp.height = 544; sp.length = 22; sp.steps = 20;
        sp.twopass.enabled = true; sp.twopass.stage2_steps = 4; sp.twopass.stage2_denoise = 0.65f;
        sp.controlnet.enabled = true;
        sp.controlnet.has_control_video = true;
        sp.controlnet.strength = 0.70f;
        sp.controlnet.start_percent = 0.0f;
        sp.controlnet.end_percent = 0.40f;
        sp.controlnet.pass2_enabled = true;
        sp.controlnet.pass2_start_percent = 0.80f;
        sp.controlnet.pass2_end_percent = 0.50f;
        H3ValidatedModePlan vp{};
        CHECK(!validate_h3_full_mode_spec(sp, vp, &err), "validate_h3_full_mode_spec must reject pass2 start > end");
    }

    std::cout << "[PASS] Pass-2 ControlNet CLI/JSON parsing, inheritance, denoise=0.65 gating & invalid rejections verified\n";
    return true;
}

} // namespace

int main() {
    const fs::path scratch = r9700::default_scratch_dir("test_h3_controlnet_plan_cpu");
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code ec; fs::remove_all(dir, ec); }
    } guard{scratch};
    fs::create_directories(scratch);

    if (!test_real_124key_checkpoint_probe()) return 1;
    if (!test_synthetic_schema_and_rejections(scratch)) return 1;
    if (!test_ieee754_sigma_step_gating()) return 1;
    if (!test_pass2_lora_non_inheritance_and_stage_c_residency()) return 1;
    if (!test_http_confinement(scratch)) return 1;
    if (!test_pass2_controlnet_cli_json_and_gating()) return 1;
    std::cout << "ALL CONTROLNET PLAN CPU TESTS PASSED!\n";
    return 0;
}

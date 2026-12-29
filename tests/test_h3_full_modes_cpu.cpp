#include "r9700/paths.hpp"
#include "models/h3/h3_full_modes.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace r9700;
using namespace r9700::models::h3;
namespace fs = std::filesystem;

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << #cond \
                      << std::endl;                                               \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

struct FakeTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string raw_bytes;
};

void pwrite_all(int fd, const void* buf, size_t len, off_t offset) {
    const char* p = static_cast<const char*>(buf);
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = ::pwrite(fd, p, rem, offset);
        CHECK(n > 0);
        p += n;
        rem -= static_cast<size_t>(n);
        offset += n;
    }
}

void write_fake_st(const std::string& path, const std::string& meta_json, const std::vector<FakeTensorSpec>& ts) {
    std::string hdr = "{";
    bool first = true;
    if (!meta_json.empty()) { hdr += "\"__metadata__\":" + meta_json; first = false; }
    uint64_t off = 0;
    std::vector<std::pair<uint64_t, std::string>> patches;
    for (const auto& t : ts) {
        if (!first) hdr += ",";
        first = false;
        uint64_t nb = t.raw_bytes.size();
        if (nb == 0) {
            nb = (t.dtype == "I8" || t.dtype == "U8") ? 1ULL : ((t.dtype == "BF16" || t.dtype == "F16") ? 2ULL : 4ULL);
            for (int64_t d : t.shape) nb *= static_cast<uint64_t>(d);
        }
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(t.shape[i]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
        if (!t.raw_bytes.empty()) patches.emplace_back(off, t.raw_bytes);
        off += nb;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    const uint64_t data_base = 8 + hlen;
    const uint64_t total_size = data_base + off;

    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    CHECK(fd >= 0);
    pwrite_all(fd, &hlen, 8, 0);
    pwrite_all(fd, hdr.data(), hdr.size(), 8);
    CHECK(::ftruncate(fd, static_cast<off_t>(total_size)) == 0);
    for (const auto& [poff, bytes] : patches) {
        pwrite_all(fd, bytes.data(), bytes.size(), static_cast<off_t>(data_base + poff));
    }
    CHECK(::close(fd) == 0);
}

void test_modes_canvas_and_temporal() {
    H3GenerationMode gm{};
    CHECK(parse_h3_generation_mode("T2VA", gm) && gm == H3GenerationMode::T2VA);
    CHECK(parse_h3_generation_mode("fl2va", gm) && gm == H3GenerationMode::FL2VA);
    CHECK(parse_h3_generation_mode("Ref2VA", gm) && gm == H3GenerationMode::Ref2VA);
    CHECK(parse_h3_generation_mode("h3_image", gm) && gm == H3GenerationMode::H3Image);

    const std::pair<int32_t, int32_t> canvases[] = {{960, 544}, {1280, 704}, {768, 1344}, {1920, 1088}};
    const std::pair<int32_t, int32_t> lengths[] = {{5, 5}, {120, 124}, {124, 124}, {240, 243}, {243, 243}, {360, 362}, {362, 362}};
    for (auto [w, h] : canvases) {
        for (auto [in_l, exp_l] : lengths) {
            H3FullModeSpec sp;
            sp.mode = H3GenerationMode::T2VA;
            sp.width = w; sp.height = h; sp.length = in_l;
            H3ValidatedModePlan plan;
            CHECK(validate_h3_full_mode_spec(sp, plan));
            CHECK(plan.aligned_width == w && plan.aligned_height == h && plan.temporal.frame_count == exp_l);
            int32_t k = (exp_l - 5) / 17;
            CHECK(plan.temporal.video_latent_t == 2 + 5 * k && plan.video_latent_shape[3] == h / 16 && plan.video_latent_shape[4] == w / 16);
        }
    }
    H3FullModeSpec bad; bad.width = 950; bad.height = 544;
    H3ValidatedModePlan bp;
    CHECK(!validate_h3_full_mode_spec(bad, bp));
    bad.auto_align_canvas = true;
    CHECK(validate_h3_full_mode_spec(bad, bp) && bp.aligned_width == 960);

    H3FullModeSpec img_sp; img_sp.mode = H3GenerationMode::H3Image; img_sp.width = 0; img_sp.height = 0;
    CHECK(validate_h3_full_mode_spec(img_sp, bp) && bp.aligned_width == 2048 && bp.temporal.audio_latent_t == 0);
    std::cout << "[PASS] T2VA / H3Image & 32-aligned WxH & 17k+5 (5s=124, 10s=243, 15s=362) verified\n";
}

void test_ref2va_multimodal() {
    for (auto sm : {H3RefImageSizeMode::Match, H3RefImageSizeMode::Max}) {
        H3FullModeSpec sp;
        sp.mode = H3GenerationMode::Ref2VA;
        sp.width = 960; sp.height = 544; sp.length = 124; sp.ref_image_size = sm;
        sp.ref_images = {{3000, 2000, nullptr, 0}, {1600, 1600, nullptr, 0}};
        sp.ref_videos = {{1920, 1080, 60, true, 90, nullptr, 0, nullptr, 0}};
        sp.ref_audios = {{80, nullptr, 0}};
        sp.prompt = "<Picture 1> and <Picture 2> follow <Audio 1><Video 1> with standalone <Audio 2>";
        H3ValidatedModePlan plan;
        CHECK(validate_h3_full_mode_spec(sp, plan));
        CHECK(plan.ref_presentation.size() == 5);
        CHECK(plan.ref_presentation[0].tag == "<Picture 1>" && plan.ref_presentation[1].tag == "<Picture 2>");
        CHECK(plan.ref_presentation[2].tag == "<Audio 1>" && plan.ref_presentation[3].tag == "<Video 1>");
        CHECK(plan.ref_presentation[4].tag == "<Audio 2>");
        if (sm == H3RefImageSizeMode::Max) CHECK(plan.ref_presentation[0].scaled_height >= 1984);
        else CHECK(plan.ref_presentation[0].scaled_width <= 960);
        CHECK(plan.ref_blocks.size() == 4 && plan.ref_blocks[2].kind == H3RefBlockKind::VideoAudio);
        CHECK(plan.pos_layout.target_origin_t > double(sp.text_len));
    }
    H3FullModeSpec bad; bad.mode = H3GenerationMode::Ref2VA; bad.ref_images = {{1024, 1024, nullptr, 0}}; bad.prompt = "<Picture 2>";
    H3ValidatedModePlan p2;
    CHECK(!validate_h3_full_mode_spec(bad, p2));
    std::cout << "[PASS] Ref2VA (<Picture i> + <Audio j><Video k> + standalone <Audio j>, match/max) verified\n";
}

void test_fl2va_guides_and_reinject() {
    const int32_t lh = 34, lw = 60, vt = 37, at = 207;
    const size_t pl = size_t(lh) * lw;
    std::vector<float> fl(24 * pl, 0.25f), ll(24 * pl, -0.5f), mvl(48 * pl, 0.75f), mal(64 * 40, 0.125f);
    H3FullModeSpec sp;
    sp.mode = H3GenerationMode::FL2VA; sp.width = 960; sp.height = 544; sp.length = 124;
    sp.guides = {
        H3GuideSpec::first_frame(fl.data(), fl.size()),
        H3GuideSpec::add_guide(39, 10, 40, mvl.data(), mvl.size(), mal.data(), mal.size()),
        H3GuideSpec::last_frame(ll.data(), ll.size()),
    };
    H3ValidatedModePlan plan;
    CHECK(validate_h3_full_mode_spec(sp, plan) && plan.keyframes.size() == 3);
    CHECK(plan.keyframes[0].resolved_frame_index == 0 && plan.keyframes[1].video_latent_t == 2 && plan.keyframes[2].resolved_frame_index == 123);

    H3KeyframeReinjectState rst;
    CHECK(build_h3_keyframe_reinject_state(vt, lh, lw, at, plan.keyframes, rst));
    CHECK(rst.has_masked_video && rst.has_masked_audio && !rst.video_patch_row_mask.empty() && !rst.audio_row_mask.empty());
    std::vector<float> vn(24 * vt * pl, 1.0f), vx(24 * vt * pl, 2.0f), an(64 * at, 1.0f), ax(64 * at, 2.0f);
    CHECK(reinject_h3_keyframe_latents_step(rst, 0.5f, 12.0f, 3.0f, vn.data(), vx.data(), an.data(), ax.data()));
    CHECK(std::fabs(vx[0] - (0.5f * 0.25f + 0.5f * 1.0f)) < 1e-5f && std::fabs(vx[5 * pl] - 2.0f) < 1e-5f);

    std::vector<float> tr(8, 9.0f), cr(4, 3.0f), pk;
    uint8_t um[3] = {0, 1, 1};
    CHECK(pack_h3_rows_with_cond_mask(tr.data(), 2, cr.data(), 1, um, 4, pk) && pk[0] == 3.0f && pk[4] == 9.0f);
    std::cout << "[PASS] FL2VA first/last + AddGuide(frame_idx) + Reinject verified\n";
}

void test_multilora_cfg_and_twopass() {
    std::vector<std::string> raw = {"--lora /models/style_v1.safetensors:0.75", "/models/detail_bf16.safetensors:-0.25"};
    std::vector<H3LoraSpec> loras;
    CHECK(parse_h3_lora_specs(raw, loras) && loras.size() == 2 && std::fabs(loras[0].strength - 0.75f) < 1e-6f);
    H3LoraSpec turbo;
    CHECK(parse_h3_lora_spec((r9700::default_models_dir() + "/loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors:1.0"), turbo) && turbo.is_turbo);

    H3FullModeSpec sp;
    sp.mode = H3GenerationMode::Ref2VA; sp.width = 960; sp.height = 544; sp.length = 124;
    sp.cfg = 3.5f; sp.negative_prompt = "blurry"; sp.loras = loras;
    sp.ref_images = {{1280, 720, nullptr, 0}}; sp.prompt = "<Picture 1> talking";
    sp.controlnet.enabled = true; sp.controlnet.start_percent = 0.0f; sp.controlnet.end_percent = 0.8f;
    sp.twopass.enabled = true; sp.twopass.stage2_steps = 4; sp.twopass.stage2_denoise = 0.50f;
    sp.twopass.stage2_lock_audio = true; sp.twopass.stage2_loras = {turbo};

    H3ValidatedModePlan plan;
    CHECK(validate_h3_full_mode_spec(sp, plan) && plan.cfg_plan.enabled && plan.neg_layout.has_value() && plan.controlnet_active);
    const auto& tp = *plan.twopass_plan;
    CHECK(tp.stage2_width == 1920 && tp.stage2_height == 1088 && tp.stage2_sample_cfg.lock_audio);
    CHECK(std::fabs(tp.stage2_sample_cfg.denoise - 0.50f) < 1e-6f && tp.requires_lora_refold_before_b2);
    CHECK(tp.vram_stages.size() == 5 && tp.max_peak_vram_mib <= 32768.0);
    float vc[2] = {2.0f, 4.0f}, vu[2] = {1.0f, 2.0f}, vo[2] = {}, ac[2] = {1.0f, 1.0f}, au[2] = {}, ao[2] = {5.0f, 5.0f};
    combine_h3_cfg_velocity_av(vc, vu, vo, 2, ac, au, ao, 2, 3.0f, true);
    CHECK(std::fabs(vo[0] - 4.0f) < 1e-5f && ao[0] == 0.0f);
    std::cout << "[PASS] Multi-LoRA + CFG>1 + Two-Pass B1->C->B2(1088p Turbo denoise=0.50 lock_audio)->D verified\n";
}

void test_twopass_arbitrary_scale_and_ar_guard() {
    double sw = 0.0, sh = 0.0, drift = 0.0;
    std::string err;

    // 1. 1344x768 -> 1920x1088 (+0.84% AR drift) PASS
    CHECK(validate_twopass_aspect_and_scale(1344, 768, 1920, 1088, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(sw - (1920.0 / 1344.0)) < 1e-9 && std::fabs(sh - (1088.0 / 768.0)) < 1e-9);
    CHECK(std::fabs(drift - (1.0 / 119.0)) < 1e-9);

    // 2. 1280x736 -> 1920x1088 (+1.47% AR drift) PASS
    CHECK(validate_twopass_aspect_and_scale(1280, 736, 1920, 1088, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(sw - 1.5) < 1e-9 && std::fabs(sh - (1088.0 / 736.0)) < 1e-9);
    CHECK(std::fabs(drift - (1.0 / 68.0)) < 1e-9);

    // 3. 1152x640 -> 1920x1088 (-1.96% AR drift) and 864x480 -> 1920x1088 (-1.96% AR drift) PASS
    CHECK(validate_twopass_aspect_and_scale(1152, 640, 1920, 1088, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(drift - (1.0 / 51.0)) < 1e-9);
    CHECK(validate_twopass_aspect_and_scale(864, 480, 1920, 1088, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(drift - (1.0 / 51.0)) < 1e-9);

    // 4. 768x448 -> 1920x1120 (exact 2.5x, 0.0% AR) PASS; 768x448 -> 1920x1088 (+2.94% AR) REJECTED by default, PASS with allow_aspect_stretch
    CHECK(validate_twopass_aspect_and_scale(768, 448, 1920, 1120, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(sw - 2.5) < 1e-9 && std::fabs(sh - 2.5) < 1e-9 && drift < 1e-12);
    err.clear();
    CHECK(!validate_twopass_aspect_and_scale(768, 448, 1920, 1088, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(drift - (1.0 / 34.0)) < 1e-9 && err.find("1344x768") != std::string::npos);
    CHECK(validate_twopass_aspect_and_scale(768, 448, 1920, 1088, true, 0.02, &sw, &sh, &drift, &err));

    // 5. 1280x704 -> 1920x1088 (-2.94% AR drift) REJECTED by default, PASS with allow_aspect_stretch=true
    err.clear();
    CHECK(!validate_twopass_aspect_and_scale(1280, 704, 1920, 1088, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(std::fabs(drift - (1.0 / 34.0)) < 1e-9);
    CHECK(err.find("1344x768") != std::string::npos && err.find("1280x736") != std::string::npos);
    CHECK(validate_twopass_aspect_and_scale(1280, 704, 1920, 1088, true, 0.02, &sw, &sh, &drift, &err));

    // 6. Scale < 1.0, Scale > 4.0, and non-32-aligned REJECTED; exact 1.0x and 4.0x PASS
    CHECK(!validate_twopass_aspect_and_scale(1920, 1088, 960, 544, true, 0.02, &sw, &sh, &drift, &err));
    CHECK(!validate_twopass_aspect_and_scale(480, 288, 1952, 1152, true, 0.02, &sw, &sh, &drift, &err));
    CHECK(!validate_twopass_aspect_and_scale(384, 224, 1920, 1088, true, 0.02, &sw, &sh, &drift, &err));
    CHECK(!validate_twopass_aspect_and_scale(1340, 768, 1920, 1088, true, 0.02, &sw, &sh, &drift, &err));
    CHECK(!validate_twopass_aspect_and_scale(1344, 768, 1920, 1080, true, 0.02, &sw, &sh, &drift, &err));
    CHECK(validate_twopass_aspect_and_scale(1344, 768, 1344, 768, false, 0.02, &sw, &sh, &drift, &err));
    CHECK(validate_twopass_aspect_and_scale(480, 288, 1920, 1152, false, 0.02, &sw, &sh, &drift, &err));

    // 7. Full plan validation for 1344x768 -> 1920x1088 (with B1 + P2 ControlNet) and VRAM < 29.5 GiB
    {
        H3FullModeSpec sp;
        sp.mode = H3GenerationMode::Ref2VA;
        sp.width = 1344; sp.height = 768; sp.length = 243;
        sp.ref_images = {{1280, 720, nullptr, 0}};
        sp.prompt = "<Picture 1> walking";
        sp.controlnet.enabled = true;
        sp.controlnet.strength = 0.70f;
        sp.controlnet.start_percent = 0.0f;
        sp.controlnet.end_percent = 0.40f;
        sp.controlnet.pass2_enabled = true;
        sp.controlnet.pass2_strength = 0.55f;
        sp.controlnet.pass2_start_percent = 0.35f;
        sp.controlnet.pass2_end_percent = 0.70f;
        sp.twopass.enabled = true;
        sp.twopass.stage2_width = 1920;
        sp.twopass.stage2_height = 1088;
        sp.twopass.stage2_steps = 4;
        sp.twopass.stage2_denoise = 0.50f;

        H3ValidatedModePlan plan;
        CHECK(validate_h3_full_mode_spec(sp, plan, &err));
        CHECK(plan.twopass_plan.has_value());
        const auto& tp = *plan.twopass_plan;
        CHECK(tp.stage1_width == 1344 && tp.stage1_height == 768);
        CHECK(tp.stage2_width == 1920 && tp.stage2_height == 1088);
        CHECK(std::fabs(tp.scale_w - (1920.0 / 1344.0)) < 1e-9);
        CHECK(std::fabs(tp.scale_h - (1088.0 / 768.0)) < 1e-9);
        CHECK(std::fabs(tp.aspect_ratio_drift - (1.0 / 119.0)) < 1e-9);
        CHECK(!tp.handoff_cfg.enforce_2x_spatial);
        CHECK(std::fabs(tp.handoff_cfg.min_spatial_scale - 1.0f) < 1e-6f);
        CHECK(std::fabs(tp.handoff_cfg.max_spatial_scale - 4.0f) < 1e-6f);
        CHECK(std::fabs(tp.handoff_cfg.max_aspect_ratio_drift - 0.02f) < 1e-6f);
        CHECK(!tp.handoff_cfg.allow_aspect_stretch);
        CHECK(tp.max_peak_vram_mib < 29.5 * 1024.0);
    }

    // 8. Full plan rejects 1280x704 -> 1920x1088 by default, accepts when allow_aspect_stretch=true
    {
        H3FullModeSpec sp;
        sp.mode = H3GenerationMode::T2VA;
        sp.width = 1280; sp.height = 704; sp.length = 124;
        sp.twopass.enabled = true;
        sp.twopass.stage2_width = 1920;
        sp.twopass.stage2_height = 1088;
        H3ValidatedModePlan plan;
        CHECK(!validate_h3_full_mode_spec(sp, plan, &err));
        sp.twopass.allow_aspect_stretch = true;
        CHECK(validate_h3_full_mode_spec(sp, plan, &err));
        CHECK(plan.twopass_plan.has_value() && plan.twopass_plan->handoff_cfg.allow_aspect_stretch);
    }

    std::cout << "[PASS] Two-Pass arbitrary [1.0x, 4.0x] scale, Veto #8 AR drift guard & dynamic VRAM verified\n";
}

void test_twopass_handoff_arbitrary_scale(const std::string& scratch) {
    using namespace r9700::app;
    const fs::path dir = fs::path(scratch) / "handoff_arb";
    fs::create_directories(dir);
    const int32_t text_len = 4, text_dim = 64, t1 = 2, h1 = 6, w1 = 10, ta = 4;
    std::vector<__hip_bfloat16> text_embeds(static_cast<size_t>(text_len * text_dim));
    for (size_t i = 0; i < text_embeds.size(); ++i) text_embeds[i] = static_cast<__hip_bfloat16>(0.1f);

    H3CondAssembleInput s1_in;
    s1_in.seed = 123; s1_in.steps = 4; s1_in.denoise = 1.0f; s1_in.stage = "768p";
    s1_in.orig_t = t1; s1_in.orig_h = h1; s1_in.orig_w = w1; s1_in.audio_t = ta;
    s1_in.text_embeds = text_embeds.data(); s1_in.text_len = text_len; s1_in.text_dim = text_dim;

    const std::string s1_cond = (dir / "s1_cond.safetensors").string();
    const std::string s1_lat  = (dir / "s1_lat.safetensors").string();
    std::string err;
    CHECK(assemble_h3_cond_safetensors(s1_cond, s1_in, &err));
    std::vector<float> v1(static_cast<size_t>(24 * t1 * h1 * w1), 0.25f);
    std::vector<float> a1(static_cast<size_t>(32 * 2 * ta), -0.1f);
    CHECK(H3CondIO::save_latent_out(s1_lat, v1.data(), {1, 24, t1, h1, w1}, a1.data(), {1, 32, 2, ta}, {}, &err));

    // 1.5x exact (h2=9, w2=15, AR drift=0%) PASS with default cfg (enforce_2x_spatial=false)
    {
        const int32_t h2 = 9, w2 = 15;
        std::vector<float> v2(static_cast<size_t>(24 * t1 * h2 * w2), 0.5f);
        Stage2HandoffResult res{};
        CHECK(build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2.data(), {1, 24, t1, h2, w2},
            (dir / "s2_1p5x.safetensors").string(), &res, &err));
        CHECK(res.stage2_video_shape[3] == h2 && res.stage2_video_shape[4] == w2);

        // Same 1.5x shape MUST be rejected when enforce_2x_spatial=true
        Stage2HandoffConfig strict_2x{};
        strict_2x.enforce_2x_spatial = true;
        CHECK(!build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2.data(), {1, 24, t1, h2, w2},
            (dir / "s2_strict2x.safetensors").string(), nullptr, &err, strict_2x));
    }

    // Temporal mismatch T2 != T1 MUST be rejected
    {
        std::vector<float> v2_bad_t(static_cast<size_t>(24 * (t1 + 1) * (h1 * 2) * (w1 * 2)), 0.5f);
        CHECK(!build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2_bad_t.data(), {1, 24, t1 + 1, h1 * 2, w1 * 2},
            (dir / "s2_bad_t.safetensors").string(), nullptr, &err));
    }

    // Scale < 1.0 or > 4.0 MUST be rejected
    {
        std::vector<float> v2_small(static_cast<size_t>(24 * t1 * (h1 - 1) * w1), 0.5f);
        CHECK(!build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2_small.data(), {1, 24, t1, h1 - 1, w1},
            (dir / "s2_small.safetensors").string(), nullptr, &err));
        std::vector<float> v2_huge(static_cast<size_t>(24 * t1 * (h1 * 5) * (w1 * 5)), 0.5f);
        CHECK(!build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2_huge.data(), {1, 24, t1, h1 * 5, w1 * 5},
            (dir / "s2_huge.safetensors").string(), nullptr, &err));
    }

    // AR drift > 2% (h1=6,w1=10 -> h2=9,w2=16 => AR2/AR1 = 1.0667 => +6.67%) rejected by default, passes with allow_aspect_stretch=true
    {
        const int32_t h2 = 9, w2 = 16;
        std::vector<float> v2_stretch(static_cast<size_t>(24 * t1 * h2 * w2), 0.5f);
        CHECK(!build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2_stretch.data(), {1, 24, t1, h2, w2},
            (dir / "s2_stretch_rej.safetensors").string(), nullptr, &err));
        Stage2HandoffConfig stretch_cfg{};
        stretch_cfg.allow_aspect_stretch = true;
        CHECK(build_stage2_cond_from_stage1(
            s1_cond, s1_lat, v2_stretch.data(), {1, 24, t1, h2, w2},
            (dir / "s2_stretch_ok.safetensors").string(), nullptr, &err, stretch_cfg));
    }

    std::cout << "[PASS] Stage2 handoff arbitrary spatial scale, T2==T1, enforce_2x_spatial & AR drift guard verified\n";
}

void test_probes_and_quant_redline(const std::string& scratch) {
    const std::string root = r9700::default_models_dir();
    const std::tuple<std::string, bool, bool> real_dits[] = {
        {root + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors", false, true},
        {root + "/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors", false, true},
        {root + "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", true, true},
        {root + "/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", true, false},
    };
    int real_cnt = 0;
    for (const auto& [p, exp_pruned, exp_aud] : real_dits) {
        if (!fs::exists(p)) continue;
        H3DitVariantInfo info;
        CHECK(probe_h3_dit_variant(p, info));
        CHECK(info.num_layers == 50 && info.hidden_size == 5376 && info.num_attention_heads == 56 && info.text_dim == 5120);
        CHECK(info.adaln_is_pruned == exp_pruned && info.has_audio_stream == exp_aud && info.is_int8_quantized && info.is_convrot);
        ++real_cnt;
        std::cout << "  [REAL DiT] " << info.variant_tag << " hidden=" << info.hidden_size << " heads=" << info.num_attention_heads
                  << " pruned=" << info.adaln_is_pruned << " pdd=" << info.pdd_steps << "\n";
    }
    if (real_cnt == 0 && !require_real_models()) {
        std::cout << "[SKIP] real DiT checkpoints not present in " << root << "\n";
    } else {
        CHECK(real_cnt >= 1);
    }

    std::string real_cn = root + "/model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors";
    if (fs::exists(real_cn)) {
        H3FunControlNetSchema cs;
        CHECK(probe_h3_fun_controlnet(real_cn, cs));
        CHECK(cs.num_control_blocks == 10 && cs.contains_layers_0_10_20_30_40 && cs.hidden_size == 5376);
        CHECK(cs.has_control_proj_in && cs.first_block_has_before_proj && cs.all_blocks_have_after_proj && cs.inpaint_post_norm);
        std::cout << "  [REAL ControlNet] blocks=" << cs.num_control_blocks << " L0/10/20/30/40=1 in_dim=" << cs.control_in_dim << "\n";
    }
    std::string real_iv = root + "/vae/minimax_h3_image_vae_fp16.safetensors";
    if (fs::exists(real_iv)) {
        H3ImageVaeSchema vs;
        CHECK(probe_h3_image_vae(real_iv, vs));
        CHECK(vs.has_encoder && vs.has_decoder && vs.latent_channels == 24 && vs.decoder_num_layers == 24 && vs.spatial_compression == 16);
        std::cout << "  [REAL ImageVAE] latent_c=" << vs.latent_channels << " dec_layers=" << vs.decoder_num_layers << " reg_tok=" << vs.num_register_tokens << "\n";
    }
    std::string real_q4 = root + "/text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors";
    if (fs::exists(real_q4)) {
        SafetensorsMmap q4m;
        CHECK(q4m.open(real_q4) && !validate_lossless_quant_safetensors(q4m, real_q4));
    }

    // Dynamic probe for 5120 & H3.1 6144 + synthetic FunControlNet v1 (5 blocks -> 0,10,20,30,40) + INT4 rejection
    for (auto [hid, heads, layers] : std::vector<std::tuple<int32_t, int32_t, int32_t>>{{5120, 40, 50}, {6144, 48, 60}}) {
        std::string p = scratch + "/synth_" + std::to_string(hid) + ".safetensors";
        std::vector<FakeTensorSpec> ts = {{"video_patch_proj.weight", "F32", {hid, 96}, ""}, {"audio_patch_proj.weight", "F32", {hid, 32}, ""}, {"rope.inv_freq", "F32", {16}, ""}};
        for (int i = 0; i < layers; ++i) {
            std::string b = "blocks." + std::to_string(i) + ".";
            ts.push_back({b + "mlp.fc2.weight", "I8", {hid, hid * 3}, ""});
            ts.push_back({b + "attn.out_proj.weight", "I8", {hid, heads * 128}, ""});
            ts.push_back({b + "attn.q_norm.weight", "BF16", {128}, ""});
            ts.push_back({b + "adaln_proj.linear.weight", "I8", {hid * 18, hid / 2}, ""});
        }
        write_fake_st(p, "", ts);
        H3DitVariantInfo di;
        CHECK(probe_h3_dit_variant(p, di) && di.hidden_size == hid && di.num_attention_heads == heads && di.num_layers == layers);
        CHECK(fs::remove(p));
    }
    H3LoraSpec bl; CHECK(!parse_h3_lora_spec("/tmp/lora_awq_gptq.safetensors:1.0", bl));
    std::string q4p = scratch + "/bad_q4.safetensors", q4j = "{\"format\":\"int4_blockwise\"}";
    write_fake_st(q4p, "", {{"blocks.0.mlp.fc2.weight", "I8", {5120, 13824}, ""}, {"blocks.0.mlp.fc2.comfy_quant", "U8", {int64_t(q4j.size())}, q4j}});
    H3DitVariantInfo bd; CHECK(!probe_h3_dit_variant(q4p, bd));
    CHECK(fs::remove(q4p));
    std::cout << "[PASS] Real disk H3/ControlNet/ImageVAE + dynamic 5120 & H3.1(6144) + INT4/AWQ/GPTQ rejection verified\n";
}

} // namespace

int main() {
    const fs::path scratch_path = r9700::default_scratch_dir("test_h3_full_modes_cpu");
    struct ScratchGuard {
        fs::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } guard{scratch_path};
    const std::string scratch = scratch_path.string();
    fs::create_directories(scratch);
    test_modes_canvas_and_temporal();
    test_ref2va_multimodal();
    test_fl2va_guides_and_reinject();
    test_multilora_cfg_and_twopass();
    test_twopass_arbitrary_scale_and_ar_guard();
    test_twopass_handoff_arbitrary_scale(scratch);
    test_probes_and_quant_redline(scratch);
    std::cout << "ALL P1_FULL_MODES_v3 CPU TESTS PASSED!\n";
    return 0;
}

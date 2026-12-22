#include "app/h3_tier1_parity_bridge.hpp"
#include "models/h3/h3_controlnet_prep.hpp"
#include "r9700/paths.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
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

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

bool test_frame_count_and_fit_frames() {
    CHECK(compute_controlnet_frame_count(37) == 124, "T_lat=37 -> 124 frames");
    CHECK(compute_controlnet_frame_count(2) == 5, "T_lat=2 -> 5 frames");
    CHECK(compute_controlnet_frame_count(7) == 22, "T_lat=7 -> 22 frames");
    CHECK(compute_controlnet_frame_count(1) == 5, "T_lat=1 -> 5 frames");

    // 2 source frames of 4x4 RGB, fit to 5 target frames -> frames 2,3,4 clamp to frame 1
    std::vector<float> src(2 * 4 * 4 * 3, 0.0f);
    for (int i = 0; i < 4 * 4 * 3; ++i) { src[i] = 0.25f; src[4 * 4 * 3 + i] = 0.75f; }
    std::vector<float> out;
    std::string err;
    CHECK(fit_and_upscale_control_frames(src.data(), 2, 4, 4, 3, 5, 4, 4, out, &err), "fit_frames failed: " + err);
    CHECK(out.size() == 5 * 4 * 4 * 3, "unexpected output size");
    CHECK(near(out[0], 0.25f), "frame 0 mismatch");
    for (int f = 1; f < 5; ++f) {
        CHECK(near(out[static_cast<size_t>(f) * 4 * 4 * 3], 0.75f), "clamped frame mismatch");
    }
    std::cout << "[PASS] compute_controlnet_frame_count & _fit_frames clamping verified\n";
    return true;
}

bool test_common_upscale_center_crop_and_bilinear() {
    // Source: 1x2x4 (H=2, W=4, aspect=2.0), target: 2x2 (aspect=1.0)
    // old_aspect=2 > new_aspect=1 -> x = round((4 - 4*(1/2))/2) = 1 -> center columns {1, 2}
    std::vector<float> src(2 * 4 * 3, 0.0f);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 4; ++x) {
            const float val = (x == 1 || x == 2) ? 0.8f : 0.1f;
            for (int c = 0; c < 3; ++c) src[(y * 4 + x) * 3 + c] = val;
        }
    }
    std::vector<float> out;
    std::string err;
    CHECK(fit_and_upscale_control_frames(src.data(), 1, 2, 4, 3, 1, 2, 2, out, &err), "center crop failed: " + err);
    for (float v : out) CHECK(near(v, 0.8f, 1e-5f), "center crop did not discard outer columns");

    // Bilinear align_corners=False check: 1x1x2 [0.0, 1.0] -> 1x1x4
    // src coords: (o + 0.5) * (2/4) - 0.5 = {-0.25 -> 0.0, 0.25, 0.75, 1.25 -> 1.0}
    const float line2[2] = {0.0f, 1.0f};
    std::vector<float> line4;
    CHECK(fit_and_upscale_control_frames(line2, 1, 1, 2, 1, 1, 4, 1, line4, &err), "bilinear failed: " + err);
    CHECK(line4.size() == 4, "line4 size");
    CHECK(near(line4[0], 0.0f) && near(line4[1], 0.25f) && near(line4[2], 0.75f) && near(line4[3], 1.0f),
          "align_corners=False bilinear values mismatch");

    // Pack [0, 1] -> [-1, 1]
    std::vector<float> thwc = {0.0f, 0.5f, 1.0f, 0.25f, 0.75f, 0.5f};
    std::vector<float> ncthw;
    pack_control_thwc01_to_vae_ncthw_neg1_1(thwc.data(), 1, 1, 2, ncthw);
    CHECK(ncthw.size() == 6, "packed size");
    CHECK(near(ncthw[0], -1.0f) && near(ncthw[1], -0.5f) &&
          near(ncthw[2], 0.0f) && near(ncthw[3], 0.5f) &&
          near(ncthw[4], 1.0f) && near(ncthw[5], 0.0f), "pack [-1, 1] layout/values mismatch");
    std::cout << "[PASS] common_upscale(bilinear, center) & pack_control_thwc01_to_vae_ncthw_neg1_1 verified\n";
    return true;
}

bool test_inpaint_post_norm_trilinear_and_49ch_concat() {
    // 1x2x2 image & mask: left column kept (mask=0 -> vis=1), right column hole (mask=1 -> vis=0)
    const float src_rgb[2 * 2 * 3] = {
        0.2f, 0.4f, 0.6f,   0.9f, 0.8f, 0.7f,
        0.3f, 0.5f, 0.7f,   0.1f, 0.2f, 0.3f,
    };
    const float mask_rgb[2 * 2 * 3] = {
        0.0f, 0.0f, 0.0f,   1.0f, 1.0f, 1.0f,
        0.1f, 0.1f, 0.1f,   0.9f, 0.9f, 0.9f,
    };
    std::vector<float> masked_ncthw, vis_1thw;
    std::string err;
    CHECK(prepare_inpaint_masked_rgb_and_visibility(
              src_rgb, mask_rgb, 1, 2, 2, 1, 2, 2, 3,
              2, 2, 2, masked_ncthw, vis_1thw, &err),
          "inpaint prep failed: " + err);
    const size_t plane = 2 * 2 * 2;
    CHECK(vis_1thw.size() == plane && masked_ncthw.size() == 3 * plane, "inpaint output sizes");
    const float im_mean[3] = {0.485f, 0.456f, 0.406f};
    const float im_std[3] = {0.229f, 0.224f, 0.225f};
    for (int f = 0; f < 2; ++f) {
        for (int y = 0; y < 2; ++y) {
            const size_t idx_keep = static_cast<size_t>(f * 4 + y * 2 + 0);
            const size_t idx_hole = static_cast<size_t>(f * 4 + y * 2 + 1);
            CHECK(near(vis_1thw[idx_keep], 1.0f) && near(vis_1thw[idx_hole], 0.0f), "visibility binarization");
            for (int c = 0; c < 3; ++c) {
                // VAE receives [-1, 1]; ImageNet norm converts ((x + 1)*0.5 - mean) / std
                const float v_hole = masked_ncthw[static_cast<size_t>(c) * plane + idx_hole];
                const float rgb01_hole = (v_hole + 1.0f) * 0.5f;
                const float post_norm = (rgb01_hole - im_mean[c]) / im_std[c];
                CHECK(near(rgb01_hole, im_mean[c], 1e-6f), "hole must equal IMAGENET_MEAN");
                CHECK(near(post_norm, 0.0f, 1e-5f), "hole post-ImageNet norm must be exact 0.0");
                const float exp_keep = src_rgb[(y * 2 + 0) * 3 + c] * 2.0f - 1.0f;
                CHECK(near(masked_ncthw[static_cast<size_t>(c) * plane + idx_keep], exp_keep, 1e-5f), "kept pixel mismatch");
            }
        }
    }

    // Also verify nullptr source defaults to zeros before IMAGENET_MEAN hole fill
    std::vector<float> masked_null_src, vis_null;
    CHECK(prepare_inpaint_masked_rgb_and_visibility(
              nullptr, mask_rgb, 0, 0, 0, 1, 2, 2, 3,
              1, 2, 2, masked_null_src, vis_null, &err),
          "inpaint null src failed: " + err);
    CHECK(near(masked_null_src[0], -1.0f), "null src kept pixel should be 0 -> -1.0 in VAE space");
    CHECK(near((masked_null_src[1] + 1.0f) * 0.5f, 0.485f, 1e-6f), "null src hole R must be 0.485");

    // Trilinear visibility_latent interpolation (align_corners=False)
    // [1, 2, 2, 2] with values 0 on t=0 and 1 on t=1 -> [1, 1, 1, 1, 1] should average to 0.5
    const float vis_cube[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    std::vector<float> vis_lat;
    CHECK(interpolate_visibility_trilinear_f32(vis_cube, 2, 2, 2, 1, 1, 1, vis_lat, &err), "trilinear failed: " + err);
    CHECK(vis_lat.size() == 1 && near(vis_lat[0], 0.5f, 1e-5f), "trilinear center average must be 0.5");

    // 49-ch concat: [hint(24) | vis(1) | masked(24)]
    const int32_t tl = 2, hl = 2, wl = 3;
    const size_t lplane = static_cast<size_t>(tl * hl * wl);
    std::vector<float> hint(24 * lplane, 1.5f), vis(lplane, 0.25f), masked(24 * lplane, -2.5f), out49;
    CHECK(concat_inpaint_control_latent_49ch(hint.data(), vis.data(), masked.data(), tl, hl, wl, out49, &err),
          "49ch concat failed: " + err);
    CHECK(out49.size() == 49 * lplane, "49ch output size");
    CHECK(near(out49[0], 1.5f) && near(out49[24 * lplane - 1], 1.5f), "hint slice mismatch");
    CHECK(near(out49[24 * lplane], 0.25f) && near(out49[25 * lplane - 1], 0.25f), "vis slice mismatch");
    CHECK(near(out49[25 * lplane], -2.5f) && near(out49[49 * lplane - 1], -2.5f), "masked slice mismatch");
    std::cout << "[PASS] inpaint_post_norm (IMAGENET_MEAN -> 0.0), trilinear visibility & 49-ch concat verified\n";
    return true;
}

bool test_ffmpeg_pipe2_image_roundtrip(const fs::path& scratch) {
    // Write a tiny 4x2 binary PPM image and decode via pipe2+fork+execv ffprobe/ffmpeg
    const fs::path ppm = scratch / "tiny_ctrl.ppm";
    {
        std::ofstream ofs(ppm, std::ios::binary);
        ofs << "P6\n4 2\n255\n";
        const uint8_t rgb[2 * 4 * 3] = {
            255, 0, 0,    0, 255, 0,    0, 0, 255,    255, 255, 255,
            0, 0, 0,      128, 64, 32,  10, 20, 30,   200, 100, 50,
        };
        ofs.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
    }
    std::vector<float> frames;
    int32_t t = 0, h = 0, w = 0;
    std::string err;
    CHECK(load_control_media_frames_rgb_f32(ppm.string(), 5, frames, t, h, w, &err),
          "pipe2+fork+execv ffmpeg image load failed: " + err);
    CHECK(t == 1 && h == 2 && w == 4 && frames.size() == 24, "decoded PPM dimensions mismatch");
    CHECK(near(frames[0], 1.0f, 1e-3f) && near(frames[1], 0.0f, 1e-3f) && near(frames[2], 0.0f, 1e-3f), "pixel (0,0) red");
    CHECK(near(frames[3], 0.0f, 1e-3f) && near(frames[4], 1.0f, 1e-3f) && near(frames[5], 0.0f, 1e-3f), "pixel (0,1) green");
    CHECK(near(frames[9], 1.0f, 1e-3f) && near(frames[10], 1.0f, 1e-3f) && near(frames[11], 1.0f, 1e-3f), "pixel (0,3) white");
    std::cout << "[PASS] pipe2+fork+execv ffprobe/ffmpeg media loader roundtrip verified\n";
    return true;
}

bool test_tier1_bridge_controlnet_stage_a() {
    Tier1BridgeConfig cfg{};
    cfg.probe_weights_on_disk = false;
    cfg.synthetic.allow_synthetic_weights = true;
    cfg.synthetic.allow_synthetic_media = true;
    Tier1ParityBridge bridge(cfg);

    // Depth mode -> 24-ch control_latent prepared in Stage A
    {
        std::vector<std::string> args = {
            "--mode", "t2va", "--width", "64", "--height", "64", "--frames", "5", "--steps", "4",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth.mp4",
            "--control-mode", "depth", "--control-strength", "0.70", "--control-start", "0.0", "--control-end", "0.40"
        };
        Tier1BridgeResult res{};
        std::string err;
        CHECK(bridge.run_cli(args, res, &err), "bridge depth run failed: " + err);
        CHECK(res.controlnet_prepared, "expected controlnet_prepared == true");
        CHECK(res.pipeline_result.stage_a.has_control_latent, "expected stage_a.has_control_latent == true");
        CHECK(res.pipeline_result.stage_a.control_latent_shape[1] == 24, "expected 24-ch depth control_latent");
    }
    // Inpaint mode -> 49-ch control_latent prepared in Stage A
    {
        std::vector<std::string> args = {
            "--mode", "t2va", "--width", "64", "--height", "64", "--frames", "5", "--steps", "4",
            "--controlnet", "synth://union20.safetensors",
            "--control-video", "synth://depth.mp4",
            "--control-inpaint-mask", "synth://mask.mp4",
            "--control-mode", "inpaint", "--control-strength", "0.80", "--control-start", "0.0", "--control-end", "0.50"
        };
        Tier1BridgeResult res{};
        std::string err;
        CHECK(bridge.run_cli(args, res, &err), "bridge inpaint run failed: " + err);
        CHECK(res.controlnet_prepared, "expected controlnet_prepared == true (inpaint)");
        CHECK(res.pipeline_result.stage_a.has_control_latent, "expected stage_a.has_control_latent == true (inpaint)");
        CHECK(res.pipeline_result.stage_a.control_latent_shape[1] == 49, "expected 49-ch inpaint control_latent");
    }
    std::cout << "[PASS] Tier1ParityBridge Stage-A ControlNet prep (24-ch depth & 49-ch inpaint) verified\n";
    return true;
}

} // namespace

int main() {
    const fs::path scratch = r9700::default_scratch_dir("test_h3_controlnet_prep_cpu");
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code ec; fs::remove_all(dir, ec); }
    } guard{scratch};
    fs::create_directories(scratch);

    if (!test_frame_count_and_fit_frames()) return 1;
    if (!test_common_upscale_center_crop_and_bilinear()) return 1;
    if (!test_inpaint_post_norm_trilinear_and_49ch_concat()) return 1;
    if (!test_ffmpeg_pipe2_image_roundtrip(scratch)) return 1;
    if (!test_tier1_bridge_controlnet_stage_a()) return 1;
    std::cout << "ALL CONTROLNET PREP CPU TESTS PASSED!\n";
    return 0;
}

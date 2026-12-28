#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

inline constexpr float H3_CONTROLNET_IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};

// ComfyUI MiniMax H3 Fun-ControlNet frame count from video latent T:
// max((T_lat - 2) // 5, 0) * 17 + 5  (e.g., T_lat=37 -> 124, T_lat=2 -> 5).
int32_t compute_controlnet_frame_count(int32_t video_latent_t) noexcept;

// Canonical center-crop box aligned to a reference aspect ratio (e.g. Pass-2 target AR).
struct ControlCropBox {
    int32_t x0 = 0;
    int32_t y0 = 0;
    int32_t w  = 0;
    int32_t h  = 0;
};

ControlCropBox compute_center_crop_box(
    int32_t src_w,
    int32_t src_h,
    int32_t target_w,
    int32_t target_h) noexcept;

// Load single image or video file into compact RGB uint8 [T, H, W, 3] (194 MB vs 3.1 GB f32)
// via pipe2 + fork + execv on ffprobe/ffmpeg (ZERO popen/system, ZERO GPU calls).
bool load_control_media_frames_rgb_u8(
    const std::string& path,
    int32_t max_frames_needed,
    std::vector<uint8_t>& out_frames_thwc_u8,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    std::string* err = nullptr);

// Load single image or video file into RGB float32 [T, H, W, 3] normalized to [0.0, 1.0]
// via pipe2 + fork + execv on ffprobe/ffmpeg (ZERO popen/system, ZERO GPU calls).
bool load_control_media_frames_rgb_f32(
    const std::string& path,
    int32_t max_frames_needed,
    std::vector<float>& out_frames_thwc,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    std::string* err = nullptr);

// ComfyUI _fit_frames (clamp index min(f, src_t - 1)) + common_upscale(bilinear, center):
// aspect-preserving center crop followed by align_corners=False bilinear resize.
bool fit_and_upscale_control_frames(
    const float* src_thwc,
    int32_t src_t,
    int32_t src_h,
    int32_t src_w,
    int32_t src_c,
    int32_t target_frames,
    int32_t dst_w,
    int32_t dst_h,
    std::vector<float>& out_thwc,
    std::string* err = nullptr,
    int32_t crop_ref_w = 0,
    int32_t crop_ref_h = 0);

// Pack [T, H, W, 3] in [0, 1] -> [1, 3, T, H, W] in [-1, 1] via v * 2.0f - 1.0f.
void pack_control_thwc01_to_vae_ncthw_neg1_1(
    const float* thwc,
    int32_t T,
    int32_t H,
    int32_t W,
    std::vector<float>& out_ncthw);

// ComfyUI Union 2.0 inpaint_post_norm preparation:
// - Binarize mask (> 0.5), _fit_frames + common_upscale(bilinear, center), re-threshold
//   visibility = 1.0 - (upscaled > 0.5 ? 1.0 : 0.0) into [1, T, H, W].
// - Fit/upscale optional source RGB (zeros if src_thwc_opt == nullptr).
// - Fill holes with IMAGENET_MEAN (0.485, 0.456, 0.406) so post-ImageNet norm == 0.0,
//   and pack into VAE input [1, 3, T, H, W] in [-1, 1].
bool prepare_inpaint_masked_rgb_and_visibility(
    const float* src_thwc_opt,
    const float* mask_thwc,
    int32_t src_t,
    int32_t src_h,
    int32_t src_w,
    int32_t mask_t,
    int32_t mask_h,
    int32_t mask_w,
    int32_t mask_c,
    int32_t target_frames,
    int32_t dst_w,
    int32_t dst_h,
    std::vector<float>& out_masked_vae_ncthw,
    std::vector<float>& out_visibility_1thw,
    std::string* err = nullptr);

// 3D trilinear interpolation (align_corners=False) from [1, in_t, in_h, in_w]
// to [1, 1, t_lat, h_lat, w_lat].
bool interpolate_visibility_trilinear_f32(
    const float* vis_1thw,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t t_lat,
    int32_t h_lat,
    int32_t w_lat,
    std::vector<float>& out_vis_latent,
    std::string* err = nullptr);

// Channel-axis concatenation [hint_24 | vis_1 | masked_24] -> [1, 49, t_lat, h_lat, w_lat].
bool concat_inpaint_control_latent_49ch(
    const float* hint_24,
    const float* vis_1,
    const float* masked_24,
    int32_t t_lat,
    int32_t h_lat,
    int32_t w_lat,
    std::vector<float>& out_49,
    std::string* err = nullptr);

} // namespace r9700::models::h3

#pragma once

#include "h3/image_pipeline_spec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace r9700::models::h3 {

// Reference-image visual condition timestep anchor matching ComfyUI MiniMaxH3ImageModel.
inline constexpr float kH3ImageRefCondTimestep = 0.999f;
inline constexpr int32_t kH3ImageSpatialPatch = 2;
inline constexpr double kH3ImageCoordScale = 32.0;

// ==========================================================================
// 1. Header-Only H3-Image Checkpoint Probe (8B header_len + JSON via pread)
// ==========================================================================
struct H3ImageCheckpointProbe {
    std::string path;
    uint64_t header_bytes = 0;
    int32_t num_tensors = 0;

    int32_t num_layers = 0;
    int32_t token_refiner_num_layers = 0;
    int32_t hidden_size = 0;
    int32_t num_heads = 0;
    int32_t head_dim = 0;
    int32_t ffn_size = 0;
    int32_t text_dim = 0;
    int32_t latents_dim = 0;
    int32_t video_patch_dim = 0;
    std::array<int32_t, 3> patch_size{1, 2, 2};
    int32_t rope_inv_freq_len = 0;
    int32_t rot_dim = 0;

    // PDD 6-head bank metadata & final_layer.video_out verification.
    int32_t pdd_steps = 0;
    std::vector<float> pdd_sigmas;
    std::vector<double> pdd_sigmas_f64;
    int32_t final_video_out_rows = 0;
    int32_t final_video_out_cols = 0;
    int32_t final_adaln_out_features = 0;

    // AdaLN contract: full 3 modalities x 6 params x hidden_size (e.g. 96768) is mandatory.
    // adaln_is_pruned is true ONLY if AdaLN output features are pruned away from 3 * 6 * hidden_size.
    // adaln_uses_curve_basis records whether the input side uses the compact adaln_t_table basis (e.g. dim=8).
    int32_t adaln_in_dim = 0;
    int32_t adaln_out_features = 0;
    int32_t adaln_modalities = 0;
    int32_t adaln_curve_grid = 0;
    bool adaln_uses_curve_basis = false;
    bool adaln_is_pruned = false;

    // Stream & quantization redlines.
    bool has_audio_stream = false;
    bool is_int8_quantized = false;
    bool has_comfy_quant = false;
    bool has_forbidden_quant = false;
    std::string forbidden_quant_token;

    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;

    // Probes a safetensors file by reading ONLY the 8-byte header length and JSON header via pread.
    // Never mmaps or reads the multi-GB tensor payload.
    static bool probe_file(
        const std::string& safetensors_path,
        H3ImageCheckpointProbe& out,
        std::string* err = nullptr);

    // Pure-memory parser/validator for a raw safetensors JSON header (useful for unit tests).
    static bool probe_header_json(
        std::string_view header_json,
        std::string_view source_hint,
        H3ImageCheckpointProbe& out,
        std::string* err = nullptr);
};

bool probe_h3_image_checkpoint(
    const std::string& safetensors_path,
    H3ImageCheckpointProbe& out,
    std::string* err = nullptr);

// ==========================================================================
// 2. 6-Step PDD Scheduler & _pdd_head Weight Bank Blending
// ==========================================================================
struct PddHeadBlendWeights {
    int32_t step_index = 0;
    float sigma = 0.0f;
    float sigma_next = 0.0f;
    int32_t start = 0;                // Inclusive grid interval start in [0, pdd_steps - 1]
    int32_t stop = 1;                 // Exclusive grid interval stop in [start + 1, pdd_steps]
    std::vector<float> block_weights; // Length == pdd_steps; block_weights[0] == 1.0f always
};

// Computes dynamic resolution shift factor mu = lerp(mu_base, mu_max, clamp((N_tok - N0) / (N1 - N0), 0, 1)).
float compute_h3_dynamic_shift_mu(
    const H3PddScheduleConfig& cfg,
    int32_t latent_h,
    int32_t latent_w);

// Rational flow SNR time shift: sigma' = (mu * sigma) / (1 + (mu - 1) * sigma).
float apply_flow_time_shift_f32(float sigma, float mu);

// Builds sigma schedule and per-step PDD head blend weights matching ComfyUI _pdd_head semantics.
bool build_h3_pdd_schedule(
    const H3PddScheduleConfig& cfg,
    int32_t latent_h,
    int32_t latent_w,
    std::vector<float>& out_sigmas,
    std::vector<PddHeadBlendWeights>& out_head_spans,
    std::string* err = nullptr);

// Pure C++ reference implementation of ComfyUI model.py::_pdd_head linear bank blending:
//   W_eff = rows[0] + sum_{k=1}^{pdd_steps-1} block_weights[k] * rows[k]
//   b_eff = brows[0] + sum_{k=1}^{pdd_steps-1} block_weights[k] * brows[k]
// where weight_bank is row-major [pdd_steps, out_dim, in_dim] and bias_bank is [pdd_steps, out_dim].
bool blend_pdd_head_weights_f32(
    const float* weight_bank,
    const float* bias_bank,
    int32_t pdd_steps,
    int32_t out_dim,
    int32_t in_dim,
    const PddHeadBlendWeights& blend,
    float* out_weight,
    float* out_bias = nullptr,
    std::string* err = nullptr);

// ==========================================================================
// 3. --ref Multi-Reference Image KV PackedLayout Planner
// ==========================================================================
enum class H3ImageSegmentKind : int32_t {
    Text = 0,
    RefImage = 1,
    TargetImage = 4,
};

struct H3ImageLayoutSegment {
    int32_t start = 0;
    int32_t stop = 0;
    H3ImageSegmentKind kind = H3ImageSegmentKind::Text;
    int32_t sub_index = 0;    // 0..K-1 for RefImage, 0 otherwise
    int32_t modality_tag = 0; // ComfyUI SEG_TAG: text=1, ref_img=0, video=0
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    int32_t padded_h = 0;
    int32_t padded_w = 0;
    double t_origin = 0.0;
};

struct H3ImageModSegment {
    int32_t start = 0;
    int32_t stop = 0;
    int32_t mod_row = 0; // t_index * 3 + modality_tag
};

struct H3ImageStepTimesteps {
    float sigma = 0.0f;
    float t_target = 0.0f;
    float t_text = 0.0f;
    float t_ref = kH3ImageRefCondTimestep;
    std::vector<float> unique_t; // Sorted ascending unique timesteps
    int32_t idx_target = -1;
    int32_t idx_ref = -1;
    std::vector<H3ImageModSegment> mod_segments;
};

struct H3ImageRefLayout {
    int32_t text_len = 0;
    int32_t target_orig_h = 0;
    int32_t target_orig_w = 0;
    int32_t target_padded_h = 0;
    int32_t target_padded_w = 0;
    int32_t target_latent_t = 1;
    int32_t num_refs = 0;
    int32_t total_tokens = 0;
    int32_t target_segment_index = -1;
    float ref_cond_timestep_anchor = kH3ImageRefCondTimestep;

    // Packed order: [text | ref_img_1..K | target_image]
    std::vector<H3ImageLayoutSegment> segments;
    // Per-token 3D RoPE position IDs (t, h, w) in float64, size == total_tokens
    std::vector<std::array<double, 3>> position_ids;
    // Visual token row indices across all ref_img + target_image segments
    std::vector<int32_t> img_pos;
    // Parallel boolean mask: 0 for ref_img (frozen KV condition), 1 for target_image
    std::vector<uint8_t> img_update;
};

// Plans [text | ref_img_1..K | target_image] PackedLayout for 0..3 reference images (T_lat == 1).
bool build_h3_image_ref_layout(
    int32_t text_len,
    int32_t target_lat_h,
    int32_t target_lat_w,
    const std::vector<std::pair<int32_t, int32_t>>& ref_latent_shapes,
    H3ImageRefLayout& out_layout,
    std::string* err = nullptr);

// Computes per-step AdaLN unique_t and mod_segments with ref_img anchored at max(t_target, 0.999f).
bool build_h3_image_step_timesteps(
    const H3ImageRefLayout& layout,
    float sigma,
    H3ImageStepTimesteps& out_ts,
    std::string* err = nullptr);

// ==========================================================================
// 4. Latent Mask Synchronous Trajectory Inpainter
// ==========================================================================
class H3LatentMaskInpainter {
public:
    H3LatentMaskInpainter() = default;

    // Downsamples pixel feather mask M_px [px_h, px_w] in [0, 1] to M_lat [lat_h, lat_w]
    // via exact Area averaging followed by optional soft dilation of `latent_soft_dilate_cells` cells.
    static bool downsample_mask_area_soft_dilate(
        const float* m_px,
        int32_t px_h,
        int32_t px_w,
        int32_t lat_h,
        int32_t lat_w,
        int32_t latent_soft_dilate_cells,
        std::vector<float>& out_m_lat,
        std::string* err = nullptr);

    // Step-wise synchronous trajectory blend using homologous initial noise eps_0:
    //   z_orig(t_{i+1}) = (1 - sigma_next) * z_canvas_clean + sigma_next * eps_0
    //   z_out           = M_lat * z_pred_next + (1 - M_lat) * z_orig
    // Supports in-place execution (z_out == z_pred_next). Layout is [channels, lat_h, lat_w].
    static bool apply_latent_mask_step(
        const float* z_pred_next,
        const float* z_canvas_clean,
        const float* eps_0,
        const float* m_lat,
        int32_t channels,
        int32_t lat_h,
        int32_t lat_w,
        float sigma_next,
        float* z_out,
        std::string* err = nullptr);

    // Vector overload with automatic channel inference (z.size() == channels * m_lat.size()).
    static bool apply_latent_mask_step(
        const std::vector<float>& z_pred_next,
        const std::vector<float>& z_canvas_clean,
        const std::vector<float>& eps_0,
        const std::vector<float>& m_lat,
        float sigma_next,
        std::vector<float>& z_out,
        std::string* err = nullptr);

    // Stateful initialization capturing M_lat, z_canvas_clean, and homologous initial noise eps_0.
    bool initialize(
        const float* m_px,
        int32_t px_h,
        int32_t px_w,
        int32_t channels,
        int32_t lat_h,
        int32_t lat_w,
        int32_t latent_soft_dilate_cells,
        const float* z_canvas_clean,
        const float* eps_0,
        std::string* err = nullptr);

    // Builds initial latent at sigma_start along the homologous trajectory:
    //   z(sigma_start) = (1 - sigma_start) * z_canvas_clean + sigma_start * eps_0
    bool build_initial_latent(
        float sigma_start,
        std::vector<float>& z_init_out,
        std::string* err = nullptr) const;

    // Applies one trajectory-synchronized mask step using the stored canvas, eps_0, and M_lat.
    bool step(
        const float* z_pred_next,
        float sigma_next,
        float* z_out,
        std::string* err = nullptr) const;

    bool initialized() const { return initialized_; }
    int32_t channels() const { return channels_; }
    int32_t lat_h() const { return lat_h_; }
    int32_t lat_w() const { return lat_w_; }
    const std::vector<float>& latent_mask() const { return m_lat_; }
    const std::vector<float>& canvas_clean() const { return z_canvas_clean_; }
    const std::vector<float>& homologous_noise() const { return eps_0_; }

private:
    bool initialized_ = false;
    int32_t channels_ = 0;
    int32_t lat_h_ = 0;
    int32_t lat_w_ = 0;
    std::vector<float> m_lat_;
    std::vector<float> z_canvas_clean_;
    std::vector<float> eps_0_;
};

} // namespace r9700::models::h3

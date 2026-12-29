#pragma once

#include "h3/image_pipeline_spec.hpp"
#include "models/h3/h3_cond_builder.hpp"
#include "models/h3/h3_sampler.hpp"
#include "r9700/safetensors.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace r9700::models::h3 {

// ============================================================================
// 1. H3-Image Checkpoint Probing (Read-Only Safetensors Header + INT4 Redline)
// ============================================================================

struct H3ImageCheckpointInfo {
    std::string path;
    int32_t num_tensors = 0;
    int32_t num_layers = 0;
    int32_t token_refiner_layers = 0;
    int32_t hidden_size = 0;
    int32_t num_heads = 0;
    int32_t head_dim = 0;
    int32_t ffn_size = 0;
    int32_t text_dim = 0;

    int32_t video_patch_dim = 0;        // e.g. 96 = 24 * 2 * 2
    int32_t latent_channels = 0;        // e.g. 24
    int32_t patch_h = 2;
    int32_t patch_w = 2;
    int32_t video_out_rows = 0;         // e.g. 576 = 96 * 6
    int32_t pdd_steps = 1;              // From __metadata__['config'].transformer.pdd_steps
    int32_t pdd_head_count = 0;         // video_out_rows / video_patch_dim
    std::vector<float> pdd_sigmas;      // From __metadata__['config'].transformer.pdd_sigmas

    bool has_audio_branch = false;      // False for H3-Image checkpoints
    bool adaln_is_pruned = false;
    int32_t adaln_in_dim = 0;           // e.g. 8 (pruned) or time_embed_dim
    int32_t adaln_out_features = 0;     // e.g. 96768
    int32_t final_adaln_out_features = 0; // e.g. 10752
    int32_t rot_dim = 0;                // e.g. 96 = rope.inv_freq[0] * 6

    bool is_int8_quantized = false;
    bool is_convrot = false;
    int32_t convrot_groupsize = 0;

    bool is_valid_h3_image() const {
        return !has_audio_branch && num_layers > 0 && hidden_size > 0 &&
               video_patch_dim > 0 && pdd_head_count >= 1;
    }
};

// Probe an already-opened SafetensorsMmap for H3-Image structure & PDD metadata.
// Strictly enforces lossless quantization redline (rejects INT4 / W4A8 / AWQ / GPTQ / FP4).
bool probe_h3_image_checkpoint_from_mmap(
    const SafetensorsMmap& st,
    std::string_view source_path,
    H3ImageCheckpointInfo& out_info,
    std::string* err = nullptr);

// Read-only probe of an H3-Image safetensors checkpoint on disk.
bool probe_h3_image_checkpoint(
    const std::string& safetensors_path,
    H3ImageCheckpointInfo& out_info,
    std::string* err = nullptr);

// ============================================================================
// 2. 6-Step PDD Image Schedule (Dynamic Resolution Shift + Partial Denoise)
// ============================================================================

struct H3PddStepEntry {
    int32_t step = 0;                 // Executed step index [0, active_steps)
    int32_t full_step_index = 0;      // Index in full pre-truncation schedule [start_step_index, full_steps)
    float sigma = 0.0f;               // Current step sigma
    float sigma_next = 0.0f;          // Next step sigma (0.0f on final step)
    float dt = 0.0f;                  // sigma - sigma_next (>= 0)
    float t_model = 0.0f;             // 1.0f - max(sigma, MIN_SIGMA_CLAMP)
    int32_t pdd_head_start = 0;       // Inclusive PDD head interval start in [0, pdd_steps - 1]
    int32_t pdd_head_stop = 1;        // Exclusive PDD head interval stop in [pdd_head_start + 1, pdd_steps]
};

struct H3PddSchedule {
    H3ScheduleMode mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    int32_t full_steps = 0;
    int32_t active_steps = 0;
    int32_t start_step_index = 0;
    float denoise = 1.0f;
    float t_start = 1.0f;             // Starting sigma (= sigmas.front())
    int32_t target_w = 0;
    int32_t target_h = 0;
    int32_t token_count = 0;          // N_tok = ceil(H/32) * ceil(W/32)
    bool dynamic_shift_applied = false;
    float applied_shift = 1.0f;       // mu if dynamic shift applied, else 1.0f
    std::vector<float> base_pdd_grid; // Checkpoint or default PDD sigma grid [pdd_steps + 1]
    std::vector<float> full_sigmas;   // Full sigma grid before denoise truncation [full_steps + 1]
    std::vector<float> sigmas;        // Active truncated sigmas [active_steps + 1], ending in 0.0f
    std::vector<H3PddStepEntry> steps;
    H3TimestepSchedule timestep_schedule; // Reusable by H3Model / H3AdalnPrecomputer
};

// Compute dynamic resolution Flow Shift mu = lerp(mu_base, mu_max, clamp((N_tok - n0)/(n1 - n0), 0, 1))
// where N_tok = ceil(target_h / 32) * ceil(target_w / 32).
float compute_h3_image_dynamic_shift(
    const H3PddScheduleConfig& cfg,
    int32_t target_w,
    int32_t target_h,
    int32_t* out_token_count = nullptr);

// Build 6-step PDD (or DiscreteFlow) image schedule with optional dynamic resolution shift and
// partial denoise truncation, producing per-step PDD head intervals and an H3TimestepSchedule.
bool build_h3_pdd_image_schedule(
    const H3PddScheduleConfig& cfg,
    int32_t target_w,
    int32_t target_h,
    H3PddSchedule& out_sched,
    std::string* err = nullptr);

// ============================================================================
// 3. PDD Head Bank Effective Weight & Bias Composition (ComfyUI _pdd_head)
// ============================================================================

// Compute effective F32 head weight [video_patch_dim, hidden_size] and optional bias [video_patch_dim]
// for stepping across grid[start_idx] -> grid[stop_idx]:
//   rows  = full_weight.reshape(pdd_steps, video_patch_dim, hidden_size)
//   brows = full_bias.reshape(pdd_steps, video_patch_dim)
//   dt[j] = grid[start_idx + j] - grid[start_idx + j + 1]
//   w[j]  = dt[j] / sum(dt)
//   first = max(start_idx, 1)
//   W_eff = rows[0]  + sum_{k=first}^{stop_idx-1} w[k - start_idx] * rows[k]
//   b_eff = brows[0] + sum_{k=first}^{stop_idx-1} w[k - start_idx] * brows[k]
// Single-step exact properties: start=0 => rows[0]; start=s>=1 => rows[0] + rows[s].
// `full_bias` and `out_b` may be nullptr if bias composition is not needed.
bool compute_pdd_step_head_weights_f32(
    const float* full_weight,
    const float* full_bias,
    int32_t pdd_steps,
    int32_t video_patch_dim,
    int32_t hidden_size,
    std::span<const float> grid,
    int32_t start_idx,
    int32_t stop_idx,
    float* out_w,
    float* out_b,
    std::string* err = nullptr);

// Convenience overload writing into resized std::vector buffers.
bool compute_pdd_step_head_weights_f32(
    const float* full_weight,
    const float* full_bias,
    int32_t pdd_steps,
    int32_t video_patch_dim,
    int32_t hidden_size,
    std::span<const float> grid,
    int32_t start_idx,
    int32_t stop_idx,
    std::vector<float>& out_w,
    std::vector<float>& out_b,
    std::string* err = nullptr);

// ============================================================================
// 4. H3-Image Packed Sequence Layout (0..3 --ref Images, T=1 Target, No Audio)
// ============================================================================

// Build packed sequence position_ids (F64 [S, 3]) and Segment descriptors for H3-Image:
//   [Text | Ref_0 (T=1) | ... | Ref_{R-1} (T=1) | Target (T=1)]
// - Supports 0..H3ImageRequest::kMaxRefImages (0..3) reference images.
// - Each ref receives a distinct, non-overlapping temporal frame coordinate ahead of Target.
// - Audio stream is strictly disabled (no Audio or RefAudio segments emitted).
bool build_h3_image_ref_packed_layout(
    int32_t text_len,
    std::span<const std::pair<int32_t, int32_t>> ref_latent_hw_list,
    int32_t target_lat_h,
    int32_t target_lat_w,
    H3PackedLayout& out_layout,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

// ============================================================================
// 5. Latent-Space Mask Downsampling, Soft Dilation & Synchronized Trajectory Blend
// ============================================================================

// Exact area downsample from pixel-space mask [img_h, img_w] (values in [0, 1]) to latent-space
// [lat_h, lat_w], followed by isotropic soft dilation of `soft_dilate_cells` latent cells
// (weight(d) = max(0, 1 - d / (R + 1)), preserving core values and preventing seam underpainting).
bool downsample_and_dilate_mask_to_latent(
    const float* mask_px_hw,
    int32_t img_h,
    int32_t img_w,
    int32_t lat_h,
    int32_t lat_w,
    int32_t soft_dilate_cells,
    std::vector<float>& out_mask_lat_hw,
    std::string* err = nullptr);

// Synchronized trajectory inpainting blend in latent space [channels, lat_h, lat_w]:
//   z_orig(t_{i+1}) = (1 - sigma_next) * z0_canvas + sigma_next * eps0_noise
//   z_out           = M_lat * z_pred + (1 - M_lat) * z_orig
// Guarantees exact z_out == z_orig where M_lat == 0 and z_out == z_pred where M_lat == 1.
// Safe for in-place execution (z_out == z_pred).
bool blend_inpaint_latent_step_cpu(
    const float* z_pred,
    const float* z0_canvas,
    const float* eps0_noise,
    const float* mask_lat_hw,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    float sigma_next,
    float* z_out,
    std::string* err = nullptr);

} // namespace r9700::models::h3

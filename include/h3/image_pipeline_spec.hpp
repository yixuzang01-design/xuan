#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

// ==========================================================================
// H3-Image Production Pipeline Specification (6-Step PDD, --ref, --canvas/--mask)
// ==========================================================================

enum class H3ScheduleMode : uint8_t {
    DiscreteFlow = 0,
    PDD_IMAGE_6STEP = 1,
};

// Canonical 6-step PDD sigma schedule embedded in minimax_h3_image_pruned_int8_convrot.safetensors.
inline constexpr int32_t kH3ImageDefaultPddSteps = 6;
inline constexpr std::array<float, 7> kH3ImageDefaultPddSigmas = {
    1.00000000f,
    0.96752369f,
    0.88754851f,
    0.75000000f,
    0.53277391f,
    0.23200887f,
    0.00000000f,
};

struct H3PddScheduleConfig {
    H3ScheduleMode mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    int32_t steps = kH3ImageDefaultPddSteps;
    float denoise = 1.0f;
    bool enable_dynamic_shift = true;
    // Dynamic resolution shift parameters: mu = lerp(mu_base, mu_max, (N_tok - n0)/(n1 - n0))
    float mu_base = 1.0f;
    float mu_max = 3.0f;
    int32_t ref_tokens_min = 1024;  // ~1024x1024 at 32x32 patch tokens
    int32_t ref_tokens_max = 4096;  // ~2048x2048 at 32x32 patch tokens
    // Checkpoint-probed PDD sigmas (if empty, falls back to kH3ImageDefaultPddSigmas)
    std::vector<float> checkpoint_pdd_sigmas;
};

struct H3ImageRefSpec {
    std::string path;
    int32_t ordinal = 1;                 // 1..3 matching <Picture 1..3>
    int32_t max_qwen_equiv_side = 1024;  // Cap area at 1024x1024 to bound 32B Qwen3-VL VRAM
    int32_t qwen_patch_grid = 32;        // 32x32 patch grid alignment (patch=16 * merge=2) for Qwen3-VL 32B 2D M-RoPE
    int32_t vae_canvas_align = 32;       // 32px spatial alignment for H3ImageVAE
};

struct H3ImageMaskSpec {
    std::string canvas_path;
    std::string mask_path;
    int32_t feather_px = 16;             // Gaussian feather radius in pixels
    float denoise = 1.0f;                // Denoise strength in (0, 1]
    int32_t latent_soft_dilate_cells = 1;// Soft dilation on latent mask to prevent seam underpaint
    bool lock_unmasked_pixels_exact = true; // Guarantee M_px == 0 => exact byte copy (MAE == 0.0)
};

struct H3ImageRequest {
    std::string prompt;
    std::string negative_prompt;
    std::string output_path = "h3_image_out.png";
    int32_t width = 1920;
    int32_t height = 1088;
    int32_t steps = kH3ImageDefaultPddSteps;
    float cfg_scale = 1.0f;
    int64_t seed = 42;
    H3ScheduleMode schedule_mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    bool enable_dynamic_shift = false;   // Default false preserves exact checkpoint PDD sigmas

    // Up to 3 reference images (<Picture 1> .. <Picture 3>)
    static constexpr int32_t kMaxRefImages = 3;
    std::vector<H3ImageRefSpec> refs;

    // Optional local masked inpainting (--canvas + --mask[:feather=px] + --denoise)
    bool has_mask_inpaint = false;
    H3ImageMaskSpec mask_spec{};

    // Optional model & caching overrides (models_dir is strictly read-only)
    std::string models_dir;
    std::string dit_model_path;
    std::string image_vae_path;
    std::string text_encoder_path;
    std::string tokenizer_dir;
    std::string prompt_cache_dir;
    bool no_prompt_cache = false;
    std::string save_latent_path;
};

struct H3MaskCompositeMetrics {
    int64_t total_pixels = 0;
    int64_t protected_pixels = 0;        // Pixels with M_px == 0.0f
    int64_t active_pixels = 0;           // Pixels with M_px >= 1.0f
    int64_t feather_pixels = 0;          // Pixels with 0 < M_px < 1
    double protected_mae = 0.0;          // Must be strictly 0.0
    int32_t protected_max_abs_diff = 0;  // Must be strictly 0
};

struct H3ImageResult {
    bool ok = false;
    std::string output_path;
    int32_t width = 0;
    int32_t height = 0;
    int32_t steps_executed = 0;
    double te_ms = 0.0;
    double dit_ms = 0.0;
    double vae_ms = 0.0;
    double total_ms = 0.0;
    uint64_t peak_vram_mib = 0;
    uint64_t vmm_post_free_mib = 0;
    int64_t pf_delta = 0;
    bool prompt_cache_hit = false;
    bool dit_resident_hit = false;
    H3MaskCompositeMetrics mask_metrics{};
    std::string error;
};

} // namespace r9700::models::h3

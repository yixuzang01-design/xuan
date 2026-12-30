#pragma once

#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"
#include "h3/image_pipeline_spec.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace r9700::codecs::qwen3vl {

// Raw RGB24 HWC reference image input paired with H3ImageRefSpec.
struct H3RefImageRawInput {
    r9700::models::h3::H3ImageRefSpec spec{};
    const uint8_t* rgb24_hwc = nullptr; // [height, width, 3] uint8 RGB24
    int32_t height = 0;
    int32_t width = 0;
};

struct H3RefPackOptions {
    int32_t spatial_merge_size = 2;       // Qwen3-VL 2x2 spatial patch merge
    int32_t temporal_patch_size = 2;      // Qwen3-VL temporal_patch_size=2 (single frame repeated)
    int32_t max_vae_short_side = 2048;    // Upper bound on Image VAE short side (32px aligned)
    bool vae_output_zero_one = false;     // false => [-1, 1] for H3ImageVAE::encode_cpu(..., false); true => [0, 1]
    bool build_flatten_patches = true;    // Populate Qwen3-VL flatten_patches buffer
};

// Qwen3-VL semantic vision branch output for a single reference image.
struct PackedQwenVisionRef {
    int32_t ordinal = 1;                  // 1..3 matching <Picture 1..3>
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    int32_t resized_h = 0;                // Strictly aligned to qwen_patch_grid (>= qwen_patch_grid)
    int32_t resized_w = 0;                // Area resized_h * resized_w <= max_qwen_equiv_side^2
    int32_t qwen_patch_grid = 32;         // Effective spatial alignment grid (patch=16 * merge=2 = 32)
    int32_t patch_size = 16;              // qwen_patch_grid / spatial_merge_size
    int32_t spatial_merge_size = 2;
    int32_t temporal_patch_size = 2;

    // 2D M-RoPE grid dimensions for this image
    int32_t grid_t = 1;
    int32_t grid_h = 0;                   // Raw patch grid height (resized_h / patch_size)
    int32_t grid_w = 0;                   // Raw patch grid width  (resized_w / patch_size)
    int32_t merged_grid_h = 0;            // Merged vision token grid height (resized_h / qwen_patch_grid)
    int32_t merged_grid_w = 0;            // Merged vision token grid width  (resized_w / qwen_patch_grid)
    int32_t merged_tokens = 0;            // grid_t * merged_grid_h * merged_grid_w

    // Resized RGB float32 HWC [resized_h, resized_w, 3] in [0, 1]
    std::vector<float> rgb_hwc_01;
    // Normalized CHW [3, resized_h, resized_w] in [-1, 1] via (v - 0.5) / 0.5
    std::vector<float> norm_chw;
    // Qwen3-VL VisionPatchOutput ready for Qwen3VLEncoder / H3VisionSpanInfo
    QwenVisionPatchOutput patch_output;
};

// Image VAE latent branch output for a single reference image.
struct PackedVaeLatentRef {
    int32_t ordinal = 1;
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    int32_t vae_h = 0;                    // Strictly aligned to vae_canvas_align (32px)
    int32_t vae_w = 0;                    // Strictly aligned to vae_canvas_align (32px)
    int32_t align = 32;
    bool in_zero_one = false;             // Matches H3ImageVAE::encode_* input_in_zero_one flag
    // Normalized FP32 CHW [3, vae_h, vae_w] ready for H3ImageVAE::encode_cpu / encode_chw_auto
    std::vector<float> image_chw;
};

// Prompt slot binding record connecting <Picture k> with <|vision_start|><|image_pad|>...<|vision_end|>.
struct RefPromptSlotBinding {
    int32_t ordinal = 1;                  // 1..3
    int32_t ref_index = 0;                // Index into PackedRefImages::qwen_refs / vae_refs
    bool explicit_in_prompt = false;      // true if user prompt explicitly contained <Picture k>
    int32_t merged_tokens = 0;            // Number of <|image_pad|> tokens bound in this slot
    std::array<int32_t, 3> grid_thw = {1, 0, 0}; // (grid_t=1, grid_h, grid_w)
    size_t expanded_slot_byte_offset = 0; // Start byte offset of <|vision_start|> in bound_prompt_expanded
    size_t expanded_slot_byte_length = 0; // Byte length of <|vision_start|>...<|vision_end|>
};

// Complete dual-branch packed output for 0..3 reference images.
struct PackedRefImages {
    std::vector<PackedQwenVisionRef> qwen_refs;
    std::vector<PackedVaeLatentRef> vae_refs;
    std::vector<RefPromptSlotBinding> bindings;

    // Prompt with <Picture k> aligned to compact <|vision_start|><|image_pad|><|vision_end|> slots
    std::string bound_prompt_compact;
    // Prompt with <Picture k> aligned to expanded <|vision_start|>(N x <|image_pad|>)<|vision_end|> slots
    std::string bound_prompt_expanded;

    int32_t total_merged_vision_tokens = 0;
};

// Pure C++ high-quality separable image resizer:
//   - Exact Area-Box downsampling when dst < src
//   - Half-pixel-center Bilinear upsampling (align_corners=False) when dst > src
// Output: float32 RGB HWC [dst_h, dst_w, 3] in [0, 1].
bool resize_rgb24_hq(
    const uint8_t* src_rgb24,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    std::vector<float>& out_rgb_hwc_01);

// Convenience uint8 RGB24 output version of resize_rgb24_hq.
bool resize_rgb24_hq_u8(
    const uint8_t* src_rgb24,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    std::vector<uint8_t>& out_rgb24);

// Compute aspect-ratio-preserving Qwen3-VL target dimensions:
//   - out_h, out_w >= patch_grid and strictly divisible by patch_grid (default 28)
//   - int64_t(out_h) * out_w <= int64_t(max_equiv_side) * max_equiv_side (default 1024*1024)
std::pair<int32_t, int32_t> compute_qwen_aligned_dims(
    int32_t src_h,
    int32_t src_w,
    int32_t max_equiv_side = 1024,
    int32_t patch_grid = 28);

// Compute aspect-ratio-preserving Image VAE target dimensions:
//   - out_h, out_w >= align and strictly divisible by align (default 32)
//   - std::min(out_h, out_w) <= max_short_side (default 2048)
std::pair<int32_t, int32_t> compute_vae_aligned_dims(
    int32_t src_h,
    int32_t src_w,
    int32_t align = 32,
    int32_t max_short_side = 2048);

// Dual-branch reference image packer for 0..3 reference images.
class H3RefImagePacker {
public:
    // Pack 0..3 reference images and align prompt <Picture 1..3> placeholders with vision token slots.
    static bool pack(
        const std::string& user_prompt,
        const std::vector<H3RefImageRawInput>& refs,
        PackedRefImages& out,
        const H3RefPackOptions& options = H3RefPackOptions{},
        std::string* err = nullptr);

    // Bind <Picture 1..3> placeholders in user_prompt to vision slots (auto-prepends any omitted <Picture k>).
    static void bind_prompt_picture_slots(
        const std::string& user_prompt,
        const std::vector<PackedQwenVisionRef>& qwen_refs,
        std::string& out_compact_prompt,
        std::string& out_expanded_prompt,
        std::vector<RefPromptSlotBinding>& out_bindings);
};

} // namespace r9700::codecs::qwen3vl

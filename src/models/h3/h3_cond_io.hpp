#pragma once

#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

// Segment kind codes per PARALLEL_PLAN.md §2.1:
// 0 = text, 1 = ref_img/cond_video, 2 = ref_audio, 3 = audio, 4 = video
enum class H3SegmentKind : int32_t {
    Text = 0,
    CondVideo = 1,
    RefAudio = 2,
    Audio = 3,
    Video = 4,
};

struct H3SegmentDesc {
    int32_t start = 0;
    int32_t stop = 0;
    int32_t kind_code = 0;
    int32_t sub_index = 0;
};

struct H3CondVideoView {
    std::string key;
    std::array<int64_t, 5> shape{1, 24, 0, 0, 0}; // [1, 24, Tc, Hc, Wc]
    const float* data = nullptr;
    size_t numel = 0;
};

struct H3CondAudioView {
    std::string key;
    std::array<int64_t, 4> shape{1, 32, 2, 0}; // [1, 32, 2, La]
    const float* data = nullptr;
    size_t numel = 0;
};

struct H3CondMetadata {
    int64_t seed = 0;
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    int32_t num_cond_videos = 0;
    int32_t num_cond_audios = 0;
    int32_t orig_t = 0;
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    std::string stage = "544p";
};

// Zero-copy host views into an opened cond_in.safetensors mmap plus parsed metadata/segments/sigmas.
struct H3CondPackage {
    SafetensorsMmap mmap;
    H3CondMetadata meta;

    // text_embeds: BF16 [L_txt, text_dim] (or [1, L_txt, text_dim])
    const __hip_bfloat16* text_embeds = nullptr;
    int32_t text_len = 0;
    int32_t text_dim = 0;

    // Optional text_token_tags: I32 [L_txt]
    const int32_t* text_token_tags = nullptr;

    // Target video latent noise / optional init: F32 [1, 24, T, H, W]
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    const float* video_noise = nullptr;
    const float* video_init = nullptr;
    size_t video_numel = 0;

    // Target audio latent noise / optional init: F32 [1, 32, 2, Ta]
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    const float* audio_noise = nullptr;
    const float* audio_init = nullptr;
    size_t audio_numel = 0;

    // Reference / condition video latents: cond_video_0 .. cond_video_{K-1}
    std::vector<H3CondVideoView> cond_videos;

    // Reference / condition audio latents: cond_audio_0 .. cond_audio_{Ka-1}
    std::vector<H3CondAudioView> cond_audios;

    // Packed sequence RoPE position_ids: F64 [S, 3]
    const double* position_ids = nullptr;
    int32_t seq_len = 0;

    // Parsed segments from I32 [n_seg, 4]
    std::vector<H3SegmentDesc> segments;

    // Exact exported sigmas: F32 [steps + 1]
    std::vector<float> sigmas;

    void reset() {
        mmap.close();
        meta = H3CondMetadata{};
        text_embeds = nullptr;
        text_len = 0;
        text_dim = 0;
        text_token_tags = nullptr;
        video_shape = {1, 24, 0, 0, 0};
        video_noise = nullptr;
        video_init = nullptr;
        video_numel = 0;
        audio_shape = {1, 32, 2, 0};
        audio_noise = nullptr;
        audio_init = nullptr;
        audio_numel = 0;
        cond_videos.clear();
        cond_audios.clear();
        position_ids = nullptr;
        seq_len = 0;
        segments.clear();
        sigmas.clear();
    }

    H3SampleConfig to_sample_config() const {
        H3SampleConfig cfg;
        cfg.steps = meta.steps;
        cfg.denoise = meta.denoise;
        cfg.shift_v = meta.shift_v;
        cfg.shift_a = meta.shift_a;
        cfg.dense_steps = meta.dense_steps;
        cfg.spark_topk = meta.spark_topk;
        cfg.lock_audio = meta.lock_audio;
        cfg.reuse_kv = false;
        return cfg;
    }

    bool has_visual_cond() const {
        if (!cond_videos.empty()) return true;
        for (const auto& s : segments) {
            if (s.kind_code == static_cast<int32_t>(H3SegmentKind::CondVideo)) return true;
        }
        return false;
    }

    bool has_audio_cond() const {
        if (!cond_audios.empty()) return true;
        for (const auto& s : segments) {
            if (s.kind_code == static_cast<int32_t>(H3SegmentKind::RefAudio)) return true;
        }
        return false;
    }
};

struct H3LatentOutMetadata {
    double dit_wall_ms = 0.0;
    double adaln_precomp_ms = 0.0;
    double lora_fold_ms = 0.0;
    double peak_vram_mib = 0.0;
    int32_t steps = 0;
    bool reuse_kv = false;
};

// Self-contained two-pass B1 -> C -> B2 -> D handoff bundle (.latent.safetensors).
// Carries B1 latents plus all Stage-A conditioning artifacts (text embeds, mm_bundle,
// guides, keyframes, locked ref audio, control latent, prompt_cache_key & source metadata)
// so --from-latent can skip Stage A & B1 with bit-exact Stage C/B2/D inputs.
struct H3TwoPassPackedVideoMeta {
    std::string key;
    std::string prompt_tag;
    int32_t comfy_kind = 0;
    int32_t segment_kind = 1;
    std::array<int64_t, 5> shape{1, 24, 0, 0, 0};
    size_t offset = 0;
    size_t numel = 0;
    int32_t token_len = 0;
};

struct H3TwoPassPackedAudioMeta {
    std::string key;
    std::string prompt_tag;
    int32_t comfy_kind = 0;
    int32_t segment_kind = 2;
    std::array<int64_t, 4> shape{1, 32, 2, 0};
    size_t offset = 0;
    size_t numel = 0;
    int32_t token_len = 0;
};

struct H3TwoPassOrderedItem {
    int32_t comfy_kind = 0;
    int32_t segment_kind = 0;
    int32_t cond_video_index = -1;
    int32_t cond_audio_index = -1;
    int32_t token_len = 0;
    std::string tag;
};

struct H3TwoPassVideoGuide {
    int32_t frame_idx = 0;
    int32_t num_frames = 1;
    float strength = 1.0f;
    std::vector<float> clean_latent;
};

struct H3TwoPassAudioGuide {
    int32_t start_frame = 0;
    int32_t num_frames = 0;
    float strength = 1.0f;
    std::vector<float> clean_latent;
};

struct H3TwoPassResolvedKeyframe {
    int32_t raw_frame_idx = 0;
    int32_t resolved_frame_index = 0;
    double timeline_offset_t = 0.0;
    uint8_t crop_mode = 1;
    bool has_video = false;
    int32_t guide_pixel_frames = 0;
    int32_t video_latent_t = 0;
    int32_t video_latent_h = 0;
    int32_t video_latent_w = 0;
    std::vector<float> video_latent;
    bool has_audio = false;
    int32_t max_audio_latent_t = 0;
    int32_t cropped_audio_latent_t = 0;
    std::vector<float> audio_latent;
};

struct H3TwoPassLatentMetadata {
    std::string format_version = "h3_twopass_latent_v1";
    std::string mode = "t2va";
    int32_t width = 0;
    int32_t height = 0;
    int32_t frames = 0;
    int64_t seed = 42;
    int32_t steps = 20;
    int32_t dense_steps = 4;
    float denoise = 1.0f;
    float cfg = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    std::string prompt;
    std::string negative_prompt;
    std::string prompt_cache_key;
    std::string neg_prompt_cache_key;
    int32_t text_tokens = 0;
    int32_t text_dim = 0;
    int32_t neg_text_tokens = 0;
    int32_t neg_text_dim = 0;
    std::array<int64_t, 5> b1_video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> b1_audio_shape{1, 32, 2, 0};
    std::vector<H3TwoPassPackedVideoMeta> mm_video_metas;
    std::vector<H3TwoPassPackedAudioMeta> mm_audio_metas;
    std::vector<H3TwoPassOrderedItem> mm_ordered_items;
    std::string mm_canonical_tag_prefix;
    // v0.5.0 separated .cond + .b1.latent reference path (empty for legacy self-contained .latent)
    std::string cond_ref_path;
};

struct H3TwoPassLatentBundle {
    H3TwoPassLatentMetadata meta{};

    // Stage B1 latents
    std::vector<float> b1_video_latent; // F32 [1, 24, T, H, W]
    std::vector<float> b1_audio_latent; // F32 [1, 32, 2, Ta]

    // Stage A text embeddings & tags (F32 CPU mock + BF16 GPU)
    std::vector<float> text_embed;
    std::vector<float> neg_text_embed;
    std::vector<uint16_t> text_embed_bf16;
    std::vector<int32_t> text_token_tags;
    std::vector<uint16_t> neg_text_embed_bf16;
    std::vector<int32_t> neg_text_token_tags;

    // Stage A MultimodalPackedCondBundle payload buffers
    std::vector<float> mm_cond_videos_flat;
    std::vector<float> mm_cond_audios_flat;

    // Stage A locked ref audio, guides, keyframes & optional ControlNet latent
    std::array<int64_t, 4> locked_ref_audio_shape{1, 32, 2, 0};
    std::vector<float> locked_ref_audio_latent;
    std::vector<H3TwoPassVideoGuide> resolved_video_guides;
    std::vector<H3TwoPassAudioGuide> resolved_audio_guides;
    std::vector<H3TwoPassResolvedKeyframe> encoded_keyframes;
    bool has_control_latent = false;
    std::array<int64_t, 5> control_latent_shape{1, 0, 0, 0, 0};
    std::vector<float> control_latent;
    bool has_stage2_control_latent = false;
    std::array<int64_t, 5> stage2_control_latent_shape{1, 0, 0, 0, 0};
    std::vector<float> stage2_control_latent;
};

class H3CondIO {
public:
    // Open and strictly validate cond_in.safetensors per PARALLEL_PLAN.md §2.1.
    static bool load_cond_in(
        const std::string& path,
        H3CondPackage& out_pkg,
        std::string* err = nullptr);

    // Write latent_out.safetensors with video_latent, audio_latent, and benchmark __metadata__.
    static bool save_latent_out(
        const std::string& path,
        const float* video_latent,
        const std::array<int64_t, 5>& video_shape,
        const float* audio_latent,
        const std::array<int64_t, 4>& audio_shape,
        const H3LatentOutMetadata& meta,
        std::string* err = nullptr);

    // Save self-contained .latent.safetensors bundle for --save-latent / --from-latent.
    static bool save_twopass_latent_bundle(
        const std::string& path,
        const H3TwoPassLatentBundle& bundle,
        std::string* err = nullptr);

    // Load complete self-contained .latent.safetensors bundle.
    static bool load_twopass_latent_bundle(
        const std::string& path,
        H3TwoPassLatentBundle& out_bundle,
        std::string* err = nullptr);

    // Fast header-only probe of .latent.safetensors metadata & shapes (zero tensor copy).
    static bool probe_twopass_latent_bundle_meta(
        const std::string& path,
        H3TwoPassLatentMetadata& out_meta,
        std::string* err = nullptr);

    // v0.5.0 Separated .cond.safetensors (shared per shot, 24-32 MiB) +
    // .b1.latent.safetensors (incremental per seed, ~8.1 MiB, 5x-8.9x smaller).
    static bool save_cond_artifact(
        const std::string& cond_path,
        const H3TwoPassLatentBundle& bundle,
        std::string* err = nullptr);

    static bool load_cond_artifact(
        const std::string& cond_path,
        H3TwoPassLatentBundle& out_bundle,
        std::string* err = nullptr);

    static bool save_b1_latent_delta(
        const std::string& b1_path,
        const std::string& cond_ref_path,
        const H3TwoPassLatentBundle& bundle,
        std::string* err = nullptr);

    static bool load_b1_latent_delta(
        const std::string& b1_path,
        H3TwoPassLatentBundle& out_bundle,
        std::string* err = nullptr);
};

} // namespace r9700::models::h3

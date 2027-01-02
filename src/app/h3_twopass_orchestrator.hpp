#pragma once

#include "app/h3_parity_cli_args.hpp"
#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_mode_runtime.hpp"
#include "r9700/paths.hpp"
#include "h3/h3_paths.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r9700::app {

struct EncodedRefVideoPayload {
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::vector<float> video_latent;
    bool has_audio = false;
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    std::vector<float> audio_latent;
};

struct EncodedRefAudioPayload {
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    std::vector<float> audio_latent;
};

struct StageACondArtifacts {
    int32_t text_tokens = 0;
    int32_t neg_text_tokens = 0;
    std::vector<float> text_embed;
    std::vector<float> neg_text_embed;
    models::h3::MultimodalPackedCondBundle mm_bundle{};
    std::vector<models::h3::VideoGuideSpec> resolved_video_guides;
    std::vector<models::h3::AudioGuideSpec> resolved_audio_guides;
    std::vector<float> locked_ref_audio_latent;
    std::array<int64_t, 4> locked_ref_audio_shape{1, 32, 2, 0};
    std::vector<uint16_t> text_embed_bf16;
    std::vector<int32_t> text_token_tags;
    int32_t text_dim = 0;
    std::vector<uint16_t> neg_text_embed_bf16;
    std::vector<int32_t> neg_text_token_tags;
    int32_t neg_text_dim = 0;
    std::vector<models::h3::H3ResolvedKeyframe> encoded_keyframes;
    bool has_control_latent = false;
    std::array<int64_t, 5> control_latent_shape{1, 0, 0, 0, 0};
    std::vector<float> control_latent;
    bool has_stage2_control_latent = false;
    std::array<int64_t, 5> stage2_control_latent_shape{1, 0, 0, 0, 0};
    std::vector<float> stage2_control_latent;
    std::string prompt_cache_key;
    std::string neg_prompt_cache_key;
};

struct DitPassInvokeContext {
    int32_t pass_index = 1; // 1 = Stage B1, 2 = Stage B2
    std::string stage_code; // "B1" or "B2"
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    int64_t seed = 0;
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    models::h3::H3DualPassScheduleConfig schedule_cfg{};
    models::h3::H3DualPassScheduleTable schedule_table{};
    std::vector<models::h3::H3LoraSpec> active_loras;
    bool lora_refolded_from_prev_pass = false;
    const StageACondArtifacts* cond = nullptr;
    const models::h3::KeyframeReinjectEngine* reinject_engine = nullptr;
    const float* video_init = nullptr; // Stage C upscaled latent in B2
    size_t video_numel = 0;
    const float* audio_init = nullptr; // Locked ref audio in B1 or B1 audio in B2
    size_t audio_numel = 0;
};

struct DitPassResult {
    std::vector<float> video_latent;
    std::vector<float> audio_latent;
    int32_t model_evals = 0;
    int32_t cond_evals = 0;
    int32_t uncond_evals = 0;
    // v0.6.0 Wave 2: Optional device-resident RelaySlot pointers (zero-copy B1->C->B2->D handoff)
    const float* d_video_latent = nullptr;
    const float* d_audio_latent = nullptr;
    bool device_relay_valid = false;
};

struct Upscale3DInvokeContext {
    std::array<int64_t, 5> input_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 5> target_shape{1, 24, 0, 0, 0};
    const float* input_video_latent = nullptr;
    size_t input_numel = 0;
    std::string upscaler_path;
    const float* d_input_video_latent = nullptr;
    float* d_output_video_latent = nullptr;
    bool use_device_relay = false;
};

struct VaeMuxInvokeContext {
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    bool audio_locked_from_b1 = false;
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    const float* video_latent = nullptr;
    size_t video_numel = 0;
    const float* audio_latent = nullptr;
    size_t audio_numel = 0;
    std::string out_path;
    bool mux_rgb24 = false; // v0.5.0: false -> GPU BT.709 left-chroma yuv420p; true -> RGB24 frame-audit path
    const float* d_video_latent = nullptr;
    bool use_device_relay = false;
};

struct TwoPassStageMetric {
    models::h3::H3PipelineStageId stage_id = models::h3::H3PipelineStageId::StageA_EncodeCond;
    std::string stage_code; // "A", "B1", "C", "B2", "D"
    std::string stage_name;
    bool executed = false;
    bool vmm_released = false;
    uint64_t post_free_delta_mib = 0;
    double elapsed_ms = 0.0;
    int32_t model_evals = 0;
};

struct TwoPassExecutionResult {
    bool completed = false;
    bool is_twopass = false;
    FullModeExecutionPlan plan{};
    StageACondArtifacts stage_a{};
    std::vector<float> b1_video_latent;
    std::vector<float> b1_audio_latent;
    std::vector<float> c_upscaled_video_latent;
    std::vector<float> b2_video_latent;
    std::vector<float> b2_audio_latent;
    bool b2_audio_bit_exact_locked = false;
    int32_t b1_model_evals = 0;
    int32_t b2_model_evals = 0;
    uint64_t max_post_free_delta_mib = 0;
    std::vector<std::string> stage_order;
    std::vector<std::string> vmm_release_order;
    std::vector<TwoPassStageMetric> stage_metrics; // Always 5 entries (A, B1, C, B2, D)
    std::string muxed_output_path;
    std::string saved_latent_path;
    bool loaded_from_latent = false;
};

struct TwoPassBackendHooks {
    std::function<bool(
        const FullModeExecutionPlan& plan,
        StageACondArtifacts& io_cond,
        std::string* err)> run_stage_a;

    // Optional hook invoked in --from-latent mode when pass2_controlnet is active
    // and the loaded bundle lacks stage2_control_latent.
    std::function<bool(
        const FullModeExecutionPlan& plan,
        StageACondArtifacts& io_cond,
        std::string* err)> prepare_stage2_control_latent;

    std::function<bool(
        const FullModeExecutionPlan& plan,
        const DitPassInvokeContext& ctx,
        DitPassResult& out_res,
        std::string* err)> run_dit_pass;

    std::function<bool(
        const FullModeExecutionPlan& plan,
        const Upscale3DInvokeContext& ctx,
        std::vector<float>& out_upscaled_video,
        std::string* err)> run_upscaler_3d;

    std::function<bool(
        const FullModeExecutionPlan& plan,
        const VaeMuxInvokeContext& ctx,
        std::string* err)> run_vae_mux;

    std::function<bool(
        const std::string& media_path,
        int32_t target_width,
        int32_t target_height,
        int32_t max_frames,
        bool is_single_image,
        EncodedRefVideoPayload& out_payload,
        std::string* err)> encode_ref_video_cpu;

    std::function<bool(
        const std::string& audio_path,
        int32_t target_audio_latent_t,
        EncodedRefAudioPayload& out_payload,
        std::string* err)> encode_ref_audio_cpu;

    std::function<bool(
        models::h3::H3PipelineStageId stage_id,
        const std::string& stage_code,
        uint64_t* out_post_free_delta_mib,
        std::string* err)> release_stage_vmm;

    const audio_vae::AudioVaeEncoderCpu* cpu_audio_encoder = nullptr;
    const video_vae::VideoVaeMultiFrameEncoderCpu* cpu_video_encoder = nullptr;
    uint64_t max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;
};

// Execute full-mode single-pass (A->B1->D) or two-pass (A->B1->C->B2->D) pipeline.
bool execute_parity_pipeline(
    const ParityCliRequest& request,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err = nullptr);

bool execute_parity_pipeline_plan(
    const FullModeExecutionPlan& plan,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err = nullptr);

// Helper for CPU hooks/tests: executes H3DualPassScheduler::run_euler_loop on DitPassInvokeContext.
bool run_cpu_euler_dit_pass(
    const DitPassInvokeContext& ctx,
    const models::h3::DualPassVelocityCallback& velocity_fn,
    DitPassResult& out_res,
    std::string* err = nullptr);

// v0.5.0 Long-Take (>362f -> 600f+) Stage B2 MultiDiffusion-in-Time sliding window plan:
// W = 57 latent frames (~192f), O = 15 latent frames (~51f), Raised-Cosine partition-of-unity velocity blend.
struct TemporalSlidingWindow {
    int32_t t_start = 0; // inclusive latent frame
    int32_t t_end = 0;   // exclusive latent frame
    int32_t valid_len() const noexcept { return t_end - t_start; }
    std::vector<float> weights; // [valid_len] Raised-Cosine window weights
};

inline constexpr int32_t kLongTakeB2MaxGlobalLatentT = 107; // 362f -> T_lat = 107; >107 triggers sliding window
inline constexpr int32_t kLongTakeB2WindowLatentT = 57;     // 192f golden RoPE domain
inline constexpr int32_t kLongTakeB2OverlapLatentT = 15;    // 51f overlap (Track A lossless default)
inline constexpr int32_t kLongTakeB2OverlapLockedT = 12;    // 40.8f overlap -> stride=45 (Track A+ 3W-Locked, 45 % 15 == 0)
inline constexpr int32_t kLongTakeB2Window362fLatentT = 62; // 211f -> stride=45 with O=17 (--b2-windowed-362f)
inline constexpr int32_t kLongTakeB2Overlap362fLatentT = 17;
inline constexpr int32_t kLongTakeB2OverlapDraftT = 7;      // Draft-only narrow overlap
inline constexpr int32_t kLongTakeStageCWindowT = 192;
inline constexpr int32_t kLongTakeStageCHaloT = 12;

// v0.6.0 Wave 3: Period-5 integer audio/video phase lock check: delta_t % 15 == 0 <=> 51q video px == 85q audio latents.
inline constexpr bool is_period5_av_locked_stride(int32_t stride_t) noexcept {
    return stride_t > 0 && (stride_t % 15) == 0;
}

struct B2SlidingWindowPlanConfig {
    int32_t window_t = kLongTakeB2WindowLatentT;
    int32_t overlap_t = kLongTakeB2OverlapLatentT;
    int32_t max_global_latent_t = kLongTakeB2MaxGlobalLatentT;
    bool enforce_period5_lock = false; // Track A+ requires stride % 15 == 0 and overlap >= 12
    bool allow_362f_windowed = false;  // Explicit --b2-windowed-362f opt-in
};

std::vector<TemporalSlidingWindow> build_long_take_b2_windows(
    int32_t total_latent_t,
    int32_t window_t = kLongTakeB2WindowLatentT,
    int32_t overlap_t = kLongTakeB2OverlapLatentT);

std::vector<TemporalSlidingWindow> build_long_take_b2_windows_v2(
    int32_t total_latent_t,
    const B2SlidingWindowPlanConfig& cfg,
    std::string* err = nullptr);

// Fuse per-window velocity predictions [1, C, W_m, H, W] into global [1, C, T, H, W] via
// partition-of-unity Raised-Cosine weights: v_bar[:, t] = sum_m w_m(t) v_m[:, t] / sum_m w_m(t).
bool blend_multidiffusion_velocities(
    const std::vector<TemporalSlidingWindow>& windows,
    const std::vector<const float*>& window_velocities,
    float* out_global_velocity,
    int32_t C,
    int32_t total_latent_t,
    int32_t H,
    int32_t W,
    std::string* err = nullptr);

// Cross-shot latent low-frequency mean/std soft color alignment (beta=0.25) to prevent color temperature jumps.
void apply_cross_shot_latent_color_anchor(
    float* target_latent_ncthw,
    const float* anchor_latent_ncthw,
    int32_t C,
    int32_t target_t,
    int32_t anchor_t,
    int32_t H,
    int32_t W,
    float beta = 0.25f);

// Compute >362f attention entropy compensation tau = 1 + 0.07 * ln(S / S_362) (returns 1.0 when S <= S_362).
float compute_long_take_attn_temp(int32_t seq_len, int32_t ref_seq_362) noexcept;

// Controlled disk deduplication cache for VAE-encoded reference / ControlNet media latents.
// Stored under r9700::models::h3::default_cache_dir("latent_media") and bounded by 8 GiB LRU.
struct LatentMediaCacheKeyInput {
    std::string media_kind; // "ref_image", "ref_video", "control_video", "ref_audio"
    std::string media_path;
    std::string vae_path;
    int32_t target_width = 0;
    int32_t target_height = 0;
    int32_t target_frames = 0;
    bool extract_audio = false;
    std::string extra_tag;
};

class LatentMediaCache {
public:
    explicit LatentMediaCache(
        std::string cache_dir = {},
        uint64_t max_bytes = r9700::kDefaultCacheMaxBytes,
        bool enabled = true);

    bool enabled() const noexcept { return enabled_; }
    const std::string& cache_dir() const noexcept { return cache_dir_; }

    static bool compute_key(
        const LatentMediaCacheKeyInput& in,
        std::string& out_hex,
        std::string* err = nullptr);

    bool get_video(
        const std::string& key_hex,
        EncodedRefVideoPayload& out_payload,
        std::string* err = nullptr) const;

    bool put_video(
        const std::string& key_hex,
        const EncodedRefVideoPayload& payload,
        std::string* err = nullptr) const;

    bool get_audio(
        const std::string& key_hex,
        EncodedRefAudioPayload& out_payload,
        std::string* err = nullptr) const;

    bool put_audio(
        const std::string& key_hex,
        const EncodedRefAudioPayload& payload,
        std::string* err = nullptr) const;

private:
    std::string entry_path(const std::string& key_hex) const;
    std::string cache_dir_;
    uint64_t max_bytes_ = r9700::kDefaultCacheMaxBytes;
    bool enabled_ = true;
};

} // namespace r9700::app

#pragma once

#include "models/h3/h3_full_modes.hpp"
#include "r9700/paths.hpp"
#include "h3/h3_paths.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace r9700::app {

inline constexpr uint64_t kParityVmmPostFreeGateMiB = 32;

struct ParityGuideCliItem {
    int32_t frame_idx = 0;
    std::string media_path;
    float strength = 1.0f;
    int32_t pixel_frames = 1;
    bool is_first_frame = false;
    bool is_last_frame = false;
};

struct ParityRefVideoItem {
    std::string path;
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    bool has_soundtrack = false;
    int32_t soundtrack_audio_latent_t = 0;
};

struct ParityRefAudioItem {
    std::string path;
    int32_t audio_latent_t = 0;
};

struct ParityCliRequest {
    models::h3::H3GenerationMode mode = models::h3::H3GenerationMode::T2VA;
    bool mode_explicit = false;

    int32_t width = 1344;
    int32_t height = 768;
    bool width_explicit = false;
    bool height_explicit = false;
    int32_t frames = 124;
    bool frames_explicit = false;

    int64_t seed = 42;
    int64_t pass2_seed_override = -1;
    int32_t steps = 20;
    int32_t pass2_steps = 4;
    float denoise = 1.0f;
    float pass2_denoise = 0.50f;
    float cfg = 1.0f;
    float pass2_cfg = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    int32_t pass2_dense_steps = 1;
    float spark_topk = 0.20f;
    std::string spark_topk_schedule;
    std::string pass2_spark_topk_schedule;
    int32_t spark_layer_mask_reuse = 1;
    bool reuse_kv = false;
    bool lock_audio = false;
    // Reference video embedded soundtrack mode: -1 = auto (extract only when prompt cites <Audio/@audio_),
    // 0 = video-only (VO, matching ComfyUI ref_video without ref_video_audio), 1 = force audio+video (AV).
    int32_t ref_video_audio = -1;
    bool twopass = false;
    int32_t pass2_width = 0;
    int32_t pass2_height = 0;

    std::string prompt;
    std::string negative_prompt;
    int32_t text_len = 128;
    int32_t neg_text_len = 32;
    std::string out_path = "build/h3_out.mp4";

    std::vector<models::h3::H3LoraSpec> loras;
    std::vector<models::h3::H3LoraSpec> pass2_loras;

    std::string first_frame_path;
    std::string last_frame_path;
    std::vector<ParityGuideCliItem> guides;

    models::h3::H3RefImageSizeMode ref_image_size_mode = models::h3::H3RefImageSizeMode::Match;
    int32_t ref_image_size_px = 0;
    std::vector<std::string> ref_images;
    std::vector<ParityRefVideoItem> ref_videos;
    std::vector<ParityRefAudioItem> ref_audios;

    std::string models_dir = r9700::models::h3::default_models_dir();
    std::string tokenizer_dir;
    std::string dit_model_path;
    std::string qwen_model_path;
    std::string video_vae_path;
    std::string audio_vae_path;
    std::string image_vae_path;
    std::string upscaler_3d_path;

    // R5 Fun-ControlNet Union 2.0 options (off by default when controlnet_path is empty)
    std::string controlnet_path;
    std::string control_video_path;
    std::string control_image_path;
    models::h3::H3ControlNetMode control_mode = models::h3::H3ControlNetMode::Depth;
    float control_strength = 0.70f;
    float control_start = 0.0f;
    float control_end = 0.40f;
    std::string control_inpaint_mask_path;
    std::string control_source_video_path;
    bool pass2_controlnet = false;
    std::string pass2_control_video_path; // Optional; empty inherits control_video_path
    float pass2_control_strength = -1.0f; // < 0 inherits control_strength
    float pass2_control_start = -1.0f;    // < 0 inherits control_start
    float pass2_control_end = -1.0f;      // < 0 inherits control_end

    float effective_pass2_control_strength() const noexcept {
        return pass2_control_strength >= 0.0f ? pass2_control_strength : control_strength;
    }
    float effective_pass2_control_start() const noexcept {
        return pass2_control_start >= 0.0f ? pass2_control_start : control_start;
    }
    float effective_pass2_control_end() const noexcept {
        return pass2_control_end >= 0.0f ? pass2_control_end : control_end;
    }
    const std::string& effective_pass2_control_video_path() const noexcept {
        return !pass2_control_video_path.empty() ? pass2_control_video_path : control_video_path;
    }

    // R3 Prompt Cache & pagecache residency options
    std::string prompt_cache_dir;
    bool no_prompt_cache = false;
    bool keep_qwen_pagecache = false;

    // v0.4 Self-contained B1 .latent.safetensors handoff (--save-latent / --from-latent)
    std::string save_latent_path;
    std::string from_latent_path;

    // v0.4.1 Wave 3 + v0.5.0 opt-in acceleration & compatibility options (ALL default OFF -> 100% lossless Track A)
    std::string solver = "euler"; // "euler", "abm32", or "unipc"
    float abm32_gamma = 1.0f;
    float pass2_abm32_gamma = 1.0f;
    bool cube_sparse = false;
    float cube_keep = 0.0f;       // Optional keep ratio in (0, 1]; 0.0 = use spark_topk (0.15 when --cube-sparse without explicit --spark-topk)
    bool sink_decouple = false;
    bool outlier_protect = false;
    bool fast_master = false;
    // v0.5.0 new CLI flags
    std::string lora_compat = "exact"; // "exact" | "comfy-half" | "comfy-mmse"
    bool mux_rgb24 = false;            // Default false -> GPU BT.709 left-chroma yuv420p; true -> RGB24 frame-audit path
    bool pass2_curvature_grid = false; // Opt-in curvature-optimal 3-step/2-step Pass-2 grid
    float tvd_beta = 0.0f;             // Opt-in 24-ch voxel isotropic soft TVD gate
    bool cfg_cache = false;            // Opt-in Adaptive Uncond Reuse when cfg > 1.0
    bool dc_fbcache = false;           // Opt-in 544p B1 Draft-only DC-FBCache (forbidden in B2)
    std::string stage_a_batch_path;    // --stage-a-batch <manifest.jsonl> batch pre-encode to .cond.safetensors
    std::string save_cond_path;        // --save-cond <path.cond.safetensors>
    std::string from_cond_path;        // --from-cond <path.cond.safetensors>
    std::string color_anchor_latent_path; // Cross-shot latent low-freq mean/std soft anchor (beta=0.25)
    float color_anchor_beta = 0.25f;

    // v0.5.1 Route B lossless .latent v2 continuation & H3-Image full suite
    std::string extend_spec;              // --extend <seg.latent[:K_lat][:at=idx][:tail|:head]>
    bool decode_enabled = true;           // --decode on|off (false skips Stage D)
    std::string canvas_path;              // --canvas <path> for H3-Image masked inpainting
    std::string mask_path;                // --mask <path[:feather=px]>
    int32_t mask_feather_px = 16;
    bool dynamic_shift = false;           // --dynamic-shift for H3-Image 6-step PDD
    bool allow_aspect_stretch = false;    // --allow-aspect-stretch for Two-Pass non-proportional target aspect

    // v0.6.0 Wave 3 Opt-In Track A+ / Draft flags (ALL default OFF -> 100% lossless Track A)
    bool unipc_3m = false;                // --unipc-3m or --solver unipc3m
    bool curvature_grid_v2 = false;       // --curvature-grid-v2 (dual-modality Jacobian density)
    bool cube_sparse_v2 = false;          // --cube-sparse-v2 (3D halo + t0>=0.35 + z_up Laplacian prior)
    bool layer_adaptive_topk = false;     // --layer-adaptive-topk (U-shaped high-freq preserving >= 0.15)
    bool b2_windowed_362f = false;        // --b2-windowed-362f (W=62, O=17, stride=45)
    int32_t b2_window_overlap = 0;        // --b2-window-overlap <15|12|7> (0=auto: 15 Track A; 12 Track A+ 3W-Locked)
    bool image_fast = false;              // --image-fast (Track A+ 5.66 GiB VRAM Prefix-KV cache)
    int32_t cn_cache_stride = 1;          // --cn-cache-stride <1|2> (Track A+ stride-2 CN INT8 residual reuse)
    bool cn_share_spark_mask = false;     // --cn-share-spark-mask (Track A+ S>48k backbone->CN mask share)
    bool taylorseer = false;              // --taylorseer (Draft-only L06..43 skip; hard-locked OFF in B2 & CN)

    // Explicit flag tracking so user-supplied flags always override --fast-master / --cube-sparse defaults
    bool steps_explicit = false;
    bool pass2_steps_explicit = false;
    bool dense_steps_explicit = false;
    bool spark_topk_explicit = false;
    bool outlier_protect_explicit = false;
    bool solver_explicit = false;
    bool pass2_abm32_gamma_explicit = false;
    bool cube_sparse_explicit = false;
    bool cube_keep_explicit = false;
    bool sink_decouple_explicit = false;
    bool cfg_explicit = false;
    bool b2_window_overlap_explicit = false;
    bool cube_sparse_v2_explicit = false;
    bool layer_adaptive_topk_explicit = false;
    bool curvature_grid_v2_explicit = false;

    bool plan_only = false;
    bool dry_run = false;
    bool json_output = false;
    std::string video_vae_mode = "fp16";
};

struct ParityStageBudgetDesc {
    models::h3::H3PipelineStageId stage_id = models::h3::H3PipelineStageId::StageA_EncodeCond;
    std::string stage_code;   // "A", "B1", "C", "B2", "D"
    std::string stage_name;
    bool enabled = true;
    double estimated_peak_mib = 0.0;
    uint64_t post_free_gate_mib = kParityVmmPostFreeGateMiB;
};

struct FullModeExecutionPlan {
    ParityCliRequest request{};
    models::h3::H3FullModeSpec full_spec{};
    models::h3::H3ValidatedModePlan validated{};
    std::vector<ParityStageBudgetDesc> stages;
    bool is_twopass = false;
};

// Strict video temporal check: frame_count >= 5 and (frame_count - 5) % 17 == 0.
bool is_strict_h3_video_frame_count(int32_t frames) noexcept;

// Parse "--guide <frame_idx:img_path[:strength]>" specification.
bool parse_parity_guide_arg(
    std::string_view raw,
    ParityGuideCliItem& out_item,
    std::string* err = nullptr);

// Parse CLI argument vector into ParityCliRequest (without mutating global state).
bool parse_parity_cli_args(
    std::span<const std::string> args,
    ParityCliRequest& out_req,
    std::string* err = nullptr,
    bool from_http_json = false);

bool parse_parity_cli_argv(
    int argc,
    const char* const* argv,
    ParityCliRequest& out_req,
    std::string* err = nullptr);

// Parse HTTP Server JSON request payload into ParityCliRequest.
bool parse_server_parity_request_json(
    std::string_view json_body,
    ParityCliRequest& out_req,
    std::string* err = nullptr,
    bool from_http_json = true);

// Build and validate FullModeExecutionPlan via h3_full_modes.
bool build_full_mode_execution_plan(
    const ParityCliRequest& req,
    FullModeExecutionPlan& out_plan,
    std::string* err = nullptr);

// Parse CLI args and directly produce a validated FullModeExecutionPlan.
bool parse_and_plan_parity_cli(
    std::span<const std::string> args,
    FullModeExecutionPlan& out_plan,
    std::string* err = nullptr);

// Parse Server JSON and directly produce a validated FullModeExecutionPlan.
bool parse_and_plan_server_parity_json(
    std::string_view json_body,
    FullModeExecutionPlan& out_plan,
    std::string* err = nullptr,
    bool from_http_json = true);

// Canonical deterministic JSON serialization of FullModeExecutionPlan.
std::string format_parity_plan_json(const FullModeExecutionPlan& plan);

// Resolve --save-latent path (expands "auto" -> <out_stem>.latent.safetensors).
std::string resolve_save_latent_output_path(const ParityCliRequest& req);

} // namespace r9700::app

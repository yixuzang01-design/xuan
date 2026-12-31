#pragma once

#include "r9700/arena.hpp"
#include "r9700/graph_lru_pool.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_adaln_precompute.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_controlnet_gpu.hpp"
#include "models/h3/h3_lora_fold.hpp"
#include "models/h3/h3_mode_runtime.hpp"
#include "models/h3/h3_modules.hpp"
#include "models/h3/h3_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace r9700::models::h3 {

struct H3ModelLoadOptions {
    std::string model_path;
    std::string lora_path;
    float lora_strength = 1.0f;
    bool reuse_kv = false; // Experimental approximate KV reuse (off by default; disabled when uncond CFG > 1 branch is active)
    bool lock_audio = false;
    int32_t mlp_chunk_tokens = 0; // 0 = auto (unchunked <= 84K tokens, 16384 for ultra-long sequences)
    std::vector<H3LoraSpec> loras = {};
    int32_t max_seq_len_hint = 0;
    int32_t max_text_len_hint = 0;
    // Track B opt-in Spark acceleration (default OFF -> 100% lossless Track A)
    int32_t spark_layer_mask_reuse = 1; // 1 = OFF; >= 2 = adjacent-layer exact-mask reuse
    float spark_topk_max_hint = 0.0f;   // Optional max Spark Top-K ratio for compact exact_stride_cap (0 = auto)
    // Wave 3-B opt-in 3D Cube Permutation / Sink Decoupling / Outlier Protection (all default OFF)
    bool cube_sparse = false;
    bool sink_decouple = false;
    bool outlier_layer_protect = false;
    float outlier_qk_threshold = 50.0f;
    float outlier_b2_topk = 0.38f;
    bool ctrl_active = false;
    // v0.5.0 Wave 2 options (approximations all default OFF; lossless StepMegaGraph default ON)
    H3LoraCompatMode lora_compat = H3LoraCompatMode::Exact;
    bool enable_step_megagraph = true;   // 100% lossless ChildGraph StepMegaGraph + <64KiB control table
    bool cfg_cache = false;              // Opt-in Adaptive Uncond Reuse when cfg_scale > 1.0 (every 2nd step)
    bool dc_fbcache = false;             // Opt-in 544p B1 Draft-only 16-token DC-FBCache (hard-locked OFF in B2)
    bool is_pass2_stage = false;         // True in Stage B2 (hard-locks dc_fbcache OFF -> +0 B VRAM)
    float tvd_beta = 0.0f;               // Opt-in 24-ch voxel isotropic soft TVD gate
    float attn_temp_scale = 1.0f;        // >362f entropy compensation tau = 1 + 0.07*ln(S/S_362)
    // v0.6.0 Wave 2 Mega-Graph v2 options (100% lossless Track A)
    bool enable_segmented_cn_graph = true;  // 12-Seg SuperBlock HIP Graph chain for S>48k + CN
    bool keep_session_arena_warm = false;   // Keep H3-Image session arena & graphs warm across requests
    int32_t graph_lru_capacity = 8;         // Dual-shape / multi-variant GraphExecLruPool capacity
    // v0.6.0 Wave 3 Opt-In Track A+ / Draft options (ALL default OFF -> 100% lossless Track A)
    bool cube_sparse_v2 = false;            // 3D temporal halo + t0>=0.35 anchor + Laplacian prior
    bool layer_adaptive_topk = false;       // U-shaped Layer-Adaptive Top-K (shallow/tail >= 0.16..0.18)
    bool layer_adaptive_action = false;     // Enforce action/CN mean >= 0.150
    float outlier_b1_topk = 0.36f;          // B1 outlier protection Top-K (fixes 1.00 -> 0.36 when cube_sparse_v2)
    bool image_fast_prefix_kv = false;      // Track A+ --image-fast device VRAM 50L Prefix-KV (0 B Pinned)
    int32_t cn_cache_stride = 1;            // 1 = OFF; 2 = opt-in Track A+ stride-2 CN INT8 residual reuse
    bool cn_share_spark_mask = false;       // Opt-in Track A+ S>48k backbone->CN Spark mask sharing
    bool taylorseer = false;                // Draft-only L06..43 odd-step skip (hard-locked OFF in B2 & CN)
};

// Device-side compact step control descriptor (< 33 KiB) shared across Graph & Eager launches.
struct alignas(64) H3DeviceStepDescriptor {
    int32_t step_idx = 0;
    int32_t vid_mod_row = 0;
    int32_t aud_mod_row = 0;
    int32_t pdd_num_weights = 0;
    float spark_topk = 0.0f;
    float outlier_spark_topk = 0.0f;
    int32_t vid_t_len = 0;
    int32_t window_id = 0;
    uint32_t flags = 0;
    uint32_t reserved0 = 0;
    float pdd_block_weights[16]{};
};

struct H3OracleStepInputs {
    const __hip_bfloat16* text_embeds = nullptr; // [L_txt, text_dim] or [L_txt, hidden_size] on host
    int32_t text_len = 0;
    int32_t text_dim = 0;
    const int32_t* text_token_tags = nullptr;    // optional [L_txt] on host

    const float* x_video = nullptr;              // [1, 24, T, H, W] F32 on host
    int32_t vid_t = 0;
    int32_t vid_h = 0;
    int32_t vid_w = 0;

    const float* x_audio = nullptr;              // [1, 32, 2, Ta] F32 on host
    int32_t aud_t = 0;

    const double* position_ids = nullptr;        // [S, 3] F64 on host
    int32_t seq_len = 0;

    const H3SegmentDesc* segments = nullptr;     // [n_seg]
    int32_t num_segments = 0;

    const float* unique_t = nullptr;             // [M_all] sorted ascending F32 on host
    int32_t num_unique_t = 0;
    int32_t idx_v = 0;
    int32_t idx_a = 0;
    int32_t idx_vcond = -1;
    int32_t idx_acond = -1;

    // Optional PDD multi-head blend weights for H3-Image (6-step PDD final_layer.video_out)
    const float* pdd_block_weights = nullptr;
    int32_t pdd_num_weights = 0;
};

struct H3OracleStepOutputs {
    std::vector<__hip_bfloat16> t_emb;           // [M_all, time_embed_dim]
    std::vector<__hip_bfloat16> h_after_refiner; // [L_txt, hidden_size]
    std::vector<__hip_bfloat16> h_packed_in;     // [S, hidden_size]
    std::vector<__hip_bfloat16> h_after_b0;      // [S, hidden_size] eager checkpoint
    std::vector<__hip_bfloat16> h_after_b24;     // [S, hidden_size] eager checkpoint
    std::vector<__hip_bfloat16> h_layers;        // optional [50 * S * hidden_size]
    std::vector<__hip_bfloat16> h_final;         // [S, hidden_size] after all 50 blocks
    std::vector<float> out_video;                // [1, 24, T, H, W] F32 (-out velocity)
    std::vector<float> out_audio;                // [1, 32, 2, Ta] F32 (-out velocity)
};

class H3Model {
public:
    H3Model() = default;
    ~H3Model();

    H3Model(const H3Model&) = delete;
    H3Model& operator=(const H3Model&) = delete;

    // 3-tier residency lifecycle (Two-Pass B1->C->B2 & warm server reuse without reloading 20 GiB DiT).
    // Tier 1: Load persistent model weights into weight_arena_ (with optional initial LoRA fold).
    // If already loaded from model_path, delegates LoRA delta switching to reconfigure_loras().
    bool load_persistent_weights(
        const std::string& model_path,
        std::span<const H3LoraSpec> initial_loras = {},
        std::string* err = nullptr);

    // Tier 1b: In-place LoRA reconfiguration on resident weight_arena_.
    // No-op when target_loras == applied_loras_; selectively restores only previously touched base
    // matrices from model_mmap_ into fixed weight_arena_ pointers (0 reallocs) before folding new LoRAs.
    bool reconfigure_loras(
        std::span<const H3LoraSpec> target_loras,
        std::string* err = nullptr,
        StaticArena* scratch_arena = nullptr);

    // Tier 2: Initialize per-pass session state (adaln_arena_, act_arena_, RoPE, static conditioning,
    // precomputed FinalLayer AdaLN table) reusing already-loaded persistent weights.
    bool init_session(
        const H3ModelLoadOptions& opts,
        const H3CondPackage& pkg,
        const H3TimestepSchedule& sched,
        std::string* err = nullptr);

    // Tier 2 teardown: Frees session arenas (act_arena_, adaln_arena_, uncond_, HIP graphs) while
    // keeping persistent weight_arena_, model_mmap_, stream_, and blas_ resident.
    void release_session() noexcept;

    // Full initialization for end-to-end sampling (delegates to load_persistent_weights + reconfigure_loras + init_session).
    bool init(
        const H3ModelLoadOptions& opts,
        const H3CondPackage& pkg,
        const H3TimestepSchedule& sched,
        std::string* err = nullptr);

    // P0-2: Inject LoRA compatibility mode before load_persistent_weights() / reconfigure_loras().
    void set_lora_compat(H3LoraCompatMode mode) noexcept { opts_.lora_compat = mode; }
    H3LoraCompatMode lora_compat() const noexcept { return opts_.lora_compat; }
    H3LoraCompatMode applied_lora_compat() const noexcept { return applied_lora_compat_; }

    // Release ControlNet-specific captured HIP graphs (e.g. when ControlNet arena reallocates).
    void release_controlnet_graphs() noexcept;

    // Explicit pagecache eviction hook (called after AdaLN precomputation / by stage manager policy
    // rather than prematurely inside load_persistent_weights before AdaLN weights are read).
    void evict_model_pagecache() const noexcept { model_mmap_.advise_file_dontneed(); }

    // Optional Fun-ControlNet Union 2.0 GPU hook (non-owning pointer; zero overhead when null/inactive).
    void attach_controlnet(H3ControlNetGpu* ctrl) noexcept;
    void detach_controlnet() noexcept;
    H3ControlNetGpu* attached_controlnet() const noexcept { return ctrl_; }

    // Update active 1-head PDD video_out slot in-place (preserving fixed device pointers for HIP graphs).
    bool update_pdd_video_head(
        const float* block_weights,
        int32_t num_weights,
        std::string* err = nullptr);

    // v0.6.0 Wave 2: B1+B2 joint single-pass AdaLN precomputation (reads 12.4 GB AdaLN weights once).
    bool precompute_joint_adaln(
        const std::vector<float>& combined_unique_t,
        std::string* err = nullptr);
    bool has_joint_adaln_for(const std::vector<float>& unique_t) const noexcept;
    void clear_joint_adaln_cache() noexcept;

    // v0.6.0 Wave 2: GraphExecLruPool master switch (cross-gen v0.7.0 Eager pass-through gate).
    void set_graph_capture_allowed(bool allow) noexcept;
    bool graph_capture_allowed() const noexcept { return graph_lru_pool_.allow_capture(); }
    size_t graph_pool_size() const noexcept { return graph_lru_pool_.size(); }
    uint64_t session_arena_epoch_digest() const noexcept;

    // v0.6.0 Wave 2: Zero-copy device output accessors (valid until release_session() / next pass).
    const float* last_video_out_device() const noexcept { return d_video_out_; }
    const float* last_audio_out_device() const noexcept { return d_audio_out_; }
    size_t video_numel() const noexcept { return video_numel_; }
    size_t audio_numel() const noexcept { return audio_numel_; }

    // v0.6.0 Wave 3: Cube-Sparse 2.0 Stage-C Laplacian brick priority & Device Prefix-KV cache hooks.
    bool set_video_brick_priority(
        std::span<const float> brick_priority,
        float alpha = 0.15f,
        std::string* err = nullptr);
    bool set_video_brick_priority_from_device_latent(
        const float* d_z_up_ncthw,
        int32_t C,
        int32_t T,
        int32_t H,
        int32_t W,
        float alpha = 0.15f,
        std::string* err = nullptr);
    bool has_device_prefix_kv_cache() const noexcept { return device_prefix_kv_valid_; }
    void invalidate_device_prefix_kv_cache() noexcept;

    // Execute one Dual-Clock DiT forward step predicting (-out) velocities on host buffers.
    bool run_step(
        const H3StepContext& ctx,
        const float* video_x_host,
        const float* audio_x_host,
        float* v_pred_video_host,
        float* v_pred_audio_host,
        std::string* err = nullptr);

    // Bind unconditional condition package for CFG > 1 dual-pass sampling.
    bool init_uncond_branch(
        const H3CondPackage& uncond_pkg,
        std::string* err = nullptr);

    // Execute conditional or unconditional Dual-Clock DiT forward step.
    bool run_step_branch(
        const H3StepContext& ctx,
        bool is_uncond,
        const float* video_x_host,
        const float* audio_x_host,
        float* v_pred_video_host,
        float* v_pred_audio_host,
        std::string* err = nullptr);

    // Run full Flow-Matching Euler loop with CFG > 1 dual-pass & keyframe/guide reinjection.
    // Note: reuse_kv is an experimental approximate mode (off by default) and is forced false when cfg_scale > 1.0f.
    bool sample_mode_runtime(
        const H3DualPassScheduleConfig& sched_cfg,
        const H3TimestepSchedule& t_sched,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        const KeyframeReinjectEngine* reinject_engine = nullptr,
        int32_t* out_model_evals = nullptr,
        int32_t* out_cond_evals = nullptr,
        int32_t* out_uncond_evals = nullptr,
        std::string* err = nullptr);

    // End-to-end Flow-Matching Euler sampler entrypoints (enforcing sample_cfg.reuse_kv = false when cfg_scale > 1.0f).
    bool sample_e2e(
        H3DualPassScheduleConfig sample_cfg,
        const H3TimestepSchedule& t_sched,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        const KeyframeReinjectEngine* reinject_engine = nullptr,
        int32_t* out_model_evals = nullptr,
        std::string* err = nullptr);

    bool sample_e2e(
        H3SampleConfig sample_cfg,
        float cfg_scale,
        const H3TimestepSchedule& t_sched,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        std::string* err = nullptr);

    // Lightweight weight-only loader + single-step Oracle runner for test_50layer_parity.
    bool init_weights_only(
        const H3ModelLoadOptions& opts,
        std::string* err = nullptr);

    bool run_single_step_oracle(
        const H3OracleStepInputs& in,
        bool use_spark,
        float spark_topk,
        bool use_hip_graph,
        H3OracleStepOutputs& out,
        std::string* err = nullptr);

    void release();

    double adaln_precomp_ms() const { return adaln_precomp_ms_; }
    double lora_fold_ms() const { return lora_fold_ms_; }
    double peak_vram_mib() const { return peak_vram_mib_; }

    const H3Config& config() const { return cfg_; }
    const H3NonBlockDims& non_block_dims() const { return non_block_.dims(); }
    const H3DitProbeReport& dit_probe() const { return dit_probe_; }

    bool weights_loaded() const noexcept { return weights_loaded_; }
    bool session_ready() const noexcept { return session_ready_; }
    const std::string& loaded_model_path() const noexcept { return loaded_model_path_; }
    const std::vector<H3LoraSpec>& applied_loras() const noexcept { return applied_loras_; }
    size_t weight_arena_bytes() const noexcept { return weight_arena_.capacity(); }

    hipStream_t compute_stream() const noexcept { return stream_; }
    const kernels::BlasLtContext& blas_context() const noexcept { return blas_; }
    const __hip_bfloat16* t_emb_all_dev() const noexcept { return d_t_emb_all_; }
    int32_t unique_t_count() const noexcept { return unique_t_count_; }
    int32_t seq_len() const noexcept { return seq_len_; }
    int32_t uncond_seq_len() const noexcept { return uncond_.seq_len; }
    int32_t cond_mod_segment_count() const noexcept { return static_cast<int32_t>(expanded_spans_.size()); }
    int32_t uncond_mod_segment_count() const noexcept { return static_cast<int32_t>(uncond_.expanded_spans.size()); }
    bool cube_sparse_enabled() const noexcept { return opts_.cube_sparse; }
    bool sink_decouple_enabled() const noexcept { return opts_.sink_decouple; }
    bool outlier_layer_protect_enabled() const noexcept { return opts_.outlier_layer_protect; }
    const int32_t* cond_cube_perm_idx_dev() const noexcept { return d_perm_idx_; }
    const int32_t* uncond_cube_perm_idx_dev() const noexcept { return uncond_.d_perm_idx; }
    const std::vector<bool>& layer_is_outlier() const noexcept { return layer_is_outlier_; }

private:
    struct StaticRowSpan {
        int32_t start = 0;
        int32_t stop = 0;
    };

    struct ExpandedModSpan {
        int32_t start = 0;
        int32_t stop = 0;
        H3SegmentKind kind = H3SegmentKind::Text;
        int32_t tag = 0; // 0=visual, 1=text, 2=audio
    };

    bool load_all_weights(
        const H3ModelLoadOptions& opts,
        std::string* err);

    bool restore_base_matrices_from_mmap(
        std::span<const std::string> prefixes,
        std::string* err);

    bool apply_loras_inplace(
        std::span<const H3LoraSpec> loras,
        std::string* err,
        StaticArena* scratch_arena = nullptr);

    bool build_expanded_mod_spans(
        const std::vector<H3SegmentDesc>& segs,
        const int32_t* text_token_tags,
        int32_t text_len,
        int32_t seq_len,
        std::string* err);

    void fill_step_mod_segments(
        int32_t idx_v,
        int32_t idx_a,
        int32_t idx_vcond,
        int32_t idx_acond,
        ModSegment* dst_segments) const;

    int32_t compute_spark_sink_kv1(
        bool has_vid,
        const H3SegmentDesc& vid_seg,
        int32_t first_visual_seg_start) const noexcept;

    int32_t compute_spark_boundary_qb(
        bool has_vid,
        const H3SegmentDesc& vid_seg,
        int32_t first_visual_seg_start) const noexcept;

    void configure_layer_spark(
        int layer_idx,
        int32_t seq_len,
        bool step_use_spark,
        float step_topk,
        bool has_aud,
        const H3SegmentDesc& aud_seg,
        int32_t spark_boundary_qb,
        bool ctrl_active,
        bool& out_layer_use_spark,
        float& out_layer_topk,
        kernels::SparkExecOpts& out_sopts) const noexcept;

    bool capture_backbone_graph(
        GraphRunner& runner,
        bool use_spark,
        float spark_topk,
        bool with_controlnet,
        std::string* err);

    bool capture_chunked_layer_graphs(
        std::vector<GraphRunner>& runners,
        bool is_uncond,
        bool use_spark,
        float spark_topk,
        std::string* err);

    bool run_step_branch_device(
        const H3StepContext& ctx,
        bool is_uncond,
        const float* d_video_x,
        const float* d_audio_x,
        float* d_v_pred_video,
        float* d_v_pred_audio,
        bool embed_audio_dynamic,
        bool compute_audio_vel,
        std::string* err);

    void update_peak_vram();
    void invalidate_graphs();
    void reset_all_graphs() noexcept;
    void release_uncond_branch();

    struct UncondSessionState {
        bool ready = false;
        int32_t seq_len = 0;
        int32_t text_len = 0;
        int32_t static_end_row = 0;
        std::vector<StaticRowSpan> static_spans;
        int32_t first_visual_seg_start = -1;
        H3SegmentDesc audio_seg{};
        bool has_audio_seg = false;
        H3SegmentDesc video_seg{};
        bool has_video_seg = false;
        std::vector<ExpandedModSpan> expanded_spans;
        ModSegment* h_mod_segments_pinned = nullptr;
        StaticArena arena;
        float* d_cos = nullptr;
        float* d_sin = nullptr;
        __hip_bfloat16* d_h_static = nullptr;
        __hip_bfloat16* d_h_work = nullptr;
        ModSegment* d_mod_segments = nullptr;
        int32_t* d_perm_idx = nullptr;
        int32_t* d_inv_perm_idx = nullptr;
        H3BlockWorkspace custom_bws{};
        bool use_custom_bws = false;
        bool locked_audio_embedded = false;
        GraphRunner graph_dense;
        GraphRunner graph_spark;
        GraphRunner graph_ctrl_dense;
        GraphRunner graph_ctrl_spark;
        std::vector<GraphRunner> chunked_graphs_dense;
        std::vector<GraphRunner> chunked_graphs_spark;
        float captured_spark_topk = -1.0f;
        int32_t captured_spark_mask_reuse = 1;
        bool captured_full_step = false;
        bool captured_include_audio = false;
    };

    SafetensorsMmap model_mmap_;
    std::string loaded_model_path_;
    std::vector<H3LoraSpec> applied_loras_;
    std::vector<H3LoraSpec> applied_inplace_loras_;
    std::vector<H3LoraSpec> applied_bypass_loras_;
    H3LoraCompatMode applied_lora_compat_ = H3LoraCompatMode::Exact;
    float applied_q_norm_temp_scale_ = 1.0f;
    H3Config cfg_{};
    H3DitProbeReport dit_probe_{};
    H3ModelLoadOptions opts_{};

    hipStream_t stream_ = nullptr;
    kernels::BlasLtContext blas_;

    StaticArena weight_arena_;
    StaticArena lora_bypass_arena_;
    StaticArena adaln_arena_;
    StaticArena act_arena_;

    H3NonBlockModules non_block_;
    std::vector<H3DiTBlock> blocks_;
    H3AdalnTable adaln_table_;
    std::vector<H3BlockWorkspace> block_ws_;
    H3ModulesWorkspace mod_ws_{};

    // Sequence & target geometry for active session
    int32_t seq_len_ = 0;
    int32_t unique_t_count_ = 0;
    int32_t text_len_ = 0;
    int32_t vid_t_ = 0;
    int32_t vid_h_ = 0;
    int32_t vid_w_ = 0;
    int32_t vid_h_pad_ = 0;
    int32_t vid_w_pad_ = 0;
    int32_t vid_tokens_ = 0;
    int32_t aud_t_ = 0;
    int32_t aud_tokens_ = 0;
    size_t video_numel_ = 0;
    size_t audio_numel_ = 0;

    H3SegmentDesc audio_seg_desc_{};
    bool has_audio_seg_ = false;
    H3SegmentDesc video_seg_desc_{};
    bool has_video_seg_ = false;
    int32_t static_end_row_ = 0;
    std::vector<StaticRowSpan> static_spans_;
    int32_t first_visual_seg_start_ = -1;
    bool locked_audio_embedded_ = false;

    static constexpr size_t kStepCtrlRingSlots = 64;

    std::vector<ExpandedModSpan> expanded_spans_;
    ModSegment* h_mod_segments_pinned_ = nullptr;
    float* h_spark_topk_ratio_pinned_ = nullptr;
    float* h_outlier_spark_topk_ratio_pinned_ = nullptr;
    int32_t* h_final_mod_rows_pinned_ = nullptr;
    hipEvent_t ctrl_ring_events_[kStepCtrlRingSlots]{};
    bool ctrl_ring_in_flight_[kStepCtrlRingSlots]{};
    size_t ctrl_ring_cursor_ = 0;
    uint32_t* h_nan_flag_pinned_ = nullptr;
    PinnedStagingBuffer io_stage_;

    // Persistent device buffers inside act_arena_
    __hip_bfloat16* d_t_emb_all_ = nullptr;         // [M_all, time_embed_dim]
    float* d_t_emb_all_f32_ = nullptr;              // [M_all, time_embed_dim] FP32 (curve-form AdaLN)
    __hip_bfloat16* d_final_adaln_table_ = nullptr; // [M_all * final_modalities, 2 * hidden]
    float* d_cos_ = nullptr;                        // [S, rot_dim / 2]
    float* d_sin_ = nullptr;                        // [S, rot_dim / 2]
    __hip_bfloat16* d_h_static_ = nullptr;          // [max_static_stop (or +audio), hidden_size]
    __hip_bfloat16* d_h_work_ = nullptr;            // [S, hidden_size] in-place 50-block buffer
    ModSegment* d_mod_segments_ = nullptr;          // [num_mod_segments]
    float* d_spark_topk_ratio_ = nullptr;           // [1] 256B-aligned dynamic Spark Top-K scalar
    float* d_outlier_spark_topk_ratio_ = nullptr;   // [1] 256B-aligned elevated Spark Top-K for B2 outlier layers
    int32_t* d_perm_idx_ = nullptr;                 // [S] Wave 3-B 4x4x4 cube gather permutation (null when cube_sparse=false)
    int32_t* d_inv_perm_idx_ = nullptr;             // [S] Wave 3-B 4x4x4 cube scatter inverse permutation
    int32_t* d_final_mod_rows_ = nullptr;           // [2] {vid_mod_row, aud_mod_row}
    uint32_t* d_nan_flag_ = nullptr;                // [1] atomic non-finite sentinel

    std::vector<bool> layer_is_outlier_;

    float* d_video_in_ = nullptr;             // [1, 24, T, H, W]
    float* d_audio_in_ = nullptr;             // [1, 32, 2, Ta]
    float* d_video_rows_out_ = nullptr;       // [vid_tokens, 96]
    float* d_audio_rows_out_ = nullptr;       // [aud_tokens, 32]
    float* d_video_out_ = nullptr;            // [1, 24, T, H, W]
    float* d_audio_out_ = nullptr;            // [1, 32, 2, Ta]

    GraphRunner graph_dense_;
    GraphRunner graph_spark_;
    GraphRunner graph_ctrl_dense_;
    GraphRunner graph_ctrl_spark_;
    // v0.5.0 StepMegaGraph ChildGraph hierarchy & <64 KiB full-step control table
    GraphRunner mega_graph_dense_;
    GraphRunner mega_graph_spark_;
    GraphRunner mega_graph_ctrl_dense_;
    GraphRunner mega_graph_ctrl_spark_;
    std::vector<GraphRunner> child_block_graphs_dense_;
    std::vector<GraphRunner> child_block_graphs_spark_;
    std::vector<GraphRunner> chunked_graphs_dense_;
    std::vector<GraphRunner> chunked_graphs_spark_;
    // v0.6.0 Wave 2: GraphExecLruPool + 12-Seg CN SuperBlock graph chain + device step descriptor + joint AdaLN cache
    GraphExecLruPool graph_lru_pool_{8, true};
    std::vector<GraphRunner> seg_cn_graphs_dense_;
    std::vector<GraphRunner> seg_cn_graphs_spark_;
    uint64_t captured_cn_arena_gen_ = 0;
    H3DeviceStepDescriptor* d_step_desc_ = nullptr;
    H3DeviceStepDescriptor* h_step_desc_pinned_ = nullptr;
    StaticArena joint_adaln_arena_;
    H3AdalnTable joint_adaln_table_{};
    std::vector<float> joint_adaln_unique_t_;
    std::vector<float> joint_adaln_t_emb_f32_host_;
    // v0.5.0 Opt-in 544p B1 DC-FBCache dynamic dual-slot [2, N_va, H] BF16 (B2 always nullptr/+0 B)
    __hip_bfloat16* d_fbcache_dyn_[2] = {nullptr, nullptr};
    H3DcFbCacheGateMetrics* d_fbcache_metrics_ = nullptr;
    H3DcFbCacheGateMetrics* h_fbcache_metrics_pinned_ = nullptr;
    // v0.5.0 Opt-in Adaptive Uncond Reuse (cfg_scale > 1.0): d_cfg_delta [video+audio]
    float* d_cfg_video_delta_ = nullptr;
    float* d_cfg_audio_delta_ = nullptr;
    bool cfg_delta_valid_ = false;
    float captured_spark_topk_ = -1.0f;
    int32_t captured_spark_mask_reuse_ = 1;
    bool captured_graph_full_step_ = false;
    bool captured_graph_include_audio_ = false;

    // Track B opt-in Spark configuration (default OFF)
    int32_t spark_layer_mask_reuse_ = 1;
    int32_t spark_exact_stride_cap_ = 0;

    // Non-owning Fun-ControlNet Union 2.0 GPU hook (zero overhead when null/inactive)
    H3ControlNetGpu* ctrl_ = nullptr;

    // P1-E static-prefix KV reuse (50-layer pinned host cache + dual-buffer async DMA)
    int32_t reuse_rows_ = 0;
    bool kv_cache_valid_ = false;
    size_t kv_layer_elems_ = 0;
    size_t kv_layer_bytes_ = 0;
    __hip_bfloat16* h_static_kv_ = nullptr;
    __hip_bfloat16* d_kv_stage_[2] = {nullptr, nullptr};
    hipStream_t kv_dma_stream_ = nullptr;
    hipEvent_t kv_event_a_[2] = {nullptr, nullptr};
    hipEvent_t kv_event_b_[2] = {nullptr, nullptr};

    double adaln_precomp_ms_ = 0.0;
    double lora_fold_ms_ = 0.0;
    double peak_vram_mib_ = 0.0;
    bool weights_loaded_ = false;
    bool session_ready_ = false;
    UncondSessionState uncond_{};

    // v0.6.0 Wave 3: Cube-Sparse 2.0 halo/anchor/Laplacian prior & U-shaped per-layer Top-K
    std::vector<float> h_layer_spark_topk_;
    float* d_layer_spark_topk_ = nullptr;              // [num_layers]
    int32_t* d_temporal_halo_prev_next_ = nullptr;     // [NQ * 2]
    int32_t anchor_qb_start_ = 0;
    int32_t anchor_qb_end_ = 0;
    float anchor_min_topk_ = 0.35f;
    float* d_brick_priority_ = nullptr;                // [NK]
    float brick_priority_alpha_ = 0.0f;

    // v0.6.0 Wave 3: Track A+ --image-fast Device VRAM 50L Prefix-KV cache (0 B Pinned)
    StaticArena device_prefix_kv_arena_;
    bool device_prefix_kv_valid_ = false;
    int32_t device_prefix_kv_rows_ = 0;
    size_t device_prefix_kv_layer_bytes_ = 0;
    __hip_bfloat16* d_prefix_kv_all_ = nullptr;        // [num_layers, prefix_rows, 2 * attn_dim]

    // v0.6.0 Wave 3: Track A+ --cn-cache-stride 2 INT8 quantized CN residual cache
    StaticArena cn_resid_cache_arena_;
    int8_t* d_cn_resid_q_i8_ = nullptr;
    float* d_cn_resid_scale_ = nullptr;
    bool cn_resid_cache_valid_ = false;
    int32_t cn_resid_cache_step_ = -1;

    // v0.6.0 Wave 3: Draft-only --taylorseer L06..43 odd-step skip state (hard-locked OFF in B2 & CN)
    __hip_bfloat16* d_taylor_prev_delta_ = nullptr;
    bool taylor_prev_valid_ = false;
};

} // namespace r9700::models::h3

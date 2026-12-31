#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_adaln_precompute.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "models/h3/h3_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace r9700::models::h3 {

// Contiguous 256B-aligned packet layout for one ControlNet block's ConvRot(G=256) INT8
// preswizzled weights (qkv_proj, out_proj, mlp.fc1, mlp.fc2, after_proj.{weight,scale,bias} ~= 395 MiB/block).
struct H3ControlNetBlockPacketLayout {
    size_t qkv_off         = 0;
    size_t qkv_bytes       = 0;
    size_t qkv_scale_off   = 0;
    size_t qkv_scale_bytes = 0;
    size_t out_off         = 0;
    size_t out_bytes       = 0;
    size_t out_scale_off   = 0;
    size_t out_scale_bytes = 0;
    size_t fc1_off         = 0;
    size_t fc1_bytes       = 0;
    size_t fc1_scale_off   = 0;
    size_t fc1_scale_bytes = 0;
    size_t fc2_off         = 0;
    size_t fc2_bytes       = 0;
    size_t fc2_scale_off   = 0;
    size_t fc2_scale_bytes = 0;
    size_t after_w_off     = 0;
    size_t after_w_bytes   = 0;
    size_t after_s_off     = 0;
    size_t after_s_bytes   = 0;
    size_t after_b_off     = 0;
    size_t after_b_bytes   = 0;
    size_t total_bytes     = 0;
    int16_t convrot_group  = 256;
    bool    weight_tiled   = true;
    bool    weight_preswizzled = true;
};

struct H3ControlNetRowSpan {
    int32_t start = 0;
    int32_t stop  = 0;
};

// v0.6.0 Wave 2: Adaptive ControlNet residency plan under 29.00 GiB (29,696 MiB) hard ceiling.
// 124f (S<=84k): K_res<=10 (0 B Pinned); 243f (84k<S<=160k): K_res<=1; 362f (S>160k): K_res==0.
struct H3ControlNetResidencyPlan {
    int32_t k_resident_blocks = 0;
    int32_t streaming_slots = 0;
    bool crop_active_stream = false;
    size_t estimated_vram_bytes = 0;
};

// Per-branch (cond or uncond) GPU session state for Fun-ControlNet Union 2.0.
// Owns d_ctrl_stream [S, hidden], d_non_audio_mask [S], d_row_kind [S], and d_mod_segments.
struct H3ControlNetBranchState {
    H3ControlNetBranchState() = default;
    ~H3ControlNetBranchState() { release(); }

    H3ControlNetBranchState(const H3ControlNetBranchState&) = delete;
    H3ControlNetBranchState& operator=(const H3ControlNetBranchState&) = delete;
    H3ControlNetBranchState(H3ControlNetBranchState&& other) noexcept;
    H3ControlNetBranchState& operator=(H3ControlNetBranchState&& other) noexcept;

    void release() noexcept;
    // Explicit pre-Stage-B2 VRAM teardown aliases (guarantees post-free VRAM <= 32 MiB).
    void release_weights() noexcept { release(); }
    void release_gpu() noexcept { release(); }

    bool ready = false;
    int32_t seq_len = 0;
    int32_t num_mod_segments = 0;
    int32_t video_start = 0;
    int32_t video_stop  = 0;
    int32_t non_audio_tokens = 0;
    int32_t last_block_q_row_start = 0; // 128-aligned leading zero-mask audio skip for k == num_blocks-1
    int32_t stream_row_base = 0;        // First logical row backed by d_ctrl_stream (0 if uncropped)
    int32_t stream_alloc_rows = 0;      // Allocated rows in d_ctrl_stream (<= seq_len)
    std::vector<H3ControlNetRowSpan> zero_cond_img_spans;
    std::vector<H3ControlNetRowSpan> active_non_audio_spans; // maximal contiguous spans where non_audio_mask == 1

    static constexpr size_t kModSegRingSlots = 64;

    StaticArena arena;
    __hip_bfloat16* d_ctrl_stream = nullptr;    // [seq_len, hidden]
    uint8_t*        d_non_audio_mask = nullptr; // [seq_len]: 0 on RefAudio/Audio, 1 on Text/CondVideo/Video
    uint8_t*        d_row_kind = nullptr;       // [seq_len]: 0=copy h_in, 1=zero_bias, 2=ctrl_embed
    ModSegment*     d_mod_segments = nullptr;   // [num_mod_segments]
    ModSegment*     h_mod_segments_pinned = nullptr; // [kModSegRingSlots * num_mod_segments]
    hipEvent_t      mod_seg_ring_events[kModSegRingSlots]{};
    bool            mod_seg_ring_in_flight[kModSegRingSlots]{};
    size_t          mod_seg_ring_cursor = 0;
};

struct H3ControlNetGpuStats {
    double adaln_precomp_ms = 0.0;
    double weight_stage_ms  = 0.0;
    double embed_precomp_ms = 0.0;
    size_t adaln_table_bytes     = 0;
    size_t resident_weight_bytes = 0;
    size_t slot_vram_bytes       = 0;
    size_t pinned_host_bytes     = 0;
    size_t embed_vram_bytes      = 0;
    int32_t active_step_count     = 0;
    int32_t unique_active_t_count = 0;
    bool pinned_blocks_mode       = false;
    bool resident_blocks_mode     = false; // true => all 10 INT8 blocks resident in VRAM (~3.89 GiB), 0 DMA
    bool convrot_i8_mode          = true;
    size_t quant_vram_bytes       = 0;     // total INT8 block weight VRAM (10 blocks resident or 2 slots)
};

// --- Wave32 gfx1201 device kernels (implemented in h3_controlnet_gpu.hip) ---

// Gather selected rows from src [M_all, K] into dst [M_sel, K].
void launch_ctrl_gather_rows_bf16(
    const __hip_bfloat16* src_bf16,
    const int32_t* indices_dev,
    __hip_bfloat16* dst_bf16,
    int32_t M_sel,
    int32_t K,
    hipStream_t stream);

// Circular-pad (pt, ph, pw) + patchify nctrhpwq->nthwcrpq with right-zero-padding to out_patch_dim (196).
void launch_patchify_control_latent_f32(
    const float* control_ncthw_f32,
    float* out_patches_f32,
    int32_t C_ctrl,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t H_pad,
    int32_t W_pad,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t out_patch_dim,
    hipStream_t stream);

// Scatter initial ControlNet input rows into c_init [c_len, hidden]:
//   row_kind == 0 -> copy d_h_work[global_row]
//   row_kind == 1 -> copy d_ctrl_zero_bias (cond / ref_img rows)
//   row_kind == 2 -> copy d_ctrl_embed[global_row - video_start] (target video rows)
void launch_ctrl_scatter_init_stream_bf16(
    const __hip_bfloat16* d_h_work,
    const __hip_bfloat16* d_ctrl_embed,
    const __hip_bfloat16* d_ctrl_zero_bias,
    const uint8_t* d_row_kind,
    __hip_bfloat16* out_c_init,
    int32_t c_len,
    int32_t hidden,
    int32_t row_offset,
    int32_t video_start,
    hipStream_t stream,
    const int32_t* d_perm_idx = nullptr,
    int32_t embed_base_vid_row = 0);

// Segmented RMSNorm + AdaLN modulation: out[r] = rmsnorm(x[r], norm_w, eps) * (1 + scale[m]) + shift[m].
void launch_ctrl_rmsnorm_mod_bf16(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* shift_table_bf16,
    const __hip_bfloat16* scale_table_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t K,
    float eps,
    int32_t row_offset,
    hipStream_t stream);

// Audio-masked scaled residual injection: dst[r, c] += strength * skip[r, c] iff non_audio_mask == nullptr || non_audio_mask[r] != 0.
void launch_ctrl_masked_scale_add_bf16(
    __hip_bfloat16* dst_bf16,
    const __hip_bfloat16* skip_bf16,
    const uint8_t* non_audio_mask,
    float strength,
    int32_t S,
    int32_t K,
    hipStream_t stream);

// Fill a 1D BF16 vector with a scalar float value (used for strength-scaled fused residual gate).
void launch_ctrl_fill_bf16(
    __hip_bfloat16* dst_bf16,
    float value,
    int32_t N,
    hipStream_t stream);

// Native RDNA4 (gfx1201) Fun-ControlNet Union 2.0 GPU Engine:
// Online ConvRot(G=256) INT8 preswizzled weights with adaptive 10-block VRAM residency (~3.89 GiB)
// or automatic 2-slot INT8 streaming fallback (~790 MiB VRAM) under VRAM guardrail (<28 GiB peak).
class H3ControlNetGpu {
public:
    H3ControlNetGpu() = default;
    ~H3ControlNetGpu() { release(); }

    H3ControlNetGpu(const H3ControlNetGpu&) = delete;
    H3ControlNetGpu& operator=(const H3ControlNetGpu&) = delete;

    void release() noexcept;
    // Explicit pre-Stage-B2 VRAM teardown aliases (guarantees post-free VRAM <= 32 MiB).
    void release_weights() noexcept { release(); }
    void release_gpu() noexcept { release(); }
    // Release any process-level pinned INT8 ControlNet cache (ensures Swap == 0 B after B2).
    static void release_shared_pinned_cache() noexcept;
    void set_keep_pinned_cache_for_b2(bool enable) noexcept { keep_pinned_cache_for_b2_ = enable; }
    bool keep_pinned_cache_for_b2() const noexcept { return keep_pinned_cache_for_b2_; }
    // Monotonic generation counter incremented whenever embed_arena_ or branch.arena is reallocated.
    // Callers with captured ControlNet HIP graphs should call release_controlnet_graphs() if changed.
    uint64_t arena_generation() const noexcept { return arena_generation_; }

    static H3ControlNetBlockPacketLayout compute_block_packet_layout(
        int32_t hidden,
        int32_t inner,
        int32_t ffn) noexcept;

    static H3ControlNetResidencyPlan plan_safe_residency(
        int32_t seq_len,
        int32_t num_blocks,
        size_t block_packet_bytes,
        size_t current_used_vram_bytes,
        size_t expected_branch_vram_bytes,
        size_t hard_ceiling_bytes = 29696ULL * 1024ULL * 1024ULL) noexcept;

    int32_t resident_block_count() const noexcept { return k_resident_blocks_; }
    bool is_block_resident(int32_t ctrl_idx) const noexcept {
        return ctrl_idx >= 0 && ctrl_idx < k_resident_blocks_;
    }
    hipStream_t dma_stream() const noexcept { return ctrl_dma_stream_; }
    hipEvent_t dma_fork_event() const noexcept { return dma_fork_ev_; }
    hipEvent_t slot_ready_event(int slot) const noexcept {
        return (slot >= 0 && slot < 2) ? slot_ready_ev_[slot] : nullptr;
    }
    hipEvent_t slot_done_event(int slot) const noexcept {
        return (slot >= 0 && slot < 2) ? slot_done_ev_[slot] : nullptr;
    }

    // Stage 1 (call BEFORE H3Model::act_arena_.init()):
    //   1) Validate Union 2.0 safetensors header via validate_h3_fun_controlnet_union20().
    //   2) Short-circuit (enabled_ = false, 0 allocations) if strength == 0.0f or zero active steps.
    //   3) Gather unique active t_idx rows from d_t_emb_all_bf16, stream 10x adaln_proj through
    //      temporary DoublePinnedStagingBuffer + temporary device buffer (~496.3 MiB, freed before return),
    //      and populate ctrl_adaln_table_ (~40.6 MiB).
    //   4) Stage resident weights (control_proj_in F32, before_proj BF16, 10x norm/qk_norm BF16),
    //      allocate 2x 790.14 MiB device BF16 block slots, stage 10 blocks into pinned host RAM
    //      (falling back to DoublePinnedStagingBuffer chunked H2D if host MemAvailable < 12 GiB),
    //      and create non-blocking ctrl_dma_stream_ + per-slot events.
    bool load_and_precompute_adaln(
        const std::string& safetensors_path,
        float strength,
        const H3TimestepSchedule& sched,
        std::span<const uint8_t> active_steps,
        const __hip_bfloat16* d_t_emb_all_bf16,
        int32_t M_all,
        const kernels::BlasLtContext& blas,
        hipStream_t compute_stream,
        std::string* err = nullptr,
        int32_t rot_dim = 96,
        float norm_eps = 1e-6f,
        float qk_norm_eps = 1e-6f,
        bool force_streaming_slots = false,
        size_t expected_branch_vram_bytes = 0);

    // Stage 2a: Precompute shared step-invariant d_ctrl_embed_ [N_vid, hidden] BF16 +
    // d_ctrl_zero_bias_ [hidden] BF16 ONCE per pass from control_latent [1, C_ctrl, T, H, W] F32 (C_ctrl in {24, 49}).
    bool init_control_embed(
        const kernels::BlasLtContext& blas,
        const float* control_latent_host_f32,
        int32_t c_ctrl,
        int32_t t_lat,
        int32_t h_lat,
        int32_t w_lat,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Stage 2b: Allocate per-branch state (d_ctrl_stream, d_non_audio_mask, d_row_kind, d_mod_segments)
    // and preload control_blocks[0] into slot[0].
    bool init_branch(
        H3ControlNetBranchState& branch,
        int32_t seq_len,
        std::span<const H3SegmentDesc> segments,
        int32_t num_mod_segments,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Convenience overload managing internal cond/uncond branch state (optionally precomputing shared embed).
    bool init_branch(
        bool is_uncond,
        int32_t seq_len,
        std::span<const H3SegmentDesc> segments,
        int32_t num_mod_segments,
        const kernels::BlasLtContext* blas_opt,
        const float* control_latent_host_f32_opt,
        int32_t c_ctrl,
        int32_t t_lat,
        int32_t h_lat,
        int32_t w_lat,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Eagerly preload control_blocks[0] into device slot[0] and synchronize ctrl_dma_stream_.
    bool preload_block0(hipStream_t compute_stream, std::string* err = nullptr);

    // Stage 3a: Remap base ModSegments (base t_idx -> active ctrl_t_idx) and async-upload before graph launch.
    bool prepare_step_segments(
        H3ControlNetBranchState& branch,
        const ModSegment* base_mod_segments_host,
        int32_t num_segments,
        hipStream_t compute_stream,
        std::string* err = nullptr) const;

    bool prepare_step_segments(
        bool is_uncond,
        const ModSegment* base_mod_segments_host,
        int32_t num_segments,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Stage 3b: Build branch.d_ctrl_stream = BF16(before_proj(c_init)) + d_h_work BEFORE base.blocks[0] mutates d_h_work.
    bool before_block0(
        H3ControlNetBranchState& branch,
        const __hip_bfloat16* d_h_work,
        const H3BlockWorkspace& shared_block_ws,
        const kernels::BlasLtContext& blas,
        hipStream_t compute_stream,
        std::string* err = nullptr,
        const int32_t* d_perm_idx_opt = nullptr);

    bool before_block0(
        bool is_uncond,
        const __hip_bfloat16* d_h_work,
        const H3BlockWorkspace& shared_block_ws,
        const kernels::BlasLtContext& blas,
        hipStream_t compute_stream,
        std::string* err = nullptr,
        const int32_t* d_perm_idx_opt = nullptr);

    // Stage 3c: Run ControlDiTBlock(ctrl_idx), prefetch (ctrl_idx + 1) % num_blocks into slot ^ 1 (streaming mode),
    // compute skip = after_proj(d_ctrl_stream) on active non-audio spans only, and inject d_h_work += strength * skip.
    bool after_block(
        int32_t ctrl_idx,
        H3ControlNetBranchState& branch,
        __hip_bfloat16* d_h_work,
        const float* d_cos,
        const float* d_sin,
        const H3BlockWorkspace& shared_block_ws,
        const kernels::BlasLtContext& blas,
        bool use_spark,
        float spark_topk,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        hipStream_t compute_stream,
        std::string* err = nullptr,
        const float* d_topk_ratio = nullptr,
        bool reuse_base_spark_mask = false);

    bool after_block(
        int32_t ctrl_idx,
        bool is_uncond,
        __hip_bfloat16* d_h_work,
        const float* d_cos,
        const float* d_sin,
        const H3BlockWorkspace& shared_block_ws,
        const kernels::BlasLtContext& blas,
        bool use_spark,
        float spark_topk,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        hipStream_t compute_stream,
        std::string* err = nullptr,
        const float* d_topk_ratio = nullptr,
        bool reuse_base_spark_mask = false);

    // Stage 3d: Rejoin forked ctrl_dma_stream_ wrap-around prefetch onto compute_stream after base.blocks[49]
    // and BEFORE hipStreamEndCapture (prevents hipErrorStreamCaptureUnjoined).
    bool join_dma_on_compute_stream(
        hipStream_t compute_stream,
        std::string* err = nullptr);

    bool enabled() const noexcept { return enabled_; }
    bool embed_ready() const noexcept { return embed_ready_; }
    bool resident_blocks_mode() const noexcept { return resident_blocks_mode_; }
    bool supports_graph_capture() const noexcept { return enabled_ && (resident_blocks_mode_ || pinned_blocks_mode_); }
    bool is_step_active(int32_t step) const noexcept;
    int32_t control_index_for_base_layer(int32_t base_layer) const noexcept;

    float strength() const noexcept { return strength_; }
    void set_strength(float s) noexcept { strength_ = s; }
    int32_t num_blocks() const noexcept { return num_blocks_; }
    int32_t hidden_size() const noexcept { return hidden_; }
    int32_t num_heads() const noexcept { return num_heads_; }
    int32_t head_dim() const noexcept { return head_dim_; }
    int32_t ffn_size() const noexcept { return ffn_; }
    int32_t rot_dim() const noexcept { return rot_dim_; }
    int32_t video_tokens() const noexcept { return n_vid_tokens_; }

    const H3FunControlNetSchema& schema() const noexcept { return schema_; }
    const H3ControlNetGpuStats& stats() const noexcept { return stats_; }
    const H3AdalnTable& adaln_table() const noexcept { return ctrl_adaln_table_; }
    const H3ControlNetBlockPacketLayout& block_layout() const noexcept { return block_layout_; }
    hipStream_t dma_stream() const noexcept { return ctrl_dma_stream_; }

    H3ControlNetBranchState& branch(bool is_uncond) noexcept {
        return is_uncond ? uncond_branch_ : cond_branch_;
    }
    const H3ControlNetBranchState& branch(bool is_uncond) const noexcept {
        return is_uncond ? uncond_branch_ : cond_branch_;
    }

private:
    struct ResidentBlockNorms {
        const __hip_bfloat16* norm1_w  = nullptr;
        const __hip_bfloat16* norm2_w  = nullptr;
        const __hip_bfloat16* q_norm_w = nullptr;
        const __hip_bfloat16* k_norm_w = nullptr;
    };

    struct StreamedBlockView {
        QuantWeightView qkv{};
        QuantWeightView out{};
        QuantWeightView fc1{};
        QuantWeightView fc2{};
        QuantWeightView after{};
    };

    StreamedBlockView block_view_from_base(const uint8_t* base) const noexcept;
    StreamedBlockView slot_view(int slot) const noexcept;
    StreamedBlockView resident_block_view(int32_t ctrl_idx) const noexcept;
    const uint8_t* pinned_block_ptr(int32_t ctrl_idx) const noexcept;
    bool stage_block_to_slot_fallback(int32_t ctrl_idx, int slot, hipStream_t stream, std::string* err);

    bool forward_block_body_standard(
        int32_t ctrl_idx,
        const StreamedBlockView& bw,
        H3ControlNetBranchState& branch,
        const float* d_cos,
        const float* d_sin,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        const float* d_topk_ratio,
        hipStream_t compute_stream,
        std::string* err,
        bool reuse_base_spark_mask = false) const;

    bool forward_block_body_chunked(
        int32_t ctrl_idx,
        const StreamedBlockView& bw,
        H3ControlNetBranchState& branch,
        const float* d_cos,
        const float* d_sin,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        const float* d_topk_ratio,
        hipStream_t compute_stream,
        std::string* err,
        bool reuse_base_spark_mask = false) const;

    bool forward_block_body_head_outer(
        int32_t ctrl_idx,
        const StreamedBlockView& bw,
        H3ControlNetBranchState& branch,
        const float* d_cos,
        const float* d_sin,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        const float* d_topk_ratio,
        hipStream_t compute_stream,
        std::string* err,
        bool reuse_base_spark_mask = false) const;

    bool enabled_ = false;
    bool embed_ready_ = false;
    bool resident_blocks_mode_ = false;
    int32_t k_resident_blocks_ = 0;
    bool pinned_blocks_mode_ = false;
    bool fc1_interleaved_ = false;
    bool keep_pinned_cache_for_b2_ = false;
    bool borrowed_pinned_blocks_ = false;
    bool block0_preloaded_ = false;
    bool dma_forked_in_step_ = false;
    int  last_prefetched_slot_ = 0;
    std::string loaded_safetensors_path_;

    float strength_ = 0.0f;
    mutable float cached_strength_gate_val_ = 0.0f;
    int32_t num_blocks_ = 0;
    int32_t hidden_ = 0;
    int32_t num_heads_ = 0;
    int32_t head_dim_ = 0;
    int32_t inner_ = 0;
    int32_t ffn_ = 0;
    int32_t control_in_dim_ = 0;
    int32_t adaln_in_dim_ = 0;
    int32_t adaln_out_features_ = 0;
    int32_t n_modalities_ = 3;
    int32_t rot_dim_ = 96;
    float norm_eps_ = 1e-6f;
    float qk_norm_eps_ = 1e-6f;

    int32_t M_all_ = 0;
    int32_t M_ctrl_ = 0;
    int32_t n_vid_tokens_ = 0;

    H3FunControlNetSchema schema_{};
    H3ControlNetGpuStats stats_{};
    H3ControlNetBlockPacketLayout block_layout_{};

    std::vector<uint8_t> active_steps_;
    std::vector<int32_t> active_base_t_indices_;
    std::vector<int32_t> base_to_ctrl_t_idx_;

    // Active-step AdaLN table (~40.6 MiB @ M_ctrl=22)
    StaticArena ctrl_adaln_arena_;
    H3AdalnTable ctrl_adaln_table_{};

    // Resident weights (~31 MiB: control_proj_in F32, before_proj ConvRot INT8, 10x norms, fused strength gate)
    StaticArena resident_arena_;
    const float* d_control_proj_in_w_ = nullptr; // F32 [5376, 196]
    const float* d_control_proj_in_b_ = nullptr; // F32 [5376]
    QuantWeightView before_proj_w_{};            // ConvRot(G=256) INT8 preswizzled [5376, 5376] + bias
    __hip_bfloat16* d_strength_gate_bf16_ = nullptr; // [hidden] filled with strength_ for fused after_proj residual
    const ModSegment* d_unit_seg_ = nullptr;         // single ModSegment{0, INT32_MAX, 0}
    std::vector<ResidentBlockNorms> resident_norms_;

    // Adaptive INT8 block storage: 10-block VRAM residency (~3.59 GiB) OR 2-slot INT8 streamer (~718 MiB)
    StaticArena slot_arena_;
    uint8_t* d_slot_[2] = {nullptr, nullptr};
    std::vector<uint8_t*> d_resident_blocks_;

    // Host backing: 10 contiguous INT8 blocks in hipHostMalloc (streaming) OR mmap + DoublePinnedStagingBuffer fallback
    uint8_t* h_blocks_pinned_ = nullptr;
    size_t h_blocks_pinned_bytes_ = 0;
    SafetensorsMmap fallback_st_;
    DoublePinnedStagingBuffer fallback_stage_;
    StaticArena fallback_quant_arena_;

    // Shared step-invariant compact control patches (~28-79 MiB vs 0.67-1.92 GiB full embed)
    StaticArena embed_arena_;
    float*          d_ctrl_patches_   = nullptr; // [N_vid, control_in_dim_ (196)] F32
    __hip_bfloat16* d_ctrl_embed_     = nullptr; // Legacy nullptr (projected lazily into slab0 tail in before_block0)
    __hip_bfloat16* d_ctrl_zero_bias_ = nullptr; // [5376]

    // Async DMA stream & cross-stream events
    hipStream_t ctrl_dma_stream_ = nullptr;
    hipStream_t last_compute_stream_ = nullptr;
    uint64_t    arena_generation_ = 0;
    hipEvent_t  dma_fork_ev_ = nullptr;
    hipEvent_t  slot_ready_ev_[2] = {nullptr, nullptr};
    hipEvent_t  slot_done_ev_[2]  = {nullptr, nullptr};

    // Managed cond & uncond branches
    H3ControlNetBranchState cond_branch_{};
    H3ControlNetBranchState uncond_branch_{};
};

} // namespace r9700::models::h3

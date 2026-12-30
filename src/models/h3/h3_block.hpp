#pragma once

#include "r9700/arena.hpp"
#include "r9700/kernels.hpp"
#include "r9700/lora_bypass.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace r9700::models::h3 {

// Contiguous host/device packet layout for async dual-buffer AdaLN H2D DMA prefetch
struct H3AdaLNPacketLayout {
    size_t qdata_off = 0;
    size_t qdata_bytes = 0;
    size_t scale_off = 0;
    size_t scale_bytes = 0;
    size_t bias_off = 0;
    size_t bias_bytes = 0;
    size_t total_bytes = 0;
};

// Pre-bound StaticArena activation workspace for zero-alloc, HIP-Graph-capturable forward
struct H3BlockWorkspace {
    int32_t max_s = 0;
    int32_t max_m = 0;
    int32_t mlp_chunk_tokens = 0;
    int32_t attn_chunk_tokens = 0;        // Balanced Q/KV chunk rows when chunked_attn == true
    int32_t fc1_row_stride = 0;           // R1-3a padded FC1 row stride in BF16 elements (e.g. 28800)
    int32_t exact_stride_cap = 0;         // R2-4/R2-6 compact Spark exact_idx stride (0 -> NK)
    bool    chunked_attn = false;
    bool    preserve_spark_mask = false;  // R2-6 keep spark_exact_idx/cnt live across MLP boundary
    bool    use_paired_swiglu = true;     // R1-3b/W0-A paired Gate+Up WMMA SwiGLU (default enabled)
    bool    use_head_outer_1x = false;    // Wave 2-A: 1.00x Norm1 + 1.00x QKV + L3-locked Head-Outer Attn
    int32_t ho_q_chunk_tokens = 0;        // Wave 2-A Q super-chunk rows (e.g. 2 balanced chunks for 243f/362f)
    int32_t ho_q_sub_chunk_tokens = 0;    // v0.6.0 Wave 0 intra-head Q sub-chunk to lock 64 MiB MALL (e.g. 36864 at 362f)
    int32_t ho_kv_micro_chunk = 0;        // Wave 2-A micro-chunk rows for K/V GEMM output staging
    int32_t ho_hm_stride_rows = 0;        // Wave 2-A head-major K/V staging head stride in rows (align64(max_s))

    int8_t*         t_q_i8         = nullptr; // [max_m, adaln_in_dim]
    float*          t_scale_f32    = nullptr; // [max_m]
    __hip_bfloat16* adaln_raw_bf16 = nullptr; // [max_m, adaln_out_features]
    __hip_bfloat16* shift_msa      = nullptr; // [max_m * n_mod, hidden]
    __hip_bfloat16* scale_msa      = nullptr;
    __hip_bfloat16* gate_msa       = nullptr;
    __hip_bfloat16* shift_mlp      = nullptr;
    __hip_bfloat16* scale_mlp      = nullptr;
    __hip_bfloat16* gate_mlp       = nullptr;

    int8_t*         act_q_i8       = nullptr; // [tiled_a_padded_rows(max_s or attn_chunk), max(hidden, inner)]
    int8_t*         mlp_act_q_i8   = nullptr; // [tiled_a_padded_rows(chunk_s), max(hidden, ffn)] (aliases slab0 tail)
    float*          act_scale_f32  = nullptr; // [max_s]
    __hip_bfloat16* lora_tmp_bf16  = nullptr; // dedicated [scale_rows, 128] BF16 buffer for Hadamard LoRA Stage 1->2 (never aliases slab0)
    size_t          lora_tmp_elems = 0;

    __hip_bfloat16* qkv_bf16       = nullptr; // [max_s, 3 * inner] (or chunked stage after kv_ws)
    void*           attn_workspace = nullptr; // attn_workspace_bytes(max_s, H, D, true, exact_stride_cap)
    __hip_bfloat16* fc1_bf16       = nullptr; // [chunk_s, fc1_row_stride]
    __hip_bfloat16* proj_out_bf16  = nullptr; // [max_s, hidden]

    __hip_bfloat16* attn_out_bf16  = nullptr; // [max_s or attn_chunk_tokens, max(inner, hidden)]
    __hip_bfloat16* mlp_out_bf16   = nullptr; // aliases attn_out_bf16

    // Optional chunked-path helpers (non-null only when enabled in layout)
    __hip_bfloat16* stage_k_bf16             = nullptr; // [max_s, inner] rotated K stage for 1.33x QKV
    uint16_t*       chunked_spark_exact_idx  = nullptr; // [H, NQ_total, chunked_spark_stride] mask cache
    int32_t*        chunked_spark_exact_cnt  = nullptr; // [H, NQ_total] mask count cache
    int32_t         chunked_spark_stride     = 0;

    // Wave 2-A 1.00x Norm1+QKV + Head-Outer L3-locked pointers (non-null only when use_head_outer_1x == true)
    size_t          ho_slack_bytes           = 0;       // >= 2 * head_bytes_1b for 5-batch forward compaction
    size_t          ho_slab0_bytes           = 0;
    size_t          ho_slab1_bytes           = 0;
    uint8_t*        ho_slab0_base            = nullptr;
    uint8_t*        ho_slab1_base            = nullptr;
    void*           ho_kv_stats_aux          = nullptr; // External [k_blk_mean, v_blk_sum] outside compaction region
    void*           ho_q_workspace           = nullptr; // Single-head L3-locked Q + Spark routing workspace
    int8_t*         ho_norm1_q_i8            = nullptr; // Cached [tiled_a_padded_rows(max_s), hidden] INT8 Norm1(x)
    float*          ho_norm1_scale_f32       = nullptr; // Cached [max_s] FP32 Norm1(x) scales
};

// Pure compute BF16 6-way AdaLN split (replaces 6x hipMemcpy2DAsync to eliminate SDMA contention)
void launch_split_adaln_6_bf16(
    const __hip_bfloat16* adaln_raw_bf16,
    __hip_bfloat16* shift_msa,
    __hip_bfloat16* scale_msa,
    __hip_bfloat16* gate_msa,
    __hip_bfloat16* shift_mlp,
    __hip_bfloat16* scale_mlp,
    __hip_bfloat16* gate_mlp,
    int32_t mod_rows,
    int32_t hidden,
    hipStream_t stream);

// Pure compute BF16 static-prefix KV pack/unpack between qkv_bf16 [S, 3*inner] and compact [rows, 2*inner]
void launch_pack_kv_prefix_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* dst_kv_bf16,
    int32_t rows,
    int32_t inner,
    hipStream_t stream);

void launch_unpack_kv_prefix_bf16(
    const __hip_bfloat16* src_kv_bf16,
    __hip_bfloat16* qkv_bf16,
    int32_t rows,
    int32_t inner,
    hipStream_t stream);

// Pure-CPU inspection summary for Gate 2 workspace & MALL layout verification.
struct H3BlockWsPlanSummary {
    bool    chunked_attn = false;
    bool    use_head_outer_1x = false;
    bool    ho_cache_norm1_full = false;
    int32_t mlp_chunk_tokens = 0;
    int32_t attn_chunk_tokens = 0;
    int32_t ho_q_chunk_tokens = 0;
    int32_t ho_q_sub_chunk_tokens = 0;
    int32_t ho_kv_micro_chunk = 0;
    size_t  slab0_bytes = 0;
    size_t  slab1_bytes = 0;
    size_t  total_bytes = 0;
};

class H3DiTBlock {
public:
    static constexpr int32_t kLongSeqAttnThreshold = 48000;
    static constexpr int32_t kLongSeqAttnChunkRows = 16384;    // Legacy/ControlNet ABI floor
    static constexpr int32_t kLongSeqBalancedChunkMax = 32768; // R2-1 balanced chunk ceiling

    H3DiTBlock() = default;

    static int32_t resolve_mlp_chunk_tokens(int32_t max_s, int32_t mlp_chunk_tokens) noexcept;
    static int32_t resolve_attn_chunk_tokens(int32_t seq_len) noexcept;
    static int32_t resolve_ho_q_chunk_tokens(int32_t seq_len, bool ctrl_active = false) noexcept;
    static int32_t resolve_ho_q_sub_chunk_tokens(int32_t seq_len, int32_t q_chunk_tokens) noexcept;

    static H3BlockWsPlanSummary plan_workspace_summary(
        const H3Config& cfg,
        int32_t max_s,
        int32_t max_m,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true,
        int32_t n_modalities = 3,
        int32_t exact_stride_cap = 0,
        bool preserve_spark_mask = false,
        bool ctrl_active = false) noexcept;

    static size_t workspace_bytes(
        const H3Config& cfg,
        int32_t max_s,
        int32_t max_m,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true,
        int32_t n_modalities = 3,
        int32_t exact_stride_cap = 0,
        bool preserve_spark_mask = false,
        bool ctrl_active = false);

    size_t workspace_bytes(
        int32_t max_s,
        int32_t max_m,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true,
        int32_t exact_stride_cap = 0,
        bool preserve_spark_mask = false,
        bool ctrl_active = false) const;

    static H3AdaLNPacketLayout compute_adaln_packet_layout(const H3Config& cfg);

    // Pack layer's AdaLN (weight + scale + bias) from mmap into a contiguous host buffer
    // (e.g. hipHostMalloc pinned memory) for single-burst async H2D DMA.
    static bool pack_adaln_host_packet(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        int layer_idx,
        void* dst_host_buf,
        std::string* err = nullptr);

    // Load block weights into weight_arena (using scratch_arena for temporary raw->tiled repack).
    // Allocates dual AdaLN device slots (0 and 1) for async H2D prefetch.
    bool load_weights(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        int layer_idx,
        StaticArena& weight_arena,
        StaticArena& scratch_arena,
        hipStream_t init_stream,
        std::string* err = nullptr) {
        return load_weights(st, cfg, layer_idx, weight_arena, scratch_arena, init_stream, err, true);
    }

    bool load_weights(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        int layer_idx,
        StaticArena& weight_arena,
        StaticArena& scratch_arena,
        hipStream_t init_stream,
        std::string* err,
        bool alloc_adaln_slots,
        PinnedStagingBuffer* h2d_stage = nullptr,
        PipelinedWeightStreamer* streamer = nullptr,
        bool preswizzle = true,
        bool interleave_fc1 = true);

    // Allocate reusable activation workspace for up to (max_s, max_m) inside act_arena.
    bool allocate_workspace(
        StaticArena& act_arena,
        int32_t max_s,
        int32_t max_m,
        H3BlockWorkspace& out_ws,
        std::string* err = nullptr,
        int32_t mlp_chunk_tokens = 0) const {
        return allocate_workspace(act_arena, max_s, max_m, out_ws, err, mlp_chunk_tokens, true);
    }

    bool allocate_workspace(
        StaticArena& act_arena,
        int32_t max_s,
        int32_t max_m,
        H3BlockWorkspace& out_ws,
        std::string* err,
        int32_t mlp_chunk_tokens,
        bool alloc_adaln_ws,
        int32_t exact_stride_cap = 0,
        bool preserve_spark_mask = false,
        bool ctrl_active = false) const;

    bool init_workspace(
        StaticArena& act_arena,
        int32_t max_s,
        int32_t max_m,
        H3BlockWorkspace& out_ws,
        std::string* err = nullptr,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true,
        int32_t exact_stride_cap = 0,
        bool preserve_spark_mask = false,
        bool ctrl_active = false) const {
        return allocate_workspace(
            act_arena, max_s, max_m, out_ws, err, mlp_chunk_tokens,
            alloc_adaln_ws, exact_stride_cap, preserve_spark_mask, ctrl_active);
    }

    // Async H2D prefetch of a packed pinned AdaLN host buffer into device slot (0 or 1).
    bool prefetch_adaln_async(
        const void* pinned_host_packet,
        int slot_idx,
        hipStream_t dma_stream);

    void set_active_adaln_slot(int slot_idx) {
        active_adaln_slot_ = (slot_idx & 1);
    }
    int active_adaln_slot() const { return active_adaln_slot_; }

    const H3Config& config() const { return cfg_; }
    const H3AdaLNPacketLayout& adaln_layout() const { return adaln_layout_; }
    const QuantWeightView& qkv_weight() const { return qkv_w_; }
    const QuantWeightView& out_weight() const { return out_w_; }
    const QuantWeightView& fc1_weight() const { return fc1_w_; }
    const QuantWeightView& fc2_weight() const { return fc2_w_; }
    const __hip_bfloat16* q_norm_w() const noexcept { return q_norm_w_; }
    const __hip_bfloat16* k_norm_w() const noexcept { return k_norm_w_; }
    float qk_norm_weight_max_abs_prod() const noexcept { return qk_norm_max_abs_prod_; }

    void set_lora_bypass(
        const kernels::LoraBypassView& qkv,
        const kernels::LoraBypassView& out,
        const kernels::LoraBypassView& fc1,
        const kernels::LoraBypassView& fc2) noexcept {
        qkv_lora_ = qkv;
        out_lora_ = out;
        fc1_lora_ = fc1;
        fc2_lora_ = fc2;
    }
    void clear_lora_bypass() noexcept {
        qkv_lora_ = kernels::LoraBypassView{};
        out_lora_ = kernels::LoraBypassView{};
        fc1_lora_ = kernels::LoraBypassView{};
        fc2_lora_ = kernels::LoraBypassView{};
    }
    bool has_lora_bypass() const noexcept {
        return qkv_lora_.active() || out_lora_.active() || fc1_lora_.active() || fc2_lora_.active();
    }
    const kernels::LoraBypassView& qkv_lora_bypass() const noexcept { return qkv_lora_; }
    const kernels::LoraBypassView& out_lora_bypass() const noexcept { return out_lora_; }
    const kernels::LoraBypassView& fc1_lora_bypass() const noexcept { return fc1_lora_; }
    const kernels::LoraBypassView& fc2_lora_bypass() const noexcept { return fc2_lora_; }
    bool preswizzled() const noexcept { return qkv_w_.weight_preswizzled; }
    void set_paired_swiglu(bool enable) noexcept { use_paired_swiglu_ = enable; }
    bool paired_swiglu() const noexcept { return use_paired_swiglu_; }
    bool fc1_interleaved() const noexcept { return fc1_interleaved_; }
    // Toggle fc1_w_ (qdata, scale, bias) in-place between [Gate_F, Up_F] and 64-row interleaved [Gate_64, Up_64].
    // Call set_fc1_interleaved(false, stream) before in-place INT8 LoRA fold and true after.
    bool set_fc1_interleaved(bool enable, hipStream_t stream);

    // Stage 1: Unpruned AdaLN projection + 6-way BF16 split into ws modulation tables.
    // Reads active_adaln_slot_ only; once complete, active_adaln_slot_ can be immediately overwritten by async H2D DMA.
    bool forward_adaln(
        const __hip_bfloat16* t_emb_bf16,
        int32_t M,
        const H3BlockWorkspace& ws,
        hipStream_t compute_stream) const;

    // Stage 2a: Norm1 + Mod + ConvRot + QKV GEMM + QK-RoPE on [q_row_start, S).
    bool forward_qkv_rope(
        const __hip_bfloat16* x_in_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        hipStream_t compute_stream,
        int32_t q_row_start = 0) const;

    // Stage 2b: Dense/Spark Attn (Q on [q_row_start, S), KV on [0, S)) + OutProj + Res1 + Chunked MLP on [q_row_start, S).
    bool forward_attn_mlp(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start = 0,
        int32_t spark_sink_kv0 = 0,
        int32_t spark_sink_kv1 = 0,
        const kernels::SparkExecOpts* spark_opts = nullptr) const;

    // Stage 2: Main DiTBlock body (Norm1 -> QKV -> QK-RoPE -> Dense/Spark Attn -> Out -> Res1 -> Norm2 -> FC1 -> SwiGLU -> FC2 -> Res2).
    // Consumes ws modulation tables; independent of adaln_slots_.
    // q_row_end < 0 means full [q_row_start, S). When q_row_start > 0 or q_row_end < S (e.g. L49 dead-row
    // stripping for lock_audio or Image prefix), KV is still computed on full [0, S) while Q/Out/MLP only
    // compute active rows [q_row_start, q_row_end) (0-ULP bit-exact on active rows).
    bool forward_body(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start = 0,
        int32_t spark_sink_kv0 = 0,
        int32_t spark_sink_kv1 = 0,
        const kernels::SparkExecOpts* spark_opts = nullptr,
        int32_t q_row_end = -1) const;

    // Execute full unpruned DiTBlock forward in-place on x_inout_bf16 [S, hidden].
    // Zero allocations and zero host synchronizations (100% HIP-Graph-capturable).
    bool forward(
        __hip_bfloat16* x_inout_bf16,
        const __hip_bfloat16* t_emb_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        int32_t M,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        const kernels::SparkExecOpts* spark_opts = nullptr) const;

private:
    bool forward_body_chunked(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        const kernels::SparkExecOpts* spark_opts,
        int32_t q_row_end = -1) const;

    bool forward_body_chunked_head_outer(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1,
        const kernels::SparkExecOpts* spark_opts,
        int32_t q_row_end = -1) const;

    H3Config cfg_{};
    int layer_idx_ = 0;
    int32_t n_modalities_ = 3;
    bool use_paired_swiglu_ = true;
    bool fc1_interleaved_ = false;
    float qk_norm_max_abs_prod_ = 0.0f;

    const __hip_bfloat16* norm1_w_  = nullptr;
    const __hip_bfloat16* norm2_w_  = nullptr;
    const __hip_bfloat16* q_norm_w_ = nullptr;
    const __hip_bfloat16* k_norm_w_ = nullptr;

    QuantWeightView qkv_w_{};
    QuantWeightView out_w_{};
    QuantWeightView fc1_w_{};
    QuantWeightView fc2_w_{};

    kernels::LoraBypassView qkv_lora_{};
    kernels::LoraBypassView out_lora_{};
    kernels::LoraBypassView fc1_lora_{};
    kernels::LoraBypassView fc2_lora_{};

    H3AdaLNPacketLayout adaln_layout_{};
    uint8_t* adaln_slot_base_[2] = {nullptr, nullptr};
    QuantWeightView adaln_slots_[2]{};
    int active_adaln_slot_ = 0;
};

} // namespace r9700::models::h3

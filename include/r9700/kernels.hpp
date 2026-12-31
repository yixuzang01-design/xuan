#pragma once
#include "r9700/types.hpp"

namespace r9700::kernels {

// Host-precomputed unsigned integer fast division/modulo (exact for all n < 2^31 and all power-of-2 d).
struct FastDivmod {
    uint32_t d = 1;
    uint32_t mul = 0;
    uint32_t shift = 0;

    __host__ __device__ static inline FastDivmod make(uint32_t div) noexcept {
        FastDivmod fd{};
        fd.d = (div == 0u) ? 1u : div;
        if (fd.d == 1u) {
            fd.mul = 0u;
            fd.shift = 0u;
            return fd;
        }
        uint32_t l = 0u;
        uint32_t tmp = fd.d - 1u;
        while (tmp != 0u) {
            ++l;
            tmp >>= 1u;
        }
        if ((fd.d & (fd.d - 1u)) == 0u) {
            fd.mul = 0x80000000u;
            fd.shift = l - 1u;
        } else {
            const uint64_t num = 1ULL << (31u + l);
            fd.mul = static_cast<uint32_t>((num / fd.d) + 1ULL);
            fd.shift = l - 1u;
        }
        return fd;
    }

    __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const noexcept {
        if (d == 1u) {
            q = n;
            r = 0u;
            return;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        q = __umulhi(n, mul) >> shift;
#else
        q = static_cast<uint32_t>((static_cast<uint64_t>(n) * mul) >> 32u) >> shift;
#endif
        r = n - q * d;
    }
};

// --- 1. Regular Hadamard ConvRot + Fused Epilogue/Prologue Quantization ---
// out_q_i8: [M_pad, K] (if tiled_a=true and K % 64 == 0, M_pad is 128-row tile-aligned; otherwise M_pad == S)
// out_scale_f32: [S]
// Requires K % 8 == 0 and group_size in {0, 64, 256} dividing K.
void launch_fused_rmsnorm_mod_convrot_quant_i8(
    const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,   // [n_mod_rows, K]
    const __hip_bfloat16* scale_table,   // [n_mod_rows, K]
    const ModSegment* segments_dev,
    int32_t n_segments,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size,
    float eps, bool tiled_a, hipStream_t stream,
    int32_t row_offset = 0,
    bool preswizzle_a = false);

// fc1_bf16: [S, 2 * K_out], gate = first half, up = second half -> silu(gate) * up -> ConvRot -> INT8
void launch_fused_swiglu_convrot_quant_i8(
    const __hip_bfloat16* fc1_bf16,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K_out, int32_t group_size,
    bool tiled_a, hipStream_t stream,
    int64_t in_row_stride_elems = 0,
    bool preswizzle_a = false);

// General ConvRot + Rowwise INT8 quantization (optional fused SiLU, used by modulation and output projections)
void launch_convrot_quant_i8(
    const __hip_bfloat16* x,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M, int32_t K, int32_t group_size,
    bool apply_silu, bool tiled_a, hipStream_t stream,
    int64_t in_row_stride_elems = 0,
    bool preswizzle_a = false);

// --- 2. Native gfx1201 Wave32 WMMA INT8 GEMM / GEMV ---
// Returns byte capacity required for pre-tiled INT8 weights (matching 128x64 tile geometry).
size_t tiled_weight_i8_bytes(int32_t N, int32_t K);
int32_t tiled_a_padded_rows(int32_t M);

void launch_repack_weight_i8_tiled(
    const int8_t* w_rowmajor,
    int8_t* w_tiled,
    int32_t N, int32_t K, hipStream_t stream,
    bool preswizzle = false);

// Computes out_bf16[M, N] = (a_i8 @ b_i8^T) * a_scale[m] * b_scale[n] + bias[n].
// Automatically dispatches high-bandwidth GEMV for M <= 8 (when layout-compatible)
// or native Wave32 16x16x16 WMMA 128x128x64 tiles.
struct GemmFusedGatedResidualDesc {
    __hip_bfloat16* x_inout = nullptr;        // [M, N] updated in-place: bf16(x + bf16(gemm_out) * gate)
    const __hip_bfloat16* gate_table = nullptr; // [n_mod_rows, N]
    const ModSegment* segments_dev = nullptr;
    int32_t n_segments = 0;
    int32_t row_offset = 0;
};

void launch_gemm_i8_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    const GemmFusedGatedResidualDesc* fused_res = nullptr,
    bool a_preswizzled = false,
    int64_t out_row_stride_elems = 0,
    const int32_t* d_runtime_m = nullptr);

// R1-3b / W0-A: Paired Gate+Up INT8 WMMA 128x64x64 GEMM + fused SwiGLU -> BF16 [M, F]
// Requires w_gate_up.N == 2 * F, F % 128 == 0, w_gate_up.K % 64 == 0.
// When interleaved_gate_up == true, w_gate_up (qdata, scale, bias) uses 64-row interleaved [Gate_64, Up_64] layout
// (each 128-row B-tile holds 64 Gate rows + 64 Up rows at +4096 B offset).
void launch_gemm_i8_paired_swiglu_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w_gate_up,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    bool a_preswizzled = false,
    int64_t out_row_stride_elems = 0,
    bool interleaved_gate_up = false,
    const int32_t* d_runtime_m = nullptr,
    bool nt_store_out = false);

// W0-A: Repack row-major [2*F, K] INT8 [Gate_F, Up_F] directly into 64-row interleaved [Gate_64, Up_64] B-tiled layout.
void launch_repack_weight_i8_paired_interleaved(
    const int8_t* w_rowmajor,
    int8_t* w_tiled_interleaved,
    int32_t N, int32_t K, hipStream_t stream,
    bool preswizzle = false);

// W0-A: Zero-scratch in-place B-tiled [Gate_F, Up_F] <-> [Gate_64, Up_64] permutation (preserves preswizzle;
// also permutes optional scale [N] and bias [N] in-place when non-null).
// Requires N == 2 * F, F % 128 == 0, K % 64 == 0.
void launch_interleave_btiled_gate_up_64_inplace(
    int8_t* w_tiled,
    int32_t N, int32_t K, bool inverse, hipStream_t stream,
    float* scale_opt = nullptr,
    __hip_bfloat16* bias_opt = nullptr);

// W0-A: Zero-scratch in-place row de-interleave [Gate_64, Up_64] -> [Gate_F, Up_F] for BF16 [M, ldc] (LoRA fallback).
void launch_deinterleave_bf16_rows_64_inplace(
    __hip_bfloat16* buf_bf16,
    int32_t M, int32_t F, int64_t row_stride_elems, hipStream_t stream);

// --- 3. Fused QK RMSNorm + Partial Split-Half RoPE & Segmented Gated Residual ---
// qkv_bf16: [S, 3 * H * D] (updates Q and K in-place across the first 2*H*D columns; V is untouched)
// cos_f32 / sin_f32: [S, rot_dim / 2]
void launch_qk_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream);

// Single-tensor (Q or K) in-place per-head RMSNorm + Partial Split-Half RoPE with custom row stride
// (e.g. Q [S_q, H*D] with row_stride_elems = H*D, or K inside KV [c_len, 2*H*D] with row_stride_elems = 2*H*D).
void launch_single_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream);

// R2-3: 1-pass fused QK-RMSNorm + Split-Half RoPE + Q INT8 quant (+ optional q_blk_mean) + K/V partial stats
void launch_qk_rmsnorm_rope_quant_stats(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* attn_workspace,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, bool write_q_blk_mean, hipStream_t stream,
    int32_t q_row_start = 0);

void launch_single_q_rmsnorm_rope_quant(
    const __hip_bfloat16* q_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* q_workspace,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D, int32_t rot_dim,
    float eps, bool write_q_blk_mean, hipStream_t stream);

void launch_single_k_rmsnorm_rope_stats_chunk(
    __hip_bfloat16* k_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* kv_workspace,
    int32_t chunk_rows, int32_t H, int32_t D, int32_t rot_dim,
    float eps, int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream);

// x[a:b] += delta[a:b] * gate_table[mod_row]
void launch_segmented_gated_residual_inplace(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int32_t S, int32_t K, hipStream_t stream,
    int32_t row_offset = 0);

// --- 4. Native gfx1201 Wave32 WMMA Attention (Dense & Spark/Sol) ---
// q / k / v support custom row_stride_elems (e.g. slicing packed QKV [S, 3*H*D] directly without copies).
struct AttnQKVDesc {
    const __hip_bfloat16* q;
    const __hip_bfloat16* k;
    const __hip_bfloat16* v;
    int64_t row_stride_elems; // e.g. 3 * H * D for packed QKV, or H * D for standalone buffers
};

struct SparkExecOpts {
    const float* d_topk_ratio = nullptr; // non-null -> read dynamic ratio on GPU (0 Graph recapture)
    int32_t exact_stride_cap  = 0;       // 0 -> NK; >0 -> compact [H, NQ, exact_stride_cap]
    bool reuse_exact_mask     = false;   // odd layer 2l+1: skip proxy+histogram, reuse exact_idx/cnt
    bool q_already_quantized  = false;   // true when R2-3 fused kernel already populated q_i8/q_scale
    bool kv_stats_ready       = false;   // true when R2-3 fused kernel already populated partial_ksum/vmax
    int32_t boundary_qb       = -1;      // optional query block straddling a modality boundary (forced exact)
    int32_t dense_q_row_start = -1;      // inclusive Q row start forced full-dense via -1 sentinel (-1 = disabled)
    int32_t dense_q_row_end   = -1;      // exclusive Q row end forced full-dense
    void* kv_stats_aux_override = nullptr; // external [k_blk_mean, v_blk_sum] buffer outside kv_workspace
    int32_t ho_head_batch     = 1;         // Wave 2-A Head-Outer Q/Spark batch heads (1..H; WMMA main stays H=1 L3-locked)
    bool smooth_v             = true;      // Track A Smooth-V channel demeaning + exact row-sum compensation
    int32_t ho_q_sub_chunk    = 0;         // Optional intra-head Q sub-chunk (0 = full S_q; e.g. 36864 to lock 64 MiB MALL)
    // v0.6.0 Wave 3: Opt-in 3D spatiotemporal halo, anchor floor, and priority prior (all default OFF -> Track A 0-ULP)
    const int32_t* d_temporal_halo_prev_next = nullptr; // Optional [NQ * 2] (prev_qb, next_qb) per query block (+0 VGPR scalar load)
    int32_t anchor_qb_start   = 0;         // Inclusive query block range enforcing anchor_min_topk
    int32_t anchor_qb_end     = 0;         // Exclusive query block range (0 = disabled)
    float anchor_min_topk     = 0.0f;      // Minimum Top-K ratio for [anchor_qb_start, anchor_qb_end) (e.g. 0.35f)
    const float* d_brick_priority = nullptr; // Optional [NK] normalized [0,1] high-frequency brick priority bias
    float brick_priority_alpha = 0.0f;     // Additive score bias weight (0.0f = disabled)
};

size_t attn_workspace_bytes(int32_t S, int32_t H, int32_t D, bool sparse, int32_t exact_stride_cap = 0);
size_t attn_kv_workspace_bytes(int32_t S_kv, int32_t H, int32_t D, bool sparse);
size_t attn_kv_stats_aux_bytes(int32_t S_kv, int32_t H, int32_t D);
size_t attn_q_chunk_workspace_bytes(int32_t max_q_rows, int32_t S_kv, int32_t H, int32_t D, bool sparse, int32_t exact_stride_cap = 0);
size_t attn_q_chunk_ho_workspace_bytes(int32_t max_q_rows, int32_t S_kv, int32_t D, bool sparse, int32_t exact_stride_cap = 0);

// Computes full-KV attention for query rows [q_row_start, S); rows [0, q_row_start) in out_bf16 are preserved.
void launch_attn_dense_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16, // [S, H * D] contiguous
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    int32_t q_row_start = 0,
    const SparkExecOpts* exec_opts = nullptr);

// Computes Spark sparse + pooled-tail attention for query rows [q_row_start, S) (preserving out_bf16[0..q_row_start));
// supports NK = ceil(S / 64) up to 65535 (S <= 4,194,240) natively on gfx1201 Wave32 WMMA.
void launch_attn_spark_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16, // [S, H * D] contiguous
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0,
    const SparkExecOpts* exec_opts = nullptr);

// Chunked KV + Q-chunked Dense/Spark Attention entrypoints for ultra-long sequences (zero full-QKV bloat)
void launch_attn_kv_stats_chunk(
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    int64_t row_stride_elems,
    void* kv_workspace,
    int32_t chunk_rows, int32_t H, int32_t D,
    int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream);

void launch_attn_kv_reduce_stats(
    void* kv_workspace,
    int32_t S_kv, int32_t H, int32_t D,
    int32_t total_stat_slots,
    hipStream_t stream,
    bool smooth_v = true);

void launch_attn_preprocess_kv_chunk(
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    int64_t row_stride_elems,
    void* kv_workspace,
    int32_t chunk_rows, int32_t S_kv, int32_t H, int32_t D,
    int32_t kv_row_start, bool write_block_stats,
    hipStream_t stream);

void launch_attn_dense_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16, // [S_q, H * D] contiguous
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    const SparkExecOpts* exec_opts = nullptr);

void launch_attn_spark_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16, // [S_q, H * D] contiguous
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, int32_t qb_diag_offset,
    hipStream_t stream,
    const SparkExecOpts* exec_opts = nullptr);

// --- 4b. Wave 2-A: Safe In-Place Compaction, Head-Major KV Staging/Quant & Head-Outer L3 Attention ---
void launch_compact_d2d_b128_batch(
    void* dst_base,
    size_t dst_stride_bytes,
    const void* src_base,
    size_t src_stride_bytes,
    size_t copy_bytes_per_head,
    int32_t h_begin,
    int32_t h_count,
    hipStream_t stream);

void launch_compact_d2d_5batch_forward(
    void* dst_base,
    size_t dst_stride_bytes,
    const void* src_base,
    size_t src_stride_bytes,
    size_t copy_bytes_per_head,
    int32_t H,
    hipStream_t stream);

void launch_k_rmsnorm_rope_to_hm_and_stats_chunk(
    const __hip_bfloat16* k_row_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    __hip_bfloat16* k_hm_bf16,
    int32_t hm_head_stride_rows,
    int32_t row_offset,
    int32_t chunk_rows,
    void* kv_workspace,
    int32_t H, int32_t D, int32_t rot_dim,
    float eps, int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream);

void launch_v_to_hm_and_stats_chunk(
    const __hip_bfloat16* v_row_bf16,
    int64_t row_stride_elems,
    __hip_bfloat16* v_hm_bf16,
    int32_t hm_head_stride_rows,
    int32_t row_offset,
    int32_t chunk_rows,
    void* kv_workspace,
    int32_t H, int32_t D,
    int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream);

void launch_quant_k_hm_to_kv_ws(
    const __hip_bfloat16* k_hm_bf16,
    int32_t hm_head_stride_rows,
    void* kv_workspace,
    void* kv_stats_aux,
    int32_t S_kv, int32_t H, int32_t D,
    bool write_k_blk_mean,
    hipStream_t stream);

void launch_quant_v_hm_to_kv_ws(
    const __hip_bfloat16* v_hm_bf16,
    int32_t hm_head_stride_rows,
    void* kv_workspace,
    void* kv_stats_aux,
    int32_t S_kv, int32_t H, int32_t D,
    bool write_v_blk_sum,
    hipStream_t stream);

// Shared pure-C++ byte-offset layout for Attn KV workspace (sparse=false base).
// Guaranteed identical across attention kernel internals and caller workspaces.
struct AttnKvWsOffsets {
    size_t partial_ksum_off = 0;
    size_t partial_vsum_off = 0;
    size_t partial_vmax_off = 0;
    size_t partial_vmin_off = 0;
    size_t k_mean_off       = 0;
    size_t v_mean_off       = 0;
    size_t v_scale_off      = 0;
    size_t k_i8_off         = 0;
    size_t k_scale_off      = 0;
    size_t v_t_fp8_off      = 0;
    size_t kv_ws_false_end  = 0;
    int32_t nk              = 0;
    int32_t s_pad           = 0;
};

inline AttnKvWsOffsets compute_attn_kv_ws_offsets(int32_t S_kv, int32_t H, int32_t D) noexcept {
    constexpr int32_t kBc = 64;
    constexpr int32_t kStatChunks = 128;
    auto align256_u = [](size_t x) noexcept -> size_t { return (x + 255ull) & ~255ull; };
    AttnKvWsOffsets o{};
    o.nk = (S_kv + kBc - 1) / kBc;
    o.s_pad = o.nk * kBc;
    const size_t h  = static_cast<size_t>(H);
    const size_t d  = static_cast<size_t>(D);
    const size_t nk = static_cast<size_t>(o.nk);
    const size_t sp = static_cast<size_t>(o.s_pad);
    size_t off = 0;
    o.partial_ksum_off = off; off += align256_u(static_cast<size_t>(kStatChunks) * h * d * sizeof(float));
    o.partial_vsum_off = off; off += align256_u(static_cast<size_t>(kStatChunks) * h * d * sizeof(float));
    o.partial_vmax_off = off; off += align256_u(static_cast<size_t>(kStatChunks) * h * d * sizeof(float));
    o.partial_vmin_off = off; off += align256_u(static_cast<size_t>(kStatChunks) * h * d * sizeof(float));
    o.k_mean_off       = off; off += align256_u(h * d * sizeof(float));
    o.v_mean_off       = off; off += align256_u(h * d * sizeof(float));
    o.v_scale_off      = off; off += align256_u(h * d * sizeof(float));
    o.k_i8_off         = off; off += align256_u(h * sp * d * sizeof(int8_t));
    o.k_scale_off      = off; off += align256_u(h * nk * sizeof(float));
    o.v_t_fp8_off      = off; off += align256_u(h * nk * d * static_cast<size_t>(kBc) * sizeof(uint8_t));
    o.kv_ws_false_end  = off;
    return o;
}

// v0.5.0 K3: Zero-HM-staging Head-Outer direct micro-chunk KV quantization.
// Eliminates k_hm_bf16 & v_hm_bf16 (6.81 GiB/layer DRAM) by directly quantizing
// row-major micro-chunk [chunk_rows, H*D] into preswizzled ws.k_i8 / ws.v_t_fp8.
// On is_first_chunk==true: performs 2-pass micro-chunk stats (k_mean / v_mean+v_scale)
// then direct quant; on is_first_chunk==false: 1-pass fused norm+rope/demean -> direct quant.
void launch_k_rmsnorm_rope_direct_quant_chunk(
    __hip_bfloat16* k_row_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t row_offset,
    int32_t chunk_rows,
    int32_t S_kv,
    void* kv_workspace,
    void* kv_stats_aux,
    int32_t H, int32_t D, int32_t rot_dim,
    float eps,
    bool write_k_blk_mean,
    bool is_first_chunk,
    hipStream_t stream);

void launch_v_direct_quant_chunk(
    const __hip_bfloat16* v_row_bf16,
    int64_t row_stride_elems,
    int32_t row_offset,
    int32_t chunk_rows,
    int32_t S_kv,
    void* kv_workspace,
    void* kv_stats_aux,
    int32_t H, int32_t D,
    bool write_v_blk_sum,
    bool is_first_chunk,
    bool smooth_v,
    hipStream_t stream);

void launch_attn_dense_wmma_qchunk_head_outer(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t rot_dim, float qk_norm_eps,
    const void* kv_workspace,
    void* ho_single_head_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    const SparkExecOpts* exec_opts = nullptr);

void launch_attn_spark_wmma_qchunk_head_outer(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t rot_dim, float qk_norm_eps,
    const void* kv_workspace,
    void* ho_single_head_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, int32_t qb_diag_offset,
    hipStream_t stream,
    const SparkExecOpts* exec_opts = nullptr);

} // namespace r9700::kernels

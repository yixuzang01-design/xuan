#pragma once

#include "r9700/kernels.hpp"
#include "r9700/types.hpp"
#include <cstdint>

namespace r9700::kernels {

// Model-agnostic runtime low-rank LoRA bypass view:
// Legacy BF16 path: delta[M, N] = ((input[M, K] @ A[R, K]^T) * scale[R]) @ B[N, R]^T
// Rotated INT8 path (zero activation reread + retired-LDS fused Stage 2):
//   Stage 1: lora_tmp[M, R_pad] = (act_q_i8[M, K] @ a_rot_i8[R_pad, K]^T) * act_scale[M] * a_scale[R_pad]
//   Stage 2: out[M, N] = base_gemm[M, N] + lora_tmp[M, R_pad] @ b_pad_bf16[N, R_pad]^T
// without mutating or requantizing the INT8 base weights.
struct LoraBypassView {
    const __hip_bfloat16* a_bf16 = nullptr;     // [R, K] row-major (legacy BF16 bypass)
    const __hip_bfloat16* b_bf16 = nullptr;     // [N, R] row-major (legacy BF16 bypass)
    const float*          scale_f32 = nullptr;  // [R] optional per-rank FP32 scale ((alpha/rank)*strength)
    int32_t N = 0;
    int32_t K = 0;
    int32_t R = 0;
    // Hadamard-rotated INT8 Stage 1 + retired-LDS fused Stage 2 fields:
    const int8_t*         a_rot_i8 = nullptr;   // [R_pad, K] row-major Regular-Hadamard pre-rotated INT8 A
    const float*          a_scale = nullptr;    // [R_pad] FP32 combined scale = (absmax(A*H)/127) * (alpha/rank)*strength
    const __hip_bfloat16* b_pad_bf16 = nullptr; // [N, R_pad] row-major 16-col-aligned B (aliases b_bf16 when R == R_pad)
    int32_t               R_pad = 0;            // 16-aligned padded rank: ((R + 15) / 16) * 16
    // Optional pre-split [Gate, Up] B views for fused Paired-SwiGLU + Multi-LoRA Stage 2:
    const __hip_bfloat16* b_gate_pad_bf16 = nullptr; // [N/2, R_pad] row-major 16-col aligned
    const __hip_bfloat16* b_up_pad_bf16   = nullptr; // [N/2, R_pad] row-major 16-col aligned

    bool active() const noexcept {
        return ((a_bf16 != nullptr && b_bf16 != nullptr) || rot_i8_active()) &&
               N > 0 && K > 0 && R > 0;
    }

    bool rot_i8_active() const noexcept {
        return a_rot_i8 != nullptr && a_scale != nullptr && b_pad_bf16 != nullptr &&
               N > 0 && K > 0 && R > 0 && R_pad > 0 && ((R_pad & 15) == 0);
    }

    bool paired_rot_i8_active() const noexcept {
        return rot_i8_active() && b_gate_pad_bf16 != nullptr && b_up_pad_bf16 != nullptr &&
               (N & 1) == 0;
    }
};

// Independent descriptor for retired-LDS fused LoRA Stage 2 inside gemm_i8_wmma.
// tmp_bf16 MUST be a dedicated buffer of >= M * R_pad BF16 elements (never alias slab0).
struct GemmFusedLoraDesc {
    const __hip_bfloat16* tmp_bf16 = nullptr; // [M, R_pad] row-major, 16B-aligned
    const __hip_bfloat16* b_bf16   = nullptr; // [N, R_pad] row-major, 16B-aligned
    int32_t               R_pad    = 0;       // multiple of 16

    __host__ __device__ inline bool active() const noexcept {
        return tmp_bf16 != nullptr && b_bf16 != nullptr && R_pad > 0;
    }
};

// Independent descriptor for retired-LDS fused Multi-LoRA Stage 2 inside paired SwiGLU GEMM.
struct PairedSwiGluLoraDesc {
    const __hip_bfloat16* tmp_bf16        = nullptr; // [M, R_pad] row-major, 16B-aligned
    const __hip_bfloat16* b_gate_pad_bf16 = nullptr; // [F, R_pad] row-major, 16B-aligned
    const __hip_bfloat16* b_up_pad_bf16   = nullptr; // [F, R_pad] row-major, 16B-aligned
    int32_t               R_pad           = 0;       // multiple of 16

    __host__ __device__ inline bool active() const noexcept {
        return tmp_bf16 != nullptr && b_gate_pad_bf16 != nullptr &&
               b_up_pad_bf16 != nullptr && R_pad > 0;
    }
};

// Zero-copy row slice of B[N, R] / B_pad[N, R_pad] for chunked Q/K/V projections.
inline LoraBypassView slice_lora_bypass_rows(
    const LoraBypassView& w,
    int32_t row_offset,
    int32_t row_count) noexcept
{
    if (!w.active() || row_offset < 0 || row_count <= 0 || row_offset + row_count > w.N) {
        return LoraBypassView{};
    }
    return LoraBypassView{
        w.a_bf16,
        w.b_bf16 ? (w.b_bf16 + static_cast<int64_t>(row_offset) * static_cast<int64_t>(w.R)) : nullptr,
        w.scale_f32,
        row_count,
        w.K,
        w.R,
        w.a_rot_i8,
        w.a_scale,
        w.b_pad_bf16 ? (w.b_pad_bf16 + static_cast<int64_t>(row_offset) * static_cast<int64_t>(w.R_pad)) : nullptr,
        w.R_pad,
        nullptr,
        nullptr
    };
}

// Plain BF16 input -> y_inout += delta (or gated_res->x_inout += gate * delta when gated_res != nullptr).
// tmp_bf16 must have at least M * w.R BF16 elements.
void launch_lora_bypass_plain_bf16(
    const __hip_bfloat16* x_bf16,
    const LoraBypassView& w,
    __hip_bfloat16* tmp_bf16,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    hipStream_t stream,
    int64_t in_row_stride_elems = 0,
    int64_t out_row_stride_elems = 0,
    const GemmFusedGatedResidualDesc* gated_res = nullptr);

// Fused RMSNorm + Segmented Modulation input -> y_inout += delta.
// inv_rms_f32 must have at least M floats; tmp_bf16 must have at least M * w.R BF16 elements.
void launch_lora_bypass_rmsnorm_mod_bf16(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const LoraBypassView& w,
    float* inv_rms_f32,
    __hip_bfloat16* tmp_bf16,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    float eps,
    hipStream_t stream,
    int32_t row_offset = 0,
    int64_t out_row_stride_elems = 0);

// Fused SwiGLU(gate, up) input from fc1_bf16 [M, 2*K] -> gated_res->x_inout += gate * delta
// (or y_inout_bf16 += delta when gated_res == nullptr).
// tmp_bf16 must have at least M * w.R BF16 elements.
void launch_lora_bypass_swiglu_bf16(
    const __hip_bfloat16* fc1_bf16,
    const LoraBypassView& w,
    __hip_bfloat16* tmp_bf16,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    hipStream_t stream,
    int64_t in_row_stride_elems = 0,
    int64_t out_row_stride_elems = 0,
    const GemmFusedGatedResidualDesc* gated_res = nullptr);

// --- Hadamard-Rotated INT8 Zero-Reread LoRA Bypass (Stage 1 + Fused GEMM Stage 2) ---
// Stage 1: consumes act_q_i8 + act_scale_f32 already produced by the preceding convrot_quant_i8
// kernel and computes lora_tmp_bf16[M, w.R_pad] = (act_q_i8 @ a_rot_i8^T) * act_scale * a_scale.
// Eliminates all unrotated BF16 activation rereads and lora_inv_rms_kernel launches.
// lora_tmp_bf16 must hold at least M * w.R_pad BF16 elements (dedicated pointer; never alias slab0).
void launch_lora_stage1_rot_i8(
    const int8_t* act_q_i8,
    const float* act_scale_f32,
    const LoraBypassView& w,
    __hip_bfloat16* lora_tmp_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    bool a_preswizzled = false);

// Stage 2 (retired-LDS in-place fusion inside gemm_i8_wmma_128x128x64_kernel):
// Computes out = dequant(a_i8 @ b_i8^T) + bias + lora_tmp_bf16 @ lora_b_bf16^T
// (with optional fused gated residual) in a single GEMM pass and single coalesced b128 store.
// When lora_desc == nullptr or !lora_desc->active(), dispatches to the unmodified HAS_LORA=false path.
void launch_gemm_i8_bf16_lora(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    const GemmFusedGatedResidualDesc* fused_res = nullptr,
    bool a_preswizzled = false,
    int64_t out_row_stride_elems = 0,
    const GemmFusedLoraDesc* lora_desc = nullptr,
    const int32_t* d_runtime_m = nullptr);

// Paired Gate+Up INT8 WMMA 128x64x64 GEMM + retired-LDS fused Multi-LoRA Stage 2 + SwiGLU -> BF16 [M, F].
// When lora_desc == nullptr or !lora_desc->active(), dispatches to unmodified launch_gemm_i8_paired_swiglu_bf16.
void launch_gemm_i8_paired_swiglu_bf16_lora(
    const int8_t* a_i8,
    const QuantWeightView& w_gate_up,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    bool a_preswizzled = false,
    int64_t out_row_stride_elems = 0,
    bool interleaved_gate_up = false,
    const int32_t* d_runtime_m = nullptr,
    bool nt_store_out = false,
    const PairedSwiGluLoraDesc* lora_desc = nullptr);

} // namespace r9700::kernels

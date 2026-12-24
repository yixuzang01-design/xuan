#pragma once

#include "r9700/kernels.hpp"
#include "r9700/types.hpp"
#include <cstdint>

namespace r9700::kernels {

// Model-agnostic runtime BF16 low-rank LoRA bypass view:
// Computes delta[M, N] = ((input[M, K] @ A[R, K]^T) * scale[R]) @ B[N, R]^T
// without mutating or requantizing the INT8 base weights.
struct LoraBypassView {
    const __hip_bfloat16* a_bf16 = nullptr; // [R, K] row-major (concatenated across active low-rank LoRAs)
    const __hip_bfloat16* b_bf16 = nullptr; // [N, R] row-major (concatenated along R)
    const float*          scale_f32 = nullptr; // [R] optional per-rank FP32 scale ((alpha/rank)*strength)
    int32_t N = 0;
    int32_t K = 0;
    int32_t R = 0;

    bool active() const noexcept {
        return a_bf16 != nullptr && b_bf16 != nullptr && N > 0 && K > 0 && R > 0;
    }
};

// Zero-copy row slice of B[N, R] for chunked Q/K/V projections.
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
        w.b_bf16 + static_cast<int64_t>(row_offset) * static_cast<int64_t>(w.R),
        w.scale_f32,
        row_count,
        w.K,
        w.R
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

// Fused RMSNorm + Segmented AdaLN Modulation input -> y_inout += delta.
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

} // namespace r9700::kernels

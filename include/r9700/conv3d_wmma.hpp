#pragma once

#include "r9700/types.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>

namespace r9700::kernels {

// Padding behavior for out-of-bounds coordinates in implicit-GEMM 3D convolution.
enum class Conv3dPadMode : uint8_t {
    Zero = 0,
    ReflectSpatialZeroTemporal = 1,
    ReplicateTemporalZeroSpatial = 2,
};

// Model-agnostic 3D implicit-GEMM Wave32 WMMA convolution descriptor (NDHWC layout).
//   input:    [batch, in_t, in_h, in_w, c_in]                 (dtype: F16 or BF16)
//   weight:   [c_out, k_t, k_h, k_w, c_in]                    (dtype: same as input; [N=c_out, K=k_t*k_h*k_w*c_in])
//   bias:     optional [c_out]                                (bias_dtype: F32, BF16, or F16)
//   residual: optional [batch, eff_out_t, out_h, out_w, c_out](dtype: same as input; fused in FP32)
//   output:   [batch, eff_out_t, out_h, out_w, c_out]         (dtype: same as input)
//
// Temporal slicing:
//   When out_t_count > 0, computes only output frames [out_t_start, out_t_start + out_t_count)
//   and stores them densely at [0, out_t_count) in output (matching residual).
//   When out_t_count <= 0, computes the full [0, out_t) range.
//
// Zero im2col workspace bytes required.
struct Conv3dWmmaDesc {
    const void* input = nullptr;
    const void* weight = nullptr;
    const void* bias = nullptr;
    const void* residual = nullptr;
    void* output = nullptr;

    DType dtype = DType::BF16;
    DType bias_dtype = DType::F32;

    int32_t batch = 1;
    int32_t in_t = 1;
    int32_t in_h = 1;
    int32_t in_w = 1;
    int32_t c_in = 1;

    int32_t c_out = 1;
    int32_t k_t = 1;
    int32_t k_h = 1;
    int32_t k_w = 1;

    int32_t stride_t = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;

    int32_t pad_t_before = 0;
    int32_t pad_t_after = 0;
    int32_t pad_h_before = 0;
    int32_t pad_h_after = 0;
    int32_t pad_w_before = 0;
    int32_t pad_w_after = 0;

    int32_t out_t_start = 0;
    int32_t out_t_count = 0;

    Conv3dPadMode pad_mode = Conv3dPadMode::Zero;
    bool apply_silu = false;
    // When true and residual != nullptr, round (acc + bias) to dtype (BF16/FP16) BEFORE
    // adding residual and rounding again, matching PyTorch two-step residual parity.
    bool round_before_residual = false;
};

inline int32_t conv3d_out_dim(
    int32_t in_dim, int32_t pad_before, int32_t pad_after, int32_t k, int32_t stride) noexcept
{
    if (stride <= 0 || k <= 0) return 0;
    const int32_t eff = in_dim + pad_before + pad_after - k;
    return (eff < 0) ? 0 : (eff / stride + 1);
}

// Launch zero-im2col-buffer Wave32 WMMA implicit-GEMM 3D convolution on gfx1201.
// Supports FP16 and BF16 inputs/weights with FP32 accumulation and fused FP32 bias + residual.
bool launch_conv3d_wmma(const Conv3dWmmaDesc& desc, hipStream_t stream);

} // namespace r9700::kernels

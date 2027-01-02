#pragma once

#include "r9700/types.hpp"

#include <cstdint>

namespace r9700::kernels {

// Model-agnostic generic tensor blending & 2D Gaussian feathering primitives.
// All device kernels compile for gfx1201 Wave32 with 0 VGPR/SGPR spill, 0 scratch, 0 ds_bpermute.

// Elementwise masked linear interpolation on BF16 tensors:
//   out[i] = bf16(m * f32(a[i]) + (1.0f - m) * f32(b[i]))
// where mask_f32[i % mask_numel] is clamped to [0, 1] (supports broadcast when mask_numel divides numel).
void launch_tensor_lerp_mask_bf16(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* mask_f32,
    __hip_bfloat16* out,
    int64_t numel,
    int64_t mask_numel,
    hipStream_t stream);

// Elementwise masked linear interpolation on FP32 tensors:
//   out[i] = m * a[i] + (1.0f - m) * b[i]
// where mask_f32[i % mask_numel] is clamped to [0, 1].
void launch_tensor_lerp_mask_fp32(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t numel,
    int64_t mask_numel,
    hipStream_t stream);

// Temporal axis cross-fade on contiguous [C, T_ov, spatial_elems] FP32 tensors:
//   out[c, t, s] = (1.0f - weights_t[t]) * prev[c, t, s] + weights_t[t] * next[c, t, s]
void launch_tensor_temporal_blend_fp32(
    const float* prev,
    const float* next,
    const float* weights_t,
    float* out,
    int32_t channels,
    int32_t t_len,
    int64_t spatial_elems,
    hipStream_t stream);

// Separable 2D Gaussian feathering for single-channel FP32 masks [H, W] in [0, 1].
// Requires scratch_fp32 of at least H * W floats. radius_px == 0 copies src -> dst clamped to [0, 1].
// When preserve_zero_guard == true, pixels with src[y,x] <= 0.0f remain strictly 0.0f after feathering.
void launch_gaussian_feather_2d_fp32(
    const float* src_hw,
    float* scratch_hw,
    float* dst_hw,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float sigma,
    bool preserve_zero_guard,
    hipStream_t stream);

// Pure CPU reference implementations (bit-verified against GPU kernels in unit tests).
void tensor_lerp_mask_fp32_cpu(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t numel,
    int64_t mask_numel);

void tensor_temporal_blend_fp32_cpu(
    const float* prev,
    const float* next,
    const float* weights_t,
    float* out,
    int32_t channels,
    int32_t t_len,
    int64_t spatial_elems);

void gaussian_feather_2d_fp32_cpu(
    const float* src_hw,
    float* dst_hw,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float sigma,
    bool preserve_zero_guard);

// v0.6.0 Wave 3: Device-resident temporal sliding-window slice / weighted accumulate / normalize primitives.
// All buffers reside on device in [C, T, spatial_elems] FP32 layout (0 host ping-pong).
void launch_window_slice_copy_fp32(
    const float* src_global,
    float* dst_win,
    int32_t channels,
    int32_t total_t,
    int32_t t_start,
    int32_t win_t,
    int64_t spatial_elems,
    hipStream_t stream);

void launch_window_weighted_accum_fp32(
    const float* src_win,
    const float* d_win_weights_t,
    float* accum_global,
    int32_t channels,
    int32_t total_t,
    int32_t t_start,
    int32_t win_t,
    int64_t spatial_elems,
    bool zero_first,
    hipStream_t stream);

void launch_window_normalize_fp32(
    float* accum_global,
    const float* d_inv_weight_sum_t,
    int32_t channels,
    int32_t total_t,
    int64_t spatial_elems,
    hipStream_t stream);

} // namespace r9700::kernels

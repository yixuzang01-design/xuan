#include "kernels/tensor_blend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace r9700::kernels {

namespace {

inline float clamp01_host(float x) noexcept {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x >= 1.0f) {
        return 1.0f;
    }
    return x;
}

inline float resolve_sigma(int32_t radius_px, float sigma) noexcept {
    if (sigma > 0.0f && std::isfinite(sigma)) {
        return sigma;
    }
    if (radius_px > 0) {
        return 0.5f * static_cast<float>(radius_px);
    }
    return 1.0f;
}

#if defined(__HIPCC__)

constexpr int32_t kBlock1D = 256;
constexpr int32_t kMaxGrid1D = 65535;
constexpr int32_t kBlock2DX = 32;
constexpr int32_t kBlock2DY = 8;
constexpr int32_t kMaxGrid2D = 65535;

__device__ __forceinline__ float clamp01_dev(float x) noexcept {
    return (x > 0.0f) ? fminf(x, 1.0f) : 0.0f;
}

// Mode 0: direct 1:1 mask indexing (mask_numel >= numel)
// Mode 1: scalar broadcast (mask_numel == 1)
// Mode 2: 32-bit modulo broadcast (numel <= INT32_MAX)
// Mode 3: 64-bit modulo broadcast (general)
template <int Mode>
__global__ __launch_bounds__(kBlock1D, 4)
void tensor_lerp_mask_bf16_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* __restrict__ mask_f32,
    __hip_bfloat16* out,
    int64_t numel,
    int64_t mask_numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    const float scalar_m = (Mode == 1) ? clamp01_dev(mask_f32[0]) : 0.0f;
    const uint32_t mask_u32 = (Mode == 2) ? static_cast<uint32_t>(mask_numel) : 1u;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
         i < numel;
         i += stride) {
        float m = scalar_m;
        if constexpr (Mode == 0) {
            m = clamp01_dev(mask_f32[i]);
        } else if constexpr (Mode == 2) {
            const uint32_t mi = static_cast<uint32_t>(i) % mask_u32;
            m = clamp01_dev(mask_f32[mi]);
        } else if constexpr (Mode == 3) {
            m = clamp01_dev(mask_f32[i % mask_numel]);
        }
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        out[i] = __float2bfloat16(m * av + (1.0f - m) * bv);
    }
}

template <int Mode>
__global__ __launch_bounds__(kBlock1D, 4)
void tensor_lerp_mask_fp32_kernel(
    const float* a,
    const float* b,
    const float* __restrict__ mask_f32,
    float* out,
    int64_t numel,
    int64_t mask_numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    const float scalar_m = (Mode == 1) ? clamp01_dev(mask_f32[0]) : 0.0f;
    const uint32_t mask_u32 = (Mode == 2) ? static_cast<uint32_t>(mask_numel) : 1u;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
         i < numel;
         i += stride) {
        float m = scalar_m;
        if constexpr (Mode == 0) {
            m = clamp01_dev(mask_f32[i]);
        } else if constexpr (Mode == 2) {
            const uint32_t mi = static_cast<uint32_t>(i) % mask_u32;
            m = clamp01_dev(mask_f32[mi]);
        } else if constexpr (Mode == 3) {
            m = clamp01_dev(mask_f32[i % mask_numel]);
        }
        out[i] = m * a[i] + (1.0f - m) * b[i];
    }
}

__global__ __launch_bounds__(kBlock1D, 4)
void tensor_temporal_blend_fp32_kernel(
    const float* prev,
    const float* next,
    const float* __restrict__ weights_t,
    float* out,
    int32_t channels,
    int32_t t_len,
    int64_t spatial_elems)
{
    const int64_t s_start = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                            static_cast<int64_t>(threadIdx.x);
    const int64_t s_stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    const int64_t t_len64 = static_cast<int64_t>(t_len);

    for (int32_t c = static_cast<int32_t>(blockIdx.z); c < channels; c += static_cast<int32_t>(gridDim.z)) {
        const int64_t c_base = static_cast<int64_t>(c) * t_len64;
        for (int32_t t = static_cast<int32_t>(blockIdx.y); t < t_len; t += static_cast<int32_t>(gridDim.y)) {
            const float w = weights_t[t];
            const float inv_w = 1.0f - w;
            const int64_t slice_off = (c_base + static_cast<int64_t>(t)) * spatial_elems;
            for (int64_t s = s_start; s < spatial_elems; s += s_stride) {
                const int64_t idx = slice_off + s;
                out[idx] = inv_w * prev[idx] + w * next[idx];
            }
        }
    }
}

__global__ __launch_bounds__(kBlock1D, 4)
void copy_clamp01_fp32_kernel(
    const float* src,
    float* dst,
    int64_t numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
         i < numel;
         i += stride) {
        dst[i] = clamp01_dev(src[i]);
    }
}

__global__ __launch_bounds__(kBlock2DX * kBlock2DY, 4)
void gaussian_feather_horiz_fp32_kernel(
    const float* __restrict__ src_hw,
    float* __restrict__ scratch_hw,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float inv_2sigma2)
{
    const int32_t x_start = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y_start = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    const int32_t x_stride = static_cast<int32_t>(gridDim.x * blockDim.x);
    const int32_t y_stride = static_cast<int32_t>(gridDim.y * blockDim.y);
    const int32_t max_x = width - 1;

    for (int32_t y = y_start; y < height; y += y_stride) {
        const int64_t row_off = static_cast<int64_t>(y) * static_cast<int64_t>(width);
        for (int32_t x = x_start; x < width; x += x_stride) {
            float sum = clamp01_dev(src_hw[row_off + x]);
            float wsum = 1.0f;
            for (int32_t d = 1; d <= radius_px; ++d) {
                const float df = static_cast<float>(d);
                const float w = expf(-(df * df) * inv_2sigma2);
                const int32_t xl = (x - d > 0) ? (x - d) : 0;
                const int32_t xr = (x + d < max_x) ? (x + d) : max_x;
                const float vl = clamp01_dev(src_hw[row_off + xl]);
                const float vr = clamp01_dev(src_hw[row_off + xr]);
                sum += w * (vl + vr);
                wsum += 2.0f * w;
            }
            scratch_hw[row_off + x] = sum / wsum;
        }
    }
}

__global__ __launch_bounds__(kBlock2DX * kBlock2DY, 4)
void gaussian_feather_vert_fp32_kernel(
    const float* src_hw,
    const float* __restrict__ scratch_hw,
    float* dst_hw,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float inv_2sigma2,
    int32_t preserve_zero_guard)
{
    const int32_t x_start = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y_start = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    const int32_t x_stride = static_cast<int32_t>(gridDim.x * blockDim.x);
    const int32_t y_stride = static_cast<int32_t>(gridDim.y * blockDim.y);
    const int32_t max_y = height - 1;
    const int64_t width64 = static_cast<int64_t>(width);

    for (int32_t y = y_start; y < height; y += y_stride) {
        const int64_t row_off = static_cast<int64_t>(y) * width64;
        for (int32_t x = x_start; x < width; x += x_stride) {
            const int64_t idx = row_off + static_cast<int64_t>(x);
            if (preserve_zero_guard != 0 && !(src_hw[idx] > 0.0f)) {
                dst_hw[idx] = 0.0f;
                continue;
            }
            float sum = scratch_hw[idx];
            float wsum = 1.0f;
            for (int32_t d = 1; d <= radius_px; ++d) {
                const float df = static_cast<float>(d);
                const float w = expf(-(df * df) * inv_2sigma2);
                const int32_t yu = (y - d > 0) ? (y - d) : 0;
                const int32_t yd = (y + d < max_y) ? (y + d) : max_y;
                const float vu = scratch_hw[static_cast<int64_t>(yu) * width64 + x];
                const float vd = scratch_hw[static_cast<int64_t>(yd) * width64 + x];
                sum += w * (vu + vd);
                wsum += 2.0f * w;
            }
            dst_hw[idx] = clamp01_dev(sum / wsum);
        }
    }
}

inline uint32_t calc_grid_1d(int64_t numel) noexcept {
    const int64_t blocks = (numel + kBlock1D - 1) / kBlock1D;
    return static_cast<uint32_t>(std::min<int64_t>(blocks, kMaxGrid1D));
}

#endif // defined(__HIPCC__)

} // namespace

#if defined(__HIPCC__)

void launch_tensor_lerp_mask_bf16(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* mask_f32,
    __hip_bfloat16* out,
    int64_t numel,
    int64_t mask_numel,
    hipStream_t stream)
{
    if (numel <= 0 || mask_numel <= 0 || !a || !b || !mask_f32 || !out) {
        return;
    }
    const uint32_t grid_x = calc_grid_1d(numel);
    if (mask_numel >= numel) {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_bf16_kernel<0>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    } else if (mask_numel == 1) {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_bf16_kernel<1>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    } else if (numel <= INT32_MAX) {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_bf16_kernel<2>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    } else {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_bf16_kernel<3>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    }
}

void launch_tensor_lerp_mask_fp32(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t numel,
    int64_t mask_numel,
    hipStream_t stream)
{
    if (numel <= 0 || mask_numel <= 0 || !a || !b || !mask_f32 || !out) {
        return;
    }
    const uint32_t grid_x = calc_grid_1d(numel);
    if (mask_numel >= numel) {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_fp32_kernel<0>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    } else if (mask_numel == 1) {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_fp32_kernel<1>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    } else if (numel <= INT32_MAX) {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_fp32_kernel<2>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    } else {
        hipLaunchKernelGGL(
            (tensor_lerp_mask_fp32_kernel<3>),
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            a, b, mask_f32, out, numel, mask_numel);
    }
}

void launch_tensor_temporal_blend_fp32(
    const float* prev,
    const float* next,
    const float* weights_t,
    float* out,
    int32_t channels,
    int32_t t_len,
    int64_t spatial_elems,
    hipStream_t stream)
{
    if (channels <= 0 || t_len <= 0 || spatial_elems <= 0 ||
        !prev || !next || !weights_t || !out) {
        return;
    }
    const uint32_t grid_x = calc_grid_1d(spatial_elems);
    const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(t_len, kMaxGrid2D));
    const uint32_t grid_z = static_cast<uint32_t>(std::min<int32_t>(channels, kMaxGrid2D));
    hipLaunchKernelGGL(
        tensor_temporal_blend_fp32_kernel,
        dim3(grid_x, grid_y, grid_z), dim3(kBlock1D), 0, stream,
        prev, next, weights_t, out, channels, t_len, spatial_elems);
}

void launch_gaussian_feather_2d_fp32(
    const float* src_hw,
    float* scratch_hw,
    float* dst_hw,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float sigma,
    bool preserve_zero_guard,
    hipStream_t stream)
{
    if (height <= 0 || width <= 0 || !src_hw || !dst_hw) {
        return;
    }
    const int64_t numel = static_cast<int64_t>(height) * static_cast<int64_t>(width);
    if (radius_px <= 0) {
        const uint32_t grid_x = calc_grid_1d(numel);
        hipLaunchKernelGGL(
            copy_clamp01_fp32_kernel,
            dim3(grid_x), dim3(kBlock1D), 0, stream,
            src_hw, dst_hw, numel);
        return;
    }
    if (!scratch_hw) {
        return;
    }
    const float eff_sigma = resolve_sigma(radius_px, sigma);
    const float inv_2sigma2 = 1.0f / (2.0f * eff_sigma * eff_sigma);
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int32_t>(
        (width + kBlock2DX - 1) / kBlock2DX, kMaxGrid2D));
    const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(
        (height + kBlock2DY - 1) / kBlock2DY, kMaxGrid2D));
    const dim3 grid(grid_x, grid_y, 1);
    const dim3 block(kBlock2DX, kBlock2DY, 1);

    hipLaunchKernelGGL(
        gaussian_feather_horiz_fp32_kernel,
        grid, block, 0, stream,
        src_hw, scratch_hw, height, width, radius_px, inv_2sigma2);
    hipLaunchKernelGGL(
        gaussian_feather_vert_fp32_kernel,
        grid, block, 0, stream,
        src_hw, scratch_hw, dst_hw, height, width, radius_px, inv_2sigma2,
        preserve_zero_guard ? 1 : 0);
}

#endif // defined(__HIPCC__)

void tensor_lerp_mask_fp32_cpu(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t numel,
    int64_t mask_numel)
{
    if (numel <= 0 || mask_numel <= 0 || !a || !b || !mask_f32 || !out) {
        return;
    }
    if (mask_numel >= numel) {
        for (int64_t i = 0; i < numel; ++i) {
            const float m = clamp01_host(mask_f32[i]);
            out[i] = m * a[i] + (1.0f - m) * b[i];
        }
    } else if (mask_numel == 1) {
        const float m = clamp01_host(mask_f32[0]);
        const float inv_m = 1.0f - m;
        for (int64_t i = 0; i < numel; ++i) {
            out[i] = m * a[i] + inv_m * b[i];
        }
    } else {
        for (int64_t i = 0; i < numel; ++i) {
            const float m = clamp01_host(mask_f32[i % mask_numel]);
            out[i] = m * a[i] + (1.0f - m) * b[i];
        }
    }
}

void tensor_temporal_blend_fp32_cpu(
    const float* prev,
    const float* next,
    const float* weights_t,
    float* out,
    int32_t channels,
    int32_t t_len,
    int64_t spatial_elems)
{
    if (channels <= 0 || t_len <= 0 || spatial_elems <= 0 ||
        !prev || !next || !weights_t || !out) {
        return;
    }
    const int64_t t_len64 = static_cast<int64_t>(t_len);
    for (int32_t c = 0; c < channels; ++c) {
        const int64_t c_base = static_cast<int64_t>(c) * t_len64;
        for (int32_t t = 0; t < t_len; ++t) {
            const float w = weights_t[t];
            const float inv_w = 1.0f - w;
            const int64_t slice_off = (c_base + static_cast<int64_t>(t)) * spatial_elems;
            for (int64_t s = 0; s < spatial_elems; ++s) {
                const int64_t idx = slice_off + s;
                out[idx] = inv_w * prev[idx] + w * next[idx];
            }
        }
    }
}

void gaussian_feather_2d_fp32_cpu(
    const float* src_hw,
    float* dst_hw,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float sigma,
    bool preserve_zero_guard)
{
    if (height <= 0 || width <= 0 || !src_hw || !dst_hw) {
        return;
    }
    const int64_t width64 = static_cast<int64_t>(width);
    const int64_t numel = static_cast<int64_t>(height) * width64;
    if (radius_px <= 0) {
        for (int64_t i = 0; i < numel; ++i) {
            dst_hw[i] = clamp01_host(src_hw[i]);
        }
        return;
    }

    const float eff_sigma = resolve_sigma(radius_px, sigma);
    const float inv_2sigma2 = 1.0f / (2.0f * eff_sigma * eff_sigma);
    const int32_t max_x = width - 1;
    const int32_t max_y = height - 1;

    std::vector<float> scratch(static_cast<size_t>(numel), 0.0f);

    // Horizontal pass
    for (int32_t y = 0; y < height; ++y) {
        const int64_t row_off = static_cast<int64_t>(y) * width64;
        for (int32_t x = 0; x < width; ++x) {
            float sum = clamp01_host(src_hw[row_off + x]);
            float wsum = 1.0f;
            for (int32_t d = 1; d <= radius_px; ++d) {
                const float df = static_cast<float>(d);
                const float w = std::exp(-(df * df) * inv_2sigma2);
                const int32_t xl = (x - d > 0) ? (x - d) : 0;
                const int32_t xr = (x + d < max_x) ? (x + d) : max_x;
                const float vl = clamp01_host(src_hw[row_off + xl]);
                const float vr = clamp01_host(src_hw[row_off + xr]);
                sum += w * (vl + vr);
                wsum += 2.0f * w;
            }
            scratch[static_cast<size_t>(row_off + x)] = sum / wsum;
        }
    }

    // Vertical pass
    for (int32_t y = 0; y < height; ++y) {
        const int64_t row_off = static_cast<int64_t>(y) * width64;
        for (int32_t x = 0; x < width; ++x) {
            const int64_t idx = row_off + static_cast<int64_t>(x);
            if (preserve_zero_guard && !(src_hw[idx] > 0.0f)) {
                dst_hw[idx] = 0.0f;
                continue;
            }
            float sum = scratch[static_cast<size_t>(idx)];
            float wsum = 1.0f;
            for (int32_t d = 1; d <= radius_px; ++d) {
                const float df = static_cast<float>(d);
                const float w = std::exp(-(df * df) * inv_2sigma2);
                const int32_t yu = (y - d > 0) ? (y - d) : 0;
                const int32_t yd = (y + d < max_y) ? (y + d) : max_y;
                const float vu = scratch[static_cast<size_t>(static_cast<int64_t>(yu) * width64 + x)];
                const float vd = scratch[static_cast<size_t>(static_cast<int64_t>(yd) * width64 + x)];
                sum += w * (vu + vd);
                wsum += 2.0f * w;
            }
            dst_hw[idx] = clamp01_host(sum / wsum);
        }
    }
}

} // namespace r9700::kernels

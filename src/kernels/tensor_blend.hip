#include "kernels/tensor_blend.hpp"

#include <algorithm>
#include <cmath>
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

inline float effective_gaussian_sigma(int32_t radius_px, float sigma) noexcept {
    if (sigma > 0.0f && std::isfinite(sigma)) {
        return sigma;
    }
    const float auto_sigma = static_cast<float>(radius_px) / 3.0f;
    return (auto_sigma > 1e-3f) ? auto_sigma : 1e-3f;
}

#if defined(__HIPCC__)

__device__ __forceinline__ float clamp01_dev(float x) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x >= 1.0f) {
        return 1.0f;
    }
    return x;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

constexpr int32_t kBlendThreads = 256;
constexpr int32_t kMaxSharedGaussianRadius = 512;

// -----------------------------------------------------------------------------
// Masked linear interpolation kernels (BF16 & FP32)
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_bf16_same_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* mask_f32,
    __hip_bfloat16* out,
    int64_t numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel;
         i += stride) {
        const float m = clamp01_dev(mask_f32[i]);
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        out[i] = __float2bfloat16(m * av + (1.0f - m) * bv);
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_bf16_scalar_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* mask_f32,
    __hip_bfloat16* out,
    int64_t numel)
{
    const float m = clamp01_dev(mask_f32[0]);
    const float inv_m = 1.0f - m;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel;
         i += stride) {
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        out[i] = __float2bfloat16(m * av + inv_m * bv);
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_bf16_divisible_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* mask_f32,
    __hip_bfloat16* out,
    int64_t mask_numel,
    int64_t repeat)
{
    const int64_t x_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t x_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < repeat; r += gridDim.y) {
        const int64_t base = r * mask_numel;
        for (int64_t m_idx = x_start; m_idx < mask_numel; m_idx += x_stride) {
            const float m = clamp01_dev(mask_f32[m_idx]);
            const int64_t idx = base + m_idx;
            const float av = __bfloat162float(a[idx]);
            const float bv = __bfloat162float(b[idx]);
            out[idx] = __float2bfloat16(m * av + (1.0f - m) * bv);
        }
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_bf16_general_u32_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    const float* mask_f32,
    __hip_bfloat16* out,
    uint32_t numel,
    uint32_t mask_numel)
{
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
        const float m = clamp01_dev(mask_f32[i % mask_numel]);
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        out[i] = __float2bfloat16(m * av + (1.0f - m) * bv);
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_fp32_same_kernel(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel;
         i += stride) {
        const float m = clamp01_dev(mask_f32[i]);
        out[i] = m * a[i] + (1.0f - m) * b[i];
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_fp32_scalar_kernel(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t numel)
{
    const float m = clamp01_dev(mask_f32[0]);
    const float inv_m = 1.0f - m;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel;
         i += stride) {
        out[i] = m * a[i] + inv_m * b[i];
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_fp32_divisible_kernel(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    int64_t mask_numel,
    int64_t repeat)
{
    const int64_t x_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t x_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < repeat; r += gridDim.y) {
        const int64_t base = r * mask_numel;
        for (int64_t m_idx = x_start; m_idx < mask_numel; m_idx += x_stride) {
            const float m = clamp01_dev(mask_f32[m_idx]);
            const int64_t idx = base + m_idx;
            out[idx] = m * a[idx] + (1.0f - m) * b[idx];
        }
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_lerp_mask_fp32_general_u32_kernel(
    const float* a,
    const float* b,
    const float* mask_f32,
    float* out,
    uint32_t numel,
    uint32_t mask_numel)
{
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
        const float m = clamp01_dev(mask_f32[i % mask_numel]);
        out[i] = m * a[i] + (1.0f - m) * b[i];
    }
}

// -----------------------------------------------------------------------------
// Temporal axis cross-fade kernel on contiguous [C, T, spatial_elems]
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(kBlendThreads, 4)
void tensor_temporal_blend_fp32_kernel(
    const float* prev,
    const float* next,
    const float* weights_t,
    float* out,
    int32_t channels,
    int32_t t_len,
    int64_t spatial_elems)
{
    const int64_t s_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t s_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t t_len64 = static_cast<int64_t>(t_len);

    for (int32_t c = static_cast<int32_t>(blockIdx.z); c < channels; c += static_cast<int32_t>(gridDim.z)) {
        const int64_t c_base = static_cast<int64_t>(c) * t_len64;
        for (int32_t t = static_cast<int32_t>(blockIdx.y); t < t_len; t += static_cast<int32_t>(gridDim.y)) {
            const float w = weights_t[t];
            const float inv_w = 1.0f - w;
            const int64_t row_base = (c_base + static_cast<int64_t>(t)) * spatial_elems;
            for (int64_t s = s_start; s < spatial_elems; s += s_stride) {
                const int64_t idx = row_base + s;
                out[idx] = inv_w * prev[idx] + w * next[idx];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Device-resident temporal sliding-window primitives on [C, T, spatial_elems]
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(kBlendThreads, 4)
void window_slice_copy_fp32_kernel(
    const float* src_global,
    float* dst_win,
    int32_t channels,
    int32_t total_t,
    int32_t t_start,
    int32_t win_t,
    int64_t spatial_elems)
{
    const int64_t s_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t s_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t total_t64 = static_cast<int64_t>(total_t);
    const int64_t win_t64 = static_cast<int64_t>(win_t);
    const int64_t t_start64 = static_cast<int64_t>(t_start);

    for (int32_t c = static_cast<int32_t>(blockIdx.z); c < channels; c += static_cast<int32_t>(gridDim.z)) {
        const int64_t src_c = static_cast<int64_t>(c) * total_t64 + t_start64;
        const int64_t dst_c = static_cast<int64_t>(c) * win_t64;
        for (int32_t lt = static_cast<int32_t>(blockIdx.y); lt < win_t; lt += static_cast<int32_t>(gridDim.y)) {
            const int64_t src_base = (src_c + static_cast<int64_t>(lt)) * spatial_elems;
            const int64_t dst_base = (dst_c + static_cast<int64_t>(lt)) * spatial_elems;
            for (int64_t s = s_start; s < spatial_elems; s += s_stride) {
                dst_win[dst_base + s] = src_global[src_base + s];
            }
        }
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void window_weighted_accum_fp32_kernel(
    const float* src_win,
    const float* d_win_weights_t,
    float* accum_global,
    int32_t channels,
    int32_t total_t,
    int32_t t_start,
    int32_t win_t,
    int64_t spatial_elems)
{
    const int64_t s_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t s_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t total_t64 = static_cast<int64_t>(total_t);
    const int64_t win_t64 = static_cast<int64_t>(win_t);
    const int64_t t_start64 = static_cast<int64_t>(t_start);

    for (int32_t c = static_cast<int32_t>(blockIdx.z); c < channels; c += static_cast<int32_t>(gridDim.z)) {
        const int64_t src_c = static_cast<int64_t>(c) * win_t64;
        const int64_t dst_c = static_cast<int64_t>(c) * total_t64 + t_start64;
        for (int32_t lt = static_cast<int32_t>(blockIdx.y); lt < win_t; lt += static_cast<int32_t>(gridDim.y)) {
            const float w = d_win_weights_t[lt];
            const int64_t src_base = (src_c + static_cast<int64_t>(lt)) * spatial_elems;
            const int64_t dst_base = (dst_c + static_cast<int64_t>(lt)) * spatial_elems;
            for (int64_t s = s_start; s < spatial_elems; s += s_stride) {
                accum_global[dst_base + s] += w * src_win[src_base + s];
            }
        }
    }
}

__global__ __launch_bounds__(kBlendThreads, 4)
void window_normalize_fp32_kernel(
    float* accum_global,
    const float* d_inv_weight_sum_t,
    int32_t channels,
    int32_t total_t,
    int64_t spatial_elems)
{
    const int64_t s_start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t s_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t total_t64 = static_cast<int64_t>(total_t);

    for (int32_t c = static_cast<int32_t>(blockIdx.z); c < channels; c += static_cast<int32_t>(gridDim.z)) {
        const int64_t c_base = static_cast<int64_t>(c) * total_t64;
        for (int32_t t = static_cast<int32_t>(blockIdx.y); t < total_t; t += static_cast<int32_t>(gridDim.y)) {
            const float inv_w = d_inv_weight_sum_t[t];
            const int64_t row_base = (c_base + static_cast<int64_t>(t)) * spatial_elems;
            for (int64_t s = s_start; s < spatial_elems; s += s_stride) {
                accum_global[row_base + s] *= inv_w;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Separable 2D Gaussian feathering kernels (copy/clamp + H pass + V pass)
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(kBlendThreads, 4)
void gaussian_copy_clamp_kernel(
    const float* src,
    float* dst,
    int64_t numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel;
         i += stride) {
        dst[i] = clamp01_dev(src[i]);
    }
}

__global__ __launch_bounds__(kBlendThreads, 2)
void gaussian_feather_h_fp32_kernel(
    const float* src,
    float* scratch,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float inv_two_sigma2)
{
    __shared__ float s_w[kMaxSharedGaussianRadius + 1];
    __shared__ float s_inv_sum;

    const int32_t tid = static_cast<int32_t>(threadIdx.y * blockDim.x + threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x * blockDim.y);
    const bool use_shared = (radius_px <= kMaxSharedGaussianRadius);

    if (use_shared) {
        for (int32_t d = tid; d <= radius_px; d += nthreads) {
            const float df = static_cast<float>(d);
            s_w[d] = expf(-(df * df) * inv_two_sigma2);
        }
        lds_barrier();
        if (tid == 0) {
            float tail = 0.0f;
            for (int32_t d = 1; d <= radius_px; ++d) {
                tail += s_w[d];
            }
            s_inv_sum = 1.0f / (s_w[0] + 2.0f * tail);
        }
        lds_barrier();
    }

    const int32_t x_start = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y_start = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    const int32_t x_stride = static_cast<int32_t>(gridDim.x * blockDim.x);
    const int32_t y_stride = static_cast<int32_t>(gridDim.y * blockDim.y);
    const int32_t last_x = width - 1;

    for (int32_t y = y_start; y < height; y += y_stride) {
        const int64_t row_off = static_cast<int64_t>(y) * static_cast<int64_t>(width);
        const float* src_row = src + row_off;
        float* dst_row = scratch + row_off;
        for (int32_t x = x_start; x < width; x += x_stride) {
            if (use_shared) {
                float acc = s_w[0] * clamp01_dev(src_row[x]);
                for (int32_t d = 1; d <= radius_px; ++d) {
                    const int32_t xl = (x > d) ? (x - d) : 0;
                    const int32_t xr = (x + d < width) ? (x + d) : last_x;
                    acc += s_w[d] * (clamp01_dev(src_row[xl]) + clamp01_dev(src_row[xr]));
                }
                dst_row[x] = acc * s_inv_sum;
            } else {
                float acc = clamp01_dev(src_row[x]);
                float tail = 0.0f;
                for (int32_t d = 1; d <= radius_px; ++d) {
                    const float df = static_cast<float>(d);
                    const float w = expf(-(df * df) * inv_two_sigma2);
                    const int32_t xl = (x > d) ? (x - d) : 0;
                    const int32_t xr = (x + d < width) ? (x + d) : last_x;
                    acc += w * (clamp01_dev(src_row[xl]) + clamp01_dev(src_row[xr]));
                    tail += w;
                }
                dst_row[x] = acc / (1.0f + 2.0f * tail);
            }
        }
    }
}

__global__ __launch_bounds__(kBlendThreads, 2)
void gaussian_feather_v_fp32_kernel(
    const float* src,
    const float* scratch,
    float* dst,
    int32_t height,
    int32_t width,
    int32_t radius_px,
    float inv_two_sigma2,
    int32_t preserve_zero_guard)
{
    __shared__ float s_w[kMaxSharedGaussianRadius + 1];
    __shared__ float s_inv_sum;

    const int32_t tid = static_cast<int32_t>(threadIdx.y * blockDim.x + threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x * blockDim.y);
    const bool use_shared = (radius_px <= kMaxSharedGaussianRadius);

    if (use_shared) {
        for (int32_t d = tid; d <= radius_px; d += nthreads) {
            const float df = static_cast<float>(d);
            s_w[d] = expf(-(df * df) * inv_two_sigma2);
        }
        lds_barrier();
        if (tid == 0) {
            float tail = 0.0f;
            for (int32_t d = 1; d <= radius_px; ++d) {
                tail += s_w[d];
            }
            s_inv_sum = 1.0f / (s_w[0] + 2.0f * tail);
        }
        lds_barrier();
    }

    const int32_t x_start = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y_start = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    const int32_t x_stride = static_cast<int32_t>(gridDim.x * blockDim.x);
    const int32_t y_stride = static_cast<int32_t>(gridDim.y * blockDim.y);
    const int32_t last_y = height - 1;
    const int64_t w64 = static_cast<int64_t>(width);

    for (int32_t y = y_start; y < height; y += y_stride) {
        const int64_t row_off = static_cast<int64_t>(y) * w64;
        for (int32_t x = x_start; x < width; x += x_stride) {
            const int64_t idx = row_off + static_cast<int64_t>(x);
            if (preserve_zero_guard != 0 && src[idx] <= 0.0f) {
                dst[idx] = 0.0f;
                continue;
            }
            if (use_shared) {
                float acc = s_w[0] * scratch[idx];
                for (int32_t d = 1; d <= radius_px; ++d) {
                    const int32_t yu = (y > d) ? (y - d) : 0;
                    const int32_t yd = (y + d < height) ? (y + d) : last_y;
                    acc += s_w[d] * (scratch[static_cast<int64_t>(yu) * w64 + x] +
                                     scratch[static_cast<int64_t>(yd) * w64 + x]);
                }
                dst[idx] = clamp01_dev(acc * s_inv_sum);
            } else {
                float acc = scratch[idx];
                float tail = 0.0f;
                for (int32_t d = 1; d <= radius_px; ++d) {
                    const float df = static_cast<float>(d);
                    const float w = expf(-(df * df) * inv_two_sigma2);
                    const int32_t yu = (y > d) ? (y - d) : 0;
                    const int32_t yd = (y + d < height) ? (y + d) : last_y;
                    acc += w * (scratch[static_cast<int64_t>(yu) * w64 + x] +
                                scratch[static_cast<int64_t>(yd) * w64 + x]);
                    tail += w;
                }
                dst[idx] = clamp01_dev(acc / (1.0f + 2.0f * tail));
            }
        }
    }
}

inline uint32_t bounded_blocks_1d(int64_t n, int32_t threads) noexcept {
    const int64_t b = (n + threads - 1) / threads;
    constexpr int64_t kMaxBlocks = 65535LL;
    return static_cast<uint32_t>(b < kMaxBlocks ? b : kMaxBlocks);
}

#endif // defined(__HIPCC__)

} // namespace

// =============================================================================
// GPU Launchers
// =============================================================================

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
    if (mask_numel == numel) {
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            tensor_lerp_mask_bf16_same_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out, numel);
        return;
    }
    if (mask_numel == 1) {
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            tensor_lerp_mask_bf16_scalar_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out, numel);
        return;
    }
    if ((numel % mask_numel) == 0) {
        const int64_t repeat = numel / mask_numel;
        const uint32_t bx = bounded_blocks_1d(mask_numel, kBlendThreads);
        const uint32_t by = static_cast<uint32_t>(repeat < 65535LL ? repeat : 65535LL);
        hipLaunchKernelGGL(
            tensor_lerp_mask_bf16_divisible_kernel,
            dim3(bx, by, 1), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out, mask_numel, repeat);
        return;
    }
    if (numel <= 0xFFFFFFFFLL && mask_numel <= 0xFFFFFFFFLL) {
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            tensor_lerp_mask_bf16_general_u32_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out,
            static_cast<uint32_t>(numel), static_cast<uint32_t>(mask_numel));
        return;
    }
    // Chunked fallback for >4B elements with non-dividing mask_numel.
    int64_t offset = 0;
    while (offset < numel) {
        const int64_t chunk = std::min<int64_t>(numel - offset, 0x40000000LL);
        const int64_t full = (chunk / mask_numel) * mask_numel;
        if (full > 0 && (offset % mask_numel) == 0) {
            const int64_t repeat = full / mask_numel;
            const uint32_t bx = bounded_blocks_1d(mask_numel, kBlendThreads);
            const uint32_t by = static_cast<uint32_t>(repeat < 65535LL ? repeat : 65535LL);
            hipLaunchKernelGGL(
                tensor_lerp_mask_bf16_divisible_kernel,
                dim3(bx, by, 1), dim3(kBlendThreads), 0, stream,
                a + offset, b + offset, mask_f32, out + offset, mask_numel, repeat);
            offset += full;
        } else {
            const int64_t m_off = offset % mask_numel;
            const int64_t step = std::min<int64_t>(numel - offset, mask_numel - m_off);
            const uint32_t blocks = bounded_blocks_1d(step, kBlendThreads);
            hipLaunchKernelGGL(
                tensor_lerp_mask_bf16_same_kernel,
                dim3(blocks), dim3(kBlendThreads), 0, stream,
                a + offset, b + offset, mask_f32 + m_off, out + offset, step);
            offset += step;
        }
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
    if (mask_numel == numel) {
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            tensor_lerp_mask_fp32_same_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out, numel);
        return;
    }
    if (mask_numel == 1) {
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            tensor_lerp_mask_fp32_scalar_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out, numel);
        return;
    }
    if ((numel % mask_numel) == 0) {
        const int64_t repeat = numel / mask_numel;
        const uint32_t bx = bounded_blocks_1d(mask_numel, kBlendThreads);
        const uint32_t by = static_cast<uint32_t>(repeat < 65535LL ? repeat : 65535LL);
        hipLaunchKernelGGL(
            tensor_lerp_mask_fp32_divisible_kernel,
            dim3(bx, by, 1), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out, mask_numel, repeat);
        return;
    }
    if (numel <= 0xFFFFFFFFLL && mask_numel <= 0xFFFFFFFFLL) {
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            tensor_lerp_mask_fp32_general_u32_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            a, b, mask_f32, out,
            static_cast<uint32_t>(numel), static_cast<uint32_t>(mask_numel));
        return;
    }
    int64_t offset = 0;
    while (offset < numel) {
        const int64_t chunk = std::min<int64_t>(numel - offset, 0x40000000LL);
        const int64_t full = (chunk / mask_numel) * mask_numel;
        if (full > 0 && (offset % mask_numel) == 0) {
            const int64_t repeat = full / mask_numel;
            const uint32_t bx = bounded_blocks_1d(mask_numel, kBlendThreads);
            const uint32_t by = static_cast<uint32_t>(repeat < 65535LL ? repeat : 65535LL);
            hipLaunchKernelGGL(
                tensor_lerp_mask_fp32_divisible_kernel,
                dim3(bx, by, 1), dim3(kBlendThreads), 0, stream,
                a + offset, b + offset, mask_f32, out + offset, mask_numel, repeat);
            offset += full;
        } else {
            const int64_t m_off = offset % mask_numel;
            const int64_t step = std::min<int64_t>(numel - offset, mask_numel - m_off);
            const uint32_t blocks = bounded_blocks_1d(step, kBlendThreads);
            hipLaunchKernelGGL(
                tensor_lerp_mask_fp32_same_kernel,
                dim3(blocks), dim3(kBlendThreads), 0, stream,
                a + offset, b + offset, mask_f32 + m_off, out + offset, step);
            offset += step;
        }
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
    const uint32_t bx = bounded_blocks_1d(spatial_elems, kBlendThreads);
    const uint32_t by = static_cast<uint32_t>(t_len < 65535 ? t_len : 65535);
    const uint32_t bz = static_cast<uint32_t>(channels < 65535 ? channels : 65535);
    hipLaunchKernelGGL(
        tensor_temporal_blend_fp32_kernel,
        dim3(bx, by, bz), dim3(kBlendThreads), 0, stream,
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
        const uint32_t blocks = bounded_blocks_1d(numel, kBlendThreads);
        hipLaunchKernelGGL(
            gaussian_copy_clamp_kernel,
            dim3(blocks), dim3(kBlendThreads), 0, stream,
            src_hw, dst_hw, numel);
        return;
    }
    if (!scratch_hw) {
        return;
    }
    const float eff_sigma = effective_gaussian_sigma(radius_px, sigma);
    const float inv_two_sigma2 = 1.0f / (2.0f * eff_sigma * eff_sigma);

    constexpr uint32_t kTileX = 32;
    constexpr uint32_t kTileY = 8;
    const uint32_t gx = bounded_blocks_1d(width, static_cast<int32_t>(kTileX));
    const uint32_t gy = bounded_blocks_1d(height, static_cast<int32_t>(kTileY));

    hipLaunchKernelGGL(
        gaussian_feather_h_fp32_kernel,
        dim3(gx, gy, 1), dim3(kTileX, kTileY, 1), 0, stream,
        src_hw, scratch_hw, height, width, radius_px, inv_two_sigma2);

    hipLaunchKernelGGL(
        gaussian_feather_v_fp32_kernel,
        dim3(gx, gy, 1), dim3(kTileX, kTileY, 1), 0, stream,
        src_hw, scratch_hw, dst_hw, height, width, radius_px, inv_two_sigma2,
        preserve_zero_guard ? 1 : 0);
}

void launch_window_slice_copy_fp32(
    const float* src_global,
    float* dst_win,
    int32_t channels,
    int32_t total_t,
    int32_t t_start,
    int32_t win_t,
    int64_t spatial_elems,
    hipStream_t stream)
{
    if (channels <= 0 || total_t <= 0 || win_t <= 0 || spatial_elems <= 0 ||
        t_start < 0 || t_start + win_t > total_t || !src_global || !dst_win) {
        return;
    }
    const uint32_t bx = bounded_blocks_1d(spatial_elems, kBlendThreads);
    const uint32_t by = static_cast<uint32_t>(win_t < 65535 ? win_t : 65535);
    const uint32_t bz = static_cast<uint32_t>(channels < 65535 ? channels : 65535);
    hipLaunchKernelGGL(
        window_slice_copy_fp32_kernel,
        dim3(bx, by, bz), dim3(kBlendThreads), 0, stream,
        src_global, dst_win, channels, total_t, t_start, win_t, spatial_elems);
}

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
    hipStream_t stream)
{
    if (channels <= 0 || total_t <= 0 || win_t <= 0 || spatial_elems <= 0 ||
        t_start < 0 || t_start + win_t > total_t ||
        !src_win || !d_win_weights_t || !accum_global) {
        return;
    }
    if (zero_first) {
        const size_t total_bytes =
            static_cast<size_t>(channels) *
            static_cast<size_t>(total_t) *
            static_cast<size_t>(spatial_elems) *
            sizeof(float);
        (void)hipMemsetAsync(accum_global, 0, total_bytes, stream);
    }
    const uint32_t bx = bounded_blocks_1d(spatial_elems, kBlendThreads);
    const uint32_t by = static_cast<uint32_t>(win_t < 65535 ? win_t : 65535);
    const uint32_t bz = static_cast<uint32_t>(channels < 65535 ? channels : 65535);
    hipLaunchKernelGGL(
        window_weighted_accum_fp32_kernel,
        dim3(bx, by, bz), dim3(kBlendThreads), 0, stream,
        src_win, d_win_weights_t, accum_global,
        channels, total_t, t_start, win_t, spatial_elems);
}

void launch_window_normalize_fp32(
    float* accum_global,
    const float* d_inv_weight_sum_t,
    int32_t channels,
    int32_t total_t,
    int64_t spatial_elems,
    hipStream_t stream)
{
    if (channels <= 0 || total_t <= 0 || spatial_elems <= 0 ||
        !accum_global || !d_inv_weight_sum_t) {
        return;
    }
    const uint32_t bx = bounded_blocks_1d(spatial_elems, kBlendThreads);
    const uint32_t by = static_cast<uint32_t>(total_t < 65535 ? total_t : 65535);
    const uint32_t bz = static_cast<uint32_t>(channels < 65535 ? channels : 65535);
    hipLaunchKernelGGL(
        window_normalize_fp32_kernel,
        dim3(bx, by, bz), dim3(kBlendThreads), 0, stream,
        accum_global, d_inv_weight_sum_t, channels, total_t, spatial_elems);
}

#endif // defined(__HIPCC__)

// =============================================================================
// Pure CPU Reference Implementations
// =============================================================================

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
    if (mask_numel == numel) {
        for (int64_t i = 0; i < numel; ++i) {
            const float m = clamp01_host(mask_f32[i]);
            out[i] = m * a[i] + (1.0f - m) * b[i];
        }
        return;
    }
    if (mask_numel == 1) {
        const float m = clamp01_host(mask_f32[0]);
        const float inv_m = 1.0f - m;
        for (int64_t i = 0; i < numel; ++i) {
            out[i] = m * a[i] + inv_m * b[i];
        }
        return;
    }
    for (int64_t i = 0; i < numel; ++i) {
        const float m = clamp01_host(mask_f32[i % mask_numel]);
        out[i] = m * a[i] + (1.0f - m) * b[i];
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
            const int64_t row_base = (c_base + static_cast<int64_t>(t)) * spatial_elems;
            for (int64_t s = 0; s < spatial_elems; ++s) {
                const int64_t idx = row_base + s;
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
    const int64_t w64 = static_cast<int64_t>(width);
    const int64_t numel = static_cast<int64_t>(height) * w64;
    if (radius_px <= 0) {
        for (int64_t i = 0; i < numel; ++i) {
            dst_hw[i] = clamp01_host(src_hw[i]);
        }
        return;
    }

    const float eff_sigma = effective_gaussian_sigma(radius_px, sigma);
    const float inv_two_sigma2 = 1.0f / (2.0f * eff_sigma * eff_sigma);

    std::vector<float> weights(static_cast<size_t>(radius_px) + 1U, 0.0f);
    weights[0] = 1.0f;
    float tail_sum = 0.0f;
    for (int32_t d = 1; d <= radius_px; ++d) {
        const float df = static_cast<float>(d);
        const float w = std::exp(-(df * df) * inv_two_sigma2);
        weights[static_cast<size_t>(d)] = w;
        tail_sum += w;
    }
    const float inv_sum = 1.0f / (weights[0] + 2.0f * tail_sum);

    std::vector<float> scratch(static_cast<size_t>(numel), 0.0f);
    const int32_t last_x = width - 1;
    const int32_t last_y = height - 1;

    // Horizontal pass
    for (int32_t y = 0; y < height; ++y) {
        const int64_t row_off = static_cast<int64_t>(y) * w64;
        const float* src_row = src_hw + row_off;
        float* dst_row = scratch.data() + row_off;
        for (int32_t x = 0; x < width; ++x) {
            float acc = weights[0] * clamp01_host(src_row[x]);
            for (int32_t d = 1; d <= radius_px; ++d) {
                const int32_t xl = (x > d) ? (x - d) : 0;
                const int32_t xr = (x + d < width) ? (x + d) : last_x;
                acc += weights[static_cast<size_t>(d)] *
                       (clamp01_host(src_row[xl]) + clamp01_host(src_row[xr]));
            }
            dst_row[x] = acc * inv_sum;
        }
    }

    // Vertical pass
    for (int32_t y = 0; y < height; ++y) {
        const int64_t row_off = static_cast<int64_t>(y) * w64;
        for (int32_t x = 0; x < width; ++x) {
            const int64_t idx = row_off + static_cast<int64_t>(x);
            if (preserve_zero_guard && src_hw[idx] <= 0.0f) {
                dst_hw[idx] = 0.0f;
                continue;
            }
            float acc = weights[0] * scratch[static_cast<size_t>(idx)];
            for (int32_t d = 1; d <= radius_px; ++d) {
                const int32_t yu = (y > d) ? (y - d) : 0;
                const int32_t yd = (y + d < height) ? (y + d) : last_y;
                acc += weights[static_cast<size_t>(d)] *
                       (scratch[static_cast<size_t>(static_cast<int64_t>(yu) * w64 + x)] +
                        scratch[static_cast<size_t>(static_cast<int64_t>(yd) * w64 + x)]);
            }
            dst_hw[idx] = clamp01_host(acc * inv_sum);
        }
    }
}

} // namespace r9700::kernels

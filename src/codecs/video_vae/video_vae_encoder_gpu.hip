#include "codecs/video_vae/video_vae_encoder_gpu.hpp"
#include "r9700/kernels.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>

namespace r9700::video_vae::gpu_enc_kernels {

namespace {

using ::r9700::kernels::FastDivmod;

struct alignas(16) Half8 {
    __half v[8];
};
struct alignas(16) BF16_8 {
    __hip_bfloat16 v[8];
};
static_assert(sizeof(Half8) == 16 && sizeof(BF16_8) == 16);

inline bool is_aligned_16b(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

// Pure gfx1201 Wave32 butterfly reduction using DPP + permlane16 + permlanex16 (zero ds_bpermute!).
__device__ __forceinline__ float wave32_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return v;
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float load_elem_f32(const void* ptr, DType dt, int64_t idx) {
    if (dt == DType::F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    }
    if (dt == DType::BF16) {
        return __bfloat162float(static_cast<const __hip_bfloat16*>(ptr)[idx]);
    }
    return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_elem_from_f32(void* ptr, DType dt, int64_t idx, float val) {
    if (dt == DType::F16) {
        static_cast<__half*>(ptr)[idx] = __float2half(val);
    } else if (dt == DType::BF16) {
        static_cast<__hip_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    } else {
        static_cast<float*>(ptr)[idx] = val;
    }
}

// Closed-form exact reflect coordinate matching PyTorch reflection_pad2d.
__device__ __forceinline__ int32_t reflect_coord_dev(int32_t idx, int32_t len) {
    if (len <= 1) return 0;
    const int32_t period = 2 * (len - 1);
    int32_t a = idx < 0 ? -idx : idx;
    if (a >= period) a %= period;
    return (a >= len) ? (period - a) : a;
}

__global__ __launch_bounds__(256)
void k_video_enc_repack_weight_oikdhw_to_ok(
    const void* __restrict__ src_oikdhw,
    DType src_dtype,
    void* __restrict__ dst_ok,
    DType dst_dtype,
    int32_t c_out,
    int32_t c_in,
    int32_t dst_c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w)
{
    const int32_t k_spatial = k_t * k_h * k_w;
    const int64_t k_dim = static_cast<int64_t>(k_spatial) * dst_c_in;
    const int64_t total = static_cast<int64_t>(c_out) * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t co = static_cast<int32_t>(idx / k_dim);
    const int64_t rem = idx % k_dim;
    const int32_t ks = static_cast<int32_t>(rem / dst_c_in);
    const int32_t ci = static_cast<int32_t>(rem % dst_c_in);
    float v = 0.0f;
    if (ci < c_in) {
        const int64_t src_idx = (static_cast<int64_t>(co) * c_in + ci) * k_spatial + ks;
        v = load_elem_f32(src_oikdhw, src_dtype, src_idx);
    }
    store_elem_from_f32(dst_ok, dst_dtype, idx, v);
}

template <bool IsBF16>
__global__ __launch_bounds__(256)
void k_video_enc_ncthw3_to_ndhwc8_vec8(
    const float* __restrict__ in_ncthw,
    uint4* __restrict__ out_vec,
    int64_t thw,
    bool apply_imagenet_norm,
    uint32_t* __restrict__ nonfinite_flag)
{
    const int64_t sp = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (sp >= thw) return;

    float v0 = in_ncthw[sp];
    float v1 = in_ncthw[thw + sp];
    float v2 = in_ncthw[2 * thw + sp];
    if (nonfinite_flag != nullptr && (!isfinite(v0) || !isfinite(v1) || !isfinite(v2))) {
        *nonfinite_flag = 1u;
    }
    if (apply_imagenet_norm) {
        v0 = (fmaf(v0, 0.5f, 0.5f) - 0.485f) * (1.0f / 0.229f);
        v1 = (fmaf(v1, 0.5f, 0.5f) - 0.456f) * (1.0f / 0.224f);
        v2 = (fmaf(v2, 0.5f, 0.5f) - 0.406f) * (1.0f / 0.225f);
    }
    if constexpr (IsBF16) {
        BF16_8 o{};
        o.v[0] = __float2bfloat16(v0);
        o.v[1] = __float2bfloat16(v1);
        o.v[2] = __float2bfloat16(v2);
        const __hip_bfloat16 z = __float2bfloat16(0.0f);
        o.v[3] = z; o.v[4] = z; o.v[5] = z; o.v[6] = z; o.v[7] = z;
        out_vec[sp] = *reinterpret_cast<const uint4*>(&o);
    } else {
        Half8 o{};
        o.v[0] = __float2half(v0);
        o.v[1] = __float2half(v1);
        o.v[2] = __float2half(v2);
        const __half z = __float2half(0.0f);
        o.v[3] = z; o.v[4] = z; o.v[5] = z; o.v[6] = z; o.v[7] = z;
        out_vec[sp] = *reinterpret_cast<const uint4*>(&o);
    }
}

__global__ __launch_bounds__(256)
void k_video_enc_ncthw_to_ndhwc(
    const float* __restrict__ in_ncthw,
    void* __restrict__ out_ndhwc,
    DType out_dtype,
    int32_t in_channels,
    int32_t out_channels,
    int64_t thw,
    FastDivmod fd_ch,
    bool apply_imagenet_norm,
    uint32_t* __restrict__ nonfinite_flag)
{
    const int64_t total = thw * out_channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    uint32_t sp_u = 0u, c_u = 0u;
    int64_t sp = 0;
    int32_t c = 0;
    if (total <= 0x7FFFFFFFLL) {
        fd_ch.divmod(static_cast<uint32_t>(idx), sp_u, c_u);
        sp = static_cast<int64_t>(sp_u);
        c = static_cast<int32_t>(c_u);
    } else {
        c = static_cast<int32_t>(idx % out_channels);
        sp = idx / out_channels;
    }
    float v = 0.0f;
    if (c < in_channels) {
        v = in_ncthw[static_cast<int64_t>(c) * thw + sp];
        if (nonfinite_flag != nullptr && !isfinite(v)) {
            *nonfinite_flag = 1u;
        }
        if (apply_imagenet_norm) {
            const int32_t cm = (in_channels == 3) ? c : (c % 3);
            const float mean_c = (cm == 0) ? 0.485f : ((cm == 1) ? 0.456f : 0.406f);
            const float inv_std_c = (cm == 0) ? (1.0f / 0.229f) : ((cm == 1) ? (1.0f / 0.224f) : (1.0f / 0.225f));
            v = (fmaf(v, 0.5f, 0.5f) - mean_c) * inv_std_c;
        }
    }
    store_elem_from_f32(out_ndhwc, out_dtype, idx, v);
}

template <bool IsBF16>
__global__ __launch_bounds__(256)
void k_video_enc_ndhwc_to_ncthw_f32_vec8(
    const uint4* __restrict__ in_vec,
    float* __restrict__ out_ncthw,
    int32_t c_vec,
    int64_t thw,
    FastDivmod fd_c_vec)
{
    const int64_t total_vec = thw * c_vec;
    const int64_t vidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (vidx >= total_vec) return;

    uint32_t sp_u = 0u, cv_u = 0u;
    fd_c_vec.divmod(static_cast<uint32_t>(vidx), sp_u, cv_u);
    const int64_t sp = static_cast<int64_t>(sp_u);
    const int32_t c0 = static_cast<int32_t>(cv_u) << 3;

    if constexpr (IsBF16) {
        const BF16_8 xv = __builtin_bit_cast(BF16_8, in_vec[vidx]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_ncthw[static_cast<int64_t>(c0 + i) * thw + sp] = __bfloat162float(xv.v[i]);
        }
    } else {
        const Half8 xv = __builtin_bit_cast(Half8, in_vec[vidx]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_ncthw[static_cast<int64_t>(c0 + i) * thw + sp] = __half2float(xv.v[i]);
        }
    }
}

__global__ __launch_bounds__(256)
void k_video_enc_ndhwc_to_ncthw_f32(
    const void* __restrict__ in_ndhwc,
    DType in_dtype,
    float* __restrict__ out_ncthw,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w)
{
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t thw = static_cast<int64_t>(t) * hw;
    const int64_t total = thw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    const int64_t sp = idx / channels;
    out_ncthw[static_cast<int64_t>(c) * thw + sp] = load_elem_f32(in_ndhwc, in_dtype, idx);
}

// Vectorized 128-bit (FP16x8 / BF16x8) per-(frame, group) partial reduction over H * W * (C / G).
template <bool IsBF16>
__global__ __launch_bounds__(256)
void k_video_enc_temporal_gn_partial_ndhwc_vec8(
    const uint4* __restrict__ x_vec,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int32_t t_dim,
    int64_t hw,
    int32_t c_vec,
    int32_t num_groups,
    int32_t cpg_vec,
    int32_t num_chunks,
    FastDivmod fd_num_groups,
    FastDivmod fd_cpg_vec)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];

    const int32_t tg = static_cast<int32_t>(blockIdx.y);
    if (tg >= t_dim * num_groups) return;
    uint32_t ti_u = 0u, g_u = 0u;
    fd_num_groups.divmod(static_cast<uint32_t>(tg), ti_u, g_u);
    const int32_t c_base_vec = static_cast<int32_t>(g_u) * cpg_vec;

    const int64_t group_vecs = hw * cpg_vec;
    const int64_t frame_base_vec = static_cast<int64_t>(ti_u) * hw * c_vec;
    const int64_t stride = static_cast<int64_t>(num_chunks) * 256;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int64_t i = start; i < group_vecs; i += stride) {
        uint32_t sp_u = 0u, cov_u = 0u;
        fd_cpg_vec.divmod(static_cast<uint32_t>(i), sp_u, cov_u);
        const int64_t off = frame_base_vec + static_cast<int64_t>(sp_u) * c_vec + c_base_vec + static_cast<int32_t>(cov_u);
        if constexpr (IsBF16) {
            const BF16_8 xv = __builtin_bit_cast(BF16_8, x_vec[off]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = __bfloat162float(xv.v[k]);
                sum += v;
                sq = fmaf(v, v, sq);
            }
        } else {
            const Half8 xv = __builtin_bit_cast(Half8, x_vec[off]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = __half2float(xv.v[k]);
                sum += v;
                sq = fmaf(v, v, sq);
            }
        }
    }

    sum = wave32_sum(sum);
    sq = wave32_sum(sq);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if ((tid & 31) == 0) {
        lds_sum[tid >> 5] = sum;
        lds_sq[tid >> 5] = sq;
    }
    lds_barrier_gfx12();

    if (tid == 0) {
        float b_sum = 0.0f;
        float b_sq = 0.0f;
        #pragma unroll
        for (int32_t wv = 0; wv < 8; ++wv) {
            b_sum += lds_sum[wv];
            b_sq += lds_sq[wv];
        }
        const int64_t out_idx = static_cast<int64_t>(tg) * num_chunks + blockIdx.x;
        partial_sum[out_idx] = b_sum;
        partial_sq[out_idx] = b_sq;
    }
}

// Per-(frame, group) partial reduction over H * W * (C / G) on NDHWC [T, H, W, C].
__global__ __launch_bounds__(256)
void k_video_enc_temporal_gn_partial_ndhwc(
    const void* __restrict__ x_ndhwc,
    DType x_dtype,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int32_t t_dim,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    int32_t num_chunks)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];

    const int32_t tg = static_cast<int32_t>(blockIdx.y);
    if (tg >= t_dim * num_groups) return;
    const int32_t ti = tg / num_groups;
    const int32_t g = tg % num_groups;
    const int32_t cpg = channels / num_groups;
    const int32_t c_base = g * cpg;

    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t group_elems = hw * cpg;
    const int64_t frame_base = static_cast<int64_t>(ti) * hw * channels;
    const int64_t stride = static_cast<int64_t>(num_chunks) * 256;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int64_t i = start; i < group_elems; i += stride) {
        const int64_t sp = i / cpg;
        const int32_t co = static_cast<int32_t>(i % cpg);
        const float v = load_elem_f32(x_ndhwc, x_dtype, frame_base + sp * channels + c_base + co);
        sum += v;
        sq = fmaf(v, v, sq);
    }

    sum = wave32_sum(sum);
    sq = wave32_sum(sq);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if ((tid & 31) == 0) {
        lds_sum[tid >> 5] = sum;
        lds_sq[tid >> 5] = sq;
    }
    lds_barrier_gfx12();

    if (tid == 0) {
        float b_sum = 0.0f;
        float b_sq = 0.0f;
        #pragma unroll
        for (int32_t wv = 0; wv < 8; ++wv) {
            b_sum += lds_sum[wv];
            b_sq += lds_sq[wv];
        }
        const int64_t out_idx = static_cast<int64_t>(tg) * num_chunks + blockIdx.x;
        partial_sum[out_idx] = b_sum;
        partial_sq[out_idx] = b_sq;
    }
}

__global__ __launch_bounds__(64)
void k_video_enc_temporal_gn_finalize(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq,
    float* __restrict__ out_mean_tg,
    float* __restrict__ out_rstd_tg,
    int32_t total_tg,
    int32_t num_chunks,
    int64_t elems_per_group,
    float eps)
{
    __shared__ float lds_s[2];
    __shared__ float lds_q[2];

    const int32_t tg = static_cast<int32_t>(blockIdx.x);
    if (tg >= total_tg) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* ps = partial_sum + static_cast<int64_t>(tg) * num_chunks;
    const float* pq = partial_sq + static_cast<int64_t>(tg) * num_chunks;

    float s = (tid < num_chunks) ? ps[tid] : 0.0f;
    float q = (tid < num_chunks) ? pq[tid] : 0.0f;
    s = wave32_sum(s);
    q = wave32_sum(q);
    if ((tid & 31) == 0) {
        lds_s[tid >> 5] = s;
        lds_q[tid >> 5] = q;
    }
    lds_barrier_gfx12();

    if (tid == 0) {
        const double total_s = static_cast<double>(lds_s[0]) + static_cast<double>(lds_s[1]);
        const double total_q = static_cast<double>(lds_q[0]) + static_cast<double>(lds_q[1]);
        const double inv_n = 1.0 / static_cast<double>(elems_per_group);
        const double mean = total_s * inv_n;
        const double var_raw = total_q * inv_n - mean * mean;
        const double var = var_raw > 0.0 ? var_raw : 0.0;
        out_mean_tg[tg] = static_cast<float>(mean);
        out_rstd_tg[tg] = rsqrtf(static_cast<float>(var) + eps);
    }
}

// Vectorized 128-bit (FP16x8 / BF16x8) Temporal GroupNorm + SiLU.
template <bool IsBF16>
__global__ __launch_bounds__(256)
void k_video_enc_temporal_gn_silu_ndhwc_vec8(
    const uint4* __restrict__ x_vec,
    const float4* __restrict__ gamma_f4,
    const float4* __restrict__ beta_f4,
    const float* __restrict__ mean_tg,
    const float* __restrict__ rstd_tg,
    uint4* __restrict__ y_vec,
    uint32_t frame_vecs,
    int32_t num_groups,
    FastDivmod fd_c_vec,
    FastDivmod fd_cpg_vec)
{
    const uint32_t ti = blockIdx.y;
    const uint32_t local_v = blockIdx.x * 256u + threadIdx.x;
    if (local_v >= frame_vecs) return;

    uint32_t sp_unused = 0u, cv = 0u;
    fd_c_vec.divmod(local_v, sp_unused, cv);
    uint32_t g = 0u, cg_unused = 0u;
    fd_cpg_vec.divmod(cv, g, cg_unused);

    const int32_t tg = static_cast<int32_t>(ti) * num_groups + static_cast<int32_t>(g);
    const float mean = mean_tg[tg];
    const float rstd = rstd_tg[tg];

    const float4 g0 = gamma_f4[cv * 2u];
    const float4 g1 = gamma_f4[cv * 2u + 1u];
    const float4 b0 = beta_f4[cv * 2u];
    const float4 b1 = beta_f4[cv * 2u + 1u];
    const float ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const float ba[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    const int64_t vec_off = static_cast<int64_t>(ti) * static_cast<int64_t>(frame_vecs) + static_cast<int64_t>(local_v);
    if constexpr (IsBF16) {
        const BF16_8 xv = __builtin_bit_cast(BF16_8, x_vec[vec_off]);
        BF16_8 yv{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float nv = fmaf((__bfloat162float(xv.v[i]) - mean) * rstd, ga[i], ba[i]);
            yv.v[i] = __float2bfloat16(fast_silu(nv));
        }
        y_vec[vec_off] = __builtin_bit_cast(uint4, yv);
    } else {
        const Half8 xv = __builtin_bit_cast(Half8, x_vec[vec_off]);
        Half8 yv{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float nv = fmaf((__half2float(xv.v[i]) - mean) * rstd, ga[i], ba[i]);
            yv.v[i] = __float2half(fast_silu(nv));
        }
        y_vec[vec_off] = __builtin_bit_cast(uint4, yv);
    }
}

__global__ __launch_bounds__(256)
void k_video_enc_temporal_gn_silu_ndhwc(
    const void* __restrict__ x_ndhwc,
    DType x_dtype,
    const float* __restrict__ gamma_f32,
    const float* __restrict__ beta_f32,
    const float* __restrict__ mean_tg,
    const float* __restrict__ rstd_tg,
    void* __restrict__ y_ndhwc,
    DType y_dtype,
    int32_t t_dim,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups)
{
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t total = static_cast<int64_t>(t_dim) * hw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    const int64_t sp_t = idx / channels;
    const int32_t ti = static_cast<int32_t>(sp_t / hw);
    const int32_t cpg = channels / num_groups;
    const int32_t g = c / cpg;
    const int32_t tg = ti * num_groups + g;

    const float x = load_elem_f32(x_ndhwc, x_dtype, idx);
    const float nv = fmaf((x - mean_tg[tg]) * rstd_tg[tg], gamma_f32[c], beta_f32[c]);
    store_elem_from_f32(y_ndhwc, y_dtype, idx, fast_silu(nv));
}

// Vectorized 128-bit (8x FP16/BF16) L3-resident causal 3D im2col with spatial reflection padding.
__global__ __launch_bounds__(64)
void k_video_enc_causal_im2col3d_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ col_vec,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_vec,
    int32_t out_h,
    int32_t out_w,
    int32_t k_spatial,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start)
{
    const uint32_t r = blockIdx.x;
    const uint32_t ks = blockIdx.y;

    const uint32_t kw_u = static_cast<uint32_t>(k_w);
    const uint32_t kh_u = static_cast<uint32_t>(k_h);
    const int32_t kw = static_cast<int32_t>(ks % kw_u);
    const uint32_t ks_th = ks / kw_u;
    const int32_t kh = static_cast<int32_t>(ks_th % kh_u);
    const int32_t kt = static_cast<int32_t>(ks_th / kh_u);

    const uint32_t ow_u = static_cast<uint32_t>(out_w);
    const uint32_t ohw_u = static_cast<uint32_t>(out_h) * ow_u;
    const uint32_t global_row = static_cast<uint32_t>(row_start) + r;
    const int32_t ot = static_cast<int32_t>(global_row / ohw_u);
    const uint32_t rem = global_row % ohw_u;
    const int32_t oh = static_cast<int32_t>(rem / ow_u);
    const int32_t ow = static_cast<int32_t>(rem % ow_u);

    const int32_t it = ot * stride_t - front_pad_t + kt;
    uint4* dst = col_vec + (static_cast<int64_t>(r) * k_spatial + ks) * c_vec;

    if (it >= 0 && it < in_t) {
        const int32_t ih = reflect_coord_dev(oh * stride_h - pad_top + kh, in_h);
        const int32_t iw = reflect_coord_dev(ow * stride_w - pad_left + kw, in_w);
        const uint4* src = in_vec + ((static_cast<int64_t>(it) * in_h + ih) * in_w + iw) * c_vec;
        for (int32_t cv = static_cast<int32_t>(threadIdx.x); cv < c_vec; cv += 64) {
            dst[cv] = src[cv];
        }
    } else {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        for (int32_t cv = static_cast<int32_t>(threadIdx.x); cv < c_vec; cv += 64) {
            dst[cv] = zero;
        }
    }
}

// Scalar fallback for C_in not divisible by 8 (e.g. conv_in with C_in = 3).
__global__ __launch_bounds__(256)
void k_video_enc_causal_im2col3d_scalar(
    const void* __restrict__ in_ndhwc,
    DType io_dtype,
    void* __restrict__ col_mk,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_in,
    int32_t out_h,
    int32_t out_w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start,
    int32_t num_rows)
{
    const int32_t k_spatial = k_t * k_h * k_w;
    const int32_t k_dim = k_spatial * c_in;
    const int64_t total = static_cast<int64_t>(num_rows) * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t r = static_cast<int32_t>(idx / k_dim);
    const int32_t k_col = static_cast<int32_t>(idx % k_dim);
    const int32_t ks = k_col / c_in;
    const int32_t ci = k_col % c_in;

    const int32_t kw = ks % k_w;
    const int32_t ks_th = ks / k_w;
    const int32_t kh = ks_th % k_h;
    const int32_t kt = ks_th / k_h;

    const int32_t ohw = out_h * out_w;
    const int32_t global_row = row_start + r;
    const int32_t ot = global_row / ohw;
    const int32_t rem = global_row % ohw;
    const int32_t oh = rem / out_w;
    const int32_t ow = rem % out_w;

    const int32_t it = ot * stride_t - front_pad_t + kt;
    float val = 0.0f;
    if (it >= 0 && it < in_t) {
        const int32_t ih = reflect_coord_dev(oh * stride_h - pad_top + kh, in_h);
        const int32_t iw = reflect_coord_dev(ow * stride_w - pad_left + kw, in_w);
        const int64_t src_idx = ((static_cast<int64_t>(it) * in_h + ih) * in_w + iw) * c_in + ci;
        val = load_elem_f32(in_ndhwc, io_dtype, src_idx);
    }
    store_elem_from_f32(col_mk, io_dtype, idx, val);
}

// Vectorized FP32 bias + residual epilogue (retained for API compatibility).
template <bool IsBF16, bool HasBias, bool HasResidual>
__global__ __launch_bounds__(256)
void k_video_enc_f32_bias_residual_to_ndhwc_vec8(
    const float4* __restrict__ acc_f4,
    const float4* __restrict__ bias_f4,
    const uint4* __restrict__ res_vec,
    uint4* __restrict__ out_vec,
    uint32_t total_vec,
    FastDivmod fd_c_vec)
{
    const uint32_t vidx = blockIdx.x * 256u + threadIdx.x;
    if (vidx >= total_vec) return;
    uint32_t row_unused = 0u, cv = 0u;
    fd_c_vec.divmod(vidx, row_unused, cv);

    const float4 a0 = acc_f4[static_cast<int64_t>(vidx) * 2];
    const float4 a1 = acc_f4[static_cast<int64_t>(vidx) * 2 + 1];
    float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    if constexpr (HasBias) {
        const float4 b0 = bias_f4[cv * 2u];
        const float4 b1 = bias_f4[cv * 2u + 1u];
        v[0] += b0.x; v[1] += b0.y; v[2] += b0.z; v[3] += b0.w;
        v[4] += b1.x; v[5] += b1.y; v[6] += b1.z; v[7] += b1.w;
    }
    if constexpr (IsBF16) {
        if constexpr (HasResidual) {
            const BF16_8 rv = __builtin_bit_cast(BF16_8, res_vec[vidx]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] += __bfloat162float(rv.v[i]);
        }
        BF16_8 ov{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) ov.v[i] = __float2bfloat16(v[i]);
        out_vec[vidx] = __builtin_bit_cast(uint4, ov);
    } else {
        if constexpr (HasResidual) {
            const Half8 rv = __builtin_bit_cast(Half8, res_vec[vidx]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] += __half2float(rv.v[i]);
        }
        Half8 ov{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) ov.v[i] = __float2half(v[i]);
        out_vec[vidx] = __builtin_bit_cast(uint4, ov);
    }
}

__global__ __launch_bounds__(256)
void k_video_enc_f32_bias_residual_to_ndhwc(
    const float* __restrict__ acc_mn_f32,
    const float* __restrict__ bias_f32,
    const void* __restrict__ residual_ndhwc_row,
    DType out_dtype,
    void* __restrict__ out_ndhwc_row,
    int32_t num_rows,
    int32_t c_out)
{
    const int64_t total = static_cast<int64_t>(num_rows) * c_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t co = static_cast<int32_t>(idx % c_out);
    float v = acc_mn_f32[idx];
    if (bias_f32 != nullptr) {
        v += bias_f32[co];
    }
    if (residual_ndhwc_row != nullptr) {
        v += load_elem_f32(residual_ndhwc_row, out_dtype, idx);
    }
    store_elem_from_f32(out_ndhwc_row, out_dtype, idx, v);
}

// Save raw bottom/right overlap strips of a tile on GPU for subsequent linear feathering.
__global__ __launch_bounds__(256)
void k_video_enc_save_tile_strips_f32(
    const float* __restrict__ raw_tile_ncthw,
    float* __restrict__ out_top_strip_ncthw,
    float* __restrict__ out_left_strip_ncthw,
    int32_t ct_planes,
    int32_t th,
    int32_t tw,
    int32_t save_bot_h,
    int32_t save_right_w)
{
    const int32_t ct = static_cast<int32_t>(blockIdx.y);
    if (ct >= ct_planes) return;
    const float* src = raw_tile_ncthw + static_cast<int64_t>(ct) * th * tw;
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);

    if (out_top_strip_ncthw != nullptr && save_bot_h > 0) {
        const int32_t bot_total = save_bot_h * tw;
        if (tid < bot_total) {
            const int32_t r = tid / tw;
            const int32_t col = tid % tw;
            float* dst = out_top_strip_ncthw + static_cast<int64_t>(ct) * bot_total;
            dst[tid] = src[(th - save_bot_h + r) * tw + col];
        }
    }
    if (out_left_strip_ncthw != nullptr && save_right_w > 0) {
        const int32_t right_total = th * save_right_w;
        if (tid < right_total) {
            const int32_t r = tid / save_right_w;
            const int32_t col = tid % save_right_w;
            float* dst = out_left_strip_ncthw + static_cast<int64_t>(ct) * right_total;
            dst[tid] = src[r * tw + (tw - save_right_w + col)];
        }
    }
}

// GPU linear feathering + placement into latent canvas + optional latent normalization + isfinite check.
// Bit-exact with CPU feathering order: top blend against raw top neighbor, then left blend against raw left neighbor.
__global__ __launch_bounds__(256)
void k_video_enc_feather_place_tile_f32(
    const float* __restrict__ raw_tile_ncthw,
    const float* __restrict__ top_strip_ncthw,
    const float* __restrict__ left_strip_ncthw,
    float* __restrict__ out_canvas_ncthw,
    const float* __restrict__ latents_mean_f32,
    const float* __restrict__ latents_inv_std_f32,
    uint32_t* __restrict__ nonfinite_flag,
    int32_t ct_planes,
    FastDivmod fd_mt,
    int32_t th,
    int32_t tw,
    int32_t top_saved_h,
    int32_t left_saved_w,
    int32_t ext_top,
    int32_t ext_left,
    int32_t copy_h,
    int32_t copy_w,
    int32_t lh,
    int32_t lw,
    int32_t ty0,
    int32_t tx0)
{
    const int32_t ct = static_cast<int32_t>(blockIdx.y);
    if (ct >= ct_planes) return;
    const int32_t pid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (pid >= copy_h * copy_w) return;

    const int32_t r = pid / copy_w;
    const int32_t col = pid % copy_w;

    float v = raw_tile_ncthw[static_cast<int64_t>(ct) * th * tw + r * tw + col];
    if (top_strip_ncthw != nullptr && ext_top > 0 && r < ext_top) {
        const float wb = static_cast<float>(r) / static_cast<float>(ext_top);
        const float wa = 1.0f - wb;
        const float prev_v = top_strip_ncthw[static_cast<int64_t>(ct) * top_saved_h * tw + (top_saved_h - ext_top + r) * tw + col];
        v = prev_v * wa + v * wb;
    }
    if (left_strip_ncthw != nullptr && ext_left > 0 && col < ext_left) {
        const float wb = static_cast<float>(col) / static_cast<float>(ext_left);
        const float wa = 1.0f - wb;
        const float prev_v = left_strip_ncthw[static_cast<int64_t>(ct) * th * left_saved_w + r * left_saved_w + (left_saved_w - ext_left + col)];
        v = prev_v * wa + v * wb;
    }
    if (latents_mean_f32 != nullptr && latents_inv_std_f32 != nullptr) {
        uint32_t c_u = 0u, t_unused = 0u;
        fd_mt.divmod(static_cast<uint32_t>(ct), c_u, t_unused);
        v = (v - latents_mean_f32[c_u]) * latents_inv_std_f32[c_u];
    }
    if (nonfinite_flag != nullptr && !isfinite(v)) {
        *nonfinite_flag = 1u;
    }
    out_canvas_ncthw[static_cast<int64_t>(ct) * lh * lw + static_cast<int64_t>(ty0 + r) * lw + (tx0 + col)] = v;
}

__global__ __launch_bounds__(256)
void k_video_enc_latent_norm_isfinite_f32(
    const float* __restrict__ moments_ncthw,
    const float* __restrict__ latents_mean_f32,
    const float* __restrict__ latents_inv_std_f32,
    float* __restrict__ out_latent_ncthw,
    uint32_t* __restrict__ nonfinite_flag,
    int32_t z_channels,
    int64_t l_thw)
{
    const int32_t c = static_cast<int32_t>(blockIdx.y);
    if (c >= z_channels) return;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= l_thw) return;
    const int64_t off = static_cast<int64_t>(c) * l_thw + i;
    const float v = (moments_ncthw[off] - latents_mean_f32[c]) * latents_inv_std_f32[c];
    if (nonfinite_flag != nullptr && !isfinite(v)) {
        *nonfinite_flag = 1u;
    }
    out_latent_ncthw[off] = v;
}

__global__ __launch_bounds__(256)
void k_video_enc_check_isfinite_f32(
    const float* __restrict__ data_f32,
    int64_t numel,
    uint32_t* __restrict__ nonfinite_flag)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= numel) return;
    if (!isfinite(data_f32[idx])) {
        *nonfinite_flag = 1u;
    }
}

} // namespace

void launch_video_enc_repack_weight_oikdhw_to_ok(
    const void* src_oikdhw,
    DType src_dtype,
    void* dst_ok_ndhwc,
    DType dst_dtype,
    int32_t c_out,
    int32_t c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    hipStream_t stream,
    int32_t dst_c_in)
{
    const int32_t eff_dst_c_in = (dst_c_in > c_in) ? dst_c_in : c_in;
    const int64_t total = static_cast<int64_t>(c_out) * eff_dst_c_in * k_t * k_h * k_w;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_repack_weight_oikdhw_to_ok,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        src_oikdhw, src_dtype, dst_ok_ndhwc, dst_dtype, c_out, c_in, eff_dst_c_in, k_t, k_h, k_w);
}

void launch_video_enc_ncthw_to_ndhwc(
    const float* in_ncthw,
    void* out_ndhwc,
    DType out_dtype,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    bool apply_imagenet_norm,
    hipStream_t stream,
    uint32_t* nonfinite_flag,
    int32_t out_channels_pad)
{
    const int32_t eff_out_ch = (out_channels_pad > channels) ? out_channels_pad : channels;
    const int64_t thw = static_cast<int64_t>(t) * h * w;
    if (thw <= 0 || eff_out_ch <= 0) return;
    if (channels == 3 && eff_out_ch == 8 && is_aligned_16b(out_ndhwc) &&
        (out_dtype == DType::BF16 || out_dtype == DType::F16)) {
        const uint32_t gx = static_cast<uint32_t>((thw + 255) / 256);
        if (out_dtype == DType::BF16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_video_enc_ncthw3_to_ndhwc8_vec8<true>),
                dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
                in_ncthw, reinterpret_cast<uint4*>(out_ndhwc), thw, apply_imagenet_norm, nonfinite_flag);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_video_enc_ncthw3_to_ndhwc8_vec8<false>),
                dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
                in_ncthw, reinterpret_cast<uint4*>(out_ndhwc), thw, apply_imagenet_norm, nonfinite_flag);
        }
        return;
    }
    const int64_t total = static_cast<int64_t>(eff_out_ch) * thw;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    const FastDivmod fd_ch = FastDivmod::make(static_cast<uint32_t>(eff_out_ch));
    hipLaunchKernelGGL(
        k_video_enc_ncthw_to_ndhwc,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        in_ncthw, out_ndhwc, out_dtype, channels, eff_out_ch, thw, fd_ch, apply_imagenet_norm, nonfinite_flag);
}

void launch_video_enc_ndhwc_to_ncthw_f32(
    const void* in_ndhwc,
    DType in_dtype,
    float* out_ncthw,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    hipStream_t stream)
{
    const int64_t thw = static_cast<int64_t>(t) * h * w;
    const int64_t total = static_cast<int64_t>(channels) * thw;
    if (total <= 0) return;
    if ((in_dtype == DType::F16 || in_dtype == DType::BF16) &&
        (channels & 7) == 0 && is_aligned_16b(in_ndhwc)) {
        const int32_t c_vec = channels >> 3;
        const int64_t total_vec = thw * c_vec;
        if (total_vec <= 0x7FFFFFFFLL) {
            const uint32_t gx = static_cast<uint32_t>((total_vec + 255) / 256);
            const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(c_vec));
            if (in_dtype == DType::BF16) {
                hipLaunchKernelGGL(
                    (k_video_enc_ndhwc_to_ncthw_f32_vec8<true>),
                    dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
                    reinterpret_cast<const uint4*>(in_ndhwc), out_ncthw, c_vec, thw, fd_c_vec);
            } else {
                hipLaunchKernelGGL(
                    (k_video_enc_ndhwc_to_ncthw_f32_vec8<false>),
                    dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
                    reinterpret_cast<const uint4*>(in_ndhwc), out_ncthw, c_vec, thw, fd_c_vec);
            }
            return;
        }
    }
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_ndhwc_to_ncthw_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        in_ndhwc, in_dtype, out_ncthw, channels, t, h, w);
}

void launch_video_enc_temporal_groupnorm_stats_ndhwc(
    const void* x_ndhwc,
    DType x_dtype,
    float* partial_scratch,
    float* out_mean_tg,
    float* out_rstd_tg,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    float eps,
    hipStream_t stream)
{
    if (t <= 0 || h <= 0 || w <= 0 || channels <= 0 || num_groups <= 0) return;
    const int32_t cpg = channels / num_groups;
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t group_elems = hw * cpg;
    const int32_t total_tg = t * num_groups;

    float* partial_sum = partial_scratch;
    float* partial_sq = partial_scratch + static_cast<size_t>(total_tg) * kMaxGnSpatialChunks;

    const bool can_vec8 = (x_dtype == DType::F16 || x_dtype == DType::BF16) &&
                          ((channels & 7) == 0) && ((cpg & 7) == 0) &&
                          is_aligned_16b(x_ndhwc) &&
                          ((hw * (cpg >> 3)) <= 0x7FFFFFFFLL);
    if (can_vec8) {
        const int32_t c_vec = channels >> 3;
        const int32_t cpg_vec = cpg >> 3;
        const int64_t group_vecs = hw * cpg_vec;
        const int32_t needed_chunks = static_cast<int32_t>((group_vecs + 255) / 256);
        const int32_t num_chunks = std::clamp(needed_chunks, 1, kMaxGnSpatialChunks);
        const FastDivmod fd_ng = FastDivmod::make(static_cast<uint32_t>(num_groups));
        const FastDivmod fd_cpg_vec = FastDivmod::make(static_cast<uint32_t>(cpg_vec));
        if (x_dtype == DType::BF16) {
            hipLaunchKernelGGL(
                (k_video_enc_temporal_gn_partial_ndhwc_vec8<true>),
                dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(total_tg), 1),
                dim3(256, 1, 1), 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc), partial_sum, partial_sq,
                t, hw, c_vec, num_groups, cpg_vec, num_chunks, fd_ng, fd_cpg_vec);
        } else {
            hipLaunchKernelGGL(
                (k_video_enc_temporal_gn_partial_ndhwc_vec8<false>),
                dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(total_tg), 1),
                dim3(256, 1, 1), 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc), partial_sum, partial_sq,
                t, hw, c_vec, num_groups, cpg_vec, num_chunks, fd_ng, fd_cpg_vec);
        }
        hipLaunchKernelGGL(
            k_video_enc_temporal_gn_finalize,
            dim3(static_cast<uint32_t>(total_tg), 1, 1),
            dim3(64, 1, 1), 0, stream,
            partial_sum, partial_sq, out_mean_tg, out_rstd_tg, total_tg, num_chunks, group_elems, eps);
        return;
    }

    const int32_t needed_chunks = static_cast<int32_t>((group_elems + 255) / 256);
    const int32_t num_chunks = std::clamp(needed_chunks, 1, kMaxGnSpatialChunks);

    hipLaunchKernelGGL(
        k_video_enc_temporal_gn_partial_ndhwc,
        dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(total_tg), 1),
        dim3(256, 1, 1), 0, stream,
        x_ndhwc, x_dtype, partial_sum, partial_sq, t, h, w, channels, num_groups, num_chunks);

    hipLaunchKernelGGL(
        k_video_enc_temporal_gn_finalize,
        dim3(static_cast<uint32_t>(total_tg), 1, 1),
        dim3(64, 1, 1), 0, stream,
        partial_sum, partial_sq, out_mean_tg, out_rstd_tg, total_tg, num_chunks, group_elems, eps);
}

void launch_video_enc_temporal_groupnorm_silu_ndhwc(
    const void* x_ndhwc,
    DType x_dtype,
    const float* gamma_f32,
    const float* beta_f32,
    const float* mean_tg,
    const float* rstd_tg,
    void* y_ndhwc,
    DType y_dtype,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(t) * h * w * channels;
    if (total <= 0) return;
    const int32_t cpg = channels / num_groups;
    const int64_t frame_vecs = static_cast<int64_t>(h) * w * (channels >> 3);
    if (x_dtype == y_dtype && (x_dtype == DType::F16 || x_dtype == DType::BF16) &&
        (channels & 7) == 0 && (cpg & 7) == 0 &&
        is_aligned_16b(x_ndhwc) && is_aligned_16b(y_ndhwc) &&
        is_aligned_16b(gamma_f32) && is_aligned_16b(beta_f32) &&
        frame_vecs <= 0x7FFFFFFFLL) {
        const uint32_t gx = static_cast<uint32_t>((frame_vecs + 255) / 256);
        const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(channels >> 3));
        const FastDivmod fd_cpg_vec = FastDivmod::make(static_cast<uint32_t>(cpg >> 3));
        if (x_dtype == DType::BF16) {
            hipLaunchKernelGGL(
                (k_video_enc_temporal_gn_silu_ndhwc_vec8<true>),
                dim3(gx, static_cast<uint32_t>(t), 1), dim3(256, 1, 1), 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc),
                reinterpret_cast<const float4*>(gamma_f32),
                reinterpret_cast<const float4*>(beta_f32),
                mean_tg, rstd_tg,
                reinterpret_cast<uint4*>(y_ndhwc),
                static_cast<uint32_t>(frame_vecs), num_groups, fd_c_vec, fd_cpg_vec);
        } else {
            hipLaunchKernelGGL(
                (k_video_enc_temporal_gn_silu_ndhwc_vec8<false>),
                dim3(gx, static_cast<uint32_t>(t), 1), dim3(256, 1, 1), 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc),
                reinterpret_cast<const float4*>(gamma_f32),
                reinterpret_cast<const float4*>(beta_f32),
                mean_tg, rstd_tg,
                reinterpret_cast<uint4*>(y_ndhwc),
                static_cast<uint32_t>(frame_vecs), num_groups, fd_c_vec, fd_cpg_vec);
        }
        return;
    }
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_temporal_gn_silu_ndhwc,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        x_ndhwc, x_dtype, gamma_f32, beta_f32, mean_tg, rstd_tg, y_ndhwc, y_dtype,
        t, h, w, channels, num_groups);
}

void launch_video_enc_causal_im2col3d_ndhwc_tile(
    const void* in_ndhwc,
    DType io_dtype,
    void* col_mk,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_in,
    int32_t out_h,
    int32_t out_w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start,
    int32_t num_rows,
    hipStream_t stream)
{
    if (num_rows <= 0 || c_in <= 0) return;
    const int32_t k_spatial = k_t * k_h * k_w;
    if ((io_dtype == DType::F16 || io_dtype == DType::BF16) && (c_in % 8) == 0) {
        const int32_t c_vec = c_in / 8;
        hipLaunchKernelGGL(
            k_video_enc_causal_im2col3d_vec8,
            dim3(static_cast<uint32_t>(num_rows), static_cast<uint32_t>(k_spatial), 1),
            dim3(64, 1, 1), 0, stream,
            reinterpret_cast<const uint4*>(in_ndhwc),
            reinterpret_cast<uint4*>(col_mk),
            in_t, in_h, in_w, c_vec, out_h, out_w, k_spatial, k_h, k_w,
            stride_t, stride_h, stride_w, front_pad_t, pad_top, pad_left, row_start);
        return;
    }
    const int64_t total = static_cast<int64_t>(num_rows) * k_spatial * c_in;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_causal_im2col3d_scalar,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        in_ndhwc, io_dtype, col_mk, in_t, in_h, in_w, c_in, out_h, out_w,
        k_t, k_h, k_w, stride_t, stride_h, stride_w, front_pad_t, pad_top, pad_left,
        row_start, num_rows);
}

void launch_video_enc_f32_bias_residual_to_ndhwc(
    const float* acc_mn_f32,
    const float* bias_f32,
    const void* residual_ndhwc_row,
    DType out_dtype,
    void* out_ndhwc_row,
    int32_t num_rows,
    int32_t c_out,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(num_rows) * c_out;
    if (total <= 0) return;
    const int64_t total_vec = total >> 3;
    if ((out_dtype == DType::F16 || out_dtype == DType::BF16) &&
        (c_out & 7) == 0 && total_vec <= 0x7FFFFFFFLL &&
        is_aligned_16b(acc_mn_f32) && is_aligned_16b(out_ndhwc_row) &&
        (bias_f32 == nullptr || is_aligned_16b(bias_f32)) &&
        (residual_ndhwc_row == nullptr || is_aligned_16b(residual_ndhwc_row))) {
        const uint32_t gx = static_cast<uint32_t>((total_vec + 255) / 256);
        const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(c_out >> 3));
        const auto* a4 = reinterpret_cast<const float4*>(acc_mn_f32);
        const auto* b4 = reinterpret_cast<const float4*>(bias_f32);
        const auto* rv = reinterpret_cast<const uint4*>(residual_ndhwc_row);
        auto* ov = reinterpret_cast<uint4*>(out_ndhwc_row);
        const bool hb = (bias_f32 != nullptr);
        const bool hr = (residual_ndhwc_row != nullptr);
        if (out_dtype == DType::BF16) {
            if (hb && hr) hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<true, true, true>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
            else if (hb)  hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<true, true, false>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
            else if (hr)  hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<true, false, true>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
            else          hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<true, false, false>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
        } else {
            if (hb && hr) hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<false, true, true>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
            else if (hb)  hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<false, true, false>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
            else if (hr)  hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<false, false, true>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
            else          hipLaunchKernelGGL((k_video_enc_f32_bias_residual_to_ndhwc_vec8<false, false, false>), dim3(gx), dim3(256), 0, stream, a4, b4, rv, ov, static_cast<uint32_t>(total_vec), fd_c_vec);
        }
        return;
    }
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_f32_bias_residual_to_ndhwc,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        acc_mn_f32, bias_f32, residual_ndhwc_row, out_dtype, out_ndhwc_row, num_rows, c_out);
}

void launch_video_enc_save_tile_strips_f32(
    const float* raw_tile_ncthw,
    float* out_top_strip_ncthw,
    float* out_left_strip_ncthw,
    int32_t c_keep,
    int32_t m_t,
    int32_t th,
    int32_t tw,
    int32_t save_bot_h,
    int32_t save_right_w,
    hipStream_t stream)
{
    const int32_t ct_planes = c_keep * m_t;
    const int32_t max_elems = std::max(
        (out_top_strip_ncthw && save_bot_h > 0) ? (save_bot_h * tw) : 0,
        (out_left_strip_ncthw && save_right_w > 0) ? (th * save_right_w) : 0);
    if (ct_planes <= 0 || max_elems <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((max_elems + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_save_tile_strips_f32,
        dim3(gx, static_cast<uint32_t>(ct_planes), 1), dim3(256, 1, 1), 0, stream,
        raw_tile_ncthw, out_top_strip_ncthw, out_left_strip_ncthw,
        ct_planes, th, tw, save_bot_h, save_right_w);
}

void launch_video_enc_feather_place_tile_f32(
    const float* raw_tile_ncthw,
    const float* top_strip_ncthw,
    const float* left_strip_ncthw,
    float* out_canvas_ncthw,
    const float* latents_mean_f32,
    const float* latents_inv_std_f32,
    uint32_t* nonfinite_flag,
    int32_t c_keep,
    int32_t m_t,
    int32_t th,
    int32_t tw,
    int32_t top_saved_h,
    int32_t left_saved_w,
    int32_t ext_top,
    int32_t ext_left,
    int32_t copy_h,
    int32_t copy_w,
    int32_t lh,
    int32_t lw,
    int32_t ty0,
    int32_t tx0,
    hipStream_t stream)
{
    const int32_t ct_planes = c_keep * m_t;
    const int32_t plane_elems = copy_h * copy_w;
    if (ct_planes <= 0 || plane_elems <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((plane_elems + 255) / 256);
    const FastDivmod fd_mt = FastDivmod::make(static_cast<uint32_t>(std::max(1, m_t)));
    hipLaunchKernelGGL(
        k_video_enc_feather_place_tile_f32,
        dim3(gx, static_cast<uint32_t>(ct_planes), 1), dim3(256, 1, 1), 0, stream,
        raw_tile_ncthw, top_strip_ncthw, left_strip_ncthw, out_canvas_ncthw,
        latents_mean_f32, latents_inv_std_f32, nonfinite_flag,
        ct_planes, fd_mt, th, tw, top_saved_h, left_saved_w,
        ext_top, ext_left, copy_h, copy_w, lh, lw, ty0, tx0);
}

void launch_video_enc_latent_norm_isfinite_f32(
    const float* moments_ncthw,
    const float* latents_mean_f32,
    const float* latents_inv_std_f32,
    float* out_latent_ncthw,
    uint32_t* nonfinite_flag,
    int32_t z_channels,
    int64_t l_thw,
    hipStream_t stream)
{
    if (z_channels <= 0 || l_thw <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((l_thw + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_latent_norm_isfinite_f32,
        dim3(gx, static_cast<uint32_t>(z_channels), 1), dim3(256, 1, 1), 0, stream,
        moments_ncthw, latents_mean_f32, latents_inv_std_f32, out_latent_ncthw,
        nonfinite_flag, z_channels, l_thw);
}

void launch_video_enc_check_isfinite_f32(
    const float* data_f32,
    int64_t numel,
    uint32_t* nonfinite_flag,
    hipStream_t stream)
{
    if (numel <= 0 || !data_f32 || !nonfinite_flag) return;
    const uint32_t gx = static_cast<uint32_t>((numel + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_check_isfinite_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        data_f32, numel, nonfinite_flag);
}

} // namespace r9700::video_vae::gpu_enc_kernels

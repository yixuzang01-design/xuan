#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "r9700/kernels.hpp"
#include <algorithm>
#include <cmath>

namespace r9700::upscaler_3d::kernels {

namespace {

using ::r9700::kernels::FastDivmod;

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};
static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t pack_lo16_pair(uint32_t a, uint32_t b) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    return __builtin_amdgcn_perm(b, a, 0x05040100u);
#else
    return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
#endif
}

__device__ __forceinline__ uint32_t pack_hi16_pair(uint32_t a, uint32_t b) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xFFFF0000u);
#endif
}

inline bool is_aligned_16b(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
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

// 2-NR reciprocal SiLU (< 0.5 ULP before BF16 cast, zero v_div_scale_f32, NaN-safe for large negative x).
__device__ __forceinline__ float fast_silu(float x) {
    const float xc = fmaxf(x, -80.0f);
    const float d = 1.0f + __expf(-xc);
    float r = __builtin_amdgcn_rcpf(d);
    r = fmaf(fmaf(-d, r, 1.0f), r, r);
    r = fmaf(fmaf(-d, r, 1.0f), r, r);
    return (x < -80.0f) ? 0.0f : (x * r);
}

__global__ __launch_bounds__(256)
void k_latent_second_norm_ncthw_to_ndhwc(
    const float* __restrict__ in_ncthw,
    const float* __restrict__ mean_c,
    const float* __restrict__ std_c,
    __hip_bfloat16* __restrict__ out_ndhwc,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / thw);
    int64_t sp = sp_b % thw;

    float v = __bfloat162float(__float2bfloat16(in_ncthw[(static_cast<int64_t>(b) * channels + c) * thw + sp]));
    float m = __bfloat162float(__float2bfloat16(mean_c[c]));
    float s = __bfloat162float(__float2bfloat16(std_c[c]));
    float diff = __bfloat162float(__float2bfloat16(v - m));
    out_ndhwc[idx] = __float2bfloat16(diff / s);
}

__global__ __launch_bounds__(256)
void k_latent_denorm_ndhwc_to_ncthw(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    const float* __restrict__ mean_c,
    const float* __restrict__ std_c,
    float* __restrict__ out_ncthw,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / thw);
    int64_t sp = sp_b % thw;

    float v = __bfloat162float(in_ndhwc[idx]);
    float m = __bfloat162float(__float2bfloat16(mean_c[c]));
    float s = __bfloat162float(__float2bfloat16(std_c[c]));
    out_ncthw[(static_cast<int64_t>(b) * channels + c) * thw + sp] =
        __bfloat162float(__float2bfloat16(fmaf(v, s, m)));
}

// Clip-wide GroupNorm partial sum/sq_sum reduction on NDHWC [B, T, H, W, C].
// Grid: (spatial_chunks, B * G). Each block of 256 threads (8 Wave32) reduces a slice of THW * (C/G).
__global__ __launch_bounds__(256)
void k_group_norm_stats_ndhwc(
    const __hip_bfloat16* __restrict__ x_ndhwc,
    float* __restrict__ group_sum,
    float* __restrict__ group_sq_sum,
    int32_t batch, int32_t t, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];

    int32_t bg = static_cast<int32_t>(blockIdx.y);
    if (bg >= batch * num_groups) return;
    int32_t b = bg / num_groups;
    int32_t g = bg % num_groups;
    int32_t c_per_g = channels / num_groups;
    int32_t c_base = g * c_per_g;

    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t group_elems = thw * c_per_g;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const __hip_bfloat16* b_ptr = x_ndhwc + static_cast<int64_t>(b) * thw * channels;
    float s = 0.0f;
    float sq = 0.0f;
    for (int64_t i = tid; i < group_elems; i += stride) {
        int64_t sp = i / c_per_g;
        int32_t ci = static_cast<int32_t>(i % c_per_g);
        float v = __bfloat162float(b_ptr[sp * channels + c_base + ci]);
        s += v;
        sq += v * v;
    }

    s = wave32_sum(s);
    sq = wave32_sum(sq);

    int32_t lane = threadIdx.x & 31;
    int32_t wid = threadIdx.x >> 5;
    if (lane == 0) {
        lds_sum[wid] = s;
        lds_sq[wid] = sq;
    }
    lds_barrier_gfx12();

    if (wid == 0) {
        float ws = (lane < 8) ? lds_sum[lane] : 0.0f;
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        ws = wave32_sum(ws);
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            atomicAdd(&group_sum[bg], ws);
            atomicAdd(&group_sq_sum[bg], wsq);
        }
    }
}

// BF16x8 (uint4) vectorized clip-wide GroupNorm stats reduction (0 global_inv, 0 64-bit / %).
__global__ __launch_bounds__(256)
void k_group_norm_stats_ndhwc_vec8(
    const uint4* __restrict__ x_vec,
    float* __restrict__ group_sum,
    float* __restrict__ group_sq_sum,
    int32_t batch,
    int64_t thw,
    int32_t c_vec,
    int32_t num_groups,
    FastDivmod fd_num_groups,
    FastDivmod fd_c_per_g_vec)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];

    const uint32_t bg = blockIdx.y;
    if (bg >= static_cast<uint32_t>(batch * num_groups)) return;
    uint32_t b_u = 0u, g_u = 0u;
    fd_num_groups.divmod(bg, b_u, g_u);
    const uint32_t c_per_g_vec = fd_c_per_g_vec.d;
    const uint32_t c_base_vec = g_u * c_per_g_vec;

    const uint32_t group_vecs = static_cast<uint32_t>(thw * static_cast<int64_t>(c_per_g_vec));
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    const uint4* b_ptr = x_vec + static_cast<int64_t>(b_u) * thw * c_vec;
    float s = 0.0f;
    float sq = 0.0f;
    for (uint32_t i = tid; i < group_vecs; i += stride) {
        uint32_t sp = 0u, ci_vec = 0u;
        fd_c_per_g_vec.divmod(i, sp, ci_vec);
        const BF16x8 xv = __builtin_bit_cast(
            BF16x8, b_ptr[static_cast<int64_t>(sp) * c_vec + static_cast<int64_t>(c_base_vec + ci_vec)]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = __bfloat162float(xv.v[k]);
            s += v;
            sq = fmaf(v, v, sq);
        }
    }

    s = wave32_sum(s);
    sq = wave32_sum(sq);

    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
    const int32_t wid = static_cast<int32_t>(threadIdx.x >> 5);
    if (lane == 0) {
        lds_sum[wid] = s;
        lds_sq[wid] = sq;
    }
    lds_barrier_gfx12();

    if (wid == 0) {
        float ws = (lane < 8) ? lds_sum[lane] : 0.0f;
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        ws = wave32_sum(ws);
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            atomicAdd(&group_sum[bg], ws);
            atomicAdd(&group_sq_sum[bg], wsq);
        }
    }
}

__global__ __launch_bounds__(64)
void k_group_norm_finalize_stats(
    const float* __restrict__ group_sum,
    const float* __restrict__ group_sq_sum,
    float* __restrict__ out_mean,
    float* __restrict__ out_rstd,
    int32_t total_bg,
    int64_t elems_per_group,
    float eps)
{
    int32_t bg = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bg >= total_bg) return;
    float inv_n = 1.0f / static_cast<float>(elems_per_group);
    float mean = group_sum[bg] * inv_n;
    float var = fmaxf(0.0f, group_sq_sum[bg] * inv_n - mean * mean);
    out_mean[bg] = mean;
    out_rstd[bg] = rsqrtf(var + eps);
}

// Once-per-ResBlock [C] channel precomputation of modulated GroupNorm affine parameters.
// Strictly preserves the 3 exact intermediate __float2bfloat16 truncations matching PyTorch parity (< 5e-3 relL2).
__global__ __launch_bounds__(256)
void k_precompute_mod_gn_affine_bf16(
    const __hip_bfloat16* __restrict__ norm_weight,
    const __hip_bfloat16* __restrict__ norm_bias,
    const __hip_bfloat16* __restrict__ mod_scale,
    const __hip_bfloat16* __restrict__ mod_shift,
    __hip_bfloat16* __restrict__ out_eff_weight,
    __hip_bfloat16* __restrict__ out_eff_bias,
    int32_t channels)
{
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (c >= channels) return;
    float w_eff = __bfloat162float(norm_weight[c]);
    float b_eff = __bfloat162float(norm_bias[c]);
    if (mod_scale != nullptr) {
        const float s = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(mod_scale[c])));
        const float sh = (mod_shift != nullptr) ? __bfloat162float(mod_shift[c]) : 0.0f;
        w_eff = __bfloat162float(__float2bfloat16(w_eff * s));
        b_eff = __bfloat162float(__float2bfloat16(fmaf(b_eff, s, sh)));
    }
    out_eff_weight[c] = __float2bfloat16(w_eff);
    out_eff_bias[c] = __float2bfloat16(b_eff);
}

__global__ __launch_bounds__(256)
void k_fused_group_norm_mod_silu_ndhwc(
    const __hip_bfloat16* __restrict__ x_ndhwc_slab,
    const __hip_bfloat16* __restrict__ norm_weight,
    const __hip_bfloat16* __restrict__ norm_bias,
    const float* __restrict__ clip_mean,
    const float* __restrict__ clip_rstd,
    const __hip_bfloat16* __restrict__ mod_scale,
    const __hip_bfloat16* __restrict__ mod_shift,
    __hip_bfloat16* __restrict__ out_ndhwc_slab,
    int32_t batch, int32_t t_slab, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups)
{
    int64_t thw = static_cast<int64_t>(t_slab) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / thw);
    int32_t c_per_g = channels / num_groups;
    int32_t g = c / c_per_g;

    float mean = clip_mean[b * num_groups + g];
    float rstd = clip_rstd[b * num_groups + g];
    float x = __bfloat162float(x_ndhwc_slab[idx]);
    float gn = (x - mean) * rstd;

    float w_eff = __bfloat162float(norm_weight[c]);
    float b_eff = __bfloat162float(norm_bias[c]);
    if (mod_scale) {
        float s = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(mod_scale[c])));
        float sh = mod_shift ? __bfloat162float(mod_shift[c]) : 0.0f;
        w_eff = __bfloat162float(__float2bfloat16(w_eff * s));
        b_eff = __bfloat162float(__float2bfloat16(fmaf(b_eff, s, sh)));
    }
    out_ndhwc_slab[idx] = __float2bfloat16(fast_silu(fmaf(gn, w_eff, b_eff)));
}

// BF16x8 (uint4) vectorized GroupNorm + AdaLN modulation + SiLU.
// Preserves exact intermediate __float2bfloat16 casts on modulation parameters for parity gate (< 5.0e-3 relL2).
template <bool HasModScale, bool HasModShift>
__global__ __launch_bounds__(256)
void k_fused_group_norm_mod_silu_ndhwc_vec8(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ w_vec,
    const uint4* __restrict__ b_vec,
    const float* __restrict__ clip_mean,
    const float* __restrict__ clip_rstd,
    const uint4* __restrict__ mod_scale_vec,
    const uint4* __restrict__ mod_shift_vec,
    uint4* __restrict__ out_vec,
    uint32_t total_per_batch_vec,
    int32_t num_groups,
    FastDivmod fd_c_vec,
    FastDivmod fd_c_per_g_vec)
{
    const uint32_t b = blockIdx.y;
    const uint32_t idx_in_b = blockIdx.x * 256u + threadIdx.x;
    if (idx_in_b >= total_per_batch_vec) return;

    uint32_t sp_unused = 0u, cv = 0u;
    fd_c_vec.divmod(idx_in_b, sp_unused, cv);
    uint32_t g = 0u, cg_unused = 0u;
    fd_c_per_g_vec.divmod(cv, g, cg_unused);

    const int64_t vec_offset = static_cast<int64_t>(b) * static_cast<int64_t>(total_per_batch_vec) +
                               static_cast<int64_t>(idx_in_b);
    const int32_t bg = static_cast<int32_t>(b) * num_groups + static_cast<int32_t>(g);
    const float mean = clip_mean[bg];
    const float rstd = clip_rstd[bg];

    const BF16x8 xv = __builtin_bit_cast(BF16x8, x_vec[vec_offset]);
    const BF16x8 wv = __builtin_bit_cast(BF16x8, w_vec[cv]);
    const BF16x8 bv = __builtin_bit_cast(BF16x8, b_vec[cv]);
    BF16x8 ms{};
    BF16x8 msh{};
    if constexpr (HasModScale) {
        ms = __builtin_bit_cast(BF16x8, mod_scale_vec[cv]);
        if constexpr (HasModShift) {
            msh = __builtin_bit_cast(BF16x8, mod_shift_vec[cv]);
        }
    }

    BF16x8 out_v{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gn = (__bfloat162float(xv.v[i]) - mean) * rstd;
        float w_eff = __bfloat162float(wv.v[i]);
        float b_eff = __bfloat162float(bv.v[i]);
        if constexpr (HasModScale) {
            const float s = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(ms.v[i])));
            const float sh = HasModShift ? __bfloat162float(msh.v[i]) : 0.0f;
            w_eff = __bfloat162float(__float2bfloat16(w_eff * s));
            b_eff = __bfloat162float(__float2bfloat16(fmaf(b_eff, s, sh)));
        }
        out_v.v[i] = __float2bfloat16(fast_silu(fmaf(gn, w_eff, b_eff)));
    }
    out_vec[vec_offset] = __builtin_bit_cast(uint4, out_v);
}

// L3-resident 3D im2col tile builder: extracts [num_rows, kT * kH * kW * C_in] in NDHWC K-order
// matching repacked weight [C_out, kT * kH * kW * C_in] for coalesced vector loads.
__global__ __launch_bounds__(64)
void k_im2col3d_bf16_tile_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ col_vec,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_vec,
    int32_t k_spatial, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start)
{
    uint32_t r = blockIdx.x;
    uint32_t ks = blockIdx.y;

    uint32_t kw_u = static_cast<uint32_t>(k_w);
    uint32_t kh_u = static_cast<uint32_t>(k_h);
    int32_t dw = static_cast<int32_t>(ks % kw_u);
    uint32_t ks_th = ks / kw_u;
    int32_t dh = static_cast<int32_t>(ks_th % kh_u);
    int32_t dt = static_cast<int32_t>(ks_th / kh_u);

    uint32_t w_u = static_cast<uint32_t>(w);
    uint32_t hw_u = static_cast<uint32_t>(h) * w_u;
    uint32_t global_row = static_cast<uint32_t>(row_start) + r;
    int32_t to = static_cast<int32_t>(global_row / hw_u);
    uint32_t rem = global_row % hw_u;
    int32_t ho = static_cast<int32_t>(rem / w_u);
    int32_t wo = static_cast<int32_t>(rem % w_u);

    int32_t ti = to + dt - pad_t;
    int32_t hi = ho + dh - pad_h;
    int32_t wi = wo + dw - pad_w;

    uint4* dst = col_vec + (static_cast<int64_t>(r) * k_spatial + static_cast<int64_t>(ks)) * c_vec;
    if (ti >= 0 && ti < t_slab && hi >= 0 && hi < h && wi >= 0 && wi < w) {
        const uint4* src = in_vec + ((static_cast<int64_t>(ti) * h + hi) * w + wi) * c_vec;
        for (int32_t v = static_cast<int32_t>(threadIdx.x); v < c_vec; v += static_cast<int32_t>(blockDim.x)) {
            dst[v] = src[v];
        }
    } else {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (int32_t v = static_cast<int32_t>(threadIdx.x); v < c_vec; v += static_cast<int32_t>(blockDim.x)) {
            dst[v] = zero;
        }
    }
}

__global__ __launch_bounds__(256)
void k_im2col3d_bf16_tile(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    __hip_bfloat16* __restrict__ col_out,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_in,
    int32_t k_t, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start, int32_t num_rows)
{
    int32_t k_spatial = k_t * k_h * k_w;
    int64_t k_dim = static_cast<int64_t>(k_spatial) * c_in;
    int64_t total = static_cast<int64_t>(num_rows) * k_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t r = static_cast<int32_t>(idx / k_dim);
    int64_t k_idx = idx % k_dim;
    int32_t ci = static_cast<int32_t>(k_idx % c_in);
    int32_t ks = static_cast<int32_t>(k_idx / c_in);
    int32_t dw = ks % k_w;
    int32_t ks_th = ks / k_w;
    int32_t dh = ks_th % k_h;
    int32_t dt = ks_th / k_h;

    int64_t hw = static_cast<int64_t>(h) * w;
    int64_t global_row = static_cast<int64_t>(row_start) + r;
    int32_t to = static_cast<int32_t>(global_row / hw);
    int32_t rem = static_cast<int32_t>(global_row % hw);
    int32_t ho = rem / w;
    int32_t wo = rem % w;

    int32_t ti = to + dt - pad_t;
    int32_t hi = ho + dh - pad_h;
    int32_t wi = wo + dw - pad_w;

    __hip_bfloat16 val = __float2bfloat16(0.0f);
    if (ti >= 0 && ti < t_slab && hi >= 0 && hi < h && wi >= 0 && wi < w) {
        val = in_ndhwc[((static_cast<int64_t>(ti) * h + hi) * w + wi) * c_in + ci];
    }
    col_out[idx] = val;
}

// Repack PyTorch Conv3d weight [C_out, C_in, kT, kH, kW] -> [C_out, kT, kH, kW, C_in] to match coalesced NDHWC im2col.
__global__ __launch_bounds__(256)
void k_repack_conv3d_weight_oikdhw_to_ok(
    const __hip_bfloat16* __restrict__ w_oikdhw,
    __hip_bfloat16* __restrict__ w_ok,
    int32_t c_out, int32_t c_in, int32_t k_t, int32_t k_h, int32_t k_w)
{
    int32_t k_spatial = k_t * k_h * k_w;
    int64_t k_dim = static_cast<int64_t>(k_spatial) * c_in;
    int64_t total = static_cast<int64_t>(c_out) * k_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t co = static_cast<int32_t>(idx / k_dim);
    int64_t k_idx = idx % k_dim;
    int32_t ci = static_cast<int32_t>(k_idx % c_in);
    int32_t ks = static_cast<int32_t>(k_idx / c_in);

    int64_t src_idx = (static_cast<int64_t>(co) * c_in + ci) * k_spatial + ks;
    w_ok[idx] = w_oikdhw[src_idx];
}

__global__ __launch_bounds__(256)
void k_temporal_dwconv_ndhwc(
    const __hip_bfloat16* __restrict__ in_ndhwc_slab,
    const __hip_bfloat16* __restrict__ dw_weight,
    const __hip_bfloat16* __restrict__ dw_bias,
    __hip_bfloat16* __restrict__ out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t k_t)
{
    int64_t hw_c = static_cast<int64_t>(h) * w * channels;
    int64_t total = static_cast<int64_t>(batch) * t_valid_len * hw_c;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t rem = idx / channels;
    int64_t sp = rem % (static_cast<int64_t>(h) * w);
    int64_t bt = rem / (static_cast<int64_t>(h) * w);
    int32_t tv = static_cast<int32_t>(bt % t_valid_len);
    int32_t b = static_cast<int32_t>(bt / t_valid_len);

    int32_t t_center = t_valid_offset + tv;
    int32_t pad = k_t / 2;
    float acc = dw_bias ? __bfloat162float(dw_bias[c]) : 0.0f;
    const __hip_bfloat16* w_ptr = dw_weight + static_cast<int64_t>(c) * k_t;
    int64_t b_base = static_cast<int64_t>(b) * t_slab * hw_c;

    for (int32_t kt = 0; kt < k_t; ++kt) {
        int32_t ti = t_center + kt - pad;
        if (ti >= 0 && ti < t_slab) {
            float x = __bfloat162float(in_ndhwc_slab[b_base + static_cast<int64_t>(ti) * hw_c + sp * channels + c]);
            acc += x * __bfloat162float(w_ptr[kt]);
        }
    }
    out_ndhwc_valid[idx] = __float2bfloat16(acc);
}

template <bool HasBias>
__global__ __launch_bounds__(256)
void k_temporal_dwconv_ndhwc_vec8(
    const uint4* __restrict__ in_vec,
    const __hip_bfloat16* __restrict__ dw_weight,
    const uint4* __restrict__ dw_bias_vec,
    uint4* __restrict__ out_vec,
    int32_t t_slab,
    int32_t t_valid_offset,
    int32_t t_valid_len,
    uint32_t hw_cvec,
    int32_t k_t,
    FastDivmod fd_c_vec)
{
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= hw_cvec) return;
    const int32_t tv = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);

    uint32_t sp_unused = 0u, cv = 0u;
    fd_c_vec.divmod(idx, sp_unused, cv);
    const int32_t c0 = static_cast<int32_t>(cv) << 3;

    float acc[8];
    if constexpr (HasBias) {
        const BF16x8 bv = __builtin_bit_cast(BF16x8, dw_bias_vec[cv]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __bfloat162float(bv.v[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = 0.0f;
        }
    }

    const int32_t t_center = t_valid_offset + tv;
    const int32_t pad = k_t >> 1;
    const int64_t hw_cvec64 = static_cast<int64_t>(hw_cvec);
    const uint4* in_b = in_vec + static_cast<int64_t>(b) * t_slab * hw_cvec64;

    #pragma unroll 1
    for (int32_t kt = 0; kt < k_t; ++kt) {
        const int32_t ti = t_center + kt - pad;
        if (ti >= 0 && ti < t_slab) {
            const BF16x8 xv = __builtin_bit_cast(BF16x8, in_b[static_cast<int64_t>(ti) * hw_cvec64 + idx]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float wv = __bfloat162float(dw_weight[static_cast<int64_t>(c0 + i) * k_t + kt]);
                acc[i] = fmaf(__bfloat162float(xv.v[i]), wv, acc[i]);
            }
        }
    }

    BF16x8 ov{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ov.v[i] = __float2bfloat16(acc[i]);
    }
    out_vec[(static_cast<int64_t>(b) * t_valid_len + tv) * hw_cvec64 + idx] = __builtin_bit_cast(uint4, ov);
}

// Fused GroupNorm + SiLU + Temporal Depthwise Conv1D on NDHWC [B, T_slab, H, W, C].
// Eliminates intermediate d_slab0 write/read traffic in TemporalConv blocks (0 spill, 0 ds_bpermute).
__global__ __launch_bounds__(256)
void k_fused_gn_silu_dwconv_ndhwc(
    const __hip_bfloat16* __restrict__ x_ndhwc_slab,
    const __hip_bfloat16* __restrict__ norm_weight,
    const __hip_bfloat16* __restrict__ norm_bias,
    const float* __restrict__ clip_mean,
    const float* __restrict__ clip_rstd,
    const __hip_bfloat16* __restrict__ dw_weight,
    const __hip_bfloat16* __restrict__ dw_bias,
    __hip_bfloat16* __restrict__ out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t num_groups, int32_t k_t)
{
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t total = static_cast<int64_t>(batch) * t_valid_len * hw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    int64_t rem = idx / channels;
    const int64_t sp = rem % hw;
    rem /= hw;
    const int32_t tv = static_cast<int32_t>(rem % t_valid_len);
    const int32_t b = static_cast<int32_t>(rem / t_valid_len);

    const int32_t c_per_g = channels / num_groups;
    const int32_t g = c / c_per_g;
    const float mean = clip_mean[b * num_groups + g];
    const float rstd = clip_rstd[b * num_groups + g];
    const float nw = __bfloat162float(norm_weight[c]);
    const float nb = __bfloat162float(norm_bias[c]);

    const int32_t pad = k_t / 2;
    const int32_t t_center = t_valid_offset + tv;
    float acc = dw_bias ? __bfloat162float(dw_bias[c]) : 0.0f;
    const __hip_bfloat16* in_b = x_ndhwc_slab + static_cast<int64_t>(b) * t_slab * hw * channels;
    const __hip_bfloat16* w_c = dw_weight + static_cast<int64_t>(c) * k_t;

    for (int32_t kt = 0; kt < k_t; ++kt) {
        const int32_t ti = t_center + kt - pad;
        if (ti >= 0 && ti < t_slab) {
            const float xv = __bfloat162float(in_b[(static_cast<int64_t>(ti) * hw + sp) * channels + c]);
            const float gn = (xv - mean) * rstd;
            const float sv = __bfloat162float(__float2bfloat16(fast_silu(fmaf(gn, nw, nb))));
            acc = fmaf(sv, __bfloat162float(w_c[kt]), acc);
        }
    }
    out_ndhwc_valid[idx] = __float2bfloat16(acc);
}

template <bool HasBias>
__global__ __launch_bounds__(256)
void k_fused_gn_silu_dwconv_ndhwc_vec8(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ norm_w_vec,
    const uint4* __restrict__ norm_b_vec,
    const float* __restrict__ clip_mean,
    const float* __restrict__ clip_rstd,
    const __hip_bfloat16* __restrict__ dw_weight,
    const uint4* __restrict__ dw_bias_vec,
    uint4* __restrict__ out_vec,
    int32_t t_slab,
    int32_t t_valid_offset,
    int32_t t_valid_len,
    uint32_t hw_cvec,
    int32_t num_groups,
    int32_t k_t,
    FastDivmod fd_c_vec,
    FastDivmod fd_c_per_g_vec)
{
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= hw_cvec) return;
    const int32_t tv = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);

    uint32_t sp_unused = 0u, cv = 0u;
    fd_c_vec.divmod(idx, sp_unused, cv);
    uint32_t g = 0u, cg_unused = 0u;
    fd_c_per_g_vec.divmod(cv, g, cg_unused);
    const int32_t c0 = static_cast<int32_t>(cv) << 3;

    const int32_t bg = b * num_groups + static_cast<int32_t>(g);
    const float mean = clip_mean[bg];
    const float rstd = clip_rstd[bg];
    const BF16x8 nw_v = __builtin_bit_cast(BF16x8, norm_w_vec[cv]);
    const BF16x8 nb_v = __builtin_bit_cast(BF16x8, norm_b_vec[cv]);

    float acc[8];
    if constexpr (HasBias) {
        const BF16x8 bv = __builtin_bit_cast(BF16x8, dw_bias_vec[cv]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __bfloat162float(bv.v[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = 0.0f;
        }
    }

    const int32_t pad = k_t >> 1;
    const int32_t t_center = t_valid_offset + tv;
    const int64_t hw_cvec64 = static_cast<int64_t>(hw_cvec);
    const uint4* in_b = x_vec + static_cast<int64_t>(b) * t_slab * hw_cvec64;

    for (int32_t kt = 0; kt < k_t; ++kt) {
        const int32_t ti = t_center + kt - pad;
        if (ti >= 0 && ti < t_slab) {
            const BF16x8 xv = __builtin_bit_cast(BF16x8, in_b[static_cast<int64_t>(ti) * hw_cvec64 + idx]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gn = (__bfloat162float(xv.v[i]) - mean) * rstd;
                const float sv = __bfloat162float(__float2bfloat16(fast_silu(fmaf(gn, __bfloat162float(nw_v.v[i]), __bfloat162float(nb_v.v[i])))));
                const float wv = __bfloat162float(dw_weight[static_cast<int64_t>(c0 + i) * k_t + kt]);
                acc[i] = fmaf(sv, wv, acc[i]);
            }
        }
    }

    BF16x8 ov{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ov.v[i] = __float2bfloat16(acc[i]);
    }
    out_vec[(static_cast<int64_t>(b) * t_valid_len + tv) * hw_cvec64 + idx] = __builtin_bit_cast(uint4, ov);
}

__device__ __forceinline__ void interp_axis_scaled(
    int32_t out_i, int32_t in_len, int32_t out_len, float scale,
    int32_t& i0, int32_t& i1, float& lam)
{
    if (out_len == in_len || in_len == 1) {
        i0 = out_i < in_len ? out_i : (in_len - 1);
        i1 = i0;
        lam = 0.0f;
        return;
    }
    float src = (static_cast<float>(out_i) + 0.5f) * scale - 0.5f;
    if (src <= 0.0f) {
        i0 = 0;
        i1 = 0;
        lam = 0.0f;
    } else if (src >= static_cast<float>(in_len - 1)) {
        i0 = in_len - 1;
        i1 = in_len - 1;
        lam = 0.0f;
    } else {
        float fl = floorf(src);
        i0 = static_cast<int32_t>(fl);
        i1 = i0 + 1;
        lam = src - fl;
    }
}

__device__ __forceinline__ void interp_axis(int32_t out_i, int32_t in_len, int32_t out_len, int32_t& i0, int32_t& i1, float& lam) {
    if (out_len == in_len || in_len == 1) {
        i0 = out_i < in_len ? out_i : (in_len - 1);
        i1 = i0;
        lam = 0.0f;
        return;
    }
    float scale = static_cast<float>(in_len) / static_cast<float>(out_len);
    float src = (static_cast<float>(out_i) + 0.5f) * scale - 0.5f;
    if (src <= 0.0f) {
        i0 = 0;
        i1 = 0;
        lam = 0.0f;
    } else if (src >= static_cast<float>(in_len - 1)) {
        i0 = in_len - 1;
        i1 = in_len - 1;
        lam = 0.0f;
    } else {
        float fl = floorf(src);
        i0 = static_cast<int32_t>(fl);
        i1 = i0 + 1;
        lam = src - fl;
    }
}

__global__ __launch_bounds__(256)
void k_trilinear_upsample3d_ndhwc(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    __hip_bfloat16* __restrict__ out_ndhwc,
    int32_t batch,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t channels)
{
    int64_t out_thw = static_cast<int64_t>(out_t) * out_h * out_w;
    int64_t total = static_cast<int64_t>(batch) * out_thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / out_thw);
    int64_t sp = sp_b % out_thw;
    int32_t ow = static_cast<int32_t>(sp % out_w);
    int64_t th = sp / out_w;
    int32_t oh = static_cast<int32_t>(th % out_h);
    int32_t ot = static_cast<int32_t>(th / out_h);

    int32_t t0, t1, h0, h1, w0, w1;
    float wt, wh, ww;
    interp_axis(ot, in_t, out_t, t0, t1, wt);
    interp_axis(oh, in_h, out_h, h0, h1, wh);
    interp_axis(ow, in_w, out_w, w0, w1, ww);

    int64_t in_thw = static_cast<int64_t>(in_t) * in_h * in_w;
    const __hip_bfloat16* b_in = in_ndhwc + static_cast<int64_t>(b) * in_thw * channels + c;

    auto rd = [&](int32_t ti, int32_t hi, int32_t wi) {
        return __bfloat162float(b_in[((static_cast<int64_t>(ti) * in_h + hi) * in_w + wi) * channels]);
    };

    float c00 = fmaf(rd(t0, h0, w1) - rd(t0, h0, w0), ww, rd(t0, h0, w0));
    float c01 = fmaf(rd(t0, h1, w1) - rd(t0, h1, w0), ww, rd(t0, h1, w0));
    float c10 = fmaf(rd(t1, h0, w1) - rd(t1, h0, w0), ww, rd(t1, h0, w0));
    float c11 = fmaf(rd(t1, h1, w1) - rd(t1, h1, w0), ww, rd(t1, h1, w0));
    float c0 = fmaf(c01 - c00, wh, c00);
    float c1 = fmaf(c11 - c10, wh, c10);
    out_ndhwc[idx] = __float2bfloat16(fmaf(c1 - c0, wt, c0));
}

// Dedicated in_t == out_t BF16x8 (uint4) spatial bilinear kernel: 4x global_load_b128 + 1x global_store_b128,
// zero 64-bit / %, 100% bit-exact with scalar trilinear when in_t == out_t.
__global__ __launch_bounds__(256)
void k_trilinear_upsample3d_ndhwc_spatial_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ out_vec,
    int32_t in_h, int32_t in_w,
    int32_t out_h, int32_t out_w,
    int32_t c_vec,
    uint32_t out_w_cvec,
    float scale_h, float scale_w,
    FastDivmod fd_c_vec)
{
    const uint32_t x_idx = blockIdx.x * 256u + threadIdx.x;
    if (x_idx >= out_w_cvec) return;
    const int32_t oh = static_cast<int32_t>(blockIdx.y);
    const int32_t bt = static_cast<int32_t>(blockIdx.z);

    uint32_t ow_u = 0u, cv = 0u;
    fd_c_vec.divmod(x_idx, ow_u, cv);

    int32_t h0, h1, w0, w1;
    float wh, ww;
    interp_axis_scaled(oh, in_h, out_h, scale_h, h0, h1, wh);
    interp_axis_scaled(static_cast<int32_t>(ow_u), in_w, out_w, scale_w, w0, w1, ww);

    const int64_t in_row_stride = static_cast<int64_t>(in_w) * c_vec;
    const uint4* in_bt = in_vec + static_cast<int64_t>(bt) * in_h * in_row_stride;
    const uint4* row0 = in_bt + static_cast<int64_t>(h0) * in_row_stride;
    const uint4* row1 = in_bt + static_cast<int64_t>(h1) * in_row_stride;

    const int64_t off_w0 = static_cast<int64_t>(w0) * c_vec + cv;
    const int64_t off_w1 = static_cast<int64_t>(w1) * c_vec + cv;
    const BF16x8 v00 = __builtin_bit_cast(BF16x8, row0[off_w0]);
    const BF16x8 v01 = __builtin_bit_cast(BF16x8, row0[off_w1]);
    const BF16x8 v10 = __builtin_bit_cast(BF16x8, row1[off_w0]);
    const BF16x8 v11 = __builtin_bit_cast(BF16x8, row1[off_w1]);

    BF16x8 ov{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float f00 = __bfloat162float(v00.v[i]);
        const float f01 = __bfloat162float(v01.v[i]);
        const float f10 = __bfloat162float(v10.v[i]);
        const float f11 = __bfloat162float(v11.v[i]);
        const float c00 = fmaf(f01 - f00, ww, f00);
        const float c01 = fmaf(f11 - f10, ww, f10);
        ov.v[i] = __float2bfloat16(fmaf(c01 - c00, wh, c00));
    }
    uint4* out_row = out_vec + (static_cast<int64_t>(bt) * out_h + oh) * static_cast<int64_t>(out_w) * c_vec;
    out_row[x_idx] = __builtin_bit_cast(uint4, ov);
}

// General in_t != out_t BF16x8 (uint4) trilinear kernel: 8x global_load_b128 + 1x global_store_b128.
__global__ __launch_bounds__(256)
void k_trilinear_upsample3d_ndhwc_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ out_vec,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t c_vec,
    uint32_t out_w_cvec,
    float scale_t, float scale_h, float scale_w,
    FastDivmod fd_out_t,
    FastDivmod fd_c_vec)
{
    const uint32_t x_idx = blockIdx.x * 256u + threadIdx.x;
    if (x_idx >= out_w_cvec) return;
    const int32_t oh = static_cast<int32_t>(blockIdx.y);
    const uint32_t bt = blockIdx.z;

    uint32_t b_u = 0u, ot_u = 0u;
    fd_out_t.divmod(bt, b_u, ot_u);
    uint32_t ow_u = 0u, cv = 0u;
    fd_c_vec.divmod(x_idx, ow_u, cv);

    int32_t t0, t1, h0, h1, w0, w1;
    float wt, wh, ww;
    interp_axis_scaled(static_cast<int32_t>(ot_u), in_t, out_t, scale_t, t0, t1, wt);
    interp_axis_scaled(oh, in_h, out_h, scale_h, h0, h1, wh);
    interp_axis_scaled(static_cast<int32_t>(ow_u), in_w, out_w, scale_w, w0, w1, ww);

    const int64_t in_row_stride = static_cast<int64_t>(in_w) * c_vec;
    const int64_t in_frame_stride = static_cast<int64_t>(in_h) * in_row_stride;
    const uint4* in_b = in_vec + static_cast<int64_t>(b_u) * in_t * in_frame_stride;
    const uint4* r00 = in_b + static_cast<int64_t>(t0) * in_frame_stride + static_cast<int64_t>(h0) * in_row_stride;
    const uint4* r01 = in_b + static_cast<int64_t>(t0) * in_frame_stride + static_cast<int64_t>(h1) * in_row_stride;
    const uint4* r10 = in_b + static_cast<int64_t>(t1) * in_frame_stride + static_cast<int64_t>(h0) * in_row_stride;
    const uint4* r11 = in_b + static_cast<int64_t>(t1) * in_frame_stride + static_cast<int64_t>(h1) * in_row_stride;

    const int64_t off_w0 = static_cast<int64_t>(w0) * c_vec + cv;
    const int64_t off_w1 = static_cast<int64_t>(w1) * c_vec + cv;
    const BF16x8 v000 = __builtin_bit_cast(BF16x8, r00[off_w0]);
    const BF16x8 v001 = __builtin_bit_cast(BF16x8, r00[off_w1]);
    const BF16x8 v010 = __builtin_bit_cast(BF16x8, r01[off_w0]);
    const BF16x8 v011 = __builtin_bit_cast(BF16x8, r01[off_w1]);
    const BF16x8 v100 = __builtin_bit_cast(BF16x8, r10[off_w0]);
    const BF16x8 v101 = __builtin_bit_cast(BF16x8, r10[off_w1]);
    const BF16x8 v110 = __builtin_bit_cast(BF16x8, r11[off_w0]);
    const BF16x8 v111 = __builtin_bit_cast(BF16x8, r11[off_w1]);

    BF16x8 ov{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float c00 = fmaf(__bfloat162float(v001.v[i]) - __bfloat162float(v000.v[i]), ww, __bfloat162float(v000.v[i]));
        const float c01 = fmaf(__bfloat162float(v011.v[i]) - __bfloat162float(v010.v[i]), ww, __bfloat162float(v010.v[i]));
        const float c10 = fmaf(__bfloat162float(v101.v[i]) - __bfloat162float(v100.v[i]), ww, __bfloat162float(v100.v[i]));
        const float c11 = fmaf(__bfloat162float(v111.v[i]) - __bfloat162float(v110.v[i]), ww, __bfloat162float(v110.v[i]));
        const float c0 = fmaf(c01 - c00, wh, c00);
        const float c1 = fmaf(c11 - c10, wh, c10);
        ov.v[i] = __float2bfloat16(fmaf(c1 - c0, wt, c0));
    }
    uint4* out_row = out_vec + (static_cast<int64_t>(bt) * out_h + oh) * static_cast<int64_t>(out_w) * c_vec;
    out_row[x_idx] = __builtin_bit_cast(uint4, ov);
}

__global__ __launch_bounds__(256)
void k_pixel_shuffle_2x_ndhwc(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    __hip_bfloat16* __restrict__ out_ndhwc,
    int32_t batch, int32_t t, int32_t h, int32_t w, int32_t out_channels)
{
    int32_t out_h = h * 2;
    int32_t out_w = w * 2;
    int64_t out_thw = static_cast<int64_t>(t) * out_h * out_w;
    int64_t total = static_cast<int64_t>(batch) * out_thw * out_channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % out_channels);
    int64_t sp_b = idx / out_channels;
    int32_t b = static_cast<int32_t>(sp_b / out_thw);
    int64_t sp = sp_b % out_thw;
    int32_t ow = static_cast<int32_t>(sp % out_w);
    int64_t th = sp / out_w;
    int32_t oh = static_cast<int32_t>(th % out_h);
    int32_t ti = static_cast<int32_t>(th / out_h);

    int32_t hi = oh >> 1;
    int32_t wi = ow >> 1;
    int32_t sub = ((oh & 1) << 1) | (ow & 1);
    int32_t in_c = out_channels * 4;
    int64_t src_idx = (((static_cast<int64_t>(b) * t + ti) * h + hi) * w + wi) * in_c + c * 4 + sub;
    out_ndhwc[idx] = in_ndhwc[src_idx];
}

// BF16x8 (uint4) 2x spatial PixelShuffle: 4x global_load_b128 -> 4x8 in-register permute -> 4x global_store_b128.
__global__ __launch_bounds__(256)
void k_pixel_shuffle_2x_ndhwc_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ out_vec,
    int32_t h, int32_t w, int32_t c_vec,
    uint32_t w_cvec,
    FastDivmod fd_c_vec)
{
    const uint32_t x_idx = blockIdx.x * 256u + threadIdx.x;
    if (x_idx >= w_cvec) return;
    const int32_t hi = static_cast<int32_t>(blockIdx.y);
    const int32_t bt = static_cast<int32_t>(blockIdx.z);

    uint32_t wi_u = 0u, cv = 0u;
    fd_c_vec.divmod(x_idx, wi_u, cv);

    const int64_t in_base = ((static_cast<int64_t>(bt) * h + hi) * w + static_cast<int64_t>(wi_u)) *
                            (static_cast<int64_t>(c_vec) * 4) + static_cast<int64_t>(cv) * 4;
    const uint4 a0 = in_vec[in_base + 0];
    const uint4 a1 = in_vec[in_base + 1];
    const uint4 a2 = in_vec[in_base + 2];
    const uint4 a3 = in_vec[in_base + 3];

    const uint4 o0 = make_uint4(
        pack_lo16_pair(a0.x, a0.z), pack_lo16_pair(a1.x, a1.z),
        pack_lo16_pair(a2.x, a2.z), pack_lo16_pair(a3.x, a3.z));
    const uint4 o1 = make_uint4(
        pack_hi16_pair(a0.x, a0.z), pack_hi16_pair(a1.x, a1.z),
        pack_hi16_pair(a2.x, a2.z), pack_hi16_pair(a3.x, a3.z));
    const uint4 o2 = make_uint4(
        pack_lo16_pair(a0.y, a0.w), pack_lo16_pair(a1.y, a1.w),
        pack_lo16_pair(a2.y, a2.w), pack_lo16_pair(a3.y, a3.w));
    const uint4 o3 = make_uint4(
        pack_hi16_pair(a0.y, a0.w), pack_hi16_pair(a1.y, a1.w),
        pack_hi16_pair(a2.y, a2.w), pack_hi16_pair(a3.y, a3.w));

    const int32_t out_h = h * 2;
    const int64_t out_row_stride = static_cast<int64_t>(w * 2) * c_vec;
    uint4* out_row0 = out_vec + (static_cast<int64_t>(bt) * out_h + (hi * 2)) * out_row_stride;
    uint4* out_row1 = out_row0 + out_row_stride;
    const int64_t col0 = static_cast<int64_t>(wi_u * 2u) * c_vec + cv;
    const int64_t col1 = col0 + c_vec;
    out_row0[col0] = o0;
    out_row0[col1] = o1;
    out_row1[col0] = o2;
    out_row1[col1] = o3;
}

__global__ __launch_bounds__(256)
void k_residual_add_slab_ndhwc(
    __hip_bfloat16* __restrict__ dst_clip_ndhwc,
    const __hip_bfloat16* __restrict__ delta_slab_ndhwc,
    int32_t t_dst_offset,
    int32_t t_slab_offset,
    int32_t t_len,
    int32_t clip_t,
    int32_t slab_t,
    int32_t h, int32_t w, int32_t channels)
{
    (void)clip_t;
    (void)slab_t;
    int64_t hw_c = static_cast<int64_t>(h) * w * channels;
    int64_t total = static_cast<int64_t>(t_len) * hw_c;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int64_t dst_idx = static_cast<int64_t>(t_dst_offset) * hw_c + idx;
    int64_t src_idx = static_cast<int64_t>(t_slab_offset) * hw_c + idx;
    float v = __bfloat162float(dst_clip_ndhwc[dst_idx]) + __bfloat162float(delta_slab_ndhwc[src_idx]);
    dst_clip_ndhwc[dst_idx] = __float2bfloat16(v);
}

__global__ __launch_bounds__(256)
void k_residual_add_slab_ndhwc_vec8(
    uint4* __restrict__ dst_vec,
    const uint4* __restrict__ src_vec,
    int64_t total_vec)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    const BF16x8 dv = __builtin_bit_cast(BF16x8, dst_vec[idx]);
    const BF16x8 sv = __builtin_bit_cast(BF16x8, src_vec[idx]);
    BF16x8 ov{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ov.v[i] = __float2bfloat16(__bfloat162float(dv.v[i]) + __bfloat162float(sv.v[i]));
    }
    dst_vec[idx] = __builtin_bit_cast(uint4, ov);
}

__global__ __launch_bounds__(256)
void k_silu_bf16(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(fast_silu(__bfloat162float(src[idx])));
}

__global__ __launch_bounds__(256)
void k_silu_bf16_vec8(
    const uint4* __restrict__ src_vec,
    uint4* __restrict__ dst_vec,
    int64_t n_vec)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;
    const BF16x8 sv = __builtin_bit_cast(BF16x8, src_vec[idx]);
    BF16x8 dv{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dv.v[i] = __float2bfloat16(fast_silu(__bfloat162float(sv.v[i])));
    }
    dst_vec[idx] = __builtin_bit_cast(uint4, dv);
}

} // namespace

void launch_latent_SecondNorm_ncthw_to_ndhwc(
    const float* in_ncthw,
    const float* mean_c,
    const float* std_c,
    __hip_bfloat16* out_ndhwc,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_latent_second_norm_ncthw_to_ndhwc, grid, block, 0, stream,
                       in_ncthw, mean_c, std_c, out_ndhwc, batch, channels, t, h, w);
}

void launch_latent_denorm_ndhwc_to_ncthw(
    const __hip_bfloat16* in_ndhwc,
    const float* mean_c,
    const float* std_c,
    float* out_ncthw,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_latent_denorm_ndhwc_to_ncthw, grid, block, 0, stream,
                       in_ndhwc, mean_c, std_c, out_ncthw, batch, channels, t, h, w);
}

void launch_group_norm_stats_ndhwc(
    const __hip_bfloat16* x_ndhwc,
    float* group_sum,
    float* group_sq_sum,
    int32_t batch, int32_t t, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups,
    hipStream_t stream,
    bool accumulate)
{
    int32_t total_bg = batch * num_groups;
    if (total_bg <= 0) return;
    if (!accumulate) {
        (void)hipMemsetAsync(group_sum, 0, static_cast<size_t>(total_bg) * sizeof(float), stream);
        (void)hipMemsetAsync(group_sq_sum, 0, static_cast<size_t>(total_bg) * sizeof(float), stream);
    }
    if (t <= 0 || h <= 0 || w <= 0) return;
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int32_t c_per_g = channels / num_groups;
    int64_t group_elems = thw * c_per_g;
    if ((channels & 7) == 0 && (c_per_g & 7) == 0 && is_aligned_16b(x_ndhwc) &&
        (group_elems >> 3) > 0 && (group_elems >> 3) <= 0x7FFFFFFFLL && total_bg <= 65535) {
        int64_t group_vecs = group_elems >> 3;
        uint32_t chunks = static_cast<uint32_t>(std::min<int64_t>(128, (group_vecs + 255) / 256));
        dim3 block(256);
        dim3 grid(chunks, static_cast<uint32_t>(total_bg));
        hipLaunchKernelGGL(
            k_group_norm_stats_ndhwc_vec8, grid, block, 0, stream,
            reinterpret_cast<const uint4*>(x_ndhwc), group_sum, group_sq_sum,
            batch, thw, channels >> 3, num_groups,
            FastDivmod::make(static_cast<uint32_t>(num_groups)),
            FastDivmod::make(static_cast<uint32_t>(c_per_g >> 3)));
        return;
    }
    uint32_t chunks = static_cast<uint32_t>(std::min<int64_t>(128, (group_elems + 255) / 256));
    dim3 block(256);
    dim3 grid(chunks, static_cast<uint32_t>(total_bg));
    hipLaunchKernelGGL(k_group_norm_stats_ndhwc, grid, block, 0, stream,
                       x_ndhwc, group_sum, group_sq_sum, batch, t, h, w, channels, num_groups);
}

void launch_group_norm_finalize_stats(
    const float* group_sum,
    const float* group_sq_sum,
    float* out_mean,
    float* out_rstd,
    int32_t batch, int32_t num_groups,
    int64_t elems_per_group, float eps,
    hipStream_t stream)
{
    int32_t total_bg = batch * num_groups;
    if (total_bg <= 0) return;
    dim3 block(64);
    dim3 grid(static_cast<uint32_t>((total_bg + 63) / 64));
    hipLaunchKernelGGL(k_group_norm_finalize_stats, grid, block, 0, stream,
                       group_sum, group_sq_sum, out_mean, out_rstd, total_bg, elems_per_group, eps);
}

void launch_precompute_mod_gn_affine_bf16(
    const __hip_bfloat16* norm_weight,
    const __hip_bfloat16* norm_bias,
    const __hip_bfloat16* mod_scale,
    const __hip_bfloat16* mod_shift,
    __hip_bfloat16* out_eff_weight,
    __hip_bfloat16* out_eff_bias,
    int32_t channels,
    hipStream_t stream)
{
    if (channels <= 0) return;
    const dim3 block(256);
    const dim3 grid(static_cast<uint32_t>((channels + 255) / 256));
    hipLaunchKernelGGL(
        k_precompute_mod_gn_affine_bf16, grid, block, 0, stream,
        norm_weight, norm_bias, mod_scale, mod_shift, out_eff_weight, out_eff_bias, channels);
}

void launch_fused_group_norm_mod_silu_ndhwc(
    const __hip_bfloat16* x_ndhwc_slab,
    const __hip_bfloat16* norm_weight,
    const __hip_bfloat16* norm_bias,
    const float* clip_mean,
    const float* clip_rstd,
    const __hip_bfloat16* mod_scale,
    const __hip_bfloat16* mod_shift,
    __hip_bfloat16* out_ndhwc_slab,
    int32_t batch, int32_t t_slab, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t_slab * h * w * channels;
    if (total <= 0) return;
    const int32_t c_per_g = channels / num_groups;
    const int64_t total_per_batch_vec = static_cast<int64_t>(t_slab) * h * w * (channels >> 3);
    const bool aligned_base =
        is_aligned_16b(x_ndhwc_slab) && is_aligned_16b(norm_weight) &&
        is_aligned_16b(norm_bias) && is_aligned_16b(out_ndhwc_slab) &&
        (!mod_scale || is_aligned_16b(mod_scale)) &&
        (!mod_scale || !mod_shift || is_aligned_16b(mod_shift));
    if ((channels & 7) == 0 && (c_per_g & 7) == 0 && aligned_base &&
        total_per_batch_vec > 0 && total_per_batch_vec <= 0x7FFFFFFFLL && batch <= 65535) {
        const dim3 block(256);
        const dim3 grid(static_cast<uint32_t>((total_per_batch_vec + 255) / 256), static_cast<uint32_t>(batch));
        const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(channels >> 3));
        const FastDivmod fd_c_per_g_vec = FastDivmod::make(static_cast<uint32_t>(c_per_g >> 3));
        const uint32_t per_b_u = static_cast<uint32_t>(total_per_batch_vec);
        if (!mod_scale) {
            hipLaunchKernelGGL(
                (k_fused_group_norm_mod_silu_ndhwc_vec8<false, false>), grid, block, 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc_slab),
                reinterpret_cast<const uint4*>(norm_weight),
                reinterpret_cast<const uint4*>(norm_bias),
                clip_mean, clip_rstd, nullptr, nullptr,
                reinterpret_cast<uint4*>(out_ndhwc_slab),
                per_b_u, num_groups, fd_c_vec, fd_c_per_g_vec);
        } else if (!mod_shift) {
            hipLaunchKernelGGL(
                (k_fused_group_norm_mod_silu_ndhwc_vec8<true, false>), grid, block, 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc_slab),
                reinterpret_cast<const uint4*>(norm_weight),
                reinterpret_cast<const uint4*>(norm_bias),
                clip_mean, clip_rstd,
                reinterpret_cast<const uint4*>(mod_scale), nullptr,
                reinterpret_cast<uint4*>(out_ndhwc_slab),
                per_b_u, num_groups, fd_c_vec, fd_c_per_g_vec);
        } else {
            hipLaunchKernelGGL(
                (k_fused_group_norm_mod_silu_ndhwc_vec8<true, true>), grid, block, 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc_slab),
                reinterpret_cast<const uint4*>(norm_weight),
                reinterpret_cast<const uint4*>(norm_bias),
                clip_mean, clip_rstd,
                reinterpret_cast<const uint4*>(mod_scale),
                reinterpret_cast<const uint4*>(mod_shift),
                reinterpret_cast<uint4*>(out_ndhwc_slab),
                per_b_u, num_groups, fd_c_vec, fd_c_per_g_vec);
        }
        return;
    }
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_fused_group_norm_mod_silu_ndhwc, grid, block, 0, stream,
                       x_ndhwc_slab, norm_weight, norm_bias, clip_mean, clip_rstd,
                       mod_scale, mod_shift, out_ndhwc_slab, batch, t_slab, h, w, channels, num_groups);
}

void launch_im2col3d_bf16_tile(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* col_out,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_in,
    int32_t k_t, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start, int32_t num_rows,
    hipStream_t stream)
{
    int32_t k_spatial = k_t * k_h * k_w;
    int64_t total = static_cast<int64_t>(num_rows) * k_spatial * c_in;
    if (total <= 0) return;

    const bool aligned_16b =
        ((reinterpret_cast<uintptr_t>(in_ndhwc) & 0xFu) == 0u) &&
        ((reinterpret_cast<uintptr_t>(col_out) & 0xFu) == 0u);
    if ((c_in % 8 == 0) && aligned_16b && k_spatial <= 65535) {
        dim3 block(64);
        dim3 grid(static_cast<uint32_t>(num_rows), static_cast<uint32_t>(k_spatial));
        hipLaunchKernelGGL(
            k_im2col3d_bf16_tile_vec8, grid, block, 0, stream,
            reinterpret_cast<const uint4*>(in_ndhwc),
            reinterpret_cast<uint4*>(col_out),
            t_slab, h, w, c_in / 8,
            k_spatial, k_h, k_w,
            pad_t, pad_h, pad_w, row_start);
        return;
    }

    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_im2col3d_bf16_tile, grid, block, 0, stream,
                       in_ndhwc, col_out, t_slab, h, w, c_in,
                       k_t, k_h, k_w, pad_t, pad_h, pad_w, row_start, num_rows);
}

void launch_temporal_dwconv_ndhwc(
    const __hip_bfloat16* in_ndhwc_slab,
    const __hip_bfloat16* dw_weight,
    const __hip_bfloat16* dw_bias,
    __hip_bfloat16* out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t k_t,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t_valid_len * h * w * channels;
    if (total <= 0) return;
    const int64_t hw_cvec = static_cast<int64_t>(h) * w * (channels >> 3);
    if ((channels & 7) == 0 && is_aligned_16b(in_ndhwc_slab) && is_aligned_16b(out_ndhwc_valid) &&
        (!dw_bias || is_aligned_16b(dw_bias)) &&
        hw_cvec > 0 && hw_cvec <= 0x7FFFFFFFLL && t_valid_len <= 65535 && batch <= 65535) {
        const dim3 block(256);
        const dim3 grid(static_cast<uint32_t>((hw_cvec + 255) / 256),
                        static_cast<uint32_t>(t_valid_len),
                        static_cast<uint32_t>(batch));
        const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(channels >> 3));
        if (dw_bias) {
            hipLaunchKernelGGL(
                k_temporal_dwconv_ndhwc_vec8<true>, grid, block, 0, stream,
                reinterpret_cast<const uint4*>(in_ndhwc_slab), dw_weight,
                reinterpret_cast<const uint4*>(dw_bias),
                reinterpret_cast<uint4*>(out_ndhwc_valid),
                t_slab, t_valid_offset, t_valid_len, static_cast<uint32_t>(hw_cvec), k_t, fd_c_vec);
        } else {
            hipLaunchKernelGGL(
                k_temporal_dwconv_ndhwc_vec8<false>, grid, block, 0, stream,
                reinterpret_cast<const uint4*>(in_ndhwc_slab), dw_weight,
                nullptr,
                reinterpret_cast<uint4*>(out_ndhwc_valid),
                t_slab, t_valid_offset, t_valid_len, static_cast<uint32_t>(hw_cvec), k_t, fd_c_vec);
        }
        return;
    }
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_temporal_dwconv_ndhwc, grid, block, 0, stream,
                       in_ndhwc_slab, dw_weight, dw_bias, out_ndhwc_valid,
                       batch, t_slab, t_valid_offset, t_valid_len, h, w, channels, k_t);
}

void launch_fused_gn_silu_dwconv_ndhwc(
    const __hip_bfloat16* x_ndhwc_slab,
    const __hip_bfloat16* norm_weight,
    const __hip_bfloat16* norm_bias,
    const float* clip_mean,
    const float* clip_rstd,
    const __hip_bfloat16* dw_weight,
    const __hip_bfloat16* dw_bias,
    __hip_bfloat16* out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t num_groups, int32_t k_t,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(batch) * t_valid_len * h * w * channels;
    if (total <= 0) return;
    const int32_t c_per_g = channels / num_groups;
    const int64_t hw_cvec = static_cast<int64_t>(h) * w * (channels >> 3);
    if ((channels & 7) == 0 && (c_per_g & 7) == 0 &&
        is_aligned_16b(x_ndhwc_slab) && is_aligned_16b(norm_weight) && is_aligned_16b(norm_bias) &&
        is_aligned_16b(out_ndhwc_valid) && (!dw_bias || is_aligned_16b(dw_bias)) &&
        hw_cvec > 0 && hw_cvec <= 0x7FFFFFFFLL && t_valid_len <= 65535 && batch <= 65535) {
        const dim3 block(256);
        const dim3 grid(static_cast<uint32_t>((hw_cvec + 255) / 256),
                        static_cast<uint32_t>(t_valid_len),
                        static_cast<uint32_t>(batch));
        const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(channels >> 3));
        const FastDivmod fd_c_per_g_vec = FastDivmod::make(static_cast<uint32_t>(c_per_g >> 3));
        if (dw_bias) {
            hipLaunchKernelGGL(
                k_fused_gn_silu_dwconv_ndhwc_vec8<true>, grid, block, 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc_slab),
                reinterpret_cast<const uint4*>(norm_weight),
                reinterpret_cast<const uint4*>(norm_bias),
                clip_mean, clip_rstd, dw_weight,
                reinterpret_cast<const uint4*>(dw_bias),
                reinterpret_cast<uint4*>(out_ndhwc_valid),
                t_slab, t_valid_offset, t_valid_len, static_cast<uint32_t>(hw_cvec),
                num_groups, k_t, fd_c_vec, fd_c_per_g_vec);
        } else {
            hipLaunchKernelGGL(
                k_fused_gn_silu_dwconv_ndhwc_vec8<false>, grid, block, 0, stream,
                reinterpret_cast<const uint4*>(x_ndhwc_slab),
                reinterpret_cast<const uint4*>(norm_weight),
                reinterpret_cast<const uint4*>(norm_bias),
                clip_mean, clip_rstd, dw_weight,
                nullptr,
                reinterpret_cast<uint4*>(out_ndhwc_valid),
                t_slab, t_valid_offset, t_valid_len, static_cast<uint32_t>(hw_cvec),
                num_groups, k_t, fd_c_vec, fd_c_per_g_vec);
        }
        return;
    }
    const dim3 block(256);
    const dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_fused_gn_silu_dwconv_ndhwc, grid, block, 0, stream,
                       x_ndhwc_slab, norm_weight, norm_bias, clip_mean, clip_rstd,
                       dw_weight, dw_bias, out_ndhwc_valid,
                       batch, t_slab, t_valid_offset, t_valid_len,
                       h, w, channels, num_groups, k_t);
}

void launch_trilinear_upsample3d_ndhwc(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* out_ndhwc,
    int32_t batch,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t channels,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * out_t * out_h * out_w * channels;
    if (total <= 0) return;
    const int32_t c_vec = channels >> 3;
    const int64_t out_w_cvec = static_cast<int64_t>(out_w) * c_vec;
    const int64_t bt_total = static_cast<int64_t>(batch) * out_t;
    if ((channels & 7) == 0 && is_aligned_16b(in_ndhwc) && is_aligned_16b(out_ndhwc) &&
        out_w_cvec > 0 && out_w_cvec <= 0x7FFFFFFFLL && out_h <= 65535 && bt_total <= 65535) {
        const dim3 block(256);
        const dim3 grid(static_cast<uint32_t>((out_w_cvec + 255) / 256),
                        static_cast<uint32_t>(out_h),
                        static_cast<uint32_t>(bt_total));
        const float scale_h = static_cast<float>(in_h) / static_cast<float>(out_h);
        const float scale_w = static_cast<float>(in_w) / static_cast<float>(out_w);
        const FastDivmod fd_c_vec = FastDivmod::make(static_cast<uint32_t>(c_vec));
        if (in_t == out_t) {
            hipLaunchKernelGGL(
                k_trilinear_upsample3d_ndhwc_spatial_vec8, grid, block, 0, stream,
                reinterpret_cast<const uint4*>(in_ndhwc), reinterpret_cast<uint4*>(out_ndhwc),
                in_h, in_w, out_h, out_w, c_vec, static_cast<uint32_t>(out_w_cvec),
                scale_h, scale_w, fd_c_vec);
        } else {
            const float scale_t = static_cast<float>(in_t) / static_cast<float>(out_t);
            hipLaunchKernelGGL(
                k_trilinear_upsample3d_ndhwc_vec8, grid, block, 0, stream,
                reinterpret_cast<const uint4*>(in_ndhwc), reinterpret_cast<uint4*>(out_ndhwc),
                in_t, in_h, in_w, out_t, out_h, out_w, c_vec, static_cast<uint32_t>(out_w_cvec),
                scale_t, scale_h, scale_w,
                FastDivmod::make(static_cast<uint32_t>(out_t)), fd_c_vec);
        }
        return;
    }
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_trilinear_upsample3d_ndhwc, grid, block, 0, stream,
                       in_ndhwc, out_ndhwc, batch, in_t, in_h, in_w, out_t, out_h, out_w, channels);
}

void launch_pixel_shuffle_2x_ndhwc(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* out_ndhwc,
    int32_t batch, int32_t t, int32_t h, int32_t w, int32_t out_channels,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * (h * 2) * (w * 2) * out_channels;
    if (total <= 0) return;
    const int32_t c_vec = out_channels >> 3;
    const int64_t w_cvec = static_cast<int64_t>(w) * c_vec;
    const int64_t bt_total = static_cast<int64_t>(batch) * t;
    if ((out_channels & 7) == 0 && is_aligned_16b(in_ndhwc) && is_aligned_16b(out_ndhwc) &&
        w_cvec > 0 && w_cvec <= 0x7FFFFFFFLL && h <= 65535 && bt_total <= 65535) {
        const dim3 block(256);
        const dim3 grid(static_cast<uint32_t>((w_cvec + 255) / 256),
                        static_cast<uint32_t>(h),
                        static_cast<uint32_t>(bt_total));
        hipLaunchKernelGGL(
            k_pixel_shuffle_2x_ndhwc_vec8, grid, block, 0, stream,
            reinterpret_cast<const uint4*>(in_ndhwc), reinterpret_cast<uint4*>(out_ndhwc),
            h, w, c_vec, static_cast<uint32_t>(w_cvec),
            FastDivmod::make(static_cast<uint32_t>(c_vec)));
        return;
    }
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_pixel_shuffle_2x_ndhwc, grid, block, 0, stream,
                       in_ndhwc, out_ndhwc, batch, t, h, w, out_channels);
}

void launch_residual_add_slab_ndhwc(
    __hip_bfloat16* dst_clip_ndhwc,
    const __hip_bfloat16* delta_slab_ndhwc,
    int32_t t_dst_offset,
    int32_t t_slab_offset,
    int32_t t_len,
    int32_t clip_t,
    int32_t slab_t,
    int32_t h, int32_t w, int32_t channels,
    hipStream_t stream)
{
    int64_t hw_c = static_cast<int64_t>(h) * w * channels;
    int64_t total = static_cast<int64_t>(t_len) * hw_c;
    if (total <= 0) return;
    if ((hw_c & 7LL) == 0LL && is_aligned_16b(dst_clip_ndhwc) && is_aligned_16b(delta_slab_ndhwc)) {
        const int64_t hw_cvec = hw_c >> 3;
        const int64_t total_vec = static_cast<int64_t>(t_len) * hw_cvec;
        uint4* dst_vec = reinterpret_cast<uint4*>(dst_clip_ndhwc) + static_cast<int64_t>(t_dst_offset) * hw_cvec;
        const uint4* src_vec = reinterpret_cast<const uint4*>(delta_slab_ndhwc) + static_cast<int64_t>(t_slab_offset) * hw_cvec;
        dim3 block(256);
        dim3 grid(static_cast<uint32_t>((total_vec + 255) / 256));
        hipLaunchKernelGGL(k_residual_add_slab_ndhwc_vec8, grid, block, 0, stream,
                           dst_vec, src_vec, total_vec);
        return;
    }
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_residual_add_slab_ndhwc, grid, block, 0, stream,
                       dst_clip_ndhwc, delta_slab_ndhwc, t_dst_offset, t_slab_offset,
                       t_len, clip_t, slab_t, h, w, channels);
}

void launch_repack_conv3d_weight_oikdhw_to_ok(
    const __hip_bfloat16* w_oikdhw,
    __hip_bfloat16* w_ok_ndhwc_order,
    int32_t c_out, int32_t c_in, int32_t k_t, int32_t k_h, int32_t k_w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(c_out) * c_in * k_t * k_h * k_w;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_repack_conv3d_weight_oikdhw_to_ok, grid, block, 0, stream,
                       w_oikdhw, w_ok_ndhwc_order, c_out, c_in, k_t, k_h, k_w);
}

void launch_silu_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    if ((numel & 7LL) == 0LL && is_aligned_16b(src) && is_aligned_16b(dst)) {
        const int64_t n_vec = numel >> 3;
        dim3 block(256);
        dim3 grid(static_cast<uint32_t>((n_vec + 255) / 256));
        hipLaunchKernelGGL(k_silu_bf16_vec8, grid, block, 0, stream,
                           reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), n_vec);
        return;
    }
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_silu_bf16, grid, block, 0, stream, src, dst, numel);
}

} // namespace r9700::upscaler_3d::kernels

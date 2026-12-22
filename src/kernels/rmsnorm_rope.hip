#include "r9700/kernels.hpp"
#include "kernels/attn_common.hpp"

#include <algorithm>
#include <cstdio>

namespace r9700::kernels {

namespace {

constexpr float kInv127 = 1.0f / 127.0f;

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float inv = __builtin_amdgcn_rcpf(x);
    inv = inv * fmaf(-x, inv, 2.0f);
    inv = inv * fmaf(-x, inv, 2.0f);
    return inv;
}

__device__ __forceinline__ float unpack_bf16x2_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float unpack_bf16x2_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_round_f32(float x) {
    uint32_t u = __float_as_uint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint2 pack_8xf32_to_i8_u2(const float (&v)[8], float inv_qs) {
    uint32_t lo =
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[0] * inv_qs)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[1] * inv_qs))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[2] * inv_qs))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[3] * inv_qs))) << 24);
    uint32_t hi =
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[4] * inv_qs)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[5] * inv_qs))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[6] * inv_qs))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(v[7] * inv_qs))) << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ float row16_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    return v;
}

__device__ __forceinline__ float row16_max(float v) {
    int b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0xfedcba98u, 0x76543210u, false, true)));
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v = row16_sum(v);
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return v;
}

__device__ __forceinline__ float perm_rope_partner(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x10ba9876u, 0xfedc5432u, false, true));
}

// R1-6: Vectorized BF16x8 (16B) norm weight preload into FP32 LDS when 16B-aligned, with scalar fallback.
__device__ __forceinline__ void load_bf16_128_to_lds(
    float (&dst)[128], const __hip_bfloat16* __restrict__ src, int32_t local_tid)
{
    if ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) {
        if (local_tid < 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(src + local_tid * 8);
            const int32_t base = local_tid * 8;
            dst[base + 0] = unpack_bf16x2_lo(raw.x);
            dst[base + 1] = unpack_bf16x2_hi(raw.x);
            dst[base + 2] = unpack_bf16x2_lo(raw.y);
            dst[base + 3] = unpack_bf16x2_hi(raw.y);
            dst[base + 4] = unpack_bf16x2_lo(raw.z);
            dst[base + 5] = unpack_bf16x2_hi(raw.z);
            dst[base + 6] = unpack_bf16x2_lo(raw.w);
            dst[base + 7] = unpack_bf16x2_hi(raw.w);
        }
    } else if (local_tid < 128) {
        dst[local_tid] = __bfloat162float(src[local_tid]);
    }
}

// R1-6 / R2-3: Vectorized BF16x8 (16B) norm weight preload into packed BF16x8 LDS (256 B total).
__device__ __forceinline__ void load_bf16_128_to_lds_pk(
    uint4 (&dst)[16], const __hip_bfloat16* __restrict__ src, int32_t local_tid)
{
    if (local_tid < 16) {
        if ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) {
            dst[local_tid] = *reinterpret_cast<const uint4*>(src + local_tid * 8);
        } else {
            const __hip_bfloat16* p = src + local_tid * 8;
            const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
            dst[local_tid] = make_uint4(
                static_cast<uint32_t>(u[0]) | (static_cast<uint32_t>(u[1]) << 16),
                static_cast<uint32_t>(u[2]) | (static_cast<uint32_t>(u[3]) << 16),
                static_cast<uint32_t>(u[4]) | (static_cast<uint32_t>(u[5]) << 16),
                static_cast<uint32_t>(u[6]) | (static_cast<uint32_t>(u[7]) << 16));
        }
    }
}

__device__ __forceinline__ void unpack_u4_bf16x8(uint4 raw, float (&v)[8]) {
    v[0] = unpack_bf16x2_lo(raw.x);
    v[1] = unpack_bf16x2_hi(raw.x);
    v[2] = unpack_bf16x2_lo(raw.y);
    v[3] = unpack_bf16x2_hi(raw.y);
    v[4] = unpack_bf16x2_lo(raw.z);
    v[5] = unpack_bf16x2_hi(raw.z);
    v[6] = unpack_bf16x2_lo(raw.w);
    v[7] = unpack_bf16x2_hi(raw.w);
}

__device__ __forceinline__ void apply_rmsnorm_rope_d128_r96_pk(
    float (&v)[8],
    uint4 nw_pk,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    int32_t sub,
    float eps)
{
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq += v[i] * v[i];
    }
    const float rstd = rsqrtf(row16_sum(sq) * (1.0f / 128.0f) + eps);
    v[0] = (v[0] * rstd) * unpack_bf16x2_lo(nw_pk.x);
    v[1] = (v[1] * rstd) * unpack_bf16x2_hi(nw_pk.x);
    v[2] = (v[2] * rstd) * unpack_bf16x2_lo(nw_pk.y);
    v[3] = (v[3] * rstd) * unpack_bf16x2_hi(nw_pk.y);
    v[4] = (v[4] * rstd) * unpack_bf16x2_lo(nw_pk.z);
    v[5] = (v[5] * rstd) * unpack_bf16x2_hi(nw_pk.z);
    v[6] = (v[6] * rstd) * unpack_bf16x2_lo(nw_pk.w);
    v[7] = (v[7] * rstd) * unpack_bf16x2_hi(nw_pk.w);

    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        const float sign = (sub < 6) ? -1.0f : 1.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float2 cv = *reinterpret_cast<const float2*>(cos_row + rbase + g * 2);
            const float2 sv = *reinterpret_cast<const float2*>(sin_row + rbase + g * 2);
            const float p0 = perm_rope_partner(v[g * 2 + 0]);
            v[g * 2 + 0] = v[g * 2 + 0] * cv.x + sign * p0 * sv.x;
            const float p1 = perm_rope_partner(v[g * 2 + 1]);
            v[g * 2 + 1] = v[g * 2 + 1] * cv.y + sign * p1 * sv.y;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Existing In-Place Kernels (R1-6: vectorized norm weight init, 0 global_inv)
// ---------------------------------------------------------------------------

// 100%-coalesced 16-byte (BF16x8) per-token kernel for D == 128, rot_dim == 96.
// 1 CTA (256 threads = 16 half-waves) processes 1 token `s` across all 2*H Q/K heads,
// caching cos/sin[48] and q_norm_w/k_norm_w[128] once in LDS.
__global__ __launch_bounds__(256, 4)
void qk_rmsnorm_rope_d128_r96_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    float eps)
{
    constexpr int32_t D = 128;
    constexpr int32_t HALF_ROT = 48;
    __shared__ float s_qw[128];
    __shared__ float s_kw[128];
    __shared__ float s_cos[48];
    __shared__ float s_sin[48];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 128) {
        load_bf16_128_to_lds(s_qw, q_norm_w, tid);
    } else {
        load_bf16_128_to_lds(s_kw, k_norm_w, tid - 128);
    }
    if (tid < 48) {
        s_cos[tid] = cos_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
        s_sin[tid] = sin_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
    }
    attn_detail::lds_barrier_gfx12();

    const int32_t half_wave_id = tid >> 4; // 0..15
    const int32_t sub = tid & 15;          // 0..15
    const int32_t d_base = sub * 8;        // 0..120
    const int32_t total_qk_heads = 2 * H;
    __hip_bfloat16* __restrict__ row_ptr = qkv_bf16 + static_cast<int64_t>(s) * (3 * H * D);

    float c_reg[8];
    float s_reg[8];
    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_reg[i] = s_cos[rbase + i];
            s_reg[i] = s_sin[rbase + i];
        }
    }

    for (int32_t qk_h = half_wave_id; qk_h < total_qk_heads; qk_h += 16) {
        const float* nw = (qk_h >= H) ? s_kw : s_qw;
        __hip_bfloat16* __restrict__ head_ptr = row_ptr + static_cast<int64_t>(qk_h) * D;

        const uint4 raw = *reinterpret_cast<const uint4*>(head_ptr + d_base);
        float v[8];
        unpack_u4_bf16x8(raw, v);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq += v[i] * v[i];
        }
        float rstd = rsqrtf(row16_sum(sq) * (1.0f / static_cast<float>(D)) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] * rstd) * nw[d_base + i];
        }

        if (sub < 12) {
            const float sign = (sub < 6) ? -1.0f : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = perm_rope_partner(v[i]);
                v[i] = v[i] * c_reg[i] + sign * p * s_reg[i];
            }
        }

        *reinterpret_cast<uint4*>(head_ptr + d_base) = attn_detail::pack_8xf32_to_bf16_u4(
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    }
}

// Model-agnostic general path for arbitrary D and rot_dim (1 wave per head, dynamic LDS).
__global__ __launch_bounds__(256)
void qk_rmsnorm_rope_general_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t rot_dim,
    float eps)
{
    extern __shared__ float smem[];
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    float* wave_buf = smem + wave_id * D;

    const int64_t total_qk_heads = 2LL * static_cast<int64_t>(H);
    const int64_t global_head_idx = static_cast<int64_t>(blockIdx.x) * 8LL + wave_id;
    const int64_t s = global_head_idx / total_qk_heads;
    const bool valid = (s < static_cast<int64_t>(S));
    __hip_bfloat16* __restrict__ head_ptr = nullptr;
    const __hip_bfloat16* __restrict__ nw = nullptr;
    if (valid) {
        const int32_t qk_h = static_cast<int32_t>(global_head_idx - s * total_qk_heads);
        nw = (qk_h >= H) ? k_norm_w : q_norm_w;
        const int64_t row_stride = 3LL * static_cast<int64_t>(H) * static_cast<int64_t>(D);
        head_ptr = qkv_bf16 + s * row_stride + static_cast<int64_t>(qk_h) * D;

        float sq = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float x = __bfloat162float(head_ptr[d]);
            wave_buf[d] = x;
            sq += x * x;
        }
        sq = wave32_sum(sq);
        float rstd = rsqrtf(sq * fast_rcp_f32(static_cast<float>(D)) + eps);

        for (int32_t d = lane; d < D; d += 32) {
            wave_buf[d] = (wave_buf[d] * rstd) * __bfloat162float(nw[d]);
        }
    }
    attn_detail::lds_barrier_gfx12();

    if (valid) {
        const int32_t half_rot = rot_dim >> 1;
        const float* __restrict__ cos_row = cos_f32 + s * half_rot;
        const float* __restrict__ sin_row = sin_f32 + s * half_rot;

        for (int32_t j = lane; j < half_rot; j += 32) {
            float x0 = wave_buf[j];
            float x1 = wave_buf[j + half_rot];
            float c = cos_row[j];
            float sn = sin_row[j];
            head_ptr[j] = __float2bfloat16(x0 * c - x1 * sn);
            head_ptr[j + half_rot] = __float2bfloat16(x0 * sn + x1 * c);
        }
        for (int32_t d = rot_dim + lane; d < D; d += 32) {
            head_ptr[d] = __float2bfloat16(wave_buf[d]);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void single_rmsnorm_rope_d128_r96_kernel(
    __hip_bfloat16* __restrict__ x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    float eps)
{
    constexpr int32_t D = 128;
    constexpr int32_t HALF_ROT = 48;
    __shared__ float s_nw[128];
    __shared__ float s_cos[48];
    __shared__ float s_sin[48];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    load_bf16_128_to_lds(s_nw, norm_w, tid);
    if (tid < 48) {
        s_cos[tid] = cos_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
        s_sin[tid] = sin_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
    }
    attn_detail::lds_barrier_gfx12();

    const int32_t half_wave_id = tid >> 4;
    const int32_t sub = tid & 15;
    const int32_t d_base = sub * 8;
    __hip_bfloat16* __restrict__ row_ptr = x_bf16 + static_cast<int64_t>(s) * row_stride_elems;

    float c_reg[8];
    float s_reg[8];
    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_reg[i] = s_cos[rbase + i];
            s_reg[i] = s_sin[rbase + i];
        }
    }

    for (int32_t h = half_wave_id; h < H; h += 16) {
        __hip_bfloat16* __restrict__ head_ptr = row_ptr + static_cast<int64_t>(h) * D;
        const uint4 raw = *reinterpret_cast<const uint4*>(head_ptr + d_base);
        float v[8];
        unpack_u4_bf16x8(raw, v);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq += v[i] * v[i];
        }
        float rstd = rsqrtf(row16_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] * rstd) * s_nw[d_base + i];
        }
        if (sub < 12) {
            const float sign = (sub < 6) ? -1.0f : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = perm_rope_partner(v[i]);
                v[i] = v[i] * c_reg[i] + sign * p * s_reg[i];
            }
        }
        *reinterpret_cast<uint4*>(head_ptr + d_base) = attn_detail::pack_8xf32_to_bf16_u4(
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    }
}

__global__ __launch_bounds__(256)
void single_rmsnorm_rope_general_kernel(
    __hip_bfloat16* __restrict__ x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t rot_dim,
    float eps)
{
    extern __shared__ float smem[];
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    float* wave_buf = smem + wave_id * D;

    const int64_t global_head_idx = static_cast<int64_t>(blockIdx.x) * 8LL + wave_id;
    const int64_t s = global_head_idx / static_cast<int64_t>(H);
    const bool valid = (s < static_cast<int64_t>(S));
    __hip_bfloat16* __restrict__ head_ptr = nullptr;
    if (valid) {
        const int32_t h = static_cast<int32_t>(global_head_idx - s * static_cast<int64_t>(H));
        head_ptr = x_bf16 + s * row_stride_elems + static_cast<int64_t>(h) * D;
        float sq = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float x = __bfloat162float(head_ptr[d]);
            wave_buf[d] = x;
            sq += x * x;
        }
        sq = wave32_sum(sq);
        float rstd = rsqrtf(sq * fast_rcp_f32(static_cast<float>(D)) + eps);
        for (int32_t d = lane; d < D; d += 32) {
            wave_buf[d] = (wave_buf[d] * rstd) * __bfloat162float(norm_w[d]);
        }
    }
    attn_detail::lds_barrier_gfx12();

    if (valid) {
        const int32_t half_rot = rot_dim >> 1;
        const float* __restrict__ cos_row = cos_f32 + s * half_rot;
        const float* __restrict__ sin_row = sin_f32 + s * half_rot;
        for (int32_t j = lane; j < half_rot; j += 32) {
            float x0 = wave_buf[j];
            float x1 = wave_buf[j + half_rot];
            float c = cos_row[j];
            float sn = sin_row[j];
            head_ptr[j] = __float2bfloat16(x0 * c - x1 * sn);
            head_ptr[j + half_rot] = __float2bfloat16(x0 * sn + x1 * c);
        }
        for (int32_t d = rot_dim + lane; d < D; d += 32) {
            head_ptr[d] = __float2bfloat16(wave_buf[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. R2-3 Fused Kernels (D == 128, rot_dim == 96, zero atomics, zero memset)
// ---------------------------------------------------------------------------

// 2a. Unchunked 1-pass Fused QK-RMSNorm + Split-Half RoPE + Q INT8 Quant (+ q_blk_mean) + K/V Partial Stats.
// Grid: (kStatChunks=128, H, 1), Block: 256 (16 half-waves x 16 lanes), LDS = 8,704 B <= 16 KiB.
// Processes Q, K, V in disjoint sequential loops within the CTA's [qb_begin, qb_end) slice so
// Q/K/V live ranges never overlap (VGPR <= 64 -> 16 waves/SIMD32, zero atomics, zero memset).
template <bool WriteQBlkMean>
__global__ __launch_bounds__(256, 4)
void qk_rmsnorm_rope_quant_stats_d128_r96_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    float* __restrict__ q_blk_mean,
    float* __restrict__ partial_ksum,
    float* __restrict__ partial_vmax,
    int32_t S,
    int32_t H,
    int32_t nq,
    int32_t qb_quant_start,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;           // 128
    constexpr int32_t HALF_ROT = 48;
    constexpr int32_t kSlots = attn_detail::kStatChunks; // 128

    __shared__ uint4 s_qw_pk[16];  // 256 B
    __shared__ uint4 s_kw_pk[16];  // 256 B
    __shared__ float s_red[16][D]; // 8,192 B (total LDS = 8,704 B)

    const int32_t slot  = static_cast<int32_t>(blockIdx.x);
    const int32_t h     = static_cast<int32_t>(blockIdx.y);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r = tid >> 4; // 0..15
    const int32_t sub   = tid & 15; // 0..15
    const int32_t col8  = sub * 8;  // 0, 8, ..., 120

    if (tid < 16) {
        load_bf16_128_to_lds_pk(s_qw_pk, q_norm_w, tid);
    } else if (tid < 32) {
        load_bf16_128_to_lds_pk(s_kw_pk, k_norm_w, tid - 16);
    }
    attn_detail::lds_barrier_gfx12();

    const int32_t qb_per_slot = (nq + kSlots - 1) / kSlots;
    const int32_t qb_begin    = min(nq, slot * qb_per_slot);
    const int32_t qb_end      = min(nq, qb_begin + qb_per_slot);
    const int64_t row_stride  = 3LL * static_cast<int64_t>(H) * D;

    // --- Phase 1: Q-RMSNorm + Split-Half RoPE -> BF16 round -> INT8 quant (+ optional q_blk_mean) ---
    {
        const int32_t qb_q_begin = max(qb_begin, qb_quant_start);
        const size_t  s_pad      = static_cast<size_t>(nq) * 64;
        const int64_t q_hd_off   = static_cast<int64_t>(h) * D + col8;

        for (int32_t qb = qb_q_begin; qb < qb_end; ++qb) {
            const int32_t t0 = qb * 64;
            if constexpr (WriteQBlkMean) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_red[sub_r][col8 + i] = 0.0f;
                }
            }

            #pragma nounroll
            for (int32_t pass = 0; pass < 4; ++pass) {
                const int32_t t = t0 + pass * 16 + sub_r;
                const size_t row_idx = static_cast<size_t>(h) * s_pad + static_cast<size_t>(t);
                if (t < S) {
                    const uint4 q_raw = *reinterpret_cast<const uint4*>(
                        qkv_bf16 + static_cast<int64_t>(t) * row_stride + q_hd_off);
                    float qv[8];
                    unpack_u4_bf16x8(q_raw, qv);
                    const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
                    const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
                    apply_rmsnorm_rope_d128_r96_pk(qv, s_qw_pk[sub], cos_row, sin_row, sub, eps);

                    float lmax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        qv[i] = bf16_round_f32(qv[i]);
                        if constexpr (WriteQBlkMean) {
                            s_red[sub_r][col8 + i] += qv[i];
                        }
                        lmax = fmaxf(lmax, fabsf(qv[i]));
                    }
                    const float rmax   = row16_max(lmax);
                    const float qs     = fmaxf(rmax * kInv127, 1e-12f);
                    const float inv_qs = fast_rcp_f32(qs);
                    if (sub == 0) {
                        q_scale[row_idx] = qs;
                    }
                    reinterpret_cast<uint2*>(q_i8 + row_idx * D)[sub] = pack_8xf32_to_i8_u2(qv, inv_qs);
                } else {
                    // Zero-pad Q tail rows [S, nq * 64) to match attn_preprocess_q_kernel exactly.
                    if (sub == 0) {
                        q_scale[row_idx] = 1e-12f;
                    }
                    reinterpret_cast<uint2*>(q_i8 + row_idx * D)[sub] = make_uint2(0u, 0u);
                }
            }

            if constexpr (WriteQBlkMean) {
                attn_detail::lds_barrier_gfx12();
                if (tid < D) {
                    float total = 0.0f;
                    #pragma unroll
                    for (int32_t r = 0; r < 16; ++r) {
                        total += s_red[r][tid];
                    }
                    const int32_t valid_len = max(0, min(64, S - t0));
                    const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
                    q_blk_mean[(static_cast<size_t>(h) * nq + qb) * D + tid] = total * inv_len;
                }
                attn_detail::lds_barrier_gfx12();
            }
        }
    }

    const int32_t t_begin = qb_begin * 64;
    const int32_t t_end   = min(S, qb_end * 64);

    // --- Phase 2: K-RMSNorm + Split-Half RoPE -> BF16x8 write-back + partial_ksum ---
    {
        float k_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int64_t k_hd_off = static_cast<int64_t>(H + h) * D + col8;
        #pragma nounroll
        for (int32_t t = t_begin + sub_r; t < t_end; t += 16) {
            __hip_bfloat16* __restrict__ k_ptr = qkv_bf16 + static_cast<int64_t>(t) * row_stride + k_hd_off;
            const uint4 k_raw = *reinterpret_cast<const uint4*>(k_ptr);
            float kv[8];
            unpack_u4_bf16x8(k_raw, kv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk(kv, s_kw_pk[sub], cos_row, sin_row, sub, eps);

            const uint4 k_pk = attn_detail::pack_8xf32_to_bf16_u4(
                kv[0], kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7]);
            *reinterpret_cast<uint4*>(k_ptr) = k_pk;

            k_acc[0] += unpack_bf16x2_lo(k_pk.x);
            k_acc[1] += unpack_bf16x2_hi(k_pk.x);
            k_acc[2] += unpack_bf16x2_lo(k_pk.y);
            k_acc[3] += unpack_bf16x2_hi(k_pk.y);
            k_acc[4] += unpack_bf16x2_lo(k_pk.z);
            k_acc[5] += unpack_bf16x2_hi(k_pk.z);
            k_acc[6] += unpack_bf16x2_lo(k_pk.w);
            k_acc[7] += unpack_bf16x2_hi(k_pk.w);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[sub_r][col8 + i] = k_acc[i];
        }
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float ks = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) {
                ks += s_red[r][tid];
            }
            partial_ksum[(static_cast<size_t>(slot) * H + h) * D + tid] = ks;
        }
    }

    // --- Phase 3: V absmax (read-only) -> partial_vmax ---
    {
        float v_amax[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int64_t v_hd_off = static_cast<int64_t>(2 * H + h) * D + col8;
        #pragma nounroll
        for (int32_t t = t_begin + sub_r; t < t_end; t += 16) {
            const uint4 v_raw = *reinterpret_cast<const uint4*>(
                qkv_bf16 + static_cast<int64_t>(t) * row_stride + v_hd_off);
            v_amax[0] = fmaxf(v_amax[0], fabsf(unpack_bf16x2_lo(v_raw.x)));
            v_amax[1] = fmaxf(v_amax[1], fabsf(unpack_bf16x2_hi(v_raw.x)));
            v_amax[2] = fmaxf(v_amax[2], fabsf(unpack_bf16x2_lo(v_raw.y)));
            v_amax[3] = fmaxf(v_amax[3], fabsf(unpack_bf16x2_hi(v_raw.y)));
            v_amax[4] = fmaxf(v_amax[4], fabsf(unpack_bf16x2_lo(v_raw.z)));
            v_amax[5] = fmaxf(v_amax[5], fabsf(unpack_bf16x2_hi(v_raw.z)));
            v_amax[6] = fmaxf(v_amax[6], fabsf(unpack_bf16x2_lo(v_raw.w)));
            v_amax[7] = fmaxf(v_amax[7], fabsf(unpack_bf16x2_hi(v_raw.w)));
        }
        attn_detail::lds_barrier_gfx12();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[sub_r][col8 + i] = v_amax[i];
        }
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vm = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) {
                vm = fmaxf(vm, s_red[r][tid]);
            }
            partial_vmax[(static_cast<size_t>(slot) * H + h) * D + tid] = vm;
        }
    }
}

// 2b. Q-Chunked Sub-pass Q: 1-pass Fused Q-RMSNorm + Split-Half RoPE + INT8 Quant (+ optional q_blk_mean).
// Reads q_bf16 read-only, writes q_ws.{q_i8, q_scale, q_blk_mean} directly.
// Grid: (nq, H, 1), Block: 256, LDS <= 8,448 B.
template <bool WriteQBlkMean>
__global__ __launch_bounds__(256, 4)
void single_q_rmsnorm_rope_quant_d128_r96_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    float* __restrict__ q_blk_mean,
    int32_t S_q,
    int32_t nq,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    constexpr int32_t HALF_ROT = 48;

    __shared__ uint4 s_qw_pk[16];
    __shared__ float s_red[WriteQBlkMean ? 16 : 1][D];

    const int32_t qb    = static_cast<int32_t>(blockIdx.x);
    const int32_t h     = static_cast<int32_t>(blockIdx.y);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r = tid >> 4;
    const int32_t sub   = tid & 15;
    const int32_t col8  = sub * 8;

    load_bf16_128_to_lds_pk(s_qw_pk, q_norm_w, tid);
    if constexpr (WriteQBlkMean) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[sub_r][col8 + i] = 0.0f;
        }
    }
    attn_detail::lds_barrier_gfx12();

    const int32_t t0     = qb * 64;
    const size_t  s_pad  = static_cast<size_t>(nq) * 64;
    const int64_t hd_off = static_cast<int64_t>(h) * D + col8;

    #pragma nounroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t t = t0 + pass * 16 + sub_r;
        const size_t row_idx = static_cast<size_t>(h) * s_pad + static_cast<size_t>(t);
        if (t < S_q) {
            const uint4 q_raw = *reinterpret_cast<const uint4*>(
                q_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off);
            float qv[8];
            unpack_u4_bf16x8(q_raw, qv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk(qv, s_qw_pk[sub], cos_row, sin_row, sub, eps);

            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[i] = bf16_round_f32(qv[i]);
                if constexpr (WriteQBlkMean) {
                    s_red[sub_r][col8 + i] += qv[i];
                }
                lmax = fmaxf(lmax, fabsf(qv[i]));
            }
            const float rmax   = row16_max(lmax);
            const float qs     = fmaxf(rmax * kInv127, 1e-12f);
            const float inv_qs = fast_rcp_f32(qs);
            if (sub == 0) {
                q_scale[row_idx] = qs;
            }
            reinterpret_cast<uint2*>(q_i8 + row_idx * D)[sub] = pack_8xf32_to_i8_u2(qv, inv_qs);
        } else {
            if (sub == 0) {
                q_scale[row_idx] = 1e-12f;
            }
            reinterpret_cast<uint2*>(q_i8 + row_idx * D)[sub] = make_uint2(0u, 0u);
        }
    }

    if constexpr (WriteQBlkMean) {
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) {
                total += s_red[r][tid];
            }
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean[(static_cast<size_t>(h) * nq + qb) * D + tid] = total * inv_len;
        }
    }
}

// 2c. Q-Chunked Sub-pass K: 1-pass Fused In-Place K-RMSNorm + Split-Half RoPE + Partial K Sum.
// Leaves partial_vmax untouched for Sub-pass V; handles chunk_rows == 0 by writing 0.0f to partial_ksum.
// Grid: (stat_slots_per_chunk, H, 1), Block: 256, LDS = 8,448 B.
__global__ __launch_bounds__(256, 4)
void single_k_rmsnorm_rope_stats_d128_r96_kernel(
    __hip_bfloat16* __restrict__ k_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    float* __restrict__ partial_ksum,
    int32_t chunk_rows,
    int32_t H,
    int32_t stat_slot_base,
    int32_t stat_slots_per_chunk,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    constexpr int32_t HALF_ROT = 48;

    __shared__ uint4 s_kw_pk[16];
    __shared__ float s_red[16][D];

    const int32_t local_slot = static_cast<int32_t>(blockIdx.x);
    const int32_t out_slot   = stat_slot_base + local_slot;
    const int32_t h          = static_cast<int32_t>(blockIdx.y);
    const int32_t tid        = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r      = tid >> 4;
    const int32_t sub        = tid & 15;
    const int32_t col8       = sub * 8;

    const int32_t rows_per_slot = (chunk_rows > 0) ? ((chunk_rows + stat_slots_per_chunk - 1) / stat_slots_per_chunk) : 0;
    const int32_t t_start = local_slot * rows_per_slot;
    const int32_t t_end   = min(chunk_rows, t_start + rows_per_slot);

    float k_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (t_start < t_end) {
        load_bf16_128_to_lds_pk(s_kw_pk, k_norm_w, tid);
        attn_detail::lds_barrier_gfx12();

        const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
        #pragma nounroll
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            __hip_bfloat16* __restrict__ k_ptr = k_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off;
            const uint4 k_raw = *reinterpret_cast<const uint4*>(k_ptr);
            float kv[8];
            unpack_u4_bf16x8(k_raw, kv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk(kv, s_kw_pk[sub], cos_row, sin_row, sub, eps);

            const uint4 k_pk = attn_detail::pack_8xf32_to_bf16_u4(
                kv[0], kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7]);
            *reinterpret_cast<uint4*>(k_ptr) = k_pk;

            k_acc[0] += unpack_bf16x2_lo(k_pk.x);
            k_acc[1] += unpack_bf16x2_hi(k_pk.x);
            k_acc[2] += unpack_bf16x2_lo(k_pk.y);
            k_acc[3] += unpack_bf16x2_hi(k_pk.y);
            k_acc[4] += unpack_bf16x2_lo(k_pk.z);
            k_acc[5] += unpack_bf16x2_hi(k_pk.z);
            k_acc[6] += unpack_bf16x2_lo(k_pk.w);
            k_acc[7] += unpack_bf16x2_hi(k_pk.w);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[sub_r][col8 + i] = k_acc[i];
    }
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float ks = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) {
            ks += s_red[r][tid];
        }
        partial_ksum[(static_cast<size_t>(out_slot) * H + h) * D + tid] = ks;
    }
}

// ---------------------------------------------------------------------------
// 3. Self-Contained D==128 Fallback Kernels (arbitrary rot_dim or unaligned)
//    Zero dependency on attn_dense_wmma.hip so standalone bench_fused_ops links cleanly.
// ---------------------------------------------------------------------------

template <bool WriteVMax>
__global__ __launch_bounds__(256)
void fallback_kv_partial_stats_d128_kernel(
    const __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ v_bf16,
    int64_t row_stride,
    float* __restrict__ partial_ksum,
    float* __restrict__ partial_vmax,
    int32_t chunk_rows,
    int32_t H,
    int32_t stat_slot_base,
    int32_t stat_slots)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_red[16][D];

    const int32_t local_slot = static_cast<int32_t>(blockIdx.x);
    const int32_t out_slot   = stat_slot_base + local_slot;
    const int32_t h          = static_cast<int32_t>(blockIdx.y);
    const int32_t tid        = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r      = tid >> 4;
    const int32_t col8       = (tid & 15) * 8;

    const int32_t rows_per_slot = (chunk_rows > 0) ? ((chunk_rows + stat_slots - 1) / stat_slots) : 0;
    const int32_t t_start = local_slot * rows_per_slot;
    const int32_t t_end   = min(chunk_rows, t_start + rows_per_slot);
    const int64_t hd_off  = static_cast<int64_t>(h) * D + col8;

    float k_acc[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_amax[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
        const int64_t idx = static_cast<int64_t>(t) * row_stride + hd_off;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            k_acc[c] += __bfloat162float(k_bf16[idx + c]);
            if constexpr (WriteVMax) {
                v_amax[c] = fmaxf(v_amax[c], fabsf(__bfloat162float(v_bf16[idx + c])));
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) s_red[sub_r][col8 + c] = k_acc[c];
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float ks = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) ks += s_red[r][tid];
        partial_ksum[(static_cast<size_t>(out_slot) * H + h) * D + tid] = ks;
    }
    if constexpr (WriteVMax) {
        attn_detail::lds_barrier_gfx12();
        #pragma unroll
        for (int c = 0; c < 8; ++c) s_red[sub_r][col8 + c] = v_amax[c];
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vm = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vm = fmaxf(vm, s_red[r][tid]);
            partial_vmax[(static_cast<size_t>(out_slot) * H + h) * D + tid] = vm;
        }
    }
}

template <bool WriteQBlkMean>
__global__ __launch_bounds__(256)
void fallback_q_quant_d128_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t row_stride,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    float* __restrict__ q_blk_mean,
    int32_t S_q,
    int32_t nq,
    int32_t qb_start)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_sum[WriteQBlkMean ? 8 : 1][D];

    const int32_t qb      = qb_start + static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t d4      = lane * 4;
    const int32_t t0      = qb * 64;
    const size_t  s_pad   = static_cast<size_t>(nq) * 64;
    const int64_t hd_base = static_cast<int64_t>(h) * D + d4;

    float csum0 = 0.0f, csum1 = 0.0f, csum2 = 0.0f, csum3 = 0.0f;

    for (int32_t r = wave_id; r < 64; r += 8) {
        const int32_t t = t0 + r;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < S_q) {
            const __hip_bfloat16* rp = q_bf16 + static_cast<int64_t>(t) * row_stride + hd_base;
            q0 = __bfloat162float(rp[0]);
            q1 = __bfloat162float(rp[1]);
            q2 = __bfloat162float(rp[2]);
            q3 = __bfloat162float(rp[3]);
            if constexpr (WriteQBlkMean) {
                csum0 += q0; csum1 += q1; csum2 += q2; csum3 += q3;
            }
        }
        float lmax   = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        float rmax   = attn_detail::wave32_max_f32(lmax);
        float qs     = fmaxf(rmax * kInv127, 1e-12f);
        float inv_qs = fast_rcp_f32(qs);

        const size_t row_idx = static_cast<size_t>(h) * s_pad + static_cast<size_t>(t);
        if (lane == 0) q_scale[row_idx] = qs;
        uint32_t packed =
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q0 * inv_qs)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q1 * inv_qs))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q2 * inv_qs))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q3 * inv_qs))) << 24);
        reinterpret_cast<uint32_t*>(q_i8 + row_idx * D)[lane] = packed;
    }

    if constexpr (WriteQBlkMean) {
        s_sum[wave_id][d4 + 0] = csum0;
        s_sum[wave_id][d4 + 1] = csum1;
        s_sum[wave_id][d4 + 2] = csum2;
        s_sum[wave_id][d4 + 3] = csum3;
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) total += s_sum[w][tid];
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean[(static_cast<size_t>(h) * nq + qb) * D + tid] = total * inv_len;
        }
    }
}

template <bool WriteQBlkMean>
__global__ __launch_bounds__(256)
void fallback_single_q_rope_quant_d128_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t row_stride,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    float* __restrict__ q_blk_mean,
    int32_t S_q,
    int32_t nq,
    int32_t rot_dim,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_qw[D];
    __shared__ float s_buf[8][D];
    __shared__ float s_sum[WriteQBlkMean ? 8 : 1][D];

    const int32_t qb      = static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t d4      = lane * 4;
    const int32_t t0      = qb * 64;
    const size_t  s_pad   = static_cast<size_t>(nq) * 64;
    const int32_t half_rot = rot_dim >> 1;

    load_bf16_128_to_lds(s_qw, q_norm_w, tid);
    attn_detail::lds_barrier_gfx12();

    float csum0 = 0.0f, csum1 = 0.0f, csum2 = 0.0f, csum3 = 0.0f;

    for (int32_t r = wave_id; r < 64; r += 8) {
        const int32_t t = t0 + r;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < S_q) {
            const __hip_bfloat16* rp = q_bf16 + static_cast<int64_t>(t) * row_stride + static_cast<int64_t>(h) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                float x = __bfloat162float(rp[d]);
                s_buf[wave_id][d] = x;
                sq += x * x;
            }
            const float rstd = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                s_buf[wave_id][d] = (s_buf[wave_id][d] * rstd) * s_qw[d];
            }
            attn_detail::wave_lds_fence_gfx12();
            const float* cos_row = cos_f32 + static_cast<int64_t>(t) * half_rot;
            const float* sin_row = sin_f32 + static_cast<int64_t>(t) * half_rot;
            for (int32_t j = lane; j < half_rot; j += 32) {
                float x0 = s_buf[wave_id][j];
                float x1 = s_buf[wave_id][j + half_rot];
                float c  = cos_row[j];
                float sn = sin_row[j];
                s_buf[wave_id][j]            = bf16_round_f32(x0 * c - x1 * sn);
                s_buf[wave_id][j + half_rot] = bf16_round_f32(x0 * sn + x1 * c);
            }
            for (int32_t d = rot_dim + lane; d < D; d += 32) {
                s_buf[wave_id][d] = bf16_round_f32(s_buf[wave_id][d]);
            }
            attn_detail::wave_lds_fence_gfx12();
            q0 = s_buf[wave_id][d4 + 0];
            q1 = s_buf[wave_id][d4 + 1];
            q2 = s_buf[wave_id][d4 + 2];
            q3 = s_buf[wave_id][d4 + 3];
            if constexpr (WriteQBlkMean) {
                csum0 += q0; csum1 += q1; csum2 += q2; csum3 += q3;
            }
        }
        float lmax   = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        float rmax   = attn_detail::wave32_max_f32(lmax);
        float qs     = fmaxf(rmax * kInv127, 1e-12f);
        float inv_qs = fast_rcp_f32(qs);

        const size_t row_idx = static_cast<size_t>(h) * s_pad + static_cast<size_t>(t);
        if (lane == 0) q_scale[row_idx] = qs;
        uint32_t packed =
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q0 * inv_qs)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q1 * inv_qs))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q2 * inv_qs))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(attn_detail::quant_f32_to_i8(q3 * inv_qs))) << 24);
        reinterpret_cast<uint32_t*>(q_i8 + row_idx * D)[lane] = packed;
    }

    if constexpr (WriteQBlkMean) {
        s_sum[wave_id][d4 + 0] = csum0;
        s_sum[wave_id][d4 + 1] = csum1;
        s_sum[wave_id][d4 + 2] = csum2;
        s_sum[wave_id][d4 + 3] = csum3;
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) total += s_sum[w][tid];
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean[(static_cast<size_t>(h) * nq + qb) * D + tid] = total * inv_len;
        }
    }
}

} // namespace

void launch_qk_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0 || D > 2048) {
        std::fprintf(stderr,
                     "[r9700::kernels::rmsnorm_rope] Invalid arguments: D=%d rot_dim=%d "
                     "(requires 0 <= rot_dim <= D <= 2048 and rot_dim %% 2 == 0)\n",
                     D, rot_dim);
        return;
    }
    if (D == 128 && rot_dim == 96 && (reinterpret_cast<uintptr_t>(qkv_bf16) & 15ULL) == 0ULL) {
        hipLaunchKernelGGL(
            qk_rmsnorm_rope_d128_r96_kernel,
            dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
            qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32, S, H, eps);
    } else {
        const int64_t total_heads = static_cast<int64_t>(S) * 2 * H;
        const uint32_t blocks = static_cast<uint32_t>((total_heads + 7) / 8);
        size_t smem_bytes = static_cast<size_t>(8 * D) * sizeof(float);
        hipLaunchKernelGGL(
            qk_rmsnorm_rope_general_kernel,
            dim3(blocks), dim3(256), smem_bytes, stream,
            qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32, S, H, D, rot_dim, eps);
    }
}

void launch_single_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0 || D > 2048) {
        std::fprintf(stderr,
                     "[r9700::kernels::rmsnorm_rope] Invalid single arguments: D=%d rot_dim=%d\n",
                     D, rot_dim);
        return;
    }
    if (D == 128 && rot_dim == 96 && (row_stride_elems & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL) {
        hipLaunchKernelGGL(
            single_rmsnorm_rope_d128_r96_kernel,
            dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
            x_bf16, row_stride_elems, norm_w, cos_f32, sin_f32, S, H, eps);
    } else {
        const int64_t total_heads = static_cast<int64_t>(S) * H;
        const uint32_t blocks = static_cast<uint32_t>((total_heads + 7) / 8);
        size_t smem_bytes = static_cast<size_t>(8 * D) * sizeof(float);
        hipLaunchKernelGGL(
            single_rmsnorm_rope_general_kernel,
            dim3(blocks), dim3(256), smem_bytes, stream,
            x_bf16, row_stride_elems, norm_w, cos_f32, sin_f32, S, H, D, rot_dim, eps);
    }
}

void launch_qk_rmsnorm_rope_quant_stats(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* attn_workspace,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, bool write_q_blk_mean, hipStream_t stream,
    int32_t q_row_start)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    if (!qkv_bf16 || !q_norm_w || !k_norm_w || !cos_f32 || !sin_f32 || !attn_workspace) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0 || D > 2048) {
        std::fprintf(stderr,
                     "[r9700::kernels::rmsnorm_rope] Invalid quant_stats arguments: D=%d rot_dim=%d\n",
                     D, rot_dim);
        return;
    }

    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    const int32_t nq = (S + attn_detail::kAttnBr - 1) / attn_detail::kAttnBr;
    const int32_t qb_quant_start = q_start >> 6;

    const bool aligned_fast =
        (((reinterpret_cast<uintptr_t>(qkv_bf16) |
           reinterpret_cast<uintptr_t>(attn_workspace)) & 15ULL) == 0ULL) &&
        (((reinterpret_cast<uintptr_t>(cos_f32) |
           reinterpret_cast<uintptr_t>(sin_f32)) & 7ULL) == 0ULL);

    if (D == attn_detail::kAttnD && rot_dim == 96 && (q_start & 63) == 0 && aligned_fast) {
        auto ws = attn_detail::bind_attn_workspace(attn_workspace, S, H, D, write_q_blk_mean);
        dim3 grid(static_cast<uint32_t>(attn_detail::kStatChunks), static_cast<uint32_t>(H), 1);
        if (write_q_blk_mean) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(qk_rmsnorm_rope_quant_stats_d128_r96_kernel<true>),
                grid, dim3(256), 0, stream,
                qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32,
                ws.q_i8, ws.q_scale, ws.q_blk_mean, ws.partial_ksum, ws.partial_vmax,
                S, H, nq, qb_quant_start, eps);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(qk_rmsnorm_rope_quant_stats_d128_r96_kernel<false>),
                grid, dim3(256), 0, stream,
                qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32,
                ws.q_i8, ws.q_scale, nullptr, ws.partial_ksum, ws.partial_vmax,
                S, H, nq, qb_quant_start, eps);
        }
        return;
    }

    // Clean fallback for arbitrary rot_dim / unaligned q_row_start / non-16B alignment
    launch_qk_rmsnorm_rope_split_half_inplace(
        qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32, S, H, D, rot_dim, eps, stream);
    if (D != attn_detail::kAttnD) return;

    auto ws = attn_detail::bind_attn_workspace(attn_workspace, S, H, D, write_q_blk_mean);
    const int64_t row_stride = 3LL * static_cast<int64_t>(H) * D;
    const __hip_bfloat16* k_ptr = qkv_bf16 + static_cast<int64_t>(H) * D;
    const __hip_bfloat16* v_ptr = qkv_bf16 + 2LL * static_cast<int64_t>(H) * D;
    dim3 stats_grid(static_cast<uint32_t>(attn_detail::kStatChunks), static_cast<uint32_t>(H), 1);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fallback_kv_partial_stats_d128_kernel<true>),
        stats_grid, dim3(256), 0, stream,
        k_ptr, v_ptr, row_stride, ws.partial_ksum, ws.partial_vmax,
        S, H, 0, attn_detail::kStatChunks);

    const int32_t nq_act = nq - qb_quant_start;
    if (nq_act > 0) {
        dim3 q_grid(static_cast<uint32_t>(nq_act), static_cast<uint32_t>(H), 1);
        if (write_q_blk_mean) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(fallback_q_quant_d128_kernel<true>),
                q_grid, dim3(256), 0, stream,
                qkv_bf16, row_stride, ws.q_i8, ws.q_scale, ws.q_blk_mean, S, nq, qb_quant_start);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(fallback_q_quant_d128_kernel<false>),
                q_grid, dim3(256), 0, stream,
                qkv_bf16, row_stride, ws.q_i8, ws.q_scale, nullptr, S, nq, qb_quant_start);
        }
    }
}

void launch_single_q_rmsnorm_rope_quant(
    const __hip_bfloat16* q_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* q_workspace,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D, int32_t rot_dim,
    float eps, bool write_q_blk_mean, hipStream_t stream)
{
    if (S_q <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!q_bf16 || !q_norm_w || !cos_f32 || !sin_f32 || !q_workspace) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) return;
    if (row_stride_elems < static_cast<int64_t>(H) * D) return;

    attn_detail::AttnWorkspacePtrs dummy_kv{};
    auto q_ws = attn_detail::bind_attn_q_chunk_workspace(
        q_workspace, dummy_kv, S_q, S_kv, H, D, write_q_blk_mean);
    const int32_t nq = (S_q + attn_detail::kAttnBr - 1) / attn_detail::kAttnBr;
    dim3 grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(H), 1);

    const bool aligned_fast =
        (((reinterpret_cast<uintptr_t>(q_bf16) |
           reinterpret_cast<uintptr_t>(q_workspace)) & 15ULL) == 0ULL) &&
        (((reinterpret_cast<uintptr_t>(cos_f32) |
           reinterpret_cast<uintptr_t>(sin_f32)) & 7ULL) == 0ULL);

    if (rot_dim == 96 && (row_stride_elems & 7) == 0 && aligned_fast) {
        if (write_q_blk_mean) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<true>),
                grid, dim3(256), 0, stream,
                q_bf16, row_stride_elems, q_norm_w, cos_f32, sin_f32,
                q_ws.q_i8, q_ws.q_scale, q_ws.q_blk_mean, S_q, nq, eps);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<false>),
                grid, dim3(256), 0, stream,
                q_bf16, row_stride_elems, q_norm_w, cos_f32, sin_f32,
                q_ws.q_i8, q_ws.q_scale, nullptr, S_q, nq, eps);
        }
        return;
    }

    if (write_q_blk_mean) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fallback_single_q_rope_quant_d128_kernel<true>),
            grid, dim3(256), 0, stream,
            q_bf16, row_stride_elems, q_norm_w, cos_f32, sin_f32,
            q_ws.q_i8, q_ws.q_scale, q_ws.q_blk_mean, S_q, nq, rot_dim, eps);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fallback_single_q_rope_quant_d128_kernel<false>),
            grid, dim3(256), 0, stream,
            q_bf16, row_stride_elems, q_norm_w, cos_f32, sin_f32,
            q_ws.q_i8, q_ws.q_scale, nullptr, S_q, nq, rot_dim, eps);
    }
}

void launch_single_k_rmsnorm_rope_stats_chunk(
    __hip_bfloat16* k_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* kv_workspace,
    int32_t chunk_rows, int32_t H, int32_t D, int32_t rot_dim,
    float eps, int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream)
{
    if (chunk_rows < 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!kv_workspace) return;
    if (stat_slot_base < 0 || stat_slots_per_chunk <= 0 ||
        stat_slot_base + stat_slots_per_chunk > attn_detail::kStatChunks) {
        return;
    }
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) return;
    if (chunk_rows > 0) {
        if (!k_bf16 || !k_norm_w || !cos_f32 || !sin_f32) return;
        if (row_stride_elems < static_cast<int64_t>(H) * D) return;
    }

    auto kv_ws = attn_detail::bind_attn_kv_workspace(kv_workspace, attn_detail::kAttnBc, H, D, false);
    dim3 grid(static_cast<uint32_t>(stat_slots_per_chunk), static_cast<uint32_t>(H), 1);

    const bool aligned_fast =
        (((reinterpret_cast<uintptr_t>(kv_workspace) |
           (chunk_rows > 0 ? reinterpret_cast<uintptr_t>(k_bf16) : 0ULL)) & 15ULL) == 0ULL) &&
        (chunk_rows == 0 || (((reinterpret_cast<uintptr_t>(cos_f32) |
                               reinterpret_cast<uintptr_t>(sin_f32)) & 7ULL) == 0ULL));

    if (rot_dim == 96 && (chunk_rows == 0 || (row_stride_elems & 7) == 0) && aligned_fast) {
        hipLaunchKernelGGL(
            single_k_rmsnorm_rope_stats_d128_r96_kernel,
            grid, dim3(256), 0, stream,
            k_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
            kv_ws.partial_ksum, chunk_rows, H, stat_slot_base, stat_slots_per_chunk, eps);
        return;
    }

    if (chunk_rows > 0) {
        launch_single_rmsnorm_rope_split_half_inplace(
            k_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
            chunk_rows, H, D, rot_dim, eps, stream);
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(fallback_kv_partial_stats_d128_kernel<false>),
        grid, dim3(256), 0, stream,
        k_bf16, nullptr, row_stride_elems, kv_ws.partial_ksum, nullptr,
        chunk_rows, H, stat_slot_base, stat_slots_per_chunk);
}

} // namespace r9700::kernels

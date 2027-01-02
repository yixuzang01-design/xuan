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

__device__ __forceinline__ int32_t preswizzle_k_sub_u2(int32_t r, int32_t sub) {
    if constexpr (attn_detail::kAttnKvPreswizzled) {
        return ((((sub >> 1) ^ (r & 7)) << 1) | ((sub & 1) ^ ((r >> 3) & 1)));
    }
    return sub;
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

__device__ __forceinline__ int pack_2xf32_to_fp8_lo(float a, float b) {
    a = fminf(fmaxf(a, -attn_detail::kFp8Max), attn_detail::kFp8Max);
    b = fminf(fmaxf(b, -attn_detail::kFp8Max), attn_detail::kFp8Max);
#if defined(__gfx1201__) || defined(__gfx1200__)
    int lo;
    asm("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(lo) : "v"(a), "v"(b));
    return lo;
#else
    return __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
#endif
}

__device__ __forceinline__ uint32_t pack_2xf32_to_fp8_hi(float c, float d, int lo) {
    c = fminf(fmaxf(c, -attn_detail::kFp8Max), attn_detail::kFp8Max);
    d = fminf(fmaxf(d, -attn_detail::kFp8Max), attn_detail::kFp8Max);
    return static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true));
}

__device__ __forceinline__ void store_f32x8_lds(float* __restrict__ dst, const float (&v)[8]) {
    *reinterpret_cast<float4*>(dst)     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ float row16_sum(float v) {
    // GFX12 native 1-cycle DPP reductions across each 16-lane row (0 v_permlane16_b32, 0 ds_bpermute).
    // 0xB1 = quad_perm:[1,0,3,2] (xor 1), 0x4E = quad_perm:[2,3,0,1] (xor 2),
    // 0x164 = row_xmask:4 (xor 4), 0x168 = row_xmask:8 (xor 8).
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1,  0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E,  0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
    return v;
}

__device__ __forceinline__ float row16_max(float v) {
    int b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1,  0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E,  0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x164, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x168, 0xf, 0xf, true)));
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v = row16_sum(v);
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = row16_max(v);
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true)));
}

__device__ __forceinline__ float perm_rope_partner(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x10ba9876u, 0xfedc5432u, false, true));
}

// Direct per-lane 128-bit BF16x8 load into register (0 LDS, 0 barrier, 0 bank conflict).
__device__ __forceinline__ uint4 load_bf16_8_reg(
    const __hip_bfloat16* __restrict__ src, int32_t sub)
{
    if ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) {
        return *reinterpret_cast<const uint4*>(src + sub * 8);
    }
    const uint16_t* u = reinterpret_cast<const uint16_t*>(src + sub * 8);
    return make_uint4(
        static_cast<uint32_t>(u[0]) | (static_cast<uint32_t>(u[1]) << 16),
        static_cast<uint32_t>(u[2]) | (static_cast<uint32_t>(u[3]) << 16),
        static_cast<uint32_t>(u[4]) | (static_cast<uint32_t>(u[5]) << 16),
        static_cast<uint32_t>(u[6]) | (static_cast<uint32_t>(u[7]) << 16));
}

// Vectorized BF16x8 (16B) norm weight preload into FP32 LDS when 16B-aligned, with scalar fallback.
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

__device__ __forceinline__ void load_f32_8_reg(
    const float* __restrict__ src, int32_t off, float (&dst)[8])
{
    if ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) {
        const float4 a = *reinterpret_cast<const float4*>(src + off);
        const float4 b = *reinterpret_cast<const float4*>(src + off + 4);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float2 fv = *reinterpret_cast<const float2*>(src + off + g * 2);
            dst[g * 2 + 0] = fv.x;
            dst[g * 2 + 1] = fv.y;
        }
    }
}

// 128-bit vectorized RMSNorm + Partial Split-Half RoPE (D=128, rot_dim=96).
// Issues cos/sin 128-bit loads cleanly; requires cos_row/sin_row 16B-aligned when Aligned16=true.
template <bool Aligned16 = true>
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
        if constexpr (Aligned16) {
            const float4 c0 = *reinterpret_cast<const float4*>(cos_row + rbase);
            const float4 c1 = *reinterpret_cast<const float4*>(cos_row + rbase + 4);
            const float4 s0 = *reinterpret_cast<const float4*>(sin_row + rbase);
            const float4 s1 = *reinterpret_cast<const float4*>(sin_row + rbase + 4);
            const float p0 = perm_rope_partner(v[0]); v[0] = v[0] * c0.x + sign * p0 * s0.x;
            const float p1 = perm_rope_partner(v[1]); v[1] = v[1] * c0.y + sign * p1 * s0.y;
            const float p2 = perm_rope_partner(v[2]); v[2] = v[2] * c0.z + sign * p2 * s0.z;
            const float p3 = perm_rope_partner(v[3]); v[3] = v[3] * c0.w + sign * p3 * s0.w;
            const float p4 = perm_rope_partner(v[4]); v[4] = v[4] * c1.x + sign * p4 * s1.x;
            const float p5 = perm_rope_partner(v[5]); v[5] = v[5] * c1.y + sign * p5 * s1.y;
            const float p6 = perm_rope_partner(v[6]); v[6] = v[6] * c1.z + sign * p6 * s1.z;
            const float p7 = perm_rope_partner(v[7]); v[7] = v[7] * c1.w + sign * p7 * s1.w;
        } else {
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
}

// ---------------------------------------------------------------------------
// 1. Existing In-Place Kernels (R1-6: vectorized norm weight init, 0 global_inv)
// ---------------------------------------------------------------------------

// 100%-coalesced 16-byte (BF16x8) per-token kernel for D == 128, rot_dim == 96.
// Zero LDS, zero barriers: each lane keeps its own 8-element norm weights and cos/sin in registers.
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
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

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t half_wave_id = tid >> 4; // 0..15
    const int32_t sub = tid & 15;          // 0..15
    const int32_t d_base = sub * 8;        // 0..120
    const int32_t total_qk_heads = 2 * H;
    __hip_bfloat16* __restrict__ row_ptr = qkv_bf16 + static_cast<int64_t>(s) * (3 * H * D);

    const uint4 qw_pk = load_bf16_8_reg(q_norm_w, sub);
    const uint4 kw_pk = load_bf16_8_reg(k_norm_w, sub);

    float c_reg[8];
    float s_reg[8];
    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(s) * HALF_ROT;
        const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(s) * HALF_ROT;
        load_f32_8_reg(cos_row, rbase, c_reg);
        load_f32_8_reg(sin_row, rbase, s_reg);
    }

    for (int32_t qk_h = half_wave_id; qk_h < total_qk_heads; qk_h += 16) {
        const uint4 nw_pk = (qk_h >= H) ? kw_pk : qw_pk;
        __hip_bfloat16* __restrict__ head_ptr = row_ptr + static_cast<int64_t>(qk_h) * D;

        const uint4 raw = *reinterpret_cast<const uint4*>(head_ptr + d_base);
        float v[8];
        unpack_u4_bf16x8(raw, v);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq += v[i] * v[i];
        }
        const float rstd = rsqrtf(row16_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
        v[0] = (v[0] * rstd) * unpack_bf16x2_lo(nw_pk.x);
        v[1] = (v[1] * rstd) * unpack_bf16x2_hi(nw_pk.x);
        v[2] = (v[2] * rstd) * unpack_bf16x2_lo(nw_pk.y);
        v[3] = (v[3] * rstd) * unpack_bf16x2_hi(nw_pk.y);
        v[4] = (v[4] * rstd) * unpack_bf16x2_lo(nw_pk.z);
        v[5] = (v[5] * rstd) * unpack_bf16x2_hi(nw_pk.z);
        v[6] = (v[6] * rstd) * unpack_bf16x2_lo(nw_pk.w);
        v[7] = (v[7] * rstd) * unpack_bf16x2_hi(nw_pk.w);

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

__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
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

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t half_wave_id = tid >> 4;
    const int32_t sub = tid & 15;
    const int32_t d_base = sub * 8;
    __hip_bfloat16* __restrict__ row_ptr = x_bf16 + static_cast<int64_t>(s) * row_stride_elems;

    const uint4 nw_pk = load_bf16_8_reg(norm_w, sub);
    float nw[8];
    unpack_u4_bf16x8(nw_pk, nw);

    float c_reg[8];
    float s_reg[8];
    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(s) * HALF_ROT;
        const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(s) * HALF_ROT;
        load_f32_8_reg(cos_row, rbase, c_reg);
        load_f32_8_reg(sin_row, rbase, s_reg);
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
        const float rstd = rsqrtf(row16_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] * rstd) * nw[i];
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
// Grid: (kStatChunks=128, H, 1), Block: 256 (16 half-waves x 16 lanes), LDS = 8,192 B <= 16 KiB.
// Processes Q, K, V in disjoint sequential loops within the CTA's [qb_begin, qb_end) slice so
// Q/K/V live ranges never overlap (VGPR <= 64, zero atomics, zero memset, register-resident norm weights).
template <bool WriteQBlkMean, bool Aligned16>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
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
    float* __restrict__ partial_vsum,
    float* __restrict__ partial_vmax,
    float* __restrict__ partial_vmin,
    int32_t S,
    int32_t H,
    int32_t nq,
    int32_t qb_quant_start,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;           // 128
    constexpr int32_t HALF_ROT = 48;
    constexpr int32_t kSlots = attn_detail::kStatChunks; // 128

    __shared__ float s_red[16][D]; // 8,192 B

    const int32_t slot  = static_cast<int32_t>(blockIdx.x);
    const int32_t h     = static_cast<int32_t>(blockIdx.y);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r = tid >> 4; // 0..15
    const int32_t sub   = tid & 15; // 0..15
    const int32_t col8  = sub * 8;  // 0, 8, ..., 120

    const int32_t qb_per_slot = (nq + kSlots - 1) / kSlots;
    const int32_t qb_begin    = min(nq, slot * qb_per_slot);
    const int32_t qb_end      = min(nq, qb_begin + qb_per_slot);
    const int64_t row_stride  = 3LL * static_cast<int64_t>(H) * D;

    // --- Phase 1: Q-RMSNorm + Split-Half RoPE -> BF16 round -> INT8 quant (+ optional q_blk_mean) ---
    {
        const int32_t qb_q_begin = max(qb_begin, qb_quant_start);
        const size_t  s_pad      = static_cast<size_t>(nq) * 64;
        const int64_t q_hd_off   = static_cast<int64_t>(h) * D + col8;
        const uint4   qw_pk      = (qb_q_begin < qb_end) ? load_bf16_8_reg(q_norm_w, sub) : make_uint4(0u, 0u, 0u, 0u);

        for (int32_t qb = qb_q_begin; qb < qb_end; ++qb) {
            const int32_t t0 = qb * 64;
            float q_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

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
                    apply_rmsnorm_rope_d128_r96_pk<Aligned16>(qv, qw_pk, cos_row, sin_row, sub, eps);

                    float lmax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        qv[i] = bf16_round_f32(qv[i]);
                        if constexpr (WriteQBlkMean) {
                            q_acc[i] += qv[i];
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
                store_f32x8_lds(&s_red[sub_r][col8], q_acc);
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
        if (t_begin < t_end) {
            const uint4   kw_pk    = load_bf16_8_reg(k_norm_w, sub);
            const int64_t k_hd_off = static_cast<int64_t>(H + h) * D + col8;
            #pragma nounroll
            for (int32_t t = t_begin + sub_r; t < t_end; t += 16) {
                __hip_bfloat16* __restrict__ k_ptr = qkv_bf16 + static_cast<int64_t>(t) * row_stride + k_hd_off;
                const uint4 k_raw = *reinterpret_cast<const uint4*>(k_ptr);
                float kv[8];
                unpack_u4_bf16x8(k_raw, kv);
                const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
                const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
                apply_rmsnorm_rope_d128_r96_pk<Aligned16>(kv, kw_pk, cos_row, sin_row, sub, eps);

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
        store_f32x8_lds(&s_red[sub_r][col8], k_acc);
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

    // --- Phase 3: V sum/max/min (read-only, Smooth-V) -> partial_vsum/vmax/vmin ---
    {
        float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float v_max[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        float v_min[8] = { 1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f};
        const int64_t v_hd_off = static_cast<int64_t>(2 * H + h) * D + col8;
        #pragma nounroll
        for (int32_t t = t_begin + sub_r; t < t_end; t += 16) {
            const uint4 v_raw = *reinterpret_cast<const uint4*>(
                qkv_bf16 + static_cast<int64_t>(t) * row_stride + v_hd_off);
            float vv[8];
            unpack_u4_bf16x8(v_raw, vv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                v_acc[c] += vv[c];
                v_max[c]  = fmaxf(v_max[c], vv[c]);
                v_min[c]  = fminf(v_min[c], vv[c]);
            }
        }
        const size_t out_off = (static_cast<size_t>(slot) * H + h) * D + tid;
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&s_red[sub_r][col8], v_acc);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vs = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vs += s_red[r][tid];
            partial_vsum[out_off] = vs;
        }
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&s_red[sub_r][col8], v_max);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vm_hi = -1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vm_hi = fmaxf(vm_hi, s_red[r][tid]);
            partial_vmax[out_off] = vm_hi;
        }
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&s_red[sub_r][col8], v_min);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vm_lo = 1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vm_lo = fminf(vm_lo, s_red[r][tid]);
            partial_vmin[out_off] = vm_lo;
        }
    }
}

// 2b. Q-Chunked Sub-pass Q: 1-pass Fused Q-RMSNorm + Split-Half RoPE + INT8 Quant (+ optional q_blk_mean).
// Reads q_bf16 read-only, writes q_ws.{q_i8, q_scale, q_blk_mean} directly.
// Supports arbitrary head slice [h_begin, h_begin + h_count) via blockIdx.y = h_local.
// Grid: (nq, h_count, 1), Block: 256, LDS = 8,192 B (WriteQBlkMean=true) or 0 B (false).
template <bool WriteQBlkMean, bool Aligned16>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void single_q_rmsnorm_rope_quant_d128_r96_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t row_stride_elems,
    int64_t head_stride_elems,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    float* __restrict__ q_blk_mean,
    int32_t S_q,
    int32_t nq,
    int32_t h_begin,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    constexpr int32_t HALF_ROT = 48;

    __shared__ float s_red[WriteQBlkMean ? 16 : 1][D];

    const int32_t qb      = static_cast<int32_t>(blockIdx.x);
    const int32_t h_local = static_cast<int32_t>(blockIdx.y);
    const int32_t h_src   = h_begin + h_local;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r   = tid >> 4;
    const int32_t sub     = tid & 15;
    const int32_t col8    = sub * 8;

    const uint4 qw_pk = load_bf16_8_reg(q_norm_w, sub);
    float q_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t t0     = qb * 64;
    const size_t  s_pad  = static_cast<size_t>(nq) * 64;
    const int64_t hd_off = static_cast<int64_t>(h_src) * head_stride_elems + col8;

    #pragma nounroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t t = t0 + pass * 16 + sub_r;
        const size_t row_idx = static_cast<size_t>(h_local) * s_pad + static_cast<size_t>(t);
        if (t < S_q) {
            const uint4 q_raw = *reinterpret_cast<const uint4*>(
                q_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off);
            float qv[8];
            unpack_u4_bf16x8(q_raw, qv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk<Aligned16>(qv, qw_pk, cos_row, sin_row, sub, eps);

            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[i] = bf16_round_f32(qv[i]);
                if constexpr (WriteQBlkMean) {
                    q_acc[i] += qv[i];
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
        store_f32x8_lds(&s_red[sub_r][col8], q_acc);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) {
                total += s_red[r][tid];
            }
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean[(static_cast<size_t>(h_local) * nq + qb) * D + tid] = total * inv_len;
        }
    }
}

// 2c. Q-Chunked Sub-pass K: 1-pass Fused In-Place K-RMSNorm + Split-Half RoPE + Partial K Sum.
// Leaves partial_vmax untouched for Sub-pass V; handles chunk_rows == 0 by writing 0.0f to partial_ksum.
// Grid: (stat_slots_per_chunk, H, 1), Block: 256, LDS = 8,192 B (register-resident norm weights).
template <bool Aligned16>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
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
        const uint4 kw_pk = load_bf16_8_reg(k_norm_w, sub);
        const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
        #pragma nounroll
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            __hip_bfloat16* __restrict__ k_ptr = k_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off;
            const uint4 k_raw = *reinterpret_cast<const uint4*>(k_ptr);
            float kv[8];
            unpack_u4_bf16x8(k_raw, kv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk<Aligned16>(kv, kw_pk, cos_row, sin_row, sub, eps);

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

    store_f32x8_lds(&s_red[sub_r][col8], k_acc);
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

template <bool WriteVStats>
__global__ __launch_bounds__(256)
void fallback_kv_partial_stats_d128_kernel(
    const __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ v_bf16,
    int64_t row_stride,
    float* __restrict__ partial_ksum,
    float* __restrict__ partial_vsum,
    float* __restrict__ partial_vmax,
    float* __restrict__ partial_vmin,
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

    float k_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_max[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float v_min[8] = { 1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f};

    const bool aligned_vec =
        (((reinterpret_cast<uintptr_t>(k_bf16) |
           (WriteVStats ? reinterpret_cast<uintptr_t>(v_bf16) : 0ULL)) & 15ULL) == 0ULL) &&
        ((row_stride & 7) == 0);

    if (aligned_vec) {
        #pragma nounroll
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            const int64_t idx = static_cast<int64_t>(t) * row_stride + hd_off;
            const uint4 kr = *reinterpret_cast<const uint4*>(k_bf16 + idx);
            k_acc[0] += unpack_bf16x2_lo(kr.x); k_acc[1] += unpack_bf16x2_hi(kr.x);
            k_acc[2] += unpack_bf16x2_lo(kr.y); k_acc[3] += unpack_bf16x2_hi(kr.y);
            k_acc[4] += unpack_bf16x2_lo(kr.z); k_acc[5] += unpack_bf16x2_hi(kr.z);
            k_acc[6] += unpack_bf16x2_lo(kr.w); k_acc[7] += unpack_bf16x2_hi(kr.w);
            if constexpr (WriteVStats) {
                const uint4 vr = *reinterpret_cast<const uint4*>(v_bf16 + idx);
                float vv[8];
                unpack_u4_bf16x8(vr, vv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    v_acc[c] += vv[c];
                    v_max[c]  = fmaxf(v_max[c], vv[c]);
                    v_min[c]  = fminf(v_min[c], vv[c]);
                }
            }
        }
    } else {
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            const int64_t idx = static_cast<int64_t>(t) * row_stride + hd_off;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                k_acc[c] += __bfloat162float(k_bf16[idx + c]);
                if constexpr (WriteVStats) {
                    const float vf = __bfloat162float(v_bf16[idx + c]);
                    v_acc[c] += vf;
                    v_max[c]  = fmaxf(v_max[c], vf);
                    v_min[c]  = fminf(v_min[c], vf);
                }
            }
        }
    }

    const size_t out_off = (static_cast<size_t>(out_slot) * H + h) * D + tid;
    store_f32x8_lds(&s_red[sub_r][col8], k_acc);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float ks = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) ks += s_red[r][tid];
        partial_ksum[out_off] = ks;
    }
    if constexpr (WriteVStats) {
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&s_red[sub_r][col8], v_acc);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vs = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vs += s_red[r][tid];
            partial_vsum[out_off] = vs;
        }
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&s_red[sub_r][col8], v_max);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vm_hi = -1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vm_hi = fmaxf(vm_hi, s_red[r][tid]);
            partial_vmax[out_off] = vm_hi;
        }
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&s_red[sub_r][col8], v_min);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float vm_lo = 1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) vm_lo = fminf(vm_lo, s_red[r][tid]);
            partial_vmin[out_off] = vm_lo;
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
        float rmax   = wave32_max(lmax);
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
        float rmax   = wave32_max(lmax);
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

// ---------------------------------------------------------------------------
// 4. Wave 2 Head-Outer L3-Resident Conflict-Free Kernels & 128-bit D2D Compaction
//    Model-agnostic, zero-spill, zero ds_bpermute, independent blk_mean/blk_sum outputs.
// ---------------------------------------------------------------------------

// 4a. Head-slice KV partial stats with arbitrary (row_stride, head_stride) -> supports
//     both token-major [S, H*D] and head-major [H, S, D].
// Grid: (stat_slots, h_count, 1), Block: 256, LDS = 8,192 B.
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void kv_partial_stats_head_slice_d128_kernel(
    const __hip_bfloat16* __restrict__ k_bf16,
    int64_t k_row_stride_elems,
    int64_t k_head_stride_elems,
    const __hip_bfloat16* __restrict__ v_bf16,
    int64_t v_row_stride_elems,
    int64_t v_head_stride_elems,
    float* __restrict__ partial_ksum,
    float* __restrict__ partial_vsum,
    float* __restrict__ partial_vmax,
    float* __restrict__ partial_vmin,
    int32_t S_kv,
    int32_t h_begin,
    int32_t h_count,
    int32_t stat_slots)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_red[16][D];

    const int32_t slot    = static_cast<int32_t>(blockIdx.x);
    const int32_t h_local = static_cast<int32_t>(blockIdx.y);
    const int32_t h_src   = h_begin + h_local;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r   = tid >> 4;
    const int32_t col8    = (tid & 15) * 8;

    const int32_t rows_per_slot = (S_kv > 0) ? ((S_kv + stat_slots - 1) / stat_slots) : 0;
    const int32_t t_start = slot * rows_per_slot;
    const int32_t t_end   = min(S_kv, t_start + rows_per_slot);

    const int64_t k_hd_off = static_cast<int64_t>(h_src) * k_head_stride_elems + col8;
    const int64_t v_hd_off = static_cast<int64_t>(h_src) * v_head_stride_elems + col8;

    float k_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_max[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float v_min[8] = { 1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f};

    const bool aligned_vec =
        (((reinterpret_cast<uintptr_t>(k_bf16 + k_hd_off) |
           reinterpret_cast<uintptr_t>(v_bf16 + v_hd_off)) & 15ULL) == 0ULL) &&
        (((k_row_stride_elems | v_row_stride_elems) & 7) == 0);

    if (aligned_vec) {
        #pragma nounroll
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            const uint4 kr = *reinterpret_cast<const uint4*>(k_bf16 + static_cast<int64_t>(t) * k_row_stride_elems + k_hd_off);
            const uint4 vr = *reinterpret_cast<const uint4*>(v_bf16 + static_cast<int64_t>(t) * v_row_stride_elems + v_hd_off);
            k_acc[0] += unpack_bf16x2_lo(kr.x); k_acc[1] += unpack_bf16x2_hi(kr.x);
            k_acc[2] += unpack_bf16x2_lo(kr.y); k_acc[3] += unpack_bf16x2_hi(kr.y);
            k_acc[4] += unpack_bf16x2_lo(kr.z); k_acc[5] += unpack_bf16x2_hi(kr.z);
            k_acc[6] += unpack_bf16x2_lo(kr.w); k_acc[7] += unpack_bf16x2_hi(kr.w);
            float vv[8];
            unpack_u4_bf16x8(vr, vv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                v_acc[c] += vv[c];
                v_max[c]  = fmaxf(v_max[c], vv[c]);
                v_min[c]  = fminf(v_min[c], vv[c]);
            }
        }
    } else {
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            const __hip_bfloat16* kp = k_bf16 + static_cast<int64_t>(t) * k_row_stride_elems + k_hd_off;
            const __hip_bfloat16* vp = v_bf16 + static_cast<int64_t>(t) * v_row_stride_elems + v_hd_off;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                k_acc[c] += __bfloat162float(kp[c]);
                const float vf = __bfloat162float(vp[c]);
                v_acc[c] += vf;
                v_max[c]  = fmaxf(v_max[c], vf);
                v_min[c]  = fminf(v_min[c], vf);
            }
        }
    }

    store_f32x8_lds(&s_red[sub_r][col8], k_acc);
    attn_detail::lds_barrier_gfx12();
    const size_t out_base = (static_cast<size_t>(slot) * h_count + h_local) * D;
    if (tid < D) {
        float ks = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) ks += s_red[r][tid];
        partial_ksum[out_base + tid] = ks;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_acc);
    attn_detail::lds_barrier_gfx12();
    if (tid < D && partial_vsum != nullptr) {
        float vs = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vs += s_red[r][tid];
        partial_vsum[out_base + tid] = vs;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_max);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vm_hi = -1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vm_hi = fmaxf(vm_hi, s_red[r][tid]);
        partial_vmax[out_base + tid] = vm_hi;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_min);
    attn_detail::lds_barrier_gfx12();
    if (tid < D && partial_vmin != nullptr) {
        float vm_lo = 1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vm_lo = fminf(vm_lo, s_red[r][tid]);
        partial_vmin[out_base + tid] = vm_lo;
    }
}

// 4b. Reduce [stat_slots, h_count, 128] partial stats -> out_k_mean, out_v_mean, out_v_scale [h_count, 128].
// Grid: (h_count, 1, 1), Block: 128.
__global__
__attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)))
void kv_reduce_stats_head_slice_d128_kernel(
    const float* __restrict__ partial_ksum,
    const float* __restrict__ partial_vsum,
    const float* __restrict__ partial_vmax,
    const float* __restrict__ partial_vmin,
    float* __restrict__ out_k_mean,
    float* __restrict__ out_v_mean,
    float* __restrict__ out_v_scale,
    int32_t S_kv,
    int32_t h_count,
    int32_t stat_slots,
    bool smooth_v)
{
    constexpr int32_t D = attn_detail::kAttnD;
    const int32_t h_local = static_cast<int32_t>(blockIdx.x);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);

    float ks    = 0.0f;
    float vs    = 0.0f;
    float vm_hi = -1e30f;
    float vm_lo =  1e30f;
    for (int32_t c = 0; c < stat_slots; ++c) {
        const size_t off = (static_cast<size_t>(c) * h_count + h_local) * D + tid;
        ks    += partial_ksum[off];
        if (partial_vsum != nullptr) vs += partial_vsum[off];
        vm_hi  = fmaxf(vm_hi, partial_vmax[off]);
        if (partial_vmin != nullptr) vm_lo = fminf(vm_lo, partial_vmin[off]);
    }
    if (partial_vmin == nullptr) vm_lo = -vm_hi;
    if (vm_hi < vm_lo) { vm_hi = 0.0f; vm_lo = 0.0f; }
    const size_t hd_off = static_cast<size_t>(h_local) * D + tid;
    const float inv_s = (S_kv > 0) ? fast_rcp_f32(static_cast<float>(S_kv)) : 0.0f;
    out_k_mean[hd_off] = ks * inv_s;
    if (smooth_v && partial_vsum != nullptr && out_v_mean != nullptr) {
        const float vm  = vs * inv_s;
        const float dev = fmaxf(fabsf(vm_hi - vm), fabsf(vm_lo - vm));
        out_v_mean[hd_off]  = vm;
        out_v_scale[hd_off] = fmaxf(dev * (1.0f / attn_detail::kFp8Max), 1e-6f);
    } else {
        const float amax = fmaxf(fabsf(vm_hi), fabsf(vm_lo));
        if (out_v_mean != nullptr) out_v_mean[hd_off] = 0.0f;
        out_v_scale[hd_off] = fmaxf(amax * (1.0f / attn_detail::kFp8Max), 1e-6f);
    }
}

// 4c. 128-bit Vectorized Head-Slice KV Preprocess (K center + INT8 block quant, V transpose + FP8 E4M3 quant)
//     with INDEPENDENT out_k_blk_mean and out_v_blk_sum pointers (zero workspace-aliasing hazard).
// Thread mapping: 256 threads = 16 row-quads (k4 = tid >> 4) x 16 col-octets (sub = tid & 15, col8 = sub * 8).
// Uses 128-bit BF16x8 loads, incremental 2x v_cvt_pk_fp8_f32 packing, 64-bit K_i8 stores, 128-bit V_T_fp8 stores.
// Grid: (nk_chunk, h_count, 1), Block: 256, LDS = 8,736 B.
template <bool WriteKBlkMean, bool WriteVBlkSum, bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void kv_preprocess_head_slice_d128_kernel(
    const __hip_bfloat16* __restrict__ k_bf16,
    int64_t k_row_stride_elems,
    int64_t k_head_stride_elems,
    const __hip_bfloat16* __restrict__ v_bf16,
    int64_t v_row_stride_elems,
    int64_t v_head_stride_elems,
    const float* __restrict__ k_mean,
    const float* __restrict__ v_mean,
    const float* __restrict__ v_scale,
    int8_t* __restrict__ out_k_i8,
    float* __restrict__ out_k_scale,
    uint8_t* __restrict__ out_v_t_fp8,
    float* __restrict__ out_k_blk_mean,
    float* __restrict__ out_v_blk_sum,
    int32_t chunk_rows,
    int32_t S_kv,
    int32_t NK,
    int32_t kb_base,
    int32_t h_begin)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float    smem_wmax[8];
    __shared__ uint32_t smem_vt[D][17]; // 8,704 B ([d=128][k4=16] +1 bank pad; aliases float[16][128])

    const int32_t local_kb    = static_cast<int32_t>(blockIdx.x);
    const int32_t kb          = kb_base + local_kb;
    const int32_t h_local     = static_cast<int32_t>(blockIdx.y);
    const int32_t h_src       = h_begin + h_local;
    const int32_t tid         = static_cast<int32_t>(threadIdx.x);
    const int32_t k4          = tid >> 4;  // 0..15 (4 consecutive rows)
    const int32_t sub         = tid & 15;  // 0..15
    const int32_t col8        = sub * 8;   // 0, 8, ..., 120
    const int32_t t0_local    = local_kb * 64;
    const int32_t t0_global   = kb * 64;
    const int32_t valid_local = min(chunk_rows - t0_local, S_kv - t0_global);
    const int32_t valid_len   = max(0, min(64, valid_local));

    const size_t stat_off = static_cast<size_t>(h_local) * D + col8;

    // Phase 1: V center + FP8 transpose + optional V_blk_sum (disjoint live range from K -> <= 96 VGPR, 16w/SIMD).
    {
        float vm[8], inv_vs[8];
        if (v_mean != nullptr) {
            load_f32_8_reg(v_mean, static_cast<int32_t>(stat_off), vm);
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) vm[c] = 0.0f;
        }
        {
            float vs[8];
            load_f32_8_reg(v_scale, static_cast<int32_t>(stat_off), vs);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                inv_vs[c] = fast_rcp_f32(vs[c]);
            }
        }

        const int64_t v_hd_off = static_cast<int64_t>(h_src) * v_head_stride_elems + col8;
        float v_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float vf_even[8];
        int   fp8_lo[8];

        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t r = k4 * 4 + j;
            float vv[8];
            if (r < valid_len) {
                const int32_t t_local = t0_local + r;
                const __hip_bfloat16* vp = v_bf16 + static_cast<int64_t>(t_local) * v_row_stride_elems + v_hd_off;
                if constexpr (AlignedVec) {
                    unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(vp), vv);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        vv[c] = __bfloat162float(vp[c]);
                    }
                }
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float vc = vv[c] - vm[c];
                    if constexpr (WriteVBlkSum) {
                        v_sum[c] += vc;
                    }
                    vv[c] = vc * inv_vs[c];
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) vv[c] = 0.0f;
            }

            if (j == 0 || j == 2) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    vf_even[c] = vv[c];
                }
            } else if (j == 1) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    fp8_lo[c] = pack_2xf32_to_fp8_lo(vf_even[c], vv[c]);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    smem_vt[col8 + c][k4] = pack_2xf32_to_fp8_hi(vf_even[c], vv[c], fp8_lo[c]);
                }
            }
        }

        attn_detail::lds_barrier_gfx12();

        // Coalesced preswizzled 128-bit (uint4) write of V_T_fp8 [h_count, NK, 128, 64] (512 uint4 = 2 per thread)
        uint4* vt_dst_u4 = reinterpret_cast<uint4*>(
            out_v_t_fp8 + (static_cast<size_t>(h_local) * NK + kb) * (D * attn_detail::kAttnBc));
        #pragma unroll
        for (int32_t step = 0; step < 2; ++step) {
            const int32_t linear4 = step * 256 + tid;
            const int32_t d_out   = linear4 >> 2;
            const int32_t c16     = linear4 & 3;
            const int32_t k4_base = c16 * 4;
            const uint4 raw_u4 = make_uint4(
                smem_vt[d_out][k4_base + 0],
                smem_vt[d_out][k4_base + 1],
                smem_vt[d_out][k4_base + 2],
                smem_vt[d_out][k4_base + 3]);
            int32_t out_pc = c16;
            const uint4 sw_u4 = attn_detail::kAttnKvPreswizzled
                ? attn_detail::preswizzle_vt_u4(d_out, c16, raw_u4, out_pc)
                : raw_u4;
            vt_dst_u4[d_out * 4 + out_pc] = sw_u4;
        }

        if constexpr (WriteVBlkSum) {
            float (*smem_stat)[D] = reinterpret_cast<float (*)[D]>(&smem_vt[0][0]);
            const size_t blk_off = (static_cast<size_t>(h_local) * NK + kb) * D + tid;
            attn_detail::lds_barrier_gfx12();
            store_f32x8_lds(&smem_stat[k4][col8], v_sum);
            attn_detail::lds_barrier_gfx12();
            if (tid < D) {
                float total_v = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 16; ++r) total_v += smem_stat[r][tid];
                out_v_blk_sum[blk_off] = total_v;
            }
        }
    }

    // Phase 2: K center + per-block INT8 quant + optional K_blk_mean.
    {
        float km[8];
        load_f32_8_reg(k_mean, static_cast<int32_t>(stat_off), km);
        const int64_t k_hd_off = static_cast<int64_t>(h_src) * k_head_stride_elems + col8;

        float k_reg[4][8];
        float cmax = 0.0f;

        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t r = k4 * 4 + j;
            if (r < valid_len) {
                const int32_t t_local = t0_local + r;
                const __hip_bfloat16* kp = k_bf16 + static_cast<int64_t>(t_local) * k_row_stride_elems + k_hd_off;
                float kv[8];
                if constexpr (AlignedVec) {
                    unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(kp), kv);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        kv[c] = __bfloat162float(kp[c]);
                    }
                }
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float kc = kv[c] - km[c];
                    k_reg[j][c] = kc;
                    cmax = fmaxf(cmax, fabsf(kc));
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    k_reg[j][c] = 0.0f;
                }
            }
        }

        const float wmax = wave32_max(cmax);
        if ((tid & 31) == 0) {
            smem_wmax[tid >> 5] = wmax;
        }
        // Also guarantees Phase 1 smem_vt / smem_stat reads finished before WriteKBlkMean reuses smem_vt.
        attn_detail::lds_barrier_gfx12();

        float bmax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
        bmax       = fmaxf(bmax, fmaxf(fmaxf(smem_wmax[4], smem_wmax[5]), fmaxf(smem_wmax[6], smem_wmax[7])));
        const float ks     = fmaxf(bmax * kInv127, 1e-12f);
        const float inv_ks = fast_rcp_f32(ks);
        if (tid == 0) {
            out_k_scale[static_cast<size_t>(h_local) * NK + kb] = ks;
        }

        // Coalesced preswizzled 64-bit (uint2) write of K_i8 [h_count, NK*64, 128] directly from registers
        const size_t k_base = (static_cast<size_t>(h_local) * NK + kb) * 64 * D;
        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t r = k4 * 4 + j;
            const uint2 pk = (r < valid_len) ? pack_8xf32_to_i8_u2(k_reg[j], inv_ks) : make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(out_k_i8 + k_base + static_cast<size_t>(r) * D)[preswizzle_k_sub_u2(r, sub)] = pk;
        }

        if constexpr (WriteKBlkMean) {
            float kc_sum[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                kc_sum[c] = ((k_reg[0][c] + k_reg[1][c]) + k_reg[2][c]) + k_reg[3][c];
            }
            float (*smem_stat)[D] = reinterpret_cast<float (*)[D]>(&smem_vt[0][0]);
            const size_t blk_off = (static_cast<size_t>(h_local) * NK + kb) * D + tid;
            store_f32x8_lds(&smem_stat[k4][col8], kc_sum);
            attn_detail::lds_barrier_gfx12();
            if (tid < D) {
                float total_k = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 16; ++r) total_k += smem_stat[r][tid];
                const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
                out_k_blk_mean[blk_off] = total_k * inv_len;
            }
        }
    }
}

// 4d. 128-bit Vectorized Forward-Safe Batched D2D Compaction Kernel.
// Copies `h_count` head slices [h_begin, h_begin + h_count) in parallel with 4x unrolled uint4 bursts.
// Grid: (ctas_per_head, h_count, 1), Block: 256, LDS = 0 B.
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void compact_d2d_b128_batch_kernel(
    uint8_t* __restrict__ dst_base,
    size_t dst_stride_bytes,
    const uint8_t* __restrict__ src_base,
    size_t src_stride_bytes,
    size_t copy_bytes_per_head,
    int32_t h_begin)
{
    const int32_t h       = h_begin + static_cast<int32_t>(blockIdx.y);
    uint8_t*       dst    = dst_base + static_cast<size_t>(h) * dst_stride_bytes;
    const uint8_t* src    = src_base + static_cast<size_t>(h) * src_stride_bytes;
    if (dst == src || copy_bytes_per_head == 0ULL) return;
    const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(threadIdx.x);
    const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL) == 0ULL;

    if (aligned16) {
        const size_t n_vec = copy_bytes_per_head >> 4;
        uint4*       dst4  = reinterpret_cast<uint4*>(dst);
        const uint4* src4  = reinterpret_cast<const uint4*>(src);

        const size_t stride4 = stride * 4ULL;
        size_t i = tid * 4ULL;
        for (; i + 3ULL < n_vec; i += stride4) {
            const uint4 v0 = src4[i + 0];
            const uint4 v1 = src4[i + 1];
            const uint4 v2 = src4[i + 2];
            const uint4 v3 = src4[i + 3];
            dst4[i + 0] = v0;
            dst4[i + 1] = v1;
            dst4[i + 2] = v2;
            dst4[i + 3] = v3;
        }
        for (; i < n_vec; ++i) {
            dst4[i] = src4[i];
        }
        const size_t tail_base = n_vec << 4;
        for (size_t b = tail_base + tid; b < copy_bytes_per_head; b += stride) {
            dst[b] = src[b];
        }
    } else {
        for (size_t b = tid; b < copy_bytes_per_head; b += stride) {
            dst[b] = src[b];
        }
    }
}

// ---------------------------------------------------------------------------
// 4e. Wave 2-A Head-Major KV Staging + Stats + Quant Primitives (1.00x Norm1 + 1.00x QKV)
//     Layout of k_hm_bf16 / v_hm_bf16: [H, hm_head_stride_rows, 128] BF16.
//     Zero spills, zero ds_bpermute, zero global_inv.
// ---------------------------------------------------------------------------

// 4e-1. Fused K-RMSNorm + Split-Half RoPE -> Head-Major BF16 [H, hm_stride, 128] + Partial K Sum.
// Grid: (stat_slots_per_chunk, H, 1), Block: 256, LDS = 8,192 B.
template <bool Aligned16>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void k_rmsnorm_rope_to_hm_stats_d128_r96_kernel(
    const __hip_bfloat16* __restrict__ k_row_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    __hip_bfloat16* __restrict__ k_hm_bf16,
    int32_t hm_head_stride_rows,
    int32_t row_offset,
    float* __restrict__ partial_ksum,
    int32_t chunk_rows,
    int32_t H,
    int32_t stat_slot_base,
    int32_t stat_slots_per_chunk,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    constexpr int32_t HALF_ROT = 48;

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
        const uint4 kw_pk = load_bf16_8_reg(k_norm_w, sub);
        const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
        __hip_bfloat16* __restrict__ hm_head_base =
            k_hm_bf16 + (static_cast<int64_t>(h) * hm_head_stride_rows + row_offset) * D + col8;
        #pragma nounroll
        for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
            const __hip_bfloat16* __restrict__ k_ptr = k_row_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off;
            const uint4 k_raw = *reinterpret_cast<const uint4*>(k_ptr);
            float kv[8];
            unpack_u4_bf16x8(k_raw, kv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk<Aligned16>(kv, kw_pk, cos_row, sin_row, sub, eps);

            const uint4 k_pk = attn_detail::pack_8xf32_to_bf16_u4(
                kv[0], kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7]);
            *reinterpret_cast<uint4*>(hm_head_base + static_cast<int64_t>(t) * D) = k_pk;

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

    store_f32x8_lds(&s_red[sub_r][col8], k_acc);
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

// General fallback for arbitrary rot_dim / optional k_norm_w / unaligned strides.
// Grid: (stat_slots_per_chunk, H, 1), Block: 256, LDS = 8,704 B.
__global__ __launch_bounds__(256)
void fallback_k_rmsnorm_rope_to_hm_stats_d128_kernel(
    const __hip_bfloat16* __restrict__ k_row_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    __hip_bfloat16* __restrict__ k_hm_bf16,
    int32_t hm_head_stride_rows,
    int32_t row_offset,
    float* __restrict__ partial_ksum,
    int32_t chunk_rows,
    int32_t H,
    int32_t rot_dim,
    int32_t stat_slot_base,
    int32_t stat_slots_per_chunk,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_kw[D];
    __shared__ float s_buf[8][D];
    __shared__ float s_red[8][D];

    const int32_t local_slot = static_cast<int32_t>(blockIdx.x);
    const int32_t out_slot   = stat_slot_base + local_slot;
    const int32_t h          = static_cast<int32_t>(blockIdx.y);
    const int32_t tid        = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id    = tid >> 5;
    const int32_t lane       = tid & 31;
    const int32_t half_rot   = rot_dim >> 1;

    if (k_norm_w != nullptr) {
        load_bf16_128_to_lds(s_kw, k_norm_w, tid);
    }
    attn_detail::lds_barrier_gfx12();

    const int32_t rows_per_slot = (chunk_rows > 0) ? ((chunk_rows + stat_slots_per_chunk - 1) / stat_slots_per_chunk) : 0;
    const int32_t t_start = local_slot * rows_per_slot;
    const int32_t t_end   = min(chunk_rows, t_start + rows_per_slot);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __hip_bfloat16* __restrict__ hm_head_base =
        k_hm_bf16 + (static_cast<int64_t>(h) * hm_head_stride_rows + row_offset) * D;

    for (int32_t t = t_start + wave_id; t < t_end; t += 8) {
        const __hip_bfloat16* rp = k_row_bf16 + static_cast<int64_t>(t) * row_stride_elems + static_cast<int64_t>(h) * D;
        __hip_bfloat16* dp = hm_head_base + static_cast<int64_t>(t) * D;
        if (k_norm_w != nullptr) {
            float sq = 0.0f;
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                float x = __bfloat162float(rp[d]);
                s_buf[wave_id][d] = x;
                sq += x * x;
            }
            const float inv_rms = rsqrtf(wave32_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                s_buf[wave_id][d] *= inv_rms * s_kw[d];
            }
            attn_detail::wave_lds_fence_gfx12();
            const float* c_row = (half_rot > 0 && cos_f32) ? (cos_f32 + static_cast<int64_t>(t) * half_rot) : nullptr;
            const float* s_row = (half_rot > 0 && sin_f32) ? (sin_f32 + static_cast<int64_t>(t) * half_rot) : nullptr;
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                float v = s_buf[wave_id][d];
                if (c_row && s_row && d < rot_dim) {
                    if (d < half_rot) {
                        v = v * c_row[d] - s_buf[wave_id][d + half_rot] * s_row[d];
                    } else {
                        const int32_t p = d - half_rot;
                        v = v * c_row[p] + s_buf[wave_id][p] * s_row[p];
                    }
                }
                const __hip_bfloat16 bv = __float2bfloat16(v);
                dp[d] = bv;
                acc[j] += __bfloat162float(bv);
            }
        } else {
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                const __hip_bfloat16 bv = rp[d];
                dp[d] = bv;
                acc[j] += __bfloat162float(bv);
            }
        }
    }

    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        s_red[wave_id][lane + j * 32] = acc[j];
    }
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float ks = 0.0f;
        #pragma unroll
        for (int32_t w = 0; w < 8; ++w) ks += s_red[w][tid];
        partial_ksum[(static_cast<size_t>(out_slot) * H + h) * D + tid] = ks;
    }
}

// 4e-2. V Row-Major -> Head-Major BF16 [H, hm_stride, 128] + Partial V Absmax.
// Leaves partial_ksum untouched; handles chunk_rows == 0 by writing 0.0f to partial_vmax.
// Grid: (stat_slots_per_chunk, H, 1), Block: 256, LDS = 8,192 B.
template <bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void v_to_hm_and_stats_d128_kernel(
    const __hip_bfloat16* __restrict__ v_row_bf16,
    int64_t row_stride_elems,
    __hip_bfloat16* __restrict__ v_hm_bf16,
    int32_t hm_head_stride_rows,
    int32_t row_offset,
    float* __restrict__ partial_vsum,
    float* __restrict__ partial_vmax,
    float* __restrict__ partial_vmin,
    int32_t chunk_rows,
    int32_t H,
    int32_t stat_slot_base,
    int32_t stat_slots_per_chunk)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_red[16][D];

    const int32_t local_slot = static_cast<int32_t>(blockIdx.x);
    const int32_t out_slot   = stat_slot_base + local_slot;
    const int32_t h          = static_cast<int32_t>(blockIdx.y);
    const int32_t tid        = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r      = tid >> 4;
    const int32_t col8       = (tid & 15) * 8;

    const int32_t rows_per_slot = (chunk_rows > 0) ? ((chunk_rows + stat_slots_per_chunk - 1) / stat_slots_per_chunk) : 0;
    const int32_t t_start = local_slot * rows_per_slot;
    const int32_t t_end   = min(chunk_rows, t_start + rows_per_slot);

    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_max[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float v_min[8] = { 1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f};

    if (t_start < t_end) {
        const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
        __hip_bfloat16* __restrict__ hm_head_base =
            v_hm_bf16 + (static_cast<int64_t>(h) * hm_head_stride_rows + row_offset) * D + col8;
        if constexpr (AlignedVec) {
            #pragma nounroll
            for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
                const uint4 vr = *reinterpret_cast<const uint4*>(
                    v_row_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off);
                *reinterpret_cast<uint4*>(hm_head_base + static_cast<int64_t>(t) * D) = vr;
                float vv[8];
                unpack_u4_bf16x8(vr, vv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    v_acc[c] += vv[c];
                    v_max[c]  = fmaxf(v_max[c], vv[c]);
                    v_min[c]  = fminf(v_min[c], vv[c]);
                }
            }
        } else {
            #pragma nounroll
            for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
                const __hip_bfloat16* sp = v_row_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off;
                __hip_bfloat16* dp = hm_head_base + static_cast<int64_t>(t) * D;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const __hip_bfloat16 bv = sp[c];
                    dp[c] = bv;
                    const float vf = __bfloat162float(bv);
                    v_acc[c] += vf;
                    v_max[c]  = fmaxf(v_max[c], vf);
                    v_min[c]  = fminf(v_min[c], vf);
                }
            }
        }
    }

    const size_t out_off = (static_cast<size_t>(out_slot) * H + h) * D + tid;
    store_f32x8_lds(&s_red[sub_r][col8], v_acc);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vs = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vs += s_red[r][tid];
        partial_vsum[out_off] = vs;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_max);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vm_hi = -1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vm_hi = fmaxf(vm_hi, s_red[r][tid]);
        partial_vmax[out_off] = vm_hi;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_min);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vm_lo = 1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vm_lo = fminf(vm_lo, s_red[r][tid]);
        partial_vmin[out_off] = vm_lo;
    }
}

// 4e-3. Head-Major K BF16 [H, hm_stride, 128] -> Centered K_i8 [H, NK*64, 128] + K_scale [H, NK] (+ optional K_blk_mean).
// Supports head-slice batching [h_begin, h_begin + h_count) for forward-aliasing-safe in-place compaction.
// Grid: (NK, h_count, 1), Block: 256, LDS = 8,224 B (WriteKBlkMean=true) or 32 B (false).
template <bool WriteKBlkMean, bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void quant_k_hm_head_slice_d128_kernel(
    const __hip_bfloat16* __restrict__ k_hm_bf16,
    int32_t hm_head_stride_rows,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ out_k_i8,
    float* __restrict__ out_k_scale,
    float* __restrict__ out_k_blk_mean,
    int32_t S_kv,
    int32_t NK,
    int32_t h_begin)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float smem_wmax[8];
    __shared__ float smem_stat[WriteKBlkMean ? 16 : 1][D];

    const int32_t kb        = static_cast<int32_t>(blockIdx.x);
    const int32_t h         = h_begin + static_cast<int32_t>(blockIdx.y);
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t k4        = tid >> 4;  // 0..15 (4 consecutive rows)
    const int32_t sub       = tid & 15;  // 0..15
    const int32_t col8      = sub * 8;   // 0, 8, ..., 120
    const int32_t t0        = kb * 64;
    const int32_t valid_len = max(0, min(64, S_kv - t0));

    const size_t stat_off = static_cast<size_t>(h) * D + col8;
    float km[8];
    load_f32_8_reg(k_mean, static_cast<int32_t>(stat_off), km);

    const __hip_bfloat16* __restrict__ k_head_base =
        k_hm_bf16 + (static_cast<int64_t>(h) * hm_head_stride_rows + t0) * D + col8;

    float k_reg[4][8];
    float kc_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float cmax = 0.0f;

    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        if (r < valid_len) {
            const __hip_bfloat16* kp = k_head_base + static_cast<int64_t>(r) * D;
            float kv[8];
            if constexpr (AlignedVec) {
                unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(kp), kv);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) kv[c] = __bfloat162float(kp[c]);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float kc = kv[c] - km[c];
                k_reg[j][c] = kc;
                cmax = fmaxf(cmax, fabsf(kc));
                if constexpr (WriteKBlkMean) {
                    kc_sum[c] += kc;
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) k_reg[j][c] = 0.0f;
        }
    }

    const float wmax = wave32_max(cmax);
    if ((tid & 31) == 0) {
        smem_wmax[tid >> 5] = wmax;
    }
    attn_detail::lds_barrier_gfx12();

    float bmax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
    bmax       = fmaxf(bmax, fmaxf(fmaxf(smem_wmax[4], smem_wmax[5]), fmaxf(smem_wmax[6], smem_wmax[7])));
    const float ks     = fmaxf(bmax * kInv127, 1e-12f);
    const float inv_ks = fast_rcp_f32(ks);
    if (tid == 0) {
        out_k_scale[static_cast<size_t>(h) * NK + kb] = ks;
    }

    const size_t k_base = (static_cast<size_t>(h) * NK + kb) * 64 * D;
    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        const uint2 pk = (r < valid_len) ? pack_8xf32_to_i8_u2(k_reg[j], inv_ks) : make_uint2(0u, 0u);
        reinterpret_cast<uint2*>(out_k_i8 + k_base + static_cast<size_t>(r) * D)[preswizzle_k_sub_u2(r, sub)] = pk;
    }

    if constexpr (WriteKBlkMean) {
        store_f32x8_lds(&smem_stat[k4][col8], kc_sum);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total_k = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total_k += smem_stat[r][tid];
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            out_k_blk_mean[(static_cast<size_t>(h) * NK + kb) * D + tid] = total_k * inv_len;
        }
    }
}

// 4e-4. Head-Major V BF16 [H, hm_stride, 128] -> Transposed V_T_fp8 [H, NK, 128, 64] (+ optional V_blk_sum).
// Supports head-slice batching [h_begin, h_begin + h_count) for forward-aliasing-safe in-place compaction.
// Grid: (NK, h_count, 1), Block: 256, LDS = 8,704 B.
template <bool WriteVBlkSum, bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void quant_v_hm_head_slice_d128_kernel(
    const __hip_bfloat16* __restrict__ v_hm_bf16,
    int32_t hm_head_stride_rows,
    const float* __restrict__ v_mean,
    const float* __restrict__ v_scale,
    uint8_t* __restrict__ out_v_t_fp8,
    float* __restrict__ out_v_blk_sum,
    int32_t S_kv,
    int32_t NK,
    int32_t h_begin)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ uint32_t smem_vt[D][17]; // 8,704 B ([d=128][k4=16] +1 bank pad; aliases float[16][128])

    const int32_t kb        = static_cast<int32_t>(blockIdx.x);
    const int32_t h         = h_begin + static_cast<int32_t>(blockIdx.y);
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t k4        = tid >> 4;  // 0..15 (4 consecutive rows)
    const int32_t sub       = tid & 15;  // 0..15
    const int32_t col8      = sub * 8;   // 0, 8, ..., 120
    const int32_t t0        = kb * 64;
    const int32_t valid_len = max(0, min(64, S_kv - t0));

    const size_t stat_off = static_cast<size_t>(h) * D + col8;
    float vm[8], vs[8], inv_vs[8];
    if (v_mean != nullptr) {
        load_f32_8_reg(v_mean, static_cast<int32_t>(stat_off), vm);
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) vm[c] = 0.0f;
    }
    load_f32_8_reg(v_scale, static_cast<int32_t>(stat_off), vs);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        inv_vs[c] = fast_rcp_f32(vs[c]);
    }

    const __hip_bfloat16* __restrict__ v_head_base =
        v_hm_bf16 + (static_cast<int64_t>(h) * hm_head_stride_rows + t0) * D + col8;

    float v_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vf_even[8];
    int   fp8_lo[8];

    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        float vv[8];
        if (r < valid_len) {
            const __hip_bfloat16* vp = v_head_base + static_cast<int64_t>(r) * D;
            if constexpr (AlignedVec) {
                unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(vp), vv);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) vv[c] = __bfloat162float(vp[c]);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float vc = vv[c] - vm[c];
                if constexpr (WriteVBlkSum) {
                    v_sum[c] += vc;
                }
                vv[c] = vc * inv_vs[c];
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) vv[c] = 0.0f;
        }

        if (j == 0 || j == 2) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) vf_even[c] = vv[c];
        } else if (j == 1) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) fp8_lo[c] = pack_2xf32_to_fp8_lo(vf_even[c], vv[c]);
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                smem_vt[col8 + c][k4] = pack_2xf32_to_fp8_hi(vf_even[c], vv[c], fp8_lo[c]);
            }
        }
    }

    attn_detail::lds_barrier_gfx12();

    uint4* vt_dst_u4 = reinterpret_cast<uint4*>(
        out_v_t_fp8 + (static_cast<size_t>(h) * NK + kb) * (D * attn_detail::kAttnBc));
    #pragma unroll
    for (int32_t step = 0; step < 2; ++step) {
        const int32_t linear4 = step * 256 + tid;
        const int32_t d_out   = linear4 >> 2;
        const int32_t c16     = linear4 & 3;
        const int32_t k4_base = c16 * 4;
        const uint4 raw_u4 = make_uint4(
            smem_vt[d_out][k4_base + 0],
            smem_vt[d_out][k4_base + 1],
            smem_vt[d_out][k4_base + 2],
            smem_vt[d_out][k4_base + 3]);
        int32_t out_pc = c16;
        const uint4 sw_u4 = attn_detail::kAttnKvPreswizzled
            ? attn_detail::preswizzle_vt_u4(d_out, c16, raw_u4, out_pc)
            : raw_u4;
        vt_dst_u4[d_out * 4 + out_pc] = sw_u4;
    }

    if constexpr (WriteVBlkSum) {
        float (*smem_stat)[D] = reinterpret_cast<float (*)[D]>(&smem_vt[0][0]);
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&smem_stat[k4][col8], v_sum);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total_v = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total_v += smem_stat[r][tid];
            out_v_blk_sum[(static_cast<size_t>(h) * NK + kb) * D + tid] = total_v;
        }
    }
}

// ---------------------------------------------------------------------------
// 4f. v0.5.0 K3: Zero-HM-Staging Head-Outer Direct Micro-Chunk KV Quant Kernels
//     Directly quantizes row-major [chunk_rows, H*D] into preswizzled ws.k_i8 / ws.v_t_fp8.
//     Zero spills, zero ds_bpermute, zero global_inv.
// ---------------------------------------------------------------------------

// 4f-1. Reduce partial_ksum [stat_slots, H, 128] -> k_mean [H, 128] (leaves v_mean/v_scale untouched).
__global__
__attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)))
void k_reduce_mean_d128_kernel(
    const float* __restrict__ partial_ksum,
    float* __restrict__ k_mean,
    int32_t sample_rows,
    int32_t H,
    int32_t stat_slots)
{
    constexpr int32_t D = attn_detail::kAttnD;
    const int32_t h   = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float ks = 0.0f;
    for (int32_t c = 0; c < stat_slots; ++c) {
        ks += partial_ksum[(static_cast<size_t>(c) * H + h) * D + tid];
    }
    const float inv_s = (sample_rows > 0) ? fast_rcp_f32(static_cast<float>(sample_rows)) : 0.0f;
    k_mean[static_cast<size_t>(h) * D + tid] = ks * inv_s;
}

// 4f-2. Direct Row-Major K BF16 (already normed+roped) -> Preswizzled K_i8 + K_scale (+ optional K_blk_mean).
// Grid: (nk_chunk, H, 1), Block: 256.
template <bool WriteKBlkMean, bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void k_row_direct_quant_d128_kernel(
    const __hip_bfloat16* __restrict__ k_row_bf16,
    int64_t row_stride_elems,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ out_k_i8,
    float* __restrict__ out_k_scale,
    float* __restrict__ out_k_blk_mean,
    int32_t eff_rows,
    int32_t NK,
    int32_t kb_base,
    int32_t H)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float smem_wmax[8];
    __shared__ float smem_stat[WriteKBlkMean ? 16 : 1][D];

    const int32_t local_kb  = static_cast<int32_t>(blockIdx.x);
    const int32_t kb        = kb_base + local_kb;
    const int32_t h         = static_cast<int32_t>(blockIdx.y);
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t k4        = tid >> 4;
    const int32_t sub       = tid & 15;
    const int32_t col8      = sub * 8;
    const int32_t t0_local  = local_kb * 64;
    const int32_t valid_len = max(0, min(64, eff_rows - t0_local));

    const size_t stat_off = static_cast<size_t>(h) * D + col8;
    float km[8];
    load_f32_8_reg(k_mean, static_cast<int32_t>(stat_off), km);

    const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
    float k_reg[4][8];
    float kc_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float cmax = 0.0f;

    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        if (r < valid_len) {
            const __hip_bfloat16* kp = k_row_bf16 + static_cast<int64_t>(t0_local + r) * row_stride_elems + hd_off;
            float kv[8];
            if constexpr (AlignedVec) {
                unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(kp), kv);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) kv[c] = __bfloat162float(kp[c]);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float kc = kv[c] - km[c];
                k_reg[j][c] = kc;
                cmax = fmaxf(cmax, fabsf(kc));
                if constexpr (WriteKBlkMean) {
                    kc_sum[c] += kc;
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) k_reg[j][c] = 0.0f;
        }
    }

    const float wmax = wave32_max(cmax);
    if ((tid & 31) == 0) smem_wmax[tid >> 5] = wmax;
    attn_detail::lds_barrier_gfx12();

    float bmax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
    bmax       = fmaxf(bmax, fmaxf(fmaxf(smem_wmax[4], smem_wmax[5]), fmaxf(smem_wmax[6], smem_wmax[7])));
    const float ks     = fmaxf(bmax * kInv127, 1e-12f);
    const float inv_ks = fast_rcp_f32(ks);
    if (tid == 0) {
        out_k_scale[static_cast<size_t>(h) * NK + kb] = ks;
    }

    const size_t k_base = (static_cast<size_t>(h) * NK + kb) * 64 * D;
    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        const uint2 pk = (r < valid_len) ? pack_8xf32_to_i8_u2(k_reg[j], inv_ks) : make_uint2(0u, 0u);
        reinterpret_cast<uint2*>(out_k_i8 + k_base + static_cast<size_t>(r) * D)[preswizzle_k_sub_u2(r, sub)] = pk;
    }

    if constexpr (WriteKBlkMean) {
        store_f32x8_lds(&smem_stat[k4][col8], kc_sum);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total_k = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total_k += smem_stat[r][tid];
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            out_k_blk_mean[(static_cast<size_t>(h) * NK + kb) * D + tid] = total_k * inv_len;
        }
    }
}

// 4f-3. 1-Pass Fused Row-Major K-RMSNorm + Split-Half RoPE (D=128, rot_dim=96) + Center by k_mean
//       -> Preswizzled K_i8 + K_scale (+ optional K_blk_mean). Read-only on k_row_bf16.
// Grid: (nk_chunk, H, 1), Block: 256.
template <bool WriteKBlkMean, bool Aligned16>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void k_rmsnorm_rope_direct_quant_d128_r96_kernel(
    const __hip_bfloat16* __restrict__ k_row_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ out_k_i8,
    float* __restrict__ out_k_scale,
    float* __restrict__ out_k_blk_mean,
    int32_t eff_rows,
    int32_t NK,
    int32_t kb_base,
    int32_t H,
    float eps)
{
    constexpr int32_t D = attn_detail::kAttnD;
    constexpr int32_t HALF_ROT = 48;
    __shared__ float smem_wmax[8];
    __shared__ float smem_stat[WriteKBlkMean ? 16 : 1][D];

    const int32_t local_kb  = static_cast<int32_t>(blockIdx.x);
    const int32_t kb        = kb_base + local_kb;
    const int32_t h         = static_cast<int32_t>(blockIdx.y);
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t k4        = tid >> 4;
    const int32_t sub       = tid & 15;
    const int32_t col8      = sub * 8;
    const int32_t t0_local  = local_kb * 64;
    const int32_t valid_len = max(0, min(64, eff_rows - t0_local));

    const uint4 kw_pk = load_bf16_8_reg(k_norm_w, sub);
    const size_t stat_off = static_cast<size_t>(h) * D + col8;
    float km[8];
    load_f32_8_reg(k_mean, static_cast<int32_t>(stat_off), km);

    const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
    float k_reg[4][8];
    float kc_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float cmax = 0.0f;

    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        if (r < valid_len) {
            const int32_t t_local = t0_local + r;
            const uint4 k_raw = *reinterpret_cast<const uint4*>(
                k_row_bf16 + static_cast<int64_t>(t_local) * row_stride_elems + hd_off);
            float kv[8];
            unpack_u4_bf16x8(k_raw, kv);
            const float* __restrict__ cos_row = cos_f32 + static_cast<int64_t>(t_local) * HALF_ROT;
            const float* __restrict__ sin_row = sin_f32 + static_cast<int64_t>(t_local) * HALF_ROT;
            apply_rmsnorm_rope_d128_r96_pk<Aligned16>(kv, kw_pk, cos_row, sin_row, sub, eps);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float kc = bf16_round_f32(kv[c]) - km[c];
                k_reg[j][c] = kc;
                cmax = fmaxf(cmax, fabsf(kc));
                if constexpr (WriteKBlkMean) {
                    kc_sum[c] += kc;
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) k_reg[j][c] = 0.0f;
        }
    }

    const float wmax = wave32_max(cmax);
    if ((tid & 31) == 0) smem_wmax[tid >> 5] = wmax;
    attn_detail::lds_barrier_gfx12();

    float bmax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
    bmax       = fmaxf(bmax, fmaxf(fmaxf(smem_wmax[4], smem_wmax[5]), fmaxf(smem_wmax[6], smem_wmax[7])));
    const float ks     = fmaxf(bmax * kInv127, 1e-12f);
    const float inv_ks = fast_rcp_f32(ks);
    if (tid == 0) {
        out_k_scale[static_cast<size_t>(h) * NK + kb] = ks;
    }

    const size_t k_base = (static_cast<size_t>(h) * NK + kb) * 64 * D;
    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        const uint2 pk = (r < valid_len) ? pack_8xf32_to_i8_u2(k_reg[j], inv_ks) : make_uint2(0u, 0u);
        reinterpret_cast<uint2*>(out_k_i8 + k_base + static_cast<size_t>(r) * D)[preswizzle_k_sub_u2(r, sub)] = pk;
    }

    if constexpr (WriteKBlkMean) {
        store_f32x8_lds(&smem_stat[k4][col8], kc_sum);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total_k = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total_k += smem_stat[r][tid];
            const float inv_len = (valid_len > 0) ? fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            out_k_blk_mean[(static_cast<size_t>(h) * NK + kb) * D + tid] = total_k * inv_len;
        }
    }
}

// 4f-4. Row-Major V partial stats (sum/max/min) over first micro-chunk (zero HM write).
// Grid: (stat_slots, H, 1), Block: 256.
template <bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void v_row_partial_stats_d128_kernel(
    const __hip_bfloat16* __restrict__ v_row_bf16,
    int64_t row_stride_elems,
    float* __restrict__ partial_vsum,
    float* __restrict__ partial_vmax,
    float* __restrict__ partial_vmin,
    int32_t eff_rows,
    int32_t H,
    int32_t stat_slots)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ float s_red[16][D];

    const int32_t slot  = static_cast<int32_t>(blockIdx.x);
    const int32_t h     = static_cast<int32_t>(blockIdx.y);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r = tid >> 4;
    const int32_t col8  = (tid & 15) * 8;

    const int32_t rows_per_slot = (eff_rows > 0) ? ((eff_rows + stat_slots - 1) / stat_slots) : 0;
    const int32_t t_start = slot * rows_per_slot;
    const int32_t t_end   = min(eff_rows, t_start + rows_per_slot);

    float v_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v_max[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float v_min[8] = { 1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f};

    if (t_start < t_end) {
        const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
        if constexpr (AlignedVec) {
            #pragma nounroll
            for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
                const uint4 vr = *reinterpret_cast<const uint4*>(
                    v_row_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off);
                float vv[8];
                unpack_u4_bf16x8(vr, vv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    v_acc[c] += vv[c];
                    v_max[c]  = fmaxf(v_max[c], vv[c]);
                    v_min[c]  = fminf(v_min[c], vv[c]);
                }
            }
        } else {
            #pragma nounroll
            for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
                const __hip_bfloat16* sp = v_row_bf16 + static_cast<int64_t>(t) * row_stride_elems + hd_off;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float vf = __bfloat162float(sp[c]);
                    v_acc[c] += vf;
                    v_max[c]  = fmaxf(v_max[c], vf);
                    v_min[c]  = fminf(v_min[c], vf);
                }
            }
        }
    }

    const size_t out_off = (static_cast<size_t>(slot) * H + h) * D + tid;
    store_f32x8_lds(&s_red[sub_r][col8], v_acc);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vs = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vs += s_red[r][tid];
        partial_vsum[out_off] = vs;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_max);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vm_hi = -1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vm_hi = fmaxf(vm_hi, s_red[r][tid]);
        partial_vmax[out_off] = vm_hi;
    }
    attn_detail::lds_barrier_gfx12();
    store_f32x8_lds(&s_red[sub_r][col8], v_min);
    attn_detail::lds_barrier_gfx12();
    if (tid < D) {
        float vm_lo = 1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) vm_lo = fminf(vm_lo, s_red[r][tid]);
        partial_vmin[out_off] = vm_lo;
    }
}

// 4f-5. Reduce partial V stats -> v_mean [H, 128] & v_scale [H, 128] with optional headroom (leaves k_mean untouched).
__global__
__attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)))
void v_reduce_stats_d128_kernel(
    const float* __restrict__ partial_vsum,
    const float* __restrict__ partial_vmax,
    const float* __restrict__ partial_vmin,
    float* __restrict__ v_mean,
    float* __restrict__ v_scale,
    int32_t sample_rows,
    int32_t H,
    int32_t stat_slots,
    bool smooth_v,
    float scale_headroom)
{
    constexpr int32_t D = attn_detail::kAttnD;
    const int32_t h   = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    float vs    = 0.0f;
    float vm_hi = -1e30f;
    float vm_lo =  1e30f;
    for (int32_t c = 0; c < stat_slots; ++c) {
        const size_t off = (static_cast<size_t>(c) * H + h) * D + tid;
        vs    += partial_vsum[off];
        vm_hi  = fmaxf(vm_hi, partial_vmax[off]);
        vm_lo  = fminf(vm_lo, partial_vmin[off]);
    }
    if (vm_hi < vm_lo) { vm_hi = 0.0f; vm_lo = 0.0f; }
    const size_t hd_off = static_cast<size_t>(h) * D + tid;
    if (smooth_v) {
        const float inv_s = (sample_rows > 0) ? fast_rcp_f32(static_cast<float>(sample_rows)) : 0.0f;
        const float vm    = vs * inv_s;
        const float dev   = fmaxf(fabsf(vm_hi - vm), fabsf(vm_lo - vm));
        v_mean[hd_off]    = vm;
        v_scale[hd_off]   = fmaxf((dev * scale_headroom) * (1.0f / attn_detail::kFp8Max), 1e-6f);
    } else {
        const float amax  = fmaxf(fabsf(vm_hi), fabsf(vm_lo));
        v_mean[hd_off]    = 0.0f;
        v_scale[hd_off]   = fmaxf((amax * scale_headroom) * (1.0f / attn_detail::kFp8Max), 1e-6f);
    }
}

// 4f-6. Direct Row-Major V BF16 -> Center (v - v_mean) + LDS Transpose + Preswizzled V_T_fp8 (+ centered V_blk_sum).
// Grid: (nk_chunk, H, 1), Block: 256.
template <bool WriteVBlkSum, bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void v_row_direct_quant_d128_kernel(
    const __hip_bfloat16* __restrict__ v_row_bf16,
    int64_t row_stride_elems,
    const float* __restrict__ v_mean,
    const float* __restrict__ v_scale,
    uint8_t* __restrict__ out_v_t_fp8,
    float* __restrict__ out_v_blk_sum,
    int32_t eff_rows,
    int32_t NK,
    int32_t kb_base,
    int32_t H)
{
    constexpr int32_t D = attn_detail::kAttnD;
    __shared__ uint32_t smem_vt[D][17];

    const int32_t local_kb  = static_cast<int32_t>(blockIdx.x);
    const int32_t kb        = kb_base + local_kb;
    const int32_t h         = static_cast<int32_t>(blockIdx.y);
    const int32_t tid       = static_cast<int32_t>(threadIdx.x);
    const int32_t k4        = tid >> 4;
    const int32_t sub       = tid & 15;
    const int32_t col8      = sub * 8;
    const int32_t t0_local  = local_kb * 64;
    const int32_t valid_len = max(0, min(64, eff_rows - t0_local));

    const size_t stat_off = static_cast<size_t>(h) * D + col8;
    float vm[8], vs[8], inv_vs[8];
    if (v_mean != nullptr) {
        load_f32_8_reg(v_mean, static_cast<int32_t>(stat_off), vm);
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) vm[c] = 0.0f;
    }
    load_f32_8_reg(v_scale, static_cast<int32_t>(stat_off), vs);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        inv_vs[c] = fast_rcp_f32(vs[c]);
    }

    const int64_t hd_off = static_cast<int64_t>(h) * D + col8;
    float v_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vf_even[8];
    int   fp8_lo[8];

    #pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t r = k4 * 4 + j;
        float vv[8];
        if (r < valid_len) {
            const __hip_bfloat16* vp = v_row_bf16 + static_cast<int64_t>(t0_local + r) * row_stride_elems + hd_off;
            if constexpr (AlignedVec) {
                unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(vp), vv);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) vv[c] = __bfloat162float(vp[c]);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float vc = vv[c] - vm[c];
                if constexpr (WriteVBlkSum) {
                    v_sum[c] += vc;
                }
                vv[c] = vc * inv_vs[c];
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) vv[c] = 0.0f;
        }

        if (j == 0 || j == 2) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) vf_even[c] = vv[c];
        } else if (j == 1) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) fp8_lo[c] = pack_2xf32_to_fp8_lo(vf_even[c], vv[c]);
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                smem_vt[col8 + c][k4] = pack_2xf32_to_fp8_hi(vf_even[c], vv[c], fp8_lo[c]);
            }
        }
    }

    attn_detail::lds_barrier_gfx12();

    uint4* vt_dst_u4 = reinterpret_cast<uint4*>(
        out_v_t_fp8 + (static_cast<size_t>(h) * NK + kb) * (D * attn_detail::kAttnBc));
    #pragma unroll
    for (int32_t step = 0; step < 2; ++step) {
        const int32_t linear4 = step * 256 + tid;
        const int32_t d_out   = linear4 >> 2;
        const int32_t c16     = linear4 & 3;
        const int32_t k4_base = c16 * 4;
        const uint4 raw_u4 = make_uint4(
            smem_vt[d_out][k4_base + 0],
            smem_vt[d_out][k4_base + 1],
            smem_vt[d_out][k4_base + 2],
            smem_vt[d_out][k4_base + 3]);
        int32_t out_pc = c16;
        const uint4 sw_u4 = attn_detail::kAttnKvPreswizzled
            ? attn_detail::preswizzle_vt_u4(d_out, c16, raw_u4, out_pc)
            : raw_u4;
        vt_dst_u4[d_out * 4 + out_pc] = sw_u4;
    }

    if constexpr (WriteVBlkSum) {
        float (*smem_stat)[D] = reinterpret_cast<float (*)[D]>(&smem_vt[0][0]);
        attn_detail::lds_barrier_gfx12();
        store_f32x8_lds(&smem_stat[k4][col8], v_sum);
        attn_detail::lds_barrier_gfx12();
        if (tid < D) {
            float total_v = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total_v += smem_stat[r][tid];
            out_v_blk_sum[(static_cast<size_t>(h) * NK + kb) * D + tid] = total_v;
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
        const bool cs_aligned16 =
            (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);
        if (write_q_blk_mean) {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(qk_rmsnorm_rope_quant_stats_d128_r96_kernel<true, true>),
                    grid, dim3(256), 0, stream,
                    qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32,
                    ws.q_i8, ws.q_scale, ws.q_blk_mean,
                    ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
                    S, H, nq, qb_quant_start, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(qk_rmsnorm_rope_quant_stats_d128_r96_kernel<true, false>),
                    grid, dim3(256), 0, stream,
                    qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32,
                    ws.q_i8, ws.q_scale, ws.q_blk_mean,
                    ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
                    S, H, nq, qb_quant_start, eps);
            }
        } else {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(qk_rmsnorm_rope_quant_stats_d128_r96_kernel<false, true>),
                    grid, dim3(256), 0, stream,
                    qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32,
                    ws.q_i8, ws.q_scale, nullptr,
                    ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
                    S, H, nq, qb_quant_start, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(qk_rmsnorm_rope_quant_stats_d128_r96_kernel<false, false>),
                    grid, dim3(256), 0, stream,
                    qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32,
                    ws.q_i8, ws.q_scale, nullptr,
                    ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
                    S, H, nq, qb_quant_start, eps);
            }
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
        k_ptr, v_ptr, row_stride,
        ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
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
        const bool cs_aligned16 =
            (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);
        const int64_t head_stride = static_cast<int64_t>(D);
        if (write_q_blk_mean) {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<true, true>),
                    grid, dim3(256), 0, stream,
                    q_bf16, row_stride_elems, head_stride, q_norm_w, cos_f32, sin_f32,
                    q_ws.q_i8, q_ws.q_scale, q_ws.q_blk_mean, S_q, nq, 0, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<true, false>),
                    grid, dim3(256), 0, stream,
                    q_bf16, row_stride_elems, head_stride, q_norm_w, cos_f32, sin_f32,
                    q_ws.q_i8, q_ws.q_scale, q_ws.q_blk_mean, S_q, nq, 0, eps);
            }
        } else {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<false, true>),
                    grid, dim3(256), 0, stream,
                    q_bf16, row_stride_elems, head_stride, q_norm_w, cos_f32, sin_f32,
                    q_ws.q_i8, q_ws.q_scale, nullptr, S_q, nq, 0, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<false, false>),
                    grid, dim3(256), 0, stream,
                    q_bf16, row_stride_elems, head_stride, q_norm_w, cos_f32, sin_f32,
                    q_ws.q_i8, q_ws.q_scale, nullptr, S_q, nq, 0, eps);
            }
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
        const bool cs_aligned16 =
            (chunk_rows == 0) ||
            (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);
        if (cs_aligned16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_k_rmsnorm_rope_stats_d128_r96_kernel<true>),
                grid, dim3(256), 0, stream,
                k_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                kv_ws.partial_ksum, chunk_rows, H, stat_slot_base, stat_slots_per_chunk, eps);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_k_rmsnorm_rope_stats_d128_r96_kernel<false>),
                grid, dim3(256), 0, stream,
                k_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                kv_ws.partial_ksum, chunk_rows, H, stat_slot_base, stat_slots_per_chunk, eps);
        }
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
        k_bf16, nullptr, row_stride_elems,
        kv_ws.partial_ksum, nullptr, nullptr, nullptr,
        chunk_rows, H, stat_slot_base, stat_slots_per_chunk);
}

// ---------------------------------------------------------------------------
// 5. Wave 2 Head-Outer Auxiliary Launch Entrypoints (model-agnostic)
// ---------------------------------------------------------------------------

void launch_single_q_rmsnorm_rope_quant_head_slice(
    const __hip_bfloat16* q_bf16,
    int64_t row_stride_elems,
    int64_t head_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int8_t* out_q_i8,
    float* out_q_scale,
    float* out_q_blk_mean,
    int32_t S_q, int32_t h_begin, int32_t h_count,
    int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream)
{
    if (S_q <= 0 || h_count <= 0 || h_begin < 0 || D != attn_detail::kAttnD || rot_dim != 96) return;
    if (!q_bf16 || !q_norm_w || !cos_f32 || !sin_f32 || !out_q_i8 || !out_q_scale) return;
    if ((row_stride_elems & 7) != 0 || (head_stride_elems & 7) != 0) return;
    if (((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(out_q_i8)) & 15ULL) != 0ULL) return;

    const int32_t nq = (S_q + attn_detail::kAttnBr - 1) / attn_detail::kAttnBr;
    dim3 grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(h_count), 1);
    const bool write_mean = (out_q_blk_mean != nullptr);
    const bool cs_aligned16 =
        (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);

    if (write_mean) {
        if (cs_aligned16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<true, true>),
                grid, dim3(256), 0, stream,
                q_bf16, row_stride_elems, head_stride_elems, q_norm_w, cos_f32, sin_f32,
                out_q_i8, out_q_scale, out_q_blk_mean, S_q, nq, h_begin, eps);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<true, false>),
                grid, dim3(256), 0, stream,
                q_bf16, row_stride_elems, head_stride_elems, q_norm_w, cos_f32, sin_f32,
                out_q_i8, out_q_scale, out_q_blk_mean, S_q, nq, h_begin, eps);
        }
    } else {
        if (cs_aligned16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<false, true>),
                grid, dim3(256), 0, stream,
                q_bf16, row_stride_elems, head_stride_elems, q_norm_w, cos_f32, sin_f32,
                out_q_i8, out_q_scale, nullptr, S_q, nq, h_begin, eps);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(single_q_rmsnorm_rope_quant_d128_r96_kernel<false, false>),
                grid, dim3(256), 0, stream,
                q_bf16, row_stride_elems, head_stride_elems, q_norm_w, cos_f32, sin_f32,
                out_q_i8, out_q_scale, nullptr, S_q, nq, h_begin, eps);
        }
    }
}

void launch_kv_stats_head_slice(
    const __hip_bfloat16* k_bf16,
    int64_t k_row_stride_elems,
    int64_t k_head_stride_elems,
    const __hip_bfloat16* v_bf16,
    int64_t v_row_stride_elems,
    int64_t v_head_stride_elems,
    float* partial_ksum,
    float* partial_vsum,
    float* partial_vmax,
    float* partial_vmin,
    float* out_k_mean,
    float* out_v_mean,
    float* out_v_scale,
    int32_t S_kv, int32_t h_begin, int32_t h_count,
    int32_t D, int32_t stat_slots,
    hipStream_t stream,
    bool smooth_v = true)
{
    if (S_kv <= 0 || h_count <= 0 || h_begin < 0 || D != attn_detail::kAttnD || stat_slots <= 0) return;
    if (!k_bf16 || !v_bf16 || !partial_ksum || !partial_vmax || !out_k_mean || !out_v_scale) return;

    dim3 pgrid(static_cast<uint32_t>(stat_slots), static_cast<uint32_t>(h_count), 1);
    hipLaunchKernelGGL(
        kv_partial_stats_head_slice_d128_kernel,
        pgrid, dim3(256), 0, stream,
        k_bf16, k_row_stride_elems, k_head_stride_elems,
        v_bf16, v_row_stride_elems, v_head_stride_elems,
        partial_ksum, partial_vsum, partial_vmax, partial_vmin,
        S_kv, h_begin, h_count, stat_slots);

    hipLaunchKernelGGL(
        kv_reduce_stats_head_slice_d128_kernel,
        dim3(static_cast<uint32_t>(h_count)), dim3(128), 0, stream,
        partial_ksum, partial_vsum, partial_vmax, partial_vmin,
        out_k_mean, out_v_mean, out_v_scale,
        S_kv, h_count, stat_slots, smooth_v);
}

void launch_kv_preprocess_head_slice(
    const __hip_bfloat16* k_bf16,
    int64_t k_row_stride_elems,
    int64_t k_head_stride_elems,
    const __hip_bfloat16* v_bf16,
    int64_t v_row_stride_elems,
    int64_t v_head_stride_elems,
    const float* k_mean,
    const float* v_mean,
    const float* v_scale,
    int8_t* out_k_i8,
    float* out_k_scale,
    uint8_t* out_v_t_fp8,
    float* out_k_blk_mean,
    float* out_v_blk_sum,
    int32_t chunk_rows, int32_t S_kv,
    int32_t kb_base, int32_t h_begin, int32_t h_count,
    int32_t D, hipStream_t stream)
{
    if (chunk_rows <= 0 || S_kv <= 0 || h_count <= 0 || h_begin < 0 || kb_base < 0 || D != attn_detail::kAttnD) return;
    if (!k_bf16 || !v_bf16 || !k_mean || !v_scale || !out_k_i8 || !out_k_scale || !out_v_t_fp8) return;

    const int32_t NK       = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    const int32_t nk_chunk = (chunk_rows + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk_chunk <= 0 || kb_base + nk_chunk > NK) return;

    dim3 grid(static_cast<uint32_t>(nk_chunk), static_cast<uint32_t>(h_count), 1);
    const bool wk = (out_k_blk_mean != nullptr);
    const bool wv = (out_v_blk_sum != nullptr);
    const bool aligned_vec =
        (((reinterpret_cast<uintptr_t>(k_bf16) | reinterpret_cast<uintptr_t>(v_bf16)) & 15ULL) == 0ULL) &&
        (((k_row_stride_elems | k_head_stride_elems | v_row_stride_elems | v_head_stride_elems) & 7) == 0);

#define R9700_LAUNCH_KV_PREPROC_HS(WK, WV, AL) \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(kv_preprocess_head_slice_d128_kernel<WK, WV, AL>), \
        grid, dim3(256), 0, stream, \
        k_bf16, k_row_stride_elems, k_head_stride_elems, \
        v_bf16, v_row_stride_elems, v_head_stride_elems, \
        k_mean, v_mean, v_scale, out_k_i8, out_k_scale, out_v_t_fp8, \
        out_k_blk_mean, out_v_blk_sum, \
        chunk_rows, S_kv, NK, kb_base, h_begin)

    if (aligned_vec) {
        if (wk && wv)       { R9700_LAUNCH_KV_PREPROC_HS(true,  true,  true); }
        else if (wk)        { R9700_LAUNCH_KV_PREPROC_HS(true,  false, true); }
        else if (wv)        { R9700_LAUNCH_KV_PREPROC_HS(false, true,  true); }
        else                { R9700_LAUNCH_KV_PREPROC_HS(false, false, true); }
    } else {
        if (wk && wv)       { R9700_LAUNCH_KV_PREPROC_HS(true,  true,  false); }
        else if (wk)        { R9700_LAUNCH_KV_PREPROC_HS(true,  false, false); }
        else if (wv)        { R9700_LAUNCH_KV_PREPROC_HS(false, true,  false); }
        else                { R9700_LAUNCH_KV_PREPROC_HS(false, false, false); }
    }
#undef R9700_LAUNCH_KV_PREPROC_HS
}

void launch_compact_d2d_b128_batch(
    void* dst_base,
    size_t dst_stride_bytes,
    const void* src_base,
    size_t src_stride_bytes,
    size_t copy_bytes_per_head,
    int32_t h_begin,
    int32_t h_count,
    hipStream_t stream)
{
    if (!dst_base || !src_base || copy_bytes_per_head == 0ULL || h_count <= 0 || h_begin < 0) return;
    // Target ~16 KiB per CTA (256 threads x 4 uint4 = 16 KiB/iter), capped at 1024 CTAs/head.
    const size_t raw_ctas = (copy_bytes_per_head + 16383ULL) >> 14;
    const uint32_t ctas_per_head = static_cast<uint32_t>(std::max<size_t>(1ULL, std::min<size_t>(1024ULL, raw_ctas)));
    dim3 grid(ctas_per_head, static_cast<uint32_t>(h_count), 1);
    hipLaunchKernelGGL(
        compact_d2d_b128_batch_kernel,
        grid, dim3(256), 0, stream,
        static_cast<uint8_t*>(dst_base), dst_stride_bytes,
        static_cast<const uint8_t*>(src_base), src_stride_bytes,
        copy_bytes_per_head, h_begin);
}

void launch_compact_d2d_5batch_forward(
    void* dst_base,
    size_t dst_stride_bytes,
    const void* src_base,
    size_t src_stride_bytes,
    size_t copy_bytes_per_head,
    int32_t H,
    hipStream_t stream)
{
    if (!dst_base || !src_base || copy_bytes_per_head == 0ULL || H <= 0) return;
    int32_t h_begin = 0;
    int32_t batch_size = 2;
    while (h_begin < H) {
        const int32_t h_count = std::min(batch_size, H - h_begin);
        launch_compact_d2d_b128_batch(
            dst_base, dst_stride_bytes,
            src_base, src_stride_bytes,
            copy_bytes_per_head, h_begin, h_count, stream);
        h_begin += h_count;
        batch_size <<= 1;
    }
}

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
        if (!k_row_bf16 || !k_hm_bf16) return;
        if (row_stride_elems < static_cast<int64_t>(H) * D) return;
        if (row_offset < 0 || row_offset + chunk_rows > hm_head_stride_rows) return;
        if (k_norm_w != nullptr && rot_dim > 0 && (!cos_f32 || !sin_f32)) return;
    }

    auto kv_ws = attn_detail::bind_attn_kv_workspace(kv_workspace, attn_detail::kAttnBc, H, D, false);
    dim3 grid(static_cast<uint32_t>(stat_slots_per_chunk), static_cast<uint32_t>(H), 1);

    const bool aligned_fast =
        (k_norm_w != nullptr) && (rot_dim == 96) &&
        (chunk_rows == 0 || ((row_stride_elems & 7) == 0)) &&
        (((reinterpret_cast<uintptr_t>(kv_workspace) |
           (chunk_rows > 0 ? (reinterpret_cast<uintptr_t>(k_row_bf16) | reinterpret_cast<uintptr_t>(k_hm_bf16)) : 0ULL)) & 15ULL) == 0ULL) &&
        (chunk_rows == 0 || (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 7ULL) == 0ULL));

    if (aligned_fast) {
        const bool cs_aligned16 =
            (chunk_rows == 0) ||
            (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);
        if (cs_aligned16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_rmsnorm_rope_to_hm_stats_d128_r96_kernel<true>),
                grid, dim3(256), 0, stream,
                k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                k_hm_bf16, hm_head_stride_rows, row_offset,
                kv_ws.partial_ksum, chunk_rows, H, stat_slot_base, stat_slots_per_chunk, eps);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_rmsnorm_rope_to_hm_stats_d128_r96_kernel<false>),
                grid, dim3(256), 0, stream,
                k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                k_hm_bf16, hm_head_stride_rows, row_offset,
                kv_ws.partial_ksum, chunk_rows, H, stat_slot_base, stat_slots_per_chunk, eps);
        }
        return;
    }

    hipLaunchKernelGGL(
        fallback_k_rmsnorm_rope_to_hm_stats_d128_kernel,
        grid, dim3(256), 0, stream,
        k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
        k_hm_bf16, hm_head_stride_rows, row_offset,
        kv_ws.partial_ksum, chunk_rows, H, rot_dim, stat_slot_base, stat_slots_per_chunk, eps);
}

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
    hipStream_t stream)
{
    if (chunk_rows < 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!kv_workspace) return;
    if (stat_slot_base < 0 || stat_slots_per_chunk <= 0 ||
        stat_slot_base + stat_slots_per_chunk > attn_detail::kStatChunks) {
        return;
    }
    if (chunk_rows > 0) {
        if (!v_row_bf16 || !v_hm_bf16) return;
        if (row_stride_elems < static_cast<int64_t>(H) * D) return;
        if (row_offset < 0 || row_offset + chunk_rows > hm_head_stride_rows) return;
    }

    auto kv_ws = attn_detail::bind_attn_kv_workspace(kv_workspace, attn_detail::kAttnBc, H, D, false);
    dim3 grid(static_cast<uint32_t>(stat_slots_per_chunk), static_cast<uint32_t>(H), 1);

    const bool aligned_vec =
        (chunk_rows == 0) ||
        ((((reinterpret_cast<uintptr_t>(v_row_bf16) | reinterpret_cast<uintptr_t>(v_hm_bf16)) & 15ULL) == 0ULL) &&
         ((row_stride_elems & 7) == 0));

    if (aligned_vec) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(v_to_hm_and_stats_d128_kernel<true>),
            grid, dim3(256), 0, stream,
            v_row_bf16, row_stride_elems, v_hm_bf16, hm_head_stride_rows, row_offset,
            kv_ws.partial_vsum, kv_ws.partial_vmax, kv_ws.partial_vmin,
            chunk_rows, H, stat_slot_base, stat_slots_per_chunk);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(v_to_hm_and_stats_d128_kernel<false>),
            grid, dim3(256), 0, stream,
            v_row_bf16, row_stride_elems, v_hm_bf16, hm_head_stride_rows, row_offset,
            kv_ws.partial_vsum, kv_ws.partial_vmax, kv_ws.partial_vmin,
            chunk_rows, H, stat_slot_base, stat_slots_per_chunk);
    }
}

void launch_quant_k_hm_to_kv_ws(
    const __hip_bfloat16* k_hm_bf16,
    int32_t hm_head_stride_rows,
    void* kv_workspace,
    void* kv_stats_aux,
    int32_t S_kv, int32_t H, int32_t D,
    bool write_k_blk_mean,
    hipStream_t stream)
{
    if (!k_hm_bf16 || !kv_workspace || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (hm_head_stride_rows < S_kv) return;

    const int32_t NK = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        kv_workspace, S_kv, H, D,
        /*sparse=*/(kv_stats_aux == nullptr) && write_k_blk_mean,
        kv_stats_aux);
    float* k_blk_mean_dst = write_k_blk_mean ? kv_ws.k_blk_mean : nullptr;
    const bool wk = (k_blk_mean_dst != nullptr);
    const bool aligned_vec = ((reinterpret_cast<uintptr_t>(k_hm_bf16) & 15ULL) == 0ULL);

    const size_t src_head_bytes = static_cast<size_t>(hm_head_stride_rows) * D * sizeof(__hip_bfloat16);
    const size_t dst_head_bytes = static_cast<size_t>(NK) * attn_detail::kAttnBc * D * sizeof(int8_t);
    const uintptr_t src_lo = reinterpret_cast<uintptr_t>(k_hm_bf16);
    const uintptr_t src_hi = src_lo + static_cast<size_t>(H) * src_head_bytes;
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(kv_ws.k_i8);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(H) * dst_head_bytes;
    const bool ki8_overlaps_src = (dst_lo < src_hi) && (src_lo < dst_hi);

    // Guard k_scale against aliasing unread k_hm_bf16 during forward compaction:
    // stage in dead partial_vmax (never partial_ksum, so Pass V reduce_stats preserves k_mean).
    const size_t k_scale_bytes = static_cast<size_t>(H) * static_cast<size_t>(NK) * sizeof(float);
    const uintptr_t ks_lo = reinterpret_cast<uintptr_t>(kv_ws.k_scale);
    const uintptr_t ks_hi = ks_lo + k_scale_bytes;
    const bool kscale_overlaps_src = (ks_lo < src_hi) && (src_lo < ks_hi);
    const size_t partial_vmax_bytes = static_cast<size_t>(attn_detail::kStatChunks) * H * D * sizeof(float);
    const bool stage_kscale = kscale_overlaps_src && (k_scale_bytes <= partial_vmax_bytes);
    float* k_scale_dst = stage_kscale ? kv_ws.partial_vmax : kv_ws.k_scale;

    auto launch_slice = [&](int32_t h_begin, int32_t h_count) {
        dim3 grid(static_cast<uint32_t>(NK), static_cast<uint32_t>(h_count), 1);
        if (aligned_vec) {
            if (wk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_k_hm_head_slice_d128_kernel<true, true>),
                    grid, dim3(256), 0, stream,
                    k_hm_bf16, hm_head_stride_rows, kv_ws.k_mean,
                    kv_ws.k_i8, k_scale_dst, k_blk_mean_dst, S_kv, NK, h_begin);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_k_hm_head_slice_d128_kernel<false, true>),
                    grid, dim3(256), 0, stream,
                    k_hm_bf16, hm_head_stride_rows, kv_ws.k_mean,
                    kv_ws.k_i8, k_scale_dst, nullptr, S_kv, NK, h_begin);
            }
        } else {
            if (wk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_k_hm_head_slice_d128_kernel<true, false>),
                    grid, dim3(256), 0, stream,
                    k_hm_bf16, hm_head_stride_rows, kv_ws.k_mean,
                    kv_ws.k_i8, k_scale_dst, k_blk_mean_dst, S_kv, NK, h_begin);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_k_hm_head_slice_d128_kernel<false, false>),
                    grid, dim3(256), 0, stream,
                    k_hm_bf16, hm_head_stride_rows, kv_ws.k_mean,
                    kv_ws.k_i8, k_scale_dst, nullptr, S_kv, NK, h_begin);
            }
        }
    };

    if (!ki8_overlaps_src) {
        launch_slice(0, H);
    } else if (src_lo >= dst_lo + dst_head_bytes) {
        // Forward-aliasing safe batching (exact 5 doubling batches [0..1],[2..5],[6..13],[14..29],[30..55] at slack=2*B1).
        int32_t h_begin = 0;
        while (h_begin < H) {
            const size_t gap = (src_lo - dst_lo) + static_cast<size_t>(h_begin) * src_head_bytes;
            const int32_t safe_end = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(H), gap / dst_head_bytes));
            const int32_t h_count = std::max<int32_t>(1, safe_end - h_begin);
            launch_slice(h_begin, h_count);
            h_begin += h_count;
        }
    } else {
        // Conservative per-head fallback if slack < 1 head
        for (int32_t h = 0; h < H; ++h) {
            launch_slice(h, 1);
        }
    }

    if (stage_kscale) {
        (void)hipMemcpyAsync(kv_ws.k_scale, kv_ws.partial_vmax, k_scale_bytes, hipMemcpyDeviceToDevice, stream);
    }
}

void launch_quant_v_hm_to_kv_ws(
    const __hip_bfloat16* v_hm_bf16,
    int32_t hm_head_stride_rows,
    void* kv_workspace,
    void* kv_stats_aux,
    int32_t S_kv, int32_t H, int32_t D,
    bool write_v_blk_sum,
    hipStream_t stream)
{
    if (!v_hm_bf16 || !kv_workspace || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (hm_head_stride_rows < S_kv) return;

    const int32_t NK = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        kv_workspace, S_kv, H, D,
        /*sparse=*/(kv_stats_aux == nullptr) && write_v_blk_sum,
        kv_stats_aux);
    float* v_blk_sum_dst = write_v_blk_sum ? kv_ws.v_blk_sum : nullptr;
    const bool wv = (v_blk_sum_dst != nullptr);
    const bool aligned_vec = ((reinterpret_cast<uintptr_t>(v_hm_bf16) & 15ULL) == 0ULL);

    const size_t src_head_bytes = static_cast<size_t>(hm_head_stride_rows) * D * sizeof(__hip_bfloat16);
    const size_t dst_head_bytes = static_cast<size_t>(NK) * D * attn_detail::kAttnBc * sizeof(uint8_t);
    const uintptr_t src_lo = reinterpret_cast<uintptr_t>(v_hm_bf16);
    const uintptr_t src_hi = src_lo + static_cast<size_t>(H) * src_head_bytes;
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(kv_ws.v_t_fp8);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(H) * dst_head_bytes;
    const bool vt_overlaps_src = (dst_lo < src_hi) && (src_lo < dst_hi);

    auto launch_slice = [&](int32_t h_begin, int32_t h_count) {
        dim3 grid(static_cast<uint32_t>(NK), static_cast<uint32_t>(h_count), 1);
        if (aligned_vec) {
            if (wv) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_v_hm_head_slice_d128_kernel<true, true>),
                    grid, dim3(256), 0, stream,
                    v_hm_bf16, hm_head_stride_rows, kv_ws.v_mean, kv_ws.v_scale,
                    kv_ws.v_t_fp8, v_blk_sum_dst, S_kv, NK, h_begin);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_v_hm_head_slice_d128_kernel<false, true>),
                    grid, dim3(256), 0, stream,
                    v_hm_bf16, hm_head_stride_rows, kv_ws.v_mean, kv_ws.v_scale,
                    kv_ws.v_t_fp8, nullptr, S_kv, NK, h_begin);
            }
        } else {
            if (wv) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_v_hm_head_slice_d128_kernel<true, false>),
                    grid, dim3(256), 0, stream,
                    v_hm_bf16, hm_head_stride_rows, kv_ws.v_mean, kv_ws.v_scale,
                    kv_ws.v_t_fp8, v_blk_sum_dst, S_kv, NK, h_begin);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(quant_v_hm_head_slice_d128_kernel<false, false>),
                    grid, dim3(256), 0, stream,
                    v_hm_bf16, hm_head_stride_rows, kv_ws.v_mean, kv_ws.v_scale,
                    kv_ws.v_t_fp8, nullptr, S_kv, NK, h_begin);
            }
        }
    };

    if (!vt_overlaps_src) {
        launch_slice(0, H);
    } else if (src_lo >= dst_lo + dst_head_bytes) {
        int32_t h_begin = 0;
        while (h_begin < H) {
            const size_t gap = (src_lo - dst_lo) + static_cast<size_t>(h_begin) * src_head_bytes;
            const int32_t safe_end = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(H), gap / dst_head_bytes));
            const int32_t h_count = std::max<int32_t>(1, safe_end - h_begin);
            launch_slice(h_begin, h_count);
            h_begin += h_count;
        }
    } else {
        for (int32_t h = 0; h < H; ++h) {
            launch_slice(h, 1);
        }
    }
}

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
    hipStream_t stream)
{
    if (chunk_rows <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (row_offset < 0 || (row_offset & 63) != 0 || row_offset >= S_kv) return;
    if (!k_row_bf16 || !kv_workspace) return;
    if (row_stride_elems < static_cast<int64_t>(H) * D) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) return;
    if (k_norm_w != nullptr && rot_dim > 0 && (!cos_f32 || !sin_f32)) return;

    const int32_t NK       = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    const int32_t kb_base  = row_offset / attn_detail::kAttnBc;
    const int32_t eff_rows = std::min(chunk_rows, S_kv - row_offset);
    const int32_t nk_chunk = (eff_rows + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk_chunk <= 0 || kb_base + nk_chunk > NK) return;

    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        kv_workspace, S_kv, H, D,
        /*sparse=*/(kv_stats_aux == nullptr) && write_k_blk_mean,
        kv_stats_aux);
    float* k_blk_mean_dst = write_k_blk_mean ? kv_ws.k_blk_mean : nullptr;
    const bool wk = (k_blk_mean_dst != nullptr);

    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(k_row_bf16) & 15ULL) == 0ULL) &&
        ((row_stride_elems & 7) == 0);
    const bool aligned_fast =
        (k_norm_w != nullptr) && (rot_dim == 96) && aligned_vec &&
        ((reinterpret_cast<uintptr_t>(kv_workspace) & 15ULL) == 0ULL) &&
        (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 7ULL) == 0ULL);
    const bool cs_aligned16 =
        aligned_fast &&
        (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);

    dim3 qgrid(static_cast<uint32_t>(nk_chunk), static_cast<uint32_t>(H), 1);

    if (is_first_chunk) {
        const int32_t stat_slots = std::max<int32_t>(1, std::min<int32_t>(attn_detail::kStatChunks, nk_chunk));
        dim3 sgrid(static_cast<uint32_t>(stat_slots), static_cast<uint32_t>(H), 1);
        if (aligned_fast) {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(single_k_rmsnorm_rope_stats_d128_r96_kernel<true>),
                    sgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                    kv_ws.partial_ksum, eff_rows, H, 0, stat_slots, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(single_k_rmsnorm_rope_stats_d128_r96_kernel<false>),
                    sgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                    kv_ws.partial_ksum, eff_rows, H, 0, stat_slots, eps);
            }
        } else {
            if (k_norm_w != nullptr) {
                launch_single_rmsnorm_rope_split_half_inplace(
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
                    eff_rows, H, D, rot_dim, eps, stream);
            }
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(fallback_kv_partial_stats_d128_kernel<false>),
                sgrid, dim3(256), 0, stream,
                k_row_bf16, nullptr, row_stride_elems,
                kv_ws.partial_ksum, nullptr, nullptr, nullptr,
                eff_rows, H, 0, stat_slots);
        }
        hipLaunchKernelGGL(
            k_reduce_mean_d128_kernel,
            dim3(static_cast<uint32_t>(H)), dim3(128), 0, stream,
            kv_ws.partial_ksum, kv_ws.k_mean, eff_rows, H, stat_slots);

        // Pass 2: quantize already-normed/roped k_row_bf16 directly to preswizzled ws.k_i8
        if (aligned_vec) {
            if (wk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<true, true>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, k_blk_mean_dst,
                    eff_rows, NK, kb_base, H);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<false, true>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, nullptr,
                    eff_rows, NK, kb_base, H);
            }
        } else {
            if (wk) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<true, false>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, k_blk_mean_dst,
                    eff_rows, NK, kb_base, H);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<false, false>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, nullptr,
                    eff_rows, NK, kb_base, H);
            }
        }
        return;
    }

    // Subsequent chunks: 1-pass fused K-RMSNorm + RoPE + Center by ws.k_mean -> Preswizzled ws.k_i8
    if (aligned_fast) {
        if (wk) {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rmsnorm_rope_direct_quant_d128_r96_kernel<true, true>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, k_blk_mean_dst,
                    eff_rows, NK, kb_base, H, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rmsnorm_rope_direct_quant_d128_r96_kernel<true, false>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, k_blk_mean_dst,
                    eff_rows, NK, kb_base, H, eps);
            }
        } else {
            if (cs_aligned16) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rmsnorm_rope_direct_quant_d128_r96_kernel<false, true>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, nullptr,
                    eff_rows, NK, kb_base, H, eps);
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rmsnorm_rope_direct_quant_d128_r96_kernel<false, false>),
                    qgrid, dim3(256), 0, stream,
                    k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32, kv_ws.k_mean,
                    kv_ws.k_i8, kv_ws.k_scale, nullptr,
                    eff_rows, NK, kb_base, H, eps);
            }
        }
        return;
    }

    if (k_norm_w != nullptr) {
        launch_single_rmsnorm_rope_split_half_inplace(
            k_row_bf16, row_stride_elems, k_norm_w, cos_f32, sin_f32,
            eff_rows, H, D, rot_dim, eps, stream);
    }
    if (aligned_vec) {
        if (wk) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<true, true>),
                qgrid, dim3(256), 0, stream,
                k_row_bf16, row_stride_elems, kv_ws.k_mean,
                kv_ws.k_i8, kv_ws.k_scale, k_blk_mean_dst,
                eff_rows, NK, kb_base, H);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<false, true>),
                qgrid, dim3(256), 0, stream,
                k_row_bf16, row_stride_elems, kv_ws.k_mean,
                kv_ws.k_i8, kv_ws.k_scale, nullptr,
                eff_rows, NK, kb_base, H);
        }
    } else {
        if (wk) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<true, false>),
                qgrid, dim3(256), 0, stream,
                k_row_bf16, row_stride_elems, kv_ws.k_mean,
                kv_ws.k_i8, kv_ws.k_scale, k_blk_mean_dst,
                eff_rows, NK, kb_base, H);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_row_direct_quant_d128_kernel<false, false>),
                qgrid, dim3(256), 0, stream,
                k_row_bf16, row_stride_elems, kv_ws.k_mean,
                kv_ws.k_i8, kv_ws.k_scale, nullptr,
                eff_rows, NK, kb_base, H);
        }
    }
}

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
    hipStream_t stream)
{
    if (chunk_rows <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (row_offset < 0 || (row_offset & 63) != 0 || row_offset >= S_kv) return;
    if (!v_row_bf16 || !kv_workspace) return;
    if (row_stride_elems < static_cast<int64_t>(H) * D) return;

    const int32_t NK       = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    const int32_t kb_base  = row_offset / attn_detail::kAttnBc;
    const int32_t eff_rows = std::min(chunk_rows, S_kv - row_offset);
    const int32_t nk_chunk = (eff_rows + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk_chunk <= 0 || kb_base + nk_chunk > NK) return;

    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        kv_workspace, S_kv, H, D,
        /*sparse=*/(kv_stats_aux == nullptr) && write_v_blk_sum,
        kv_stats_aux);
    float* v_blk_sum_dst = write_v_blk_sum ? kv_ws.v_blk_sum : nullptr;
    const bool wv = (v_blk_sum_dst != nullptr);
    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(v_row_bf16) & 15ULL) == 0ULL) &&
        ((row_stride_elems & 7) == 0);

    if (is_first_chunk) {
        const int32_t stat_slots = std::max<int32_t>(1, std::min<int32_t>(attn_detail::kStatChunks, nk_chunk));
        dim3 sgrid(static_cast<uint32_t>(stat_slots), static_cast<uint32_t>(H), 1);
        if (aligned_vec) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(v_row_partial_stats_d128_kernel<true>),
                sgrid, dim3(256), 0, stream,
                v_row_bf16, row_stride_elems,
                kv_ws.partial_vsum, kv_ws.partial_vmax, kv_ws.partial_vmin,
                eff_rows, H, stat_slots);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(v_row_partial_stats_d128_kernel<false>),
                sgrid, dim3(256), 0, stream,
                v_row_bf16, row_stride_elems,
                kv_ws.partial_vsum, kv_ws.partial_vmax, kv_ws.partial_vmin,
                eff_rows, H, stat_slots);
        }
        const float headroom = (eff_rows < S_kv) ? 2.0f : 1.0f;
        hipLaunchKernelGGL(
            v_reduce_stats_d128_kernel,
            dim3(static_cast<uint32_t>(H)), dim3(128), 0, stream,
            kv_ws.partial_vsum, kv_ws.partial_vmax, kv_ws.partial_vmin,
            kv_ws.v_mean, kv_ws.v_scale,
            eff_rows, H, stat_slots, smooth_v, headroom);
    }

    const float* v_mean_ptr = smooth_v ? kv_ws.v_mean : nullptr;
    dim3 qgrid(static_cast<uint32_t>(nk_chunk), static_cast<uint32_t>(H), 1);
    if (aligned_vec) {
        if (wv) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(v_row_direct_quant_d128_kernel<true, true>),
                qgrid, dim3(256), 0, stream,
                v_row_bf16, row_stride_elems, v_mean_ptr, kv_ws.v_scale,
                kv_ws.v_t_fp8, v_blk_sum_dst, eff_rows, NK, kb_base, H);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(v_row_direct_quant_d128_kernel<false, true>),
                qgrid, dim3(256), 0, stream,
                v_row_bf16, row_stride_elems, v_mean_ptr, kv_ws.v_scale,
                kv_ws.v_t_fp8, nullptr, eff_rows, NK, kb_base, H);
        }
    } else {
        if (wv) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(v_row_direct_quant_d128_kernel<true, false>),
                qgrid, dim3(256), 0, stream,
                v_row_bf16, row_stride_elems, v_mean_ptr, kv_ws.v_scale,
                kv_ws.v_t_fp8, v_blk_sum_dst, eff_rows, NK, kb_base, H);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(v_row_direct_quant_d128_kernel<false, false>),
                qgrid, dim3(256), 0, stream,
                v_row_bf16, row_stride_elems, v_mean_ptr, kv_ws.v_scale,
                kv_ws.v_t_fp8, nullptr, eff_rows, NK, kb_base, H);
        }
    }
}

} // namespace r9700::kernels

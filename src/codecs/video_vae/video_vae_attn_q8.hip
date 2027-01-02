#include "codecs/video_vae/video_vae.hpp"
#include "kernels/attn_common.hpp"
#include "r9700/cache_hints.cuh"
#include <algorithm>

namespace r9700::video_vae::kernels {
namespace {
using namespace r9700::kernels::attn_detail;
struct alignas(16) BF16x8 { __hip_bfloat16 v[8]; };

__device__ __forceinline__ float row_max8_f32(float v) {
    int b = __float_as_int(v); v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true)));
    b = __float_as_int(v); v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true)));
    b = __float_as_int(v); return fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, true)));
}

__device__ __forceinline__ float row_sum8_f32(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    return v;
}

__device__ __forceinline__ float lane_xor8_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}

__device__ __forceinline__ float lane_xor16_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}

// Split-half RoPE (rot_dim=48, half_rot=24) mate exchange across 8 lanes per head (col8 = lane & 7):
// col8: 0<->3 (d 0..7 <-> 24..31), 1<->4 (d 8..15 <-> 32..39), 2<->5 (d 16..23 <-> 40..47), 6->6, 7->7.
// Single v_permlane16_b32 instruction (0 LDS, 0 ds_bpermute!).
__device__ __forceinline__ float perm_rope48_mate_f32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x76210543u, 0xfea98dcbu, false, true));
}

__device__ __forceinline__ void store_lds_64x64(void* stage_ptr, int32_t row, int32_t c16, uint4 v) {
    reinterpret_cast<uint4*>(stage_ptr)[row * 4 + (c16 ^ ((row >> 1) & 3))] = ((row & 8) != 0) ? make_uint4(v.z, v.w, v.x, v.y) : v;
}

__device__ __forceinline__ i32x2 load_lds_64x64(const void* stage_ptr, int32_t blk16, int32_t idx16, int32_t sub4, int32_t half) {
    const int32_t row = blk16 * 16 + idx16, pc = sub4 ^ ((idx16 >> 1) & 3), ph = half ^ ((idx16 >> 3) & 1);
    return reinterpret_cast<const i32x2*>(reinterpret_cast<const uint4*>(stage_ptr) + row * 4 + pc)[ph];
}

// Vectorized BF16x8 per-channel V amax reduction: 32 rows x 8 BF16x8 cols per CTA (128B coalesced cache lines).
__global__ __launch_bounds__(256)
void k_vit3d_v_scale_d64(const __hip_bfloat16* __restrict__ qkv_bf16, float* __restrict__ v_scale, int32_t S, int32_t H) {
    __shared__ float smem[8][64];
    const int32_t h = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wid = tid >> 5, lane = tid & 31;
    const int32_t r32 = tid >> 3, c8 = tid & 7, d0 = c8 * 8;
    const size_t qkv_stride = static_cast<size_t>(H) * 192;
    const __hip_bfloat16* v_ptr = qkv_bf16 + static_cast<size_t>(b) * S * qkv_stride + static_cast<size_t>(h) * 192 + 128 + d0;
    float amax[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t s = r32; s < S; s += 32) {
        const BF16x8 vv = *reinterpret_cast<const BF16x8*>(v_ptr + static_cast<size_t>(s) * qkv_stride);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax[i] = fmaxf(amax[i], fabsf(__bfloat162float(vv.v[i])));
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax[i] = fmaxf(amax[i], lane_xor8_f32(amax[i]));
        amax[i] = fmaxf(amax[i], lane_xor16_f32(amax[i]));
    }
    if ((lane >> 3) == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem[wid][d0 + i] = amax[i];
        }
    }
    lds_barrier_gfx12();
    if (tid < 64) {
        const float m0 = fmaxf(fmaxf(smem[0][tid], smem[1][tid]), fmaxf(smem[2][tid], smem[3][tid]));
        const float m1 = fmaxf(fmaxf(smem[4][tid], smem[5][tid]), fmaxf(smem[6][tid], smem[7][tid]));
        v_scale[(static_cast<size_t>(b) * H + h) * 64 + tid] = fmaxf(fmaxf(m0, m1) * (1.0f / kFp8Max), 1e-12f);
    }
}

template <bool FUSE_QK_ROPE>
__global__ __launch_bounds__(256)
void k_vit3d_qkv_quant_d64(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ v_scale,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_t_fp8,
    int32_t S,
    int32_t H,
    int32_t NK,
    float norm_eps)
{
    // Bank-conflict-free 4x4-tile LDS buffer for V -> V^T transpose via ds_load_b128 + v_perm_b32 (0 ds_load_u8!)
    __shared__ alignas(16) uint4 smem_v[16][16];
    __shared__ float smem_kmax[8];
    const int32_t kb = static_cast<int32_t>(blockIdx.x), h = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wid = tid >> 5, lane = tid & 31, sub_row = lane >> 3, col8 = lane & 7, d0 = col8 * 8;
    const size_t bh = static_cast<size_t>(b) * H + h, s_pad = static_cast<size_t>(NK) * 64, qkv_stride = static_cast<size_t>(H) * 192;
    const float4* vs4 = reinterpret_cast<const float4*>(v_scale + bh * 64 + d0);
    const float4 vs0 = vs4[0], vs1 = vs4[1];
    const float inv_vs[8] = {1.0f/vs0.x, 1.0f/vs0.y, 1.0f/vs0.z, 1.0f/vs0.w, 1.0f/vs1.x, 1.0f/vs1.y, 1.0f/vs1.z, 1.0f/vs1.w};
    const int32_t tc0 = col8 * 2;
    const int32_t tc1 = tc0 + 1;
    const int32_t sw_tc0 = (tc0 >> 1) | ((tc0 & 1) << 3);
    const int32_t sw_tc1 = (tc1 >> 1) | ((tc1 & 1) << 3);
    const int32_t p_base = (col8 < 3) ? d0 : (d0 - 24);
    float kf[2][8], k_amax = 0.0f;

    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t r = p * 32 + wid * 4 + sub_row, s = kb * 64 + r;
        const int32_t tr = r >> 2;
        const int32_t r_in4 = r & 3;
        const size_t q_off = (bh * s_pad + static_cast<size_t>(s)) * 64 + d0;
        if (s < S) {
            const __hip_bfloat16* rp = qkv_bf16 + (static_cast<size_t>(b) * S + s) * qkv_stride + static_cast<size_t>(h) * 192;
            const BF16x8 qv = *reinterpret_cast<const BF16x8*>(rp + d0);
            const BF16x8 kv = *reinterpret_cast<const BF16x8*>(rp + 64 + d0);
            const BF16x8 vv = *reinterpret_cast<const BF16x8*>(rp + 128 + d0);
            float qf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = __bfloat162float(qv.v[i]);
                kf[p][i] = __bfloat162float(kv.v[i]);
            }
            if constexpr (FUSE_QK_ROPE) {
                float q_sq = 0.0f, k_sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q_sq = fmaf(qf[i], qf[i], q_sq);
                    k_sq = fmaf(kf[p][i], kf[p][i], k_sq);
                }
                const float q_rstd = rsqrtf(row_sum8_f32(q_sq) * (1.0f / 64.0f) + norm_eps);
                const float k_rstd = rsqrtf(row_sum8_f32(k_sq) * (1.0f / 64.0f) + norm_eps);
                float ca[8], sa[8];
                if (col8 < 6) {
                    const float* cos_row = rope_cos + static_cast<size_t>(s) * 24 + p_base;
                    const float* sin_row = rope_sin + static_cast<size_t>(s) * 24 + p_base;
                    const float4 c0 = *reinterpret_cast<const float4*>(cos_row);
                    const float4 c1 = *reinterpret_cast<const float4*>(cos_row + 4);
                    const float4 s0 = *reinterpret_cast<const float4*>(sin_row);
                    const float4 s1 = *reinterpret_cast<const float4*>(sin_row + 4);
                    ca[0] = c0.x; ca[1] = c0.y; ca[2] = c0.z; ca[3] = c0.w;
                    ca[4] = c1.x; ca[5] = c1.y; ca[6] = c1.z; ca[7] = c1.w;
                    sa[0] = s0.x; sa[1] = s0.y; sa[2] = s0.z; sa[3] = s0.w;
                    sa[4] = s1.x; sa[5] = s1.y; sa[6] = s1.z; sa[7] = s1.w;
                }
                const bool first_half = (col8 < 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qn = qf[i] * q_rstd;
                    const float kn = kf[p][i] * k_rstd;
                    const float q_mate = perm_rope48_mate_f32(qn);
                    const float k_mate = perm_rope48_mate_f32(kn);
                    float qr = qn, kr = kn;
                    if (col8 < 6) {
                        qr = first_half ? (qn * ca[i] - q_mate * sa[i]) : (q_mate * sa[i] + qn * ca[i]);
                        kr = first_half ? (kn * ca[i] - k_mate * sa[i]) : (k_mate * sa[i] + kn * ca[i]);
                    }
                    qf[i]    = __bfloat162float(__float2bfloat16(qr));
                    kf[p][i] = __bfloat162float(__float2bfloat16(kr));
                }
            }
            float q_amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_amax = fmaxf(q_amax, fabsf(qf[i]));
                k_amax = fmaxf(k_amax, fabsf(kf[p][i]));
            }
            q_amax = row_max8_f32(q_amax);
            const float qs = fmaxf(q_amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qs = (q_amax > 1e-12f) ? (127.0f / q_amax) : 0.0f;
            int8_t qi[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) qi[i] = quant_f32_to_i8(qf[i] * inv_qs);
            *reinterpret_cast<uint64_t*>(q_i8 + q_off) = *reinterpret_cast<const uint64_t*>(qi);
            if (col8 == 0) q_scale[bh * s_pad + static_cast<size_t>(s)] = qs;
            const uint32_t vlo = static_cast<uint32_t>(pack_4xf32_to_fp8_e4m3(
                __bfloat162float(vv.v[0])*inv_vs[0], __bfloat162float(vv.v[1])*inv_vs[1],
                __bfloat162float(vv.v[2])*inv_vs[2], __bfloat162float(vv.v[3])*inv_vs[3]));
            const uint32_t vhi = static_cast<uint32_t>(pack_4xf32_to_fp8_e4m3(
                __bfloat162float(vv.v[4])*inv_vs[4], __bfloat162float(vv.v[5])*inv_vs[5],
                __bfloat162float(vv.v[6])*inv_vs[6], __bfloat162float(vv.v[7])*inv_vs[7]));
            reinterpret_cast<uint32_t*>(&smem_v[tc0][tr ^ sw_tc0])[r_in4] = vlo;
            reinterpret_cast<uint32_t*>(&smem_v[tc1][tr ^ sw_tc1])[r_in4] = vhi;
        } else {
            *reinterpret_cast<uint64_t*>(q_i8 + q_off) = 0ull;
            if (col8 == 0) q_scale[bh * s_pad + static_cast<size_t>(s)] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kf[p][i] = 0.0f;
            reinterpret_cast<uint32_t*>(&smem_v[tc0][tr ^ sw_tc0])[r_in4] = 0u;
            reinterpret_cast<uint32_t*>(&smem_v[tc1][tr ^ sw_tc1])[r_in4] = 0u;
        }
    }
    k_amax = wave32_max_f32(k_amax);
    if (lane == 0) smem_kmax[wid] = k_amax;
    lds_barrier_gfx12();
    const float blk_kmax = fmaxf(fmaxf(fmaxf(smem_kmax[0], smem_kmax[1]), fmaxf(smem_kmax[2], smem_kmax[3])),
                                 fmaxf(fmaxf(smem_kmax[4], smem_kmax[5]), fmaxf(smem_kmax[6], smem_kmax[7])));
    const float ks = fmaxf(blk_kmax * (1.0f / 127.0f), 1e-12f);
    const float inv_ks = (blk_kmax > 1e-12f) ? (127.0f / blk_kmax) : 0.0f;
    if (tid == 0) k_scale[bh * NK + kb] = ks;
    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t s = kb * 64 + p * 32 + wid * 4 + sub_row;
        int8_t ki[8] = {0,0,0,0,0,0,0,0};
        if (s < S) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) ki[i] = quant_f32_to_i8(kf[p][i] * inv_ks);
        }
        *reinterpret_cast<uint64_t*>(k_i8 + (bh * s_pad + static_cast<size_t>(s)) * 64 + d0) = *reinterpret_cast<const uint64_t*>(ki);
    }

    // 4x4 byte transpose of V -> V^T using 1x ds_load_b128 + 8x v_perm_b32 (0 ds_load_u8!)
    const int32_t tc = tid >> 4; // 0..15 (d_base = tc * 4)
    const int32_t tr = tid & 15; // 0..15 (r_base = tr * 4)
    const int32_t sw_tc = (tc >> 1) | ((tc & 1) << 3);
    const uint4 v4 = smem_v[tc][tr ^ sw_tc];
    const uint32_t t0 = __builtin_amdgcn_perm(v4.y, v4.x, 0x05010400u);
    const uint32_t t1 = __builtin_amdgcn_perm(v4.w, v4.z, 0x05010400u);
    const uint32_t t2 = __builtin_amdgcn_perm(v4.y, v4.x, 0x07030602u);
    const uint32_t t3 = __builtin_amdgcn_perm(v4.w, v4.z, 0x07030602u);
    const uint32_t o0 = __builtin_amdgcn_perm(t1, t0, 0x05040100u);
    const uint32_t o1 = __builtin_amdgcn_perm(t1, t0, 0x07060302u);
    const uint32_t o2 = __builtin_amdgcn_perm(t3, t2, 0x05040100u);
    const uint32_t o3 = __builtin_amdgcn_perm(t3, t2, 0x07060302u);
    uint32_t* vt_u32 = reinterpret_cast<uint32_t*>(v_t_fp8 + (bh * NK + kb) * 4096) + (tc * 4) * 16 + tr;
    vt_u32[0]  = o0;
    vt_u32[16] = o1;
    vt_u32[32] = o2;
    vt_u32[48] = o3;
}

__global__ R9700_LAUNCH_BOUNDS_W12_512
void k_vit3d_flash_attn_d64_q8_fp8_batched(
    const int8_t* __restrict__ q_i8, const float* __restrict__ q_scale, const int8_t* __restrict__ k_i8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_t_fp8, const float* __restrict__ v_scale, __hip_bfloat16* __restrict__ out_bf16,
    int32_t S, int32_t H, int32_t NK, float attn_scale) {
    __shared__ alignas(16) int8_t  smem_k[2][64][64];
    __shared__ alignas(16) uint8_t smem_vt[2][64][64];
    const int32_t qb256 = static_cast<int32_t>(blockIdx.x), h = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx16 = lane & 15;
    const int32_t load_idx = tid & 255;
    const bool is_k_loader = (tid < 256);
    const size_t bh = static_cast<size_t>(b) * H + h, s_pad = static_cast<size_t>(NK) * 64;
    const int32_t q_global = qb256 * 256 + wave_id * 16 + idx16, q_clamped = (q_global < S) ? q_global : (S - 1);
    i32x2 q_reg[4];
    const int8_t* q_row_ptr = q_i8 + (bh * s_pad + q_clamped) * 64;
    #pragma unroll
    for (int32_t ds = 0; ds < 4; ++ds) q_reg[ds] = *reinterpret_cast<const i32x2*>(q_row_ptr + ds * 16 + half * 8);
    const float q_row_scale_log2e = q_scale[bh * s_pad + q_clamped] * attn_scale * kLog2E;
    f32x8 o_acc[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    float m_i = -1e30f, neg_m_shifted = 8.0f - (-1e20f), l_i = 0.0f;
    const uint4* k_head_u4  = reinterpret_cast<const uint4*>(k_i8 + bh * s_pad * 64);
    const float* ks_head_base = k_scale + bh * NK;
    const uint4* vt_head_u4 = reinterpret_cast<const uint4*>(v_t_fp8 + bh * NK * 4096);
    if (is_k_loader) {
        store_lds_64x64(smem_k[0], load_idx >> 2, load_idx & 3, k_head_u4[load_idx]);
    } else {
        store_lds_64x64(smem_vt[0], load_idx >> 2, load_idx & 3, vt_head_u4[load_idx]);
    }
    float s_scale = q_row_scale_log2e * ks_head_base[0];
    lds_barrier_gfx12();
    const uint8_t* smem_k_u8 = reinterpret_cast<const uint8_t*>(&smem_k[0][0][0]), *smem_vt_u8 = &smem_vt[0][0][0];
    const uint32_t sw = static_cast<uint32_t>((idx16 >> 1) & 3), ph = static_cast<uint32_t>(half ^ ((idx16 >> 3) & 1));
    const uint32_t row_off = static_cast<uint32_t>(idx16 * 64) + ph * 8u;

    auto run_pair_full = [&](uint32_t stage_bytes, int32_t ks_base) __attribute__((always_inline)) {
        i32x8 acc0 = {0,0,0,0,0,0,0,0};
        i32x8 acc1 = {0,0,0,0,0,0,0,0};
        const uint32_t k_base = stage_bytes + row_off + static_cast<uint32_t>(ks_base * 1024);
        #pragma unroll
        for (int32_t ds = 0; ds < 4; ++ds) {
            const uint32_t off = k_base + ((static_cast<uint32_t>(ds) ^ sw) << 4);
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lds_load_b64_off(smem_k_u8, off), true, q_reg[ds], acc0, false);
            acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lds_load_b64_off(smem_k_u8, off + 1024u), true, q_reg[ds], acc1, false);
        }
        int32_t m_i32 = acc0[0];
        #pragma unroll
        for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc0[r]);
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc1[r]);
        const float m_pair = static_cast<float>(max(m_i32, swap_half_wave32_i32(m_i32))) * s_scale;
        if (!wave32_any(m_pair > m_i + kPvTauLog2)) return;
        if (m_pair > m_i) {
            const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha;
            m_i = m_pair;
            neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f);
        }
        // sub=0 exp2f + FP8 pack
        const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[0]), s_scale, neg_m_shifted));
        const float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[1]), s_scale, neg_m_shifted));
        const float p2 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[2]), s_scale, neg_m_shifted));
        const float p3 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[3]), s_scale, neg_m_shifted));
        float p_sum = (p0 + p1) + (p2 + p3);
        i32x2 p_fp8_0;
        p_fp8_0[0] = pack_4xf32_prob_to_fp8_e4m3(p0, p1, p2, p3);
        const float p4 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[4]), s_scale, neg_m_shifted));
        const float p5 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[5]), s_scale, neg_m_shifted));
        const float p6 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[6]), s_scale, neg_m_shifted));
        const float p7 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[7]), s_scale, neg_m_shifted));
        p_sum += (p4 + p5) + (p6 + p7);
        p_fp8_0[1] = pack_4xf32_prob_to_fp8_e4m3(p4, p5, p6, p7);
        __builtin_amdgcn_sched_barrier(0);

        // Interleave sub=0 P*V FP8 WMMAs (Matrix pipe) with sub=1 exp2f (SFU pipe)
        const uint32_t vt_off0 = stage_bytes + row_off + ((static_cast<uint32_t>(ks_base) ^ sw) << 4);
        o_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lds_load_b64_off(smem_vt_u8, vt_off0 + 0u),    p_fp8_0, o_acc[0]);
        o_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lds_load_b64_off(smem_vt_u8, vt_off0 + 1024u), p_fp8_0, o_acc[1]);

        const float q0 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[0]), s_scale, neg_m_shifted));
        const float q1 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[1]), s_scale, neg_m_shifted));
        const float q2 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[2]), s_scale, neg_m_shifted));
        const float q3 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[3]), s_scale, neg_m_shifted));
        p_sum += (q0 + q1) + (q2 + q3);
        i32x2 p_fp8_1;
        p_fp8_1[0] = pack_4xf32_prob_to_fp8_e4m3(q0, q1, q2, q3);

        o_acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lds_load_b64_off(smem_vt_u8, vt_off0 + 2048u), p_fp8_0, o_acc[2]);
        o_acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lds_load_b64_off(smem_vt_u8, vt_off0 + 3072u), p_fp8_0, o_acc[3]);

        const float q4 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[4]), s_scale, neg_m_shifted));
        const float q5 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[5]), s_scale, neg_m_shifted));
        const float q6 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[6]), s_scale, neg_m_shifted));
        const float q7 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[7]), s_scale, neg_m_shifted));
        p_sum += (q4 + q5) + (q6 + q7);
        p_fp8_1[1] = pack_4xf32_prob_to_fp8_e4m3(q4, q5, q6, q7);
        l_i += p_sum + swap_half_wave32(p_sum);

        const uint32_t vt_off1 = stage_bytes + row_off + ((static_cast<uint32_t>(ks_base + 1) ^ sw) << 4);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                lds_load_b64_off(smem_vt_u8, vt_off1 + static_cast<uint32_t>(dt * 1024)), p_fp8_1, o_acc[dt]);
        }
    };

    // Main pipelined full-tile loop: kb + 1 < NK is unconditionally true (0 branch, 0 PHI s_wait_loadcnt!)
    const int32_t full_nk = S >> 6;
    const int32_t main_end = (full_nk < NK) ? full_nk : (full_nk - 1);
    for (int32_t kb = 0; kb < main_end; ++kb) {
        const int32_t cur = kb & 1, nxt = cur ^ 1;
        const uint32_t stage_bytes = static_cast<uint32_t>(cur) << 12;
        const size_t pf_off = static_cast<size_t>(kb + 1) * 256 + static_cast<size_t>(load_idx);
        const uint4 pf_val = is_k_loader ? k_head_u4[pf_off] : vt_head_u4[pf_off];
        const float next_ks = ks_head_base[kb + 1];
        __builtin_amdgcn_sched_barrier(0);
        run_pair_full(stage_bytes, 0);
        __builtin_amdgcn_sched_barrier(0);
        run_pair_full(stage_bytes, 2);
        __builtin_amdgcn_sched_barrier(0);
        if (is_k_loader) {
            store_lds_64x64(smem_k[nxt], load_idx >> 2, load_idx & 3, pf_val);
        } else {
            store_lds_64x64(smem_vt[nxt], load_idx >> 2, load_idx & 3, pf_val);
        }
        s_scale = q_row_scale_log2e * next_ks;
        lds_barrier_gfx12();
    }
    if (full_nk == NK && full_nk > 0) {
        const uint32_t stage_bytes = static_cast<uint32_t>((full_nk - 1) & 1) << 12;
        run_pair_full(stage_bytes, 0);
        run_pair_full(stage_bytes, 2);
    } else if (full_nk < NK) {
        const int32_t cur = full_nk & 1, kb_t0 = full_nk * 64;
        for (int32_t pair = 0; pair < 2; ++pair) {
            float s_f32[2][8], m_local = -1e30f;
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                const int32_t ks = pair * 2 + sub, k_base_global = kb_t0 + ks * 16 + half * 8;
                i32x8 s_i32 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int32_t ds = 0; ds < 4; ++ds) s_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, load_lds_64x64(smem_k[cur], ks, idx16, ds, half), true, q_reg[ds], s_i32, false);
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) { float sv = (k_base_global + r < S) ? (static_cast<float>(s_i32[r]) * s_scale) : -1e30f; s_f32[sub][r] = sv; m_local = fmaxf(m_local, sv); }
            }
            const float m_pair = fmaxf(m_local, swap_half_wave32(m_local));
            if (m_pair > m_i) { const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair); l_i *= alpha; for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha; m_i = m_pair; }
            const float m_shifted = fmaxf(m_i, -1e20f) - 8.0f;
            float p_sum = 0.0f;
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                float p[8];
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) p[r] = __builtin_amdgcn_exp2f(s_f32[sub][r] - m_shifted);
                p_sum += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                i32x2 p_fp8 = {pack_4xf32_prob_to_fp8_e4m3(p[0], p[1], p[2], p[3]), pack_4xf32_prob_to_fp8_e4m3(p[4], p[5], p[6], p[7])};
                const int32_t ks = pair * 2 + sub;
                #pragma unroll
                for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(load_lds_64x64(smem_vt[cur], dt, idx16, ks, half), p_fp8, o_acc[dt]);
            }
            l_i += p_sum + swap_half_wave32(p_sum);
        }
    }
    if (q_global < S) {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const float* vs_ptr = v_scale + bh * 64;
        __hip_bfloat16* out_row = out_bf16 + ((static_cast<size_t>(b) * S + q_global) * H + h) * 64;
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            const float4 vs0 = *reinterpret_cast<const float4*>(vs_ptr + d_base);
            const float4 vs1 = *reinterpret_cast<const float4*>(vs_ptr + d_base + 4);
            *reinterpret_cast<uint4*>(out_row + d_base) = pack_8xf32_to_bf16_u4(
                o_acc[dt][0] * (vs0.x * inv_denom), o_acc[dt][1] * (vs0.y * inv_denom),
                o_acc[dt][2] * (vs0.z * inv_denom), o_acc[dt][3] * (vs0.w * inv_denom),
                o_acc[dt][4] * (vs1.x * inv_denom), o_acc[dt][5] * (vs1.y * inv_denom),
                o_acc[dt][6] * (vs1.z * inv_denom), o_acc[dt][7] * (vs1.w * inv_denom));
        }
    }
}

// 1-Wave (32 threads) tail kernel for S % 256 in [1, 16] (e.g. S=1029 -> full 256-row CTAs + 1-wave 5-row tail).
// Eliminates 15 idle waves (251 dead rows) in the final CTA with zero cross-wave barriers and 8 KiB LDS.
__global__ __launch_bounds__(32)
void k_vit3d_flash_attn_d64_q8_fp8_tail_w1(
    const int8_t* __restrict__ q_i8, const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_i8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_t_fp8, const float* __restrict__ v_scale,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t q_start, int32_t S, int32_t H, int32_t NK, float attn_scale) {
    __shared__ alignas(16) int8_t  smem_k[64][64];
    __shared__ alignas(16) uint8_t smem_vt[64][64];
    const int32_t h = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t half = lane >> 4, idx16 = lane & 15;
    const size_t bh = static_cast<size_t>(b) * H + h, s_pad = static_cast<size_t>(NK) * 64;
    const int32_t q_global = q_start + idx16, q_clamped = (q_global < S) ? q_global : (S - 1);
    i32x2 q_reg[4];
    const int8_t* q_row_ptr = q_i8 + (bh * s_pad + q_clamped) * 64;
    #pragma unroll
    for (int32_t ds = 0; ds < 4; ++ds) q_reg[ds] = *reinterpret_cast<const i32x2*>(q_row_ptr + ds * 16 + half * 8);
    const float q_row_scale_log2e = q_scale[bh * s_pad + q_clamped] * attn_scale * kLog2E;
    f32x8 o_acc[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    float m_i = -1e30f, l_i = 0.0f;
    const uint4* k_head_u4  = reinterpret_cast<const uint4*>(k_i8 + bh * s_pad * 64);
    const float* ks_head_base = k_scale + bh * NK;
    const uint4* vt_head_u4 = reinterpret_cast<const uint4*>(v_t_fp8 + bh * NK * 4096);
    const uint8_t* smem_k_u8 = reinterpret_cast<const uint8_t*>(&smem_k[0][0]);
    const uint8_t* smem_vt_u8 = &smem_vt[0][0];
    const uint32_t sw = static_cast<uint32_t>((idx16 >> 1) & 3), ph = static_cast<uint32_t>(half ^ ((idx16 >> 3) & 1));
    const uint32_t row_off = static_cast<uint32_t>(idx16 * 64) + ph * 8u;

    for (int32_t kb = 0; kb < NK; ++kb) {
        const size_t base_u4 = static_cast<size_t>(kb) * 256;
        #pragma unroll 1
        for (int32_t it = 0; it < 8; ++it) {
            const int32_t lid = it * 32 + lane;
            store_lds_64x64(smem_k,  lid >> 2, lid & 3, k_head_u4[base_u4 + lid]);
            store_lds_64x64(smem_vt, lid >> 2, lid & 3, vt_head_u4[base_u4 + lid]);
        }
        const float s_scale = q_row_scale_log2e * ks_head_base[kb];
        const int32_t kb_t0 = kb * 64;
        const bool full_tile = (kb_t0 + 64 <= S);
#if defined(__gfx1201__) || defined(__gfx1200__)
        asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
        __threadfence_block();
#endif
        #pragma unroll 1
        for (int32_t ks = 0; ks < 4; ++ks) {
            const int32_t k_base_global = kb_t0 + ks * 16 + half * 8;
            i32x8 s_i32 = {0,0,0,0,0,0,0,0};
            const uint32_t k_base = row_off + static_cast<uint32_t>(ks * 1024);
            #pragma unroll
            for (int32_t ds = 0; ds < 4; ++ds) {
                const uint32_t off = k_base + ((static_cast<uint32_t>(ds) ^ sw) << 4);
                s_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lds_load_b64_off(smem_k_u8, off), true, q_reg[ds], s_i32, false);
            }
            float s_f32[8];
            float m_local = -1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const float sv = (full_tile || (k_base_global + r < S)) ? (static_cast<float>(s_i32[r]) * s_scale) : -1e30f;
                s_f32[r] = sv;
                m_local = fmaxf(m_local, sv);
            }
            const float m_sub = fmaxf(m_local, swap_half_wave32(m_local));
            if (full_tile && !wave32_any(m_sub > m_i + kPvTauLog2)) continue;
            if (m_sub > m_i) {
                const float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                l_i *= alpha;
                #pragma unroll
                for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha;
                m_i = m_sub;
            }
            const float neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f);
            float p[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) p[r] = __builtin_amdgcn_exp2f(s_f32[r] + neg_m_shifted);
            const float p_sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            l_i += p_sum + swap_half_wave32(p_sum);
            const i32x2 p_fp8 = {pack_4xf32_prob_to_fp8_e4m3(p[0], p[1], p[2], p[3]),
                                 pack_4xf32_prob_to_fp8_e4m3(p[4], p[5], p[6], p[7])};
            const uint32_t vt_off = row_off + ((static_cast<uint32_t>(ks) ^ sw) << 4);
            #pragma unroll
            for (int32_t dt = 0; dt < 4; ++dt) {
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    lds_load_b64_off(smem_vt_u8, vt_off + static_cast<uint32_t>(dt * 1024)), p_fp8, o_acc[dt]);
            }
        }
    }
    if (q_global < S) {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const float* vs_ptr = v_scale + bh * 64;
        __hip_bfloat16* out_row = out_bf16 + ((static_cast<size_t>(b) * S + q_global) * H + h) * 64;
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            const float4 vs0 = *reinterpret_cast<const float4*>(vs_ptr + d_base);
            const float4 vs1 = *reinterpret_cast<const float4*>(vs_ptr + d_base + 4);
            *reinterpret_cast<uint4*>(out_row + d_base) = pack_8xf32_to_bf16_u4(
                o_acc[dt][0] * (vs0.x * inv_denom), o_acc[dt][1] * (vs0.y * inv_denom),
                o_acc[dt][2] * (vs0.z * inv_denom), o_acc[dt][3] * (vs0.w * inv_denom),
                o_acc[dt][4] * (vs1.x * inv_denom), o_acc[dt][5] * (vs1.y * inv_denom),
                o_acc[dt][6] * (vs1.z * inv_denom), o_acc[dt][7] * (vs1.w * inv_denom));
        }
    }
}

inline void dispatch_q8_fp8_attn_split(
    const int8_t* q_i8, const float* q_scale, const int8_t* k_i8, const float* k_scale,
    const uint8_t* v_t_fp8, const float* v_scale, __hip_bfloat16* out_bf16,
    int32_t cur_b, int32_t S, int32_t H, int32_t nk, float scale, hipStream_t stream)
{
    const int32_t full_ctas = S >> 8;
    const int32_t tail_rows = S - (full_ctas << 8);
    if (tail_rows > 0 && tail_rows <= 16) {
        if (full_ctas > 0) {
            k_vit3d_flash_attn_d64_q8_fp8_batched<<<dim3(static_cast<uint32_t>(full_ctas), static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 512, 0, stream>>>(
                q_i8, q_scale, k_i8, k_scale, v_t_fp8, v_scale, out_bf16, S, H, nk, scale);
        }
        k_vit3d_flash_attn_d64_q8_fp8_tail_w1<<<dim3(1u, static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 32, 0, stream>>>(
            q_i8, q_scale, k_i8, k_scale, v_t_fp8, v_scale, out_bf16, full_ctas << 8, S, H, nk, scale);
    } else {
        k_vit3d_flash_attn_d64_q8_fp8_batched<<<dim3(static_cast<uint32_t>((S + 255) / 256), static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 512, 0, stream>>>(
            q_i8, q_scale, k_i8, k_scale, v_t_fp8, v_scale, out_bf16, S, H, nk, scale);
    }
}

} // namespace

void launch_vit3d_flash_attn_d64_q8_fp8_batched(const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16,
    void* workspace, size_t ws_bytes, int32_t B_tiles, int32_t S, int32_t H, float scale, hipStream_t stream,
    int32_t b_attn_chunk) {
    if (B_tiles <= 0 || S <= 0 || H <= 0) return;
    const int32_t chunk_cap = std::max(1, std::min(3, b_attn_chunk));
    const int32_t b_ws = std::min(B_tiles, chunk_cap);
    const int32_t nk = (S + 63) / 64;
    const size_t bh_total = static_cast<size_t>(b_ws) * H, s_pad = static_cast<size_t>(nk) * 64;
    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace), base = (raw + 255ull) & ~255ull;
    const size_t sz_vs = align256(bh_total * 256), sz_qs = align256(bh_total * s_pad * 4), sz_ks = align256(bh_total * nk * 4);
    const size_t sz_qi = align256(bh_total * s_pad * 64), sz_vt = align256(bh_total * static_cast<size_t>(nk) * 4096);
    if (!workspace || ws_bytes < static_cast<size_t>(base - raw) + sz_vs + sz_qs + sz_ks + 2 * sz_qi + sz_vt) {
        launch_vit3d_flash_attn_d64_wmma_bf16_batched(qkv_bf16, out_bf16, B_tiles, S, H, scale, stream);
        return;
    }
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    float* v_scale = reinterpret_cast<float*>(p); p += sz_vs; float* q_scale = reinterpret_cast<float*>(p); p += sz_qs;
    float* k_scale = reinterpret_cast<float*>(p); p += sz_ks; int8_t* q_i8 = reinterpret_cast<int8_t*>(p); p += sz_qi;
    int8_t* k_i8 = reinterpret_cast<int8_t*>(p); p += sz_qi;
    const size_t qkv_tile_elems = static_cast<size_t>(S) * 3ULL * static_cast<size_t>(H) * 64ULL;
    const size_t out_tile_elems = static_cast<size_t>(S) * static_cast<size_t>(H) * 64ULL;
    for (int32_t b0 = 0; b0 < B_tiles; b0 += chunk_cap) {
        const int32_t cur_b = std::min(chunk_cap, B_tiles - b0);
        const __hip_bfloat16* qkv_sub = qkv_bf16 + static_cast<size_t>(b0) * qkv_tile_elems;
        __hip_bfloat16* out_sub = out_bf16 + static_cast<size_t>(b0) * out_tile_elems;
        k_vit3d_v_scale_d64<<<dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 256, 0, stream>>>(qkv_sub, v_scale, S, H);
        k_vit3d_qkv_quant_d64<false><<<dim3(static_cast<uint32_t>(nk), static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 256, 0, stream>>>(
            qkv_sub, v_scale, nullptr, nullptr, q_i8, q_scale, k_i8, k_scale, p, S, H, nk, 1e-5f);
        dispatch_q8_fp8_attn_split(q_i8, q_scale, k_i8, k_scale, p, v_scale, out_sub, cur_b, S, H, nk, scale, stream);
    }
}

void launch_vit3d_qk_rope_q8_fp8_attn_d64(
    __hip_bfloat16* qkv_bf16,
    const float* rope_cos,
    const float* rope_sin,
    __hip_bfloat16* out_bf16,
    void* workspace,
    size_t ws_bytes,
    int32_t B_tiles,
    int32_t S,
    int32_t H,
    int32_t rot_dim,
    float norm_eps,
    float scale,
    hipStream_t stream,
    int32_t b_attn_chunk)
{
    if (B_tiles <= 0 || S <= 0 || H <= 0) return;
    const int32_t chunk_cap = std::max(1, std::min(3, b_attn_chunk));
    const int32_t b_ws = std::min(B_tiles, chunk_cap);
    const int32_t nk = (S + 63) / 64;
    const size_t bh_total = static_cast<size_t>(b_ws) * H, s_pad = static_cast<size_t>(nk) * 64;
    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace), base = (raw + 255ull) & ~255ull;
    const size_t sz_vs = align256(bh_total * 256), sz_qs = align256(bh_total * s_pad * 4), sz_ks = align256(bh_total * nk * 4);
    const size_t sz_qi = align256(bh_total * s_pad * 64), sz_vt = align256(bh_total * static_cast<size_t>(nk) * 4096);
    if (rot_dim != 48 || !rope_cos || !rope_sin ||
        !workspace || ws_bytes < static_cast<size_t>(base - raw) + sz_vs + sz_qs + sz_ks + 2 * sz_qi + sz_vt) {
        launch_vit3d_qk_norm_rope_d64_fast_bf16(qkv_bf16, rope_cos, rope_sin, B_tiles, S, H, 64, rot_dim, norm_eps, stream);
        launch_vit3d_flash_attn_d64_wmma_bf16_batched(qkv_bf16, out_bf16, B_tiles, S, H, scale, stream);
        return;
    }
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    float* v_scale = reinterpret_cast<float*>(p); p += sz_vs; float* q_scale = reinterpret_cast<float*>(p); p += sz_qs;
    float* k_scale = reinterpret_cast<float*>(p); p += sz_ks; int8_t* q_i8 = reinterpret_cast<int8_t*>(p); p += sz_qi;
    int8_t* k_i8 = reinterpret_cast<int8_t*>(p); p += sz_qi;
    const size_t qkv_tile_elems = static_cast<size_t>(S) * 3ULL * static_cast<size_t>(H) * 64ULL;
    const size_t out_tile_elems = static_cast<size_t>(S) * static_cast<size_t>(H) * 64ULL;
    for (int32_t b0 = 0; b0 < B_tiles; b0 += chunk_cap) {
        const int32_t cur_b = std::min(chunk_cap, B_tiles - b0);
        __hip_bfloat16* qkv_sub = qkv_bf16 + static_cast<size_t>(b0) * qkv_tile_elems;
        __hip_bfloat16* out_sub = out_bf16 + static_cast<size_t>(b0) * out_tile_elems;
        k_vit3d_v_scale_d64<<<dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 256, 0, stream>>>(qkv_sub, v_scale, S, H);
        k_vit3d_qkv_quant_d64<true><<<dim3(static_cast<uint32_t>(nk), static_cast<uint32_t>(H), static_cast<uint32_t>(cur_b)), 256, 0, stream>>>(
            qkv_sub, v_scale, rope_cos, rope_sin, q_i8, q_scale, k_i8, k_scale, p, S, H, nk, norm_eps);
        dispatch_q8_fp8_attn_split(q_i8, q_scale, k_i8, k_scale, p, v_scale, out_sub, cur_b, S, H, nk, scale, stream);
    }
}

} // namespace r9700::video_vae::kernels

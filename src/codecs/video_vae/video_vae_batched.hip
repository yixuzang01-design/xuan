#include "codecs/video_vae/video_vae.hpp"
#include "kernels/attn_common.hpp"

namespace r9700::video_vae::kernels {
namespace {

using s16x8 = short __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
struct alignas(8)  BF16x4 { __hip_bfloat16 v[4]; };
struct alignas(16) BF16x8 { __hip_bfloat16 v[8]; };
struct alignas(8)  I8x8   { int8_t v[8]; };

constexpr int32_t kTileM  = 128;
constexpr float   kLog2E  = 1.44269504088896340736f;
constexpr float   kInv127 = 1.0f / 127.0f;

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float readfirstlane_f32(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float inv = __builtin_amdgcn_rcpf(x);
    inv = inv * fmaf(-x, inv, 2.0f);
    inv = inv * fmaf(-x, inv, 2.0f);
    return inv;
}

__device__ __forceinline__ float lane_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor4(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
}
__device__ __forceinline__ float lane_xor6(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x10325476u, 0x98badcfeu, false, true));
}
__device__ __forceinline__ float lane_xor8(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}
__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}
__device__ __forceinline__ float lane_xor24(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}
__device__ __forceinline__ float swap_half_wave32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float wave32_sum(float v) {
    v += lane_xor1(v); v += lane_xor2(v); v += lane_xor4(v); v += lane_xor8(v); v += lane_xor16(v);
    return v;
}
__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, lane_xor1(v)); v = fmaxf(v, lane_xor2(v)); v = fmaxf(v, lane_xor4(v));
    v = fmaxf(v, lane_xor8(v)); v = fmaxf(v, lane_xor16(v));
    return v;
}
__device__ __forceinline__ void hadamard4_inplace(float& x0, float& x1, float& x2, float& x3) {
    float a0 = x0, a1 = x1, a2 = x2, a3 = x3, s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3; x1 = s - 2.0f * a2; x2 = s - 2.0f * a1; x3 = s - 2.0f * a0;
}
__device__ __forceinline__ void wave32_convrot_256(float (&x)[8], int32_t group_size) {
    if (group_size != 64 && group_size != 256) return;
    hadamard4_inplace(x[0], x[1], x[2], x[3]);
    hadamard4_inplace(x[4], x[5], x[6], x[7]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float lo = x[r], hi = x[r + 4], olo = lane_xor1(lo), ohi = lane_xor1(hi);
        float s = (lo + hi) + (olo + ohi);
        x[r] = s - 2.0f * ohi; x[r + 4] = s - 2.0f * olo;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i], s = v + lane_xor2(v);
        s += lane_xor4(s);
        float out = s - 2.0f * lane_xor6(v);
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }
    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = x[i], s = v + lane_xor8(v);
            s += lane_xor16(s);
            x[i] = (s - 2.0f * lane_xor24(v)) * 0.0625f;
        }
    }
}

__device__ __forceinline__ void store_q_vec8(
    int8_t* __restrict__ out_q_i8, int32_t row, int32_t col, int32_t K, bool tiled_a, const I8x8& pack)
{
    if (tiled_a && ((K & 63) == 0)) {
        const int32_t m_blk = row >> 7;
        const int32_t m_in  = row & 127;
        const int32_t k_blk = col >> 6;
        const int32_t k_in  = col & 63;
        const int64_t tile_base = (static_cast<int64_t>(m_blk) * (K >> 6) + k_blk) << 13;
        *reinterpret_cast<I8x8*>(out_q_i8 + tile_base + (m_in << 6) + k_in) = pack;
    } else {
        *reinterpret_cast<I8x8*>(out_q_i8 + static_cast<int64_t>(row) * K + col) = pack;
    }
}

__device__ __forceinline__ uint32_t lane_xor1_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xB1, 0xf, 0xf, true));
}

__device__ __forceinline__ uint32_t pack_4xi8_to_u32(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a3)) << 24);
}

__device__ __forceinline__ void store_q_vec16_nt(
    int8_t* __restrict__ out_q_i8, int32_t row, int32_t col, int32_t K, bool tiled_a, u32x4 pack)
{
    if (tiled_a && ((K & 63) == 0)) {
        const int32_t m_blk = row >> 7;
        const int32_t m_in  = row & 127;
        const int32_t k_blk = col >> 6;
        const int32_t k_in  = col & 63;
        const int64_t tile_base = (static_cast<int64_t>(m_blk) * (K >> 6) + k_blk) << 13;
        __builtin_nontemporal_store(pack, reinterpret_cast<u32x4*>(out_q_i8 + tile_base + (m_in << 6) + k_in));
    } else {
        __builtin_nontemporal_store(pack, reinterpret_cast<u32x4*>(out_q_i8 + static_cast<int64_t>(row) * K + col));
    }
}

// Multi-row (4 rows/CTA) fused [Res+]RMSNorm+ConvRot+INT8 quant:
// amortizes norm_w and res_scale register loads across 4 rows & removes 1 LDS barrier/row.
template <bool HasRes>
__global__ __launch_bounds__(256)
void k_vit3d_rmsnorm_convrot_quant_i8(
    __hip_bfloat16* __restrict__ x_inout, const __hip_bfloat16* __restrict__ res_delta,
    const __hip_bfloat16* __restrict__ res_scale, const __hip_bfloat16* __restrict__ norm_w,
    int8_t* __restrict__ out_q_i8, float* __restrict__ out_scale_f32,
    int32_t M, int32_t grid_rows, int32_t D, float inv_D, int32_t group_size, float eps, bool tiled_a)
{
    __shared__ float s_sq[2][8];
    __shared__ float s_mx[2][8];
    const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 4;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, col = tid * 8;
    const bool col_valid = (col < D);
    const bool has_norm_w = (norm_w != nullptr);
    const bool has_res_scale = HasRes && (res_scale != nullptr);

    float nw_reg[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    float rs_reg[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    if (col_valid) {
        if (has_norm_w) {
            const BF16x8 pw = *reinterpret_cast<const BF16x8*>(norm_w + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) nw_reg[i] = __bfloat162float(pw.v[i]);
        }
        if constexpr (HasRes) {
            if (has_res_scale) {
                const BF16x8 ps = *reinterpret_cast<const BF16x8*>(res_scale + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) rs_reg[i] = __bfloat162float(ps.v[i]);
            }
        }
    }

    #pragma unroll 1
    for (int32_t ri = 0; ri < 4; ++ri) {
        const int32_t row = row_base + ri;
        if (row >= grid_rows) break;
        if (row >= M) {
            if (col + 8 <= D) { I8x8 z{}; store_q_vec8(out_q_i8, row, col, D, tiled_a, z); }
            continue;
        }
        const int32_t buf = ri & 1;
        float regs[8] = {0, 0, 0, 0, 0, 0, 0, 0}, sum_sq = 0.0f;
        const int64_t off = static_cast<int64_t>(row) * D + col;
        if (col_valid) {
            BF16x8 px = *reinterpret_cast<const BF16x8*>(x_inout + off);
            if constexpr (HasRes) {
                const BF16x8 pd = *reinterpret_cast<const BF16x8*>(res_delta + off);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __hip_bfloat16 xn = __float2bfloat16(fmaf(__bfloat162float(pd.v[i]), rs_reg[i], __bfloat162float(px.v[i])));
                    px.v[i] = xn;
                    const float v = __bfloat162float(xn);
                    regs[i] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
                *reinterpret_cast<BF16x8*>(x_inout + off) = px;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float v = __bfloat162float(px.v[i]);
                    regs[i] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
            }
        }
        sum_sq = wave32_sum(sum_sq);
        if (lane == 0) s_sq[buf][wave_id] = sum_sq;
        lds_barrier_gfx12();
        float wsq = (lane < 8) ? s_sq[buf][lane] : 0.0f;
        wsq += lane_xor1(wsq); wsq += lane_xor2(wsq); wsq += lane_xor4(wsq);
        const float rstd = rsqrtf(readfirstlane_f32(wsq) * inv_D + eps);
        if (col_valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) regs[i] = (regs[i] * rstd) * nw_reg[i];
        }
        if (wave_id * 256 < D) wave32_convrot_256(regs, group_size);
        float lmax = 0.0f;
        if (col_valid) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(regs[i]));
        }
        lmax = wave32_max(lmax);
        if (lane == 0) s_mx[buf][wave_id] = lmax;
        lds_barrier_gfx12();
        float wmx = (lane < 8) ? s_mx[buf][lane] : 0.0f;
        wmx = fmaxf(wmx, lane_xor1(wmx)); wmx = fmaxf(wmx, lane_xor2(wmx)); wmx = fmaxf(wmx, lane_xor4(wmx));
        const float row_scale = readfirstlane_f32(fmaxf(readfirstlane_f32(wmx) * kInv127, 1e-30f));
        const float inv_scale = readfirstlane_f32(fast_rcp_f32(row_scale));
        if (tid == 0) out_scale_f32[row] = row_scale;
        if (col_valid) {
            I8x8 qpack;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qpack.v[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(regs[i] * inv_scale), -127.0f), 127.0f)));
            }
            store_q_vec8(out_q_i8, row, col, D, tiled_a, qpack);
        }
    }
}

// Specialized single-iteration D==2048 ConvRot + INT8 quant (1 CTA/row, VGPR <= 36, 0 global_inv, 0 v_div_scale_f32)
__global__ __launch_bounds__(256)
void k_vit3d_convrot_quant_d2048_i8(
    const __hip_bfloat16* __restrict__ x,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t M, int32_t group_size, bool tiled_a)
{
    constexpr int32_t kD = 2048;
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, col = tid << 3;
    if (row >= M) {
        I8x8 z{};
        store_q_vec8(out_q_i8, row, col, kD, tiled_a, z);
        return;
    }
    const BF16x8 px = *reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * kD + col);
    float regs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) regs[i] = __bfloat162float(px.v[i]);
    wave32_convrot_256(regs, group_size);
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(regs[i]));
    lmax = wave32_max(lmax);
    if (lane == 0) s_red[wave_id] = lmax;
    lds_barrier_gfx12();
    float wmx = (lane < 8) ? s_red[lane] : 0.0f;
    wmx = fmaxf(wmx, lane_xor1(wmx)); wmx = fmaxf(wmx, lane_xor2(wmx)); wmx = fmaxf(wmx, lane_xor4(wmx));
    const float row_scale = readfirstlane_f32(fmaxf(readfirstlane_f32(wmx) * kInv127, 1e-30f));
    const float inv_scale = readfirstlane_f32(fast_rcp_f32(row_scale));
    if (tid == 0) out_scale_f32[row] = row_scale;
    I8x8 qpack;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qpack.v[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(regs[i] * inv_scale), -127.0f), 127.0f)));
    }
    store_q_vec8(out_q_i8, row, col, kD, tiled_a, qpack);
}

// v0.5.0 Stage D: Register-resident K=8192, G=256 ConvRot + INT8 quant (1 CTA = 1 row, 512T = 16 waves).
// Each wave holds 2x256 groups (16 floats/thread), swaps 8B with lane^1 via DPP 0xB1, and issues
// coalesced 16B native __builtin_nontemporal_store (0 spill, 0 ds_bpermute, 0 global_inv).
__global__ __launch_bounds__(512, 2)
void k_vit3d_convrot_quant_f8192_i8(
    const __hip_bfloat16* __restrict__ x,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t M, bool tiled_a)
{
    constexpr int32_t kD = 8192;
    __shared__ float s_red[16];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31;
    const int32_t is_odd = lane & 1;
    const int32_t dst_grp = (wave_id << 1) + is_odd;
    const int32_t dst_col = (dst_grp << 8) + ((lane >> 1) << 4);
    if (row >= M) {
        const u32x4 z{0u, 0u, 0u, 0u};
        store_q_vec16_nt(out_q_i8, row, dst_col, kD, tiled_a, z);
        return;
    }
    const int32_t col0 = (wave_id << 9) + (lane << 3);
    const int32_t col1 = col0 + 256;
    const __hip_bfloat16* row_ptr = x + static_cast<int64_t>(row) * kD;
    const BF16x8 px0 = *reinterpret_cast<const BF16x8*>(row_ptr + col0);
    const BF16x8 px1 = *reinterpret_cast<const BF16x8*>(row_ptr + col1);
    float regs0[8], regs1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        regs0[i] = __bfloat162float(px0.v[i]);
        regs1[i] = __bfloat162float(px1.v[i]);
    }
    wave32_convrot_256(regs0, 256);
    wave32_convrot_256(regs1, 256);
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        lmax = fmaxf(lmax, fabsf(regs0[i]));
        lmax = fmaxf(lmax, fabsf(regs1[i]));
    }
    lmax = wave32_max(lmax);
    if (lane == 0) s_red[wave_id] = lmax;
    lds_barrier_gfx12();
    float wmx = (lane < 16) ? s_red[lane] : 0.0f;
    wmx = fmaxf(wmx, lane_xor1(wmx));
    wmx = fmaxf(wmx, lane_xor2(wmx));
    wmx = fmaxf(wmx, lane_xor4(wmx));
    wmx = fmaxf(wmx, lane_xor8(wmx));
    const float row_scale = readfirstlane_f32(fmaxf(readfirstlane_f32(wmx) * kInv127, 1e-30f));
    const float inv_scale = readfirstlane_f32(fast_rcp_f32(row_scale));
    if (tid == 0) out_scale_f32[row] = row_scale;

    int8_t q0[8], q1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q0[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(regs0[i] * inv_scale), -127.0f), 127.0f)));
        q1[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(regs1[i] * inv_scale), -127.0f), 127.0f)));
    }
    const uint32_t q0_lo = pack_4xi8_to_u32(q0[0], q0[1], q0[2], q0[3]);
    const uint32_t q0_hi = pack_4xi8_to_u32(q0[4], q0[5], q0[6], q0[7]);
    const uint32_t q1_lo = pack_4xi8_to_u32(q1[0], q1[1], q1[2], q1[3]);
    const uint32_t q1_hi = pack_4xi8_to_u32(q1[4], q1[5], q1[6], q1[7]);
    const uint32_t recv_lo = lane_xor1_u32(is_odd ? q0_lo : q1_lo);
    const uint32_t recv_hi = lane_xor1_u32(is_odd ? q0_hi : q1_hi);
    const u32x4 pack = is_odd ? u32x4{recv_lo, recv_hi, q1_lo, q1_hi}
                              : u32x4{q0_lo, q0_hi, recv_lo, recv_hi};
    store_q_vec16_nt(out_q_i8, row, dst_col, kD, tiled_a, pack);
}

__global__ __launch_bounds__(256)
void k_scaled_residual_vec8_bf16(
    __hip_bfloat16* __restrict__ residual_inout, const __hip_bfloat16* __restrict__ delta,
    const __hip_bfloat16* __restrict__ scale_vec, int64_t total_vec8, int32_t d_vec8)
{
    int64_t idx8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx8 >= total_vec8) return;
    BF16x8 pr = reinterpret_cast<const BF16x8*>(residual_inout)[idx8];
    BF16x8 pd = reinterpret_cast<const BF16x8*>(delta)[idx8];
    BF16x8 ps = scale_vec ? reinterpret_cast<const BF16x8*>(scale_vec)[idx8 % d_vec8] : BF16x8{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sc = scale_vec ? __bfloat162float(ps.v[i]) : 1.0f;
        pr.v[i] = __float2bfloat16(fmaf(__bfloat162float(pd.v[i]), sc, __bfloat162float(pr.v[i])));
    }
    reinterpret_cast<BF16x8*>(residual_inout)[idx8] = pr;
}

__global__ __launch_bounds__(256)
void k_vit3d_qk_norm_rope_d64_fast_bf16(
    __hip_bfloat16* __restrict__ qkv_bf16, const float* __restrict__ cos_f32, const float* __restrict__ sin_f32,
    int64_t total_pairs, int32_t S, int32_t H, int32_t rot_dim, float eps)
{
    __shared__ float s_qk[8][2][64];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wid = tid >> 5, lane = tid & 31, half = lane >> 4, d_base = (lane & 15) * 4;
    const int32_t half_rot = rot_dim >> 1;
    const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    const bool active = (pair_idx < total_pairs);
    __hip_bfloat16* head_ptr = nullptr;
    int32_t s_idx = 0;
    float v[4] = {0, 0, 0, 0};
    if (active) {
        const int64_t bs = pair_idx / H;
        const int32_t h_idx = static_cast<int32_t>(pair_idx % H);
        s_idx = static_cast<int32_t>(bs % S);
        head_ptr = qkv_bf16 + bs * (static_cast<int64_t>(3) * H * 64) + static_cast<int64_t>(3 * h_idx + half) * 64;
        BF16x4 px = *reinterpret_cast<const BF16x4*>(head_ptr + d_base);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = __bfloat162float(px.v[i]); sq = fmaf(v[i], v[i], sq); }
        sq += lane_xor1(sq); sq += lane_xor2(sq); sq += lane_xor4(sq); sq += lane_xor8(sq);
        float rstd = rsqrtf(sq * (1.0f / 64.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rstd;
        if (d_base < rot_dim) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_qk[wid][half][d_base + i] = v[i];
        }
    }
    lds_barrier_gfx12();
    if (active) {
        const float* cos_row = cos_f32 + static_cast<int64_t>(s_idx) * half_rot;
        const float* sin_row = sin_f32 + static_cast<int64_t>(s_idx) * half_rot;
        if (d_base < rot_dim) {
            const bool first_half = (d_base < half_rot);
            const int32_t p_base = first_half ? d_base : (d_base - half_rot);
            const float4 c4 = *reinterpret_cast<const float4*>(cos_row + p_base);
            const float4 sn4 = *reinterpret_cast<const float4*>(sin_row + p_base);
            const float ca[4] = {c4.x, c4.y, c4.z, c4.w}, sa[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float mate = s_qk[wid][half][(first_half ? (d_base + half_rot) : p_base) + i];
                v[i] = first_half ? (v[i] * ca[i] - mate * sa[i]) : (mate * sa[i] + v[i] * ca[i]);
            }
        }
        BF16x4 out_p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out_p.v[i] = __float2bfloat16(v[i]);
        *reinterpret_cast<BF16x4*>(head_ptr + d_base) = out_p;
    }
}

#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 3)
#endif
void k_vit3d_flash_attn_d64_wmma_bf16_batched(
    const __hip_bfloat16* __restrict__ qkv_bf16, __hip_bfloat16* __restrict__ out_bf16,
    int32_t S, int32_t H, float scale)
{
#if defined(__gfx1100__)
    using s16x16 = short __attribute__((ext_vector_type(16)));
    constexpr int32_t kD = 64, kBr = 128, kBc = 64;
    __shared__ alignas(16) s16x8 smem_k[2][kBc][8];
    __shared__ alignas(16) s16x8 smem_vt[2][kD][8];

    auto join_s16x16 = [](s16x8 lo, s16x8 hi) __attribute__((always_inline)) -> s16x16 {
        return s16x16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                      hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
    };
    auto swap_half_u32 = [](uint32_t u) __attribute__((always_inline)) -> uint32_t {
        return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
    };
    auto pack_bf16_pair = [](float a, float b) __attribute__((always_inline)) -> uint32_t {
        const uint32_t ua = __float_as_uint(a);
        const uint32_t ub = __float_as_uint(b);
        const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
        const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
        return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
    };

    const int32_t qb128 = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx16 = lane & 15;
    const int64_t qkv_stride = static_cast<int64_t>(3) * H * kD;
    const short* qkv_s16 = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(b) * S * qkv_stride);
    __hip_bfloat16* out_b = out_bf16 + static_cast<int64_t>(b) * S * H * kD;
    const int64_t q_off_h = static_cast<int64_t>(3 * h + 0) * kD;
    const int64_t k_off_h = static_cast<int64_t>(3 * h + 1) * kD;
    const int64_t v_off_h = static_cast<int64_t>(3 * h + 2) * kD;
    const int32_t wave_q_base = qb128 * kBr + wave_id * 16;
    const int32_t qr = wave_q_base + idx16;

    s16x16 q_reg[4];
    f32x8 o_acc[4];
    {
        const int32_t qr_c = (qr < S) ? qr : (S - 1);
        const short* qp = qkv_s16 + static_cast<int64_t>(qr_c) * qkv_stride + q_off_h;
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            const s16x8 lo = *reinterpret_cast<const s16x8*>(qp + ds * 16);
            const s16x8 hi = *reinterpret_cast<const s16x8*>(qp + ds * 16 + 8);
            q_reg[ds] = join_s16x16(lo, hi);
            o_acc[ds] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    float m_i = -1e30f, l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    const int32_t r_pair = tid >> 3;
    const int32_t r0 = r_pair * 2;
    const int32_t r1 = r0 + 1;
    const int32_t c8 = tid & 7;
    const int32_t load_d = c8 * 8;
    const int32_t vt_k8 = r_pair >> 2;
    const int32_t vt_sub = r_pair & 3;
    const int32_t nk_tiles = (S + kBc - 1) / kBc;

    auto load_kv_gmem_clamped = [&](int32_t kb_base, s16x8& kv0, s16x8& kv1, s16x8& vv0, s16x8& vv1) __attribute__((always_inline)) {
        const int32_t gk0 = (kb_base + r0 < S) ? (kb_base + r0) : (S - 1);
        const int32_t gk1 = (kb_base + r1 < S) ? (kb_base + r1) : (S - 1);
        const short* rb0 = qkv_s16 + static_cast<int64_t>(gk0) * qkv_stride + load_d;
        const short* rb1 = qkv_s16 + static_cast<int64_t>(gk1) * qkv_stride + load_d;
        kv0 = *reinterpret_cast<const s16x8*>(rb0 + k_off_h);
        vv0 = *reinterpret_cast<const s16x8*>(rb0 + v_off_h);
        kv1 = *reinterpret_cast<const s16x8*>(rb1 + k_off_h);
        vv1 = *reinterpret_cast<const s16x8*>(rb1 + v_off_h);
    };

    auto store_kv_lds = [&](int32_t stage, int32_t kb_base, s16x8 kv0, s16x8 kv1, s16x8 vv0, s16x8 vv1) __attribute__((always_inline)) {
        if (kb_base + kBc > S) {
            const s16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (kb_base + r0 >= S) { kv0 = zero8; vv0 = zero8; }
            if (kb_base + r1 >= S) { kv1 = zero8; vv1 = zero8; }
        }
        smem_k[stage][r0][c8 ^ (r0 & 7)] = kv0;
        smem_k[stage][r1][c8 ^ (r1 & 7)] = kv1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t d_row = load_d + j;
            const uint32_t pair_u32 =
                static_cast<uint32_t>(static_cast<uint16_t>(vv0[j])) |
                (static_cast<uint32_t>(static_cast<uint16_t>(vv1[j])) << 16);
            reinterpret_cast<uint32_t*>(&smem_vt[stage][d_row][vt_k8 ^ j ^ c8])[vt_sub] = pair_u32;
        }
    };

    {
        s16x8 kv0, kv1, vv0, vv1;
        load_kv_gmem_clamped(0, kv0, kv1, vv0, vv1);
        store_kv_lds(0, 0, kv0, kv1, vv0, vv1);
        lds_barrier_gfx12();
    }

    const int32_t sw_k = idx16 & 7;
    const int32_t sw_vt_base = (idx16 & 7) ^ (idx16 >> 3);

    auto interleave_p_s16x16 = [&](const float (&pv)[8]) __attribute__((always_inline)) -> s16x16 {
        uint32_t my_u[4];
        my_u[0] = pack_bf16_pair(pv[0], pv[1]);
        my_u[1] = pack_bf16_pair(pv[2], pv[3]);
        my_u[2] = pack_bf16_pair(pv[4], pv[5]);
        my_u[3] = pack_bf16_pair(pv[6], pv[7]);
        uint32_t pw[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth = swap_half_u32(my_u[i]);
            const uint32_t ev = (half == 0) ? my_u[i] : oth;
            const uint32_t od = (half == 0) ? oth : my_u[i];
            pw[2 * i + 0] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
            pw[2 * i + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
        }
        return __builtin_bit_cast(s16x16, pw);
    };

    for (int32_t ti = 0; ti < nk_tiles; ++ti) {
        const int32_t stage = ti & 1;
        const int32_t kb = ti * kBc;
        const int32_t pf_kb = ((ti + 1 < nk_tiles) ? (ti + 1) : ti) * kBc;

        s16x8 n_kv0, n_kv1, n_vv0, n_vv1;
        load_kv_gmem_clamped(pf_kb, n_kv0, n_kv1, n_vv0, n_vv1);
        __builtin_amdgcn_sched_barrier(0);

        if (wave_q_base < S) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int32_t ks0 = kp * 2;
                const int32_t k_pair_base = kb + ks0 * 16;
                if (k_pair_base < S) {
                    f32x8 s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    f32x8 s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    const int32_t kr_a0 = ks0 * 16 + idx16;
                    const int32_t kr_a1 = kr_a0 + 16;
                    #pragma unroll
                    for (int ds = 0; ds < 4; ++ds) {
                        const int32_t pk0 = (ds * 2 + 0) ^ sw_k;
                        const int32_t pk1 = (ds * 2 + 1) ^ sw_k;
                        s16x16 a_k0 = join_s16x16(smem_k[stage][kr_a0][pk0], smem_k[stage][kr_a0][pk1]);
                        s16x16 a_k1 = join_s16x16(smem_k[stage][kr_a1][pk0], smem_k[stage][kr_a1][pk1]);
                        s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_k0, q_reg[ds], s_acc0);
                        s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_k1, q_reg[ds], s_acc1);
                    }
                    const bool full32 = (k_pair_base + 32 <= S);
                    float m_loc = -1e30f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t k0 = k_pair_base + 2 * r + half;
                        const int32_t k1 = k0 + 16;
                        float sv0 = (full32 || (k0 < S)) ? (s_acc0[r] * scale_log2e) : -1e30f;
                        float sv1 = (full32 || (k1 < S)) ? (s_acc1[r] * scale_log2e) : -1e30f;
                        s_acc0[r] = sv0;
                        s_acc1[r] = sv1;
                        m_loc = fmaxf(m_loc, fmaxf(sv0, sv1));
                    }
                    float m_sub = fmaxf(m_loc, swap_half_wave32(m_loc));
                    if (m_sub > m_i) {
                        float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                        l_i *= alpha;
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha;
                        m_i = m_sub;
                    }
                    float pv0[8];
                    float p_sum = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t k0 = k_pair_base + 2 * r + half;
                        pv0[r] = (full32 || (k0 < S)) ? __builtin_amdgcn_exp2f(s_acc0[r] - m_i) : 0.0f;
                        p_sum += pv0[r];
                    }
                    const s16x16 p_bf16_0 = interleave_p_s16x16(pv0);
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int32_t d_row = dt * 16 + idx16;
                        const int32_t sw_vt = sw_vt_base ^ (dt * 2);
                        s16x16 a_vt0 = join_s16x16(
                            smem_vt[stage][d_row][(ks0 * 2 + 0) ^ sw_vt],
                            smem_vt[stage][d_row][(ks0 * 2 + 1) ^ sw_vt]);
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vt0, p_bf16_0, o_acc[dt]);
                    }
                    float pv1[8];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t k1 = k_pair_base + 16 + 2 * r + half;
                        pv1[r] = (full32 || (k1 < S)) ? __builtin_amdgcn_exp2f(s_acc1[r] - m_i) : 0.0f;
                        p_sum += pv1[r];
                    }
                    l_i += p_sum + swap_half_wave32(p_sum);
                    if (k_pair_base + 16 < S) {
                        const s16x16 p_bf16_1 = interleave_p_s16x16(pv1);
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            const int32_t d_row = dt * 16 + idx16;
                            const int32_t sw_vt = sw_vt_base ^ (dt * 2);
                            s16x16 a_vt1 = join_s16x16(
                                smem_vt[stage][d_row][((ks0 + 1) * 2 + 0) ^ sw_vt],
                                smem_vt[stage][d_row][((ks0 + 1) * 2 + 1) ^ sw_vt]);
                            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vt1, p_bf16_1, o_acc[dt]);
                        }
                    }
                }
            }
        }

        __builtin_amdgcn_sched_barrier(0);
        if (ti + 1 < nk_tiles) {
            store_kv_lds(stage ^ 1, pf_kb, n_kv0, n_kv1, n_vv0, n_vv1);
            lds_barrier_gfx12();
        }
    }

    if (qr < S) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __hip_bfloat16* out_row = out_b + (static_cast<int64_t>(qr) * H + h) * kD;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const uint32_t m0 = pack_bf16_pair(o_acc[dt][0] * inv_l, o_acc[dt][1] * inv_l);
            const uint32_t m1 = pack_bf16_pair(o_acc[dt][2] * inv_l, o_acc[dt][3] * inv_l);
            const uint32_t m2 = pack_bf16_pair(o_acc[dt][4] * inv_l, o_acc[dt][5] * inv_l);
            const uint32_t m3 = pack_bf16_pair(o_acc[dt][6] * inv_l, o_acc[dt][7] * inv_l);
            const uint32_t r0 = swap_half_u32((half == 0) ? m2 : m0);
            const uint32_t r1 = swap_half_u32((half == 0) ? m3 : m1);
            const uint32_t ev0 = (half == 0) ? m0 : r0;
            const uint32_t od0 = (half == 0) ? r0 : m2;
            const uint32_t ev1 = (half == 0) ? m1 : r1;
            const uint32_t od1 = (half == 0) ? r1 : m3;
            *reinterpret_cast<uint4*>(out_row + dt * 16 + half * 8) = make_uint4(
                __builtin_amdgcn_perm(od0, ev0, 0x05040100u),
                __builtin_amdgcn_perm(od0, ev0, 0x07060302u),
                __builtin_amdgcn_perm(od1, ev1, 0x05040100u),
                __builtin_amdgcn_perm(od1, ev1, 0x07060302u));
        }
    }
#else
    constexpr int32_t kD = 64, kBr = 128, kBc = 64;
    __shared__ alignas(16) s16x8 smem_k[2][kBc][8];
    __shared__ alignas(16) s16x8 smem_vt[2][kD][8];

    const int32_t qb128 = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx16 = lane & 15;
    const int64_t qkv_stride = static_cast<int64_t>(3) * H * kD;
    const short* qkv_s16 = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(b) * S * qkv_stride);
    __hip_bfloat16* out_b = out_bf16 + static_cast<int64_t>(b) * S * H * kD;
    const int64_t q_off_h = static_cast<int64_t>(3 * h + 0) * kD;
    const int64_t k_off_h = static_cast<int64_t>(3 * h + 1) * kD;
    const int64_t v_off_h = static_cast<int64_t>(3 * h + 2) * kD;
    const int32_t wave_q_base = qb128 * kBr + wave_id * 16;
    const int32_t qr = wave_q_base + idx16;

    s16x8 q_reg[4];
    f32x8 o_acc[4];
    {
        const int32_t qr_c = (qr < S) ? qr : (S - 1);
        const short* qp = qkv_s16 + static_cast<int64_t>(qr_c) * qkv_stride + q_off_h;
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            q_reg[ds] = *reinterpret_cast<const s16x8*>(qp + ds * 16 + half * 8);
            o_acc[ds] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    float m_i = -1e30f, l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    const int32_t r_pair = tid >> 3;   // 0..31
    const int32_t r0 = r_pair * 2;     // 0, 2, ..., 62
    const int32_t r1 = r0 + 1;         // 1, 3, ..., 63
    const int32_t c8 = tid & 7;        // 0..7
    const int32_t load_d = c8 * 8;     // 0, 8, ..., 56
    const int32_t vt_k8 = r_pair >> 2; // 0..7
    const int32_t vt_sub = r_pair & 3; // 0..3
    const int32_t nk_tiles = (S + kBc - 1) / kBc;

    // Branchless clamped VMEM prefetch (0 conditional s_wait_loadcnt 0x0 before WMMAs!)
    auto load_kv_gmem_clamped = [&](int32_t kb_base, s16x8& kv0, s16x8& kv1, s16x8& vv0, s16x8& vv1) __attribute__((always_inline)) {
        const int32_t gk0 = (kb_base + r0 < S) ? (kb_base + r0) : (S - 1);
        const int32_t gk1 = (kb_base + r1 < S) ? (kb_base + r1) : (S - 1);
        const short* rb0 = qkv_s16 + static_cast<int64_t>(gk0) * qkv_stride + load_d;
        const short* rb1 = qkv_s16 + static_cast<int64_t>(gk1) * qkv_stride + load_d;
        kv0 = *reinterpret_cast<const s16x8*>(rb0 + k_off_h);
        vv0 = *reinterpret_cast<const s16x8*>(rb0 + v_off_h);
        kv1 = *reinterpret_cast<const s16x8*>(rb1 + k_off_h);
        vv1 = *reinterpret_cast<const s16x8*>(rb1 + v_off_h);
    };

    auto store_kv_lds = [&](int32_t stage, int32_t kb_base, s16x8 kv0, s16x8 kv1, s16x8 vv0, s16x8 vv1) __attribute__((always_inline)) {
        if (kb_base + kBc > S) {
            const s16x8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (kb_base + r0 >= S) { kv0 = zero8; vv0 = zero8; }
            if (kb_base + r1 >= S) { kv1 = zero8; vv1 = zero8; }
        }
        smem_k[stage][r0][c8 ^ (r0 & 7)] = kv0;
        smem_k[stage][r1][c8 ^ (r1 & 7)] = kv1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t d_row = load_d + j;
            const uint32_t pair_u32 =
                static_cast<uint32_t>(static_cast<uint16_t>(vv0[j])) |
                (static_cast<uint32_t>(static_cast<uint16_t>(vv1[j])) << 16);
            reinterpret_cast<uint32_t*>(&smem_vt[stage][d_row][vt_k8 ^ j ^ c8])[vt_sub] = pair_u32;
        }
    };

    {
        s16x8 kv0, kv1, vv0, vv1;
        load_kv_gmem_clamped(0, kv0, kv1, vv0, vv1);
        store_kv_lds(0, 0, kv0, kv1, vv0, vv1);
        lds_barrier_gfx12();
    }

    const int32_t sw_k = idx16 & 7;
    const int32_t sw_vt_base = (idx16 & 7) ^ (idx16 >> 3);

    for (int32_t ti = 0; ti < nk_tiles; ++ti) {
        const int32_t stage = ti & 1;
        const int32_t kb = ti * kBc;
        const int32_t pf_kb = ((ti + 1 < nk_tiles) ? (ti + 1) : ti) * kBc;

        s16x8 n_kv0, n_kv1, n_vv0, n_vv1;
        load_kv_gmem_clamped(pf_kb, n_kv0, n_kv1, n_vv0, n_vv1);
        __builtin_amdgcn_sched_barrier(0);

        if (wave_q_base < S) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int32_t ks0 = kp * 2;
                const int32_t k_pair_base = kb + ks0 * 16;
                if (k_pair_base < S) {
                    f32x8 s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    f32x8 s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    const int32_t kr_a0 = ks0 * 16 + idx16;
                    const int32_t kr_a1 = kr_a0 + 16;
                    #pragma unroll
                    for (int ds = 0; ds < 4; ++ds) {
                        const int32_t pk = (ds * 2 + half) ^ sw_k;
                        s16x8 a_k0 = smem_k[stage][kr_a0][pk];
                        s16x8 a_k1 = smem_k[stage][kr_a1][pk];
                        s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_k0, q_reg[ds], s_acc0);
                        s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_k1, q_reg[ds], s_acc1);
                    }
                    const bool full32 = (k_pair_base + 32 <= S);
                    const int32_t k_lane0 = k_pair_base + half * 8;
                    const int32_t k_lane1 = k_lane0 + 16;
                    float m_loc = -1e30f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        float sv0 = (full32 || (k_lane0 + r < S)) ? (s_acc0[r] * scale_log2e) : -1e30f;
                        float sv1 = (full32 || (k_lane1 + r < S)) ? (s_acc1[r] * scale_log2e) : -1e30f;
                        s_acc0[r] = sv0;
                        s_acc1[r] = sv1;
                        m_loc = fmaxf(m_loc, fmaxf(sv0, sv1));
                    }
                    float m_sub = fmaxf(m_loc, swap_half_wave32(m_loc));
                    if (m_sub > m_i) {
                        float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                        l_i *= alpha;
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha;
                        m_i = m_sub;
                    }
                    float pv0[8];
                    float p_sum = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        pv0[r] = (full32 || (k_lane0 + r < S)) ? __builtin_amdgcn_exp2f(s_acc0[r] - m_i) : 0.0f;
                        p_sum += pv0[r];
                    }
                    const s16x8 p_bf16_0 = __builtin_bit_cast(s16x8,
                        r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
                            pv0[0], pv0[1], pv0[2], pv0[3], pv0[4], pv0[5], pv0[6], pv0[7]));
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int32_t d_row = dt * 16 + idx16;
                        const int32_t pk_vt0 = (ks0 * 2 + half) ^ (sw_vt_base ^ (dt * 2));
                        s16x8 a_vt0 = smem_vt[stage][d_row][pk_vt0];
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_vt0, p_bf16_0, o_acc[dt]);
                    }
                    float pv1[8];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        pv1[r] = (full32 || (k_lane1 + r < S)) ? __builtin_amdgcn_exp2f(s_acc1[r] - m_i) : 0.0f;
                        p_sum += pv1[r];
                    }
                    l_i += p_sum + swap_half_wave32(p_sum);
                    if (k_pair_base + 16 < S) {
                        const s16x8 p_bf16_1 = __builtin_bit_cast(s16x8,
                            r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
                                pv1[0], pv1[1], pv1[2], pv1[3], pv1[4], pv1[5], pv1[6], pv1[7]));
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            const int32_t d_row = dt * 16 + idx16;
                            const int32_t pk_vt1 = ((ks0 + 1) * 2 + half) ^ (sw_vt_base ^ (dt * 2));
                            s16x8 a_vt1 = smem_vt[stage][d_row][pk_vt1];
                            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_vt1, p_bf16_1, o_acc[dt]);
                        }
                    }
                }
            }
        }

        __builtin_amdgcn_sched_barrier(0);
        if (ti + 1 < nk_tiles) {
            store_kv_lds(stage ^ 1, pf_kb, n_kv0, n_kv1, n_vv0, n_vv1);
            lds_barrier_gfx12();
        }
    }

    if (qr < S) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __hip_bfloat16* out_row = out_b + (static_cast<int64_t>(qr) * H + h) * kD;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            *reinterpret_cast<uint4*>(out_row + dt * 16 + half * 8) =
                r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
                    o_acc[dt][0] * inv_l, o_acc[dt][1] * inv_l, o_acc[dt][2] * inv_l, o_acc[dt][3] * inv_l,
                    o_acc[dt][4] * inv_l, o_acc[dt][5] * inv_l, o_acc[dt][6] * inv_l, o_acc[dt][7] * inv_l);
        }
    }
#endif
}

__global__ __launch_bounds__(256)
void k_blend_spatial_tiles_rgb_f32(
    const float* __restrict__ tile_rgb, const SpatialTileGpuDesc* __restrict__ descs,
    const float* __restrict__ tile_weights, const float* __restrict__ inv_wsum,
    float* __restrict__ chunk_acc, int32_t b_cur, int32_t clip_frames, int32_t py_len, int32_t px_len,
    int32_t out_h, int32_t out_w, bool first_batch, bool last_batch, int32_t frame_start)
{
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 16, y0 = static_cast<int32_t>(blockIdx.y) * 16;
    const int32_t ft = frame_start + static_cast<int32_t>(blockIdx.z);
    const int32_t x = x0 + static_cast<int32_t>(threadIdx.x & 15), y = y0 + static_cast<int32_t>(threadIdx.x >> 4);
    if (x >= out_w || y >= out_h) return;
    int32_t hits[9], nhit = 0;
    for (int32_t bi = 0; bi < b_cur; ++bi) {
        const SpatialTileGpuDesc d = descs[bi];
        if (y0 >= d.py0 && y0 < d.py0 + py_len && x0 >= d.px0 && x0 < d.px0 + px_len) {
            if (nhit < 9) {
                hits[nhit++] = bi;
            }
        }
    }
    if (nhit == 0 && !first_batch && !last_batch) return;
    const size_t pix_idx = (static_cast<size_t>(ft) * out_h + y) * out_w + x;
    float r = first_batch ? 0.0f : chunk_acc[pix_idx * 3 + 0];
    float g = first_batch ? 0.0f : chunk_acc[pix_idx * 3 + 1];
    float b = first_batch ? 0.0f : chunk_acc[pix_idx * 3 + 2];
    const size_t one_tile_elems = static_cast<size_t>(clip_frames) * py_len * px_len * 3ULL;
    for (int32_t hi = 0; hi < nhit; ++hi) {
        const int32_t bi = hits[hi];
        const SpatialTileGpuDesc d = descs[bi];
        const int32_t ty = y - d.py0, tx = x - d.px0;
        const float w = tile_weights[static_cast<size_t>(d.w_offset) + static_cast<size_t>(ty) * px_len + tx];
        const float* sp = tile_rgb + static_cast<size_t>(bi) * one_tile_elems + ((static_cast<size_t>(ft) * py_len + ty) * px_len + tx) * 3ULL;
        r = fmaf(sp[0], w, r); g = fmaf(sp[1], w, g); b = fmaf(sp[2], w, b);
    }
    if (last_batch) {
        const float iw = inv_wsum[static_cast<size_t>(y) * out_w + x];
        r *= iw; g *= iw; b *= iw;
    }
    chunk_acc[pix_idx * 3 + 0] = r; chunk_acc[pix_idx * 3 + 1] = g; chunk_acc[pix_idx * 3 + 2] = b;
}

__global__ __launch_bounds__(256)
void k_finalize_chunk_rgb_f32(
    const float* __restrict__ chunk_acc, const float* __restrict__ prev_tail, float* __restrict__ dst_rgb,
    int64_t frame_pixels, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames)
{
    const int32_t k = static_cast<int32_t>(blockIdx.y);
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= emit_frames || p >= frame_pixels) return;
    const int64_t p_off = p * 3;
    const float* cur = chunk_acc + (static_cast<int64_t>(frame_pre_pad + k) * frame_pixels) * 3 + p_off;
    float r = cur[0], g = cur[1], b = cur[2];
    if (k < prev_tail_frames) {
        const float a = static_cast<float>(k + 1) / static_cast<float>(prev_tail_frames + 1), oma = 1.0f - a;
        const float* prv = prev_tail + (static_cast<int64_t>(k) * frame_pixels) * 3 + p_off;
        r = oma * prv[0] + a * r; g = oma * prv[1] + a * g; b = oma * prv[2] + a * b;
    }
    float* dst = dst_rgb + (static_cast<int64_t>(k) * frame_pixels + p) * 3;
    dst[0] = fminf(fmaxf(fmaf(r, 0.229f, 0.485f), 0.0f), 1.0f);
    dst[1] = fminf(fmaxf(fmaf(g, 0.224f, 0.456f), 0.0f), 1.0f);
    dst[2] = fminf(fmaxf(fmaf(b, 0.225f, 0.406f), 0.0f), 1.0f);
}

__global__ __launch_bounds__(256)
void k_finalize_chunk_rgb_u8(
    const float* __restrict__ chunk_acc, const float* __restrict__ prev_tail, uint8_t* __restrict__ dst_rgb_u8,
    int64_t frame_pixels, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames)
{
    const int32_t k = static_cast<int32_t>(blockIdx.y);
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= emit_frames || p >= frame_pixels) return;
    const int64_t p_off = p * 3;
    const float* cur = chunk_acc + (static_cast<int64_t>(frame_pre_pad + k) * frame_pixels) * 3 + p_off;
    float r = cur[0], g = cur[1], b = cur[2];
    if (k < prev_tail_frames) {
        const float a = static_cast<float>(k + 1) / static_cast<float>(prev_tail_frames + 1), oma = 1.0f - a;
        const float* prv = prev_tail + (static_cast<int64_t>(k) * frame_pixels) * 3 + p_off;
        r = oma * prv[0] + a * r; g = oma * prv[1] + a * g; b = oma * prv[2] + a * b;
    }
    uint8_t* dst = dst_rgb_u8 + (static_cast<int64_t>(k) * frame_pixels + p) * 3;
    dst[0] = static_cast<uint8_t>(__builtin_floorf(fminf(fmaxf(fmaf(r, 0.229f, 0.485f), 0.0f), 1.0f) * 255.0f + 0.5f));
    dst[1] = static_cast<uint8_t>(__builtin_floorf(fminf(fmaxf(fmaf(g, 0.224f, 0.456f), 0.0f), 1.0f) * 255.0f + 0.5f));
    dst[2] = static_cast<uint8_t>(__builtin_floorf(fminf(fmaxf(fmaf(b, 0.225f, 0.406f), 0.0f), 1.0f) * 255.0f + 0.5f));
}

// v0.5.0 Stage D: FP16 spatial tile feathering (__half, NEVER BF16; accumulates in FP32).
__global__ __launch_bounds__(256)
void k_blend_spatial_tiles_rgb_f16(
    const __half* __restrict__ tile_rgb_f16, const SpatialTileGpuDesc* __restrict__ descs,
    const float* __restrict__ tile_weights, const float* __restrict__ inv_wsum, __half* __restrict__ chunk_acc_f16,
    int32_t b_cur, int32_t tile_frames, int32_t py_len, int32_t px_len, int32_t out_h, int32_t out_w,
    bool first_batch, bool last_batch, int32_t src_frame_offset, int32_t dst_frame_start)
{
    const int32_t kf = static_cast<int32_t>(blockIdx.z);
    const int32_t src_ft = src_frame_offset + kf;
    const int32_t dst_ft = dst_frame_start + kf;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 16, y0 = static_cast<int32_t>(blockIdx.y) * 16;
    const int32_t x = x0 + static_cast<int32_t>(threadIdx.x & 15), y = y0 + static_cast<int32_t>(threadIdx.x >> 4);
    if (x >= out_w || y >= out_h) return;
    int32_t hits[9], nhit = 0;
    for (int32_t bi = 0; bi < b_cur; ++bi) {
        const SpatialTileGpuDesc d = descs[bi];
        if (y0 >= d.py0 && y0 < d.py0 + py_len && x0 >= d.px0 && x0 < d.px0 + px_len) {
            if (nhit < 9) {
                hits[nhit++] = bi;
            }
        }
    }
    if (nhit == 0 && !first_batch && !last_batch) return;
    const size_t pix_idx = (static_cast<size_t>(dst_ft) * out_h + y) * out_w + x;
    float r = first_batch ? 0.0f : __half2float(chunk_acc_f16[pix_idx * 3 + 0]);
    float g = first_batch ? 0.0f : __half2float(chunk_acc_f16[pix_idx * 3 + 1]);
    float b = first_batch ? 0.0f : __half2float(chunk_acc_f16[pix_idx * 3 + 2]);
    const size_t one_tile_elems = static_cast<size_t>(tile_frames) * py_len * px_len * 3ULL;
    for (int32_t hi = 0; hi < nhit; ++hi) {
        const int32_t bi = hits[hi];
        const SpatialTileGpuDesc d = descs[bi];
        const int32_t ty = y - d.py0, tx = x - d.px0;
        const float w = tile_weights[static_cast<size_t>(d.w_offset) + static_cast<size_t>(ty) * px_len + tx];
        const __half* sp = tile_rgb_f16 + static_cast<size_t>(bi) * one_tile_elems + ((static_cast<size_t>(src_ft) * py_len + ty) * px_len + tx) * 3ULL;
        r = fmaf(__half2float(sp[0]), w, r);
        g = fmaf(__half2float(sp[1]), w, g);
        b = fmaf(__half2float(sp[2]), w, b);
    }
    if (last_batch) {
        const float iw = inv_wsum[static_cast<size_t>(y) * out_w + x];
        r *= iw; g *= iw; b *= iw;
    }
    chunk_acc_f16[pix_idx * 3 + 0] = __float2half(r);
    chunk_acc_f16[pix_idx * 3 + 1] = __float2half(g);
    chunk_acc_f16[pix_idx * 3 + 2] = __float2half(b);
}

__global__ __launch_bounds__(256)
void k_finalize_chunk_rgb_f16_to_f32(
    const __half* __restrict__ chunk_acc_f16, const __half* __restrict__ prev_tail_f16, float* __restrict__ dst_rgb,
    int64_t frame_pixels, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames)
{
    const int32_t k = static_cast<int32_t>(blockIdx.y);
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= emit_frames || p >= frame_pixels) return;
    const int64_t p_off = p * 3;
    const __half* cur = chunk_acc_f16 + (static_cast<int64_t>(frame_pre_pad + k) * frame_pixels) * 3 + p_off;
    float r = __half2float(cur[0]), g = __half2float(cur[1]), b = __half2float(cur[2]);
    if (k < prev_tail_frames && prev_tail_f16 != nullptr) {
        const float a = static_cast<float>(k + 1) / static_cast<float>(prev_tail_frames + 1), oma = 1.0f - a;
        const __half* prv = prev_tail_f16 + (static_cast<int64_t>(k) * frame_pixels) * 3 + p_off;
        r = oma * __half2float(prv[0]) + a * r;
        g = oma * __half2float(prv[1]) + a * g;
        b = oma * __half2float(prv[2]) + a * b;
    }
    float* dst = dst_rgb + (static_cast<int64_t>(k) * frame_pixels + p) * 3;
    dst[0] = fminf(fmaxf(fmaf(r, 0.229f, 0.485f), 0.0f), 1.0f);
    dst[1] = fminf(fmaxf(fmaf(g, 0.224f, 0.456f), 0.0f), 1.0f);
    dst[2] = fminf(fmaxf(fmaf(b, 0.225f, 0.406f), 0.0f), 1.0f);
}

__global__ __launch_bounds__(256)
void k_finalize_chunk_rgb_f16_to_u8(
    const __half* __restrict__ chunk_acc_f16, const __half* __restrict__ prev_tail_f16, uint8_t* __restrict__ dst_rgb_u8,
    int64_t frame_pixels, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames)
{
    const int32_t k = static_cast<int32_t>(blockIdx.y);
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= emit_frames || p >= frame_pixels) return;
    const int64_t p_off = p * 3;
    const __half* cur = chunk_acc_f16 + (static_cast<int64_t>(frame_pre_pad + k) * frame_pixels) * 3 + p_off;
    float r = __half2float(cur[0]), g = __half2float(cur[1]), b = __half2float(cur[2]);
    if (k < prev_tail_frames && prev_tail_f16 != nullptr) {
        const float a = static_cast<float>(k + 1) / static_cast<float>(prev_tail_frames + 1), oma = 1.0f - a;
        const __half* prv = prev_tail_f16 + (static_cast<int64_t>(k) * frame_pixels) * 3 + p_off;
        r = oma * __half2float(prv[0]) + a * r;
        g = oma * __half2float(prv[1]) + a * g;
        b = oma * __half2float(prv[2]) + a * b;
    }
    uint8_t* dst = dst_rgb_u8 + (static_cast<int64_t>(k) * frame_pixels + p) * 3;
    dst[0] = static_cast<uint8_t>(__builtin_floorf(fminf(fmaxf(fmaf(r, 0.229f, 0.485f), 0.0f), 1.0f) * 255.0f + 0.5f));
    dst[1] = static_cast<uint8_t>(__builtin_floorf(fminf(fmaxf(fmaf(g, 0.224f, 0.456f), 0.0f), 1.0f) * 255.0f + 0.5f));
    dst[2] = static_cast<uint8_t>(__builtin_floorf(fminf(fmaxf(fmaf(b, 0.225f, 0.406f), 0.0f), 1.0f) * 255.0f + 0.5f));
}

__device__ __forceinline__ void load_final_rgb_f16(
    const __half* __restrict__ cur_frame, const __half* __restrict__ prv_frame,
    int32_t out_w, int32_t y, int32_t x, bool do_blend, float oma, float a,
    float& R, float& G, float& B)
{
    const int64_t off = (static_cast<int64_t>(y) * out_w + x) * 3;
    float r = __half2float(cur_frame[off + 0]);
    float g = __half2float(cur_frame[off + 1]);
    float b = __half2float(cur_frame[off + 2]);
    if (do_blend) {
        r = oma * __half2float(prv_frame[off + 0]) + a * r;
        g = oma * __half2float(prv_frame[off + 1]) + a * g;
        b = oma * __half2float(prv_frame[off + 2]) + a * b;
    }
    R = fminf(fmaxf(fmaf(r, 0.229f, 0.485f), 0.0f), 1.0f);
    G = fminf(fmaxf(fmaf(g, 0.224f, 0.456f), 0.0f), 1.0f);
    B = fminf(fmaxf(fmaf(b, 0.225f, 0.406f), 0.0f), 1.0f);
}

__device__ __forceinline__ uint8_t bt709_y_u8(float R, float G, float B) {
    const float y = fmaf(219.0f, fmaf(0.2126f, R, fmaf(0.7152f, G, 0.0722f * B)), 16.0f);
    return static_cast<uint8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(y), 16.0f), 235.0f)));
}

// v0.5.0 Stage D: GPU native BT.709 TV-Range planar yuv420p with exact chroma_sample_location=left
// horizontal [1, 2, 1]/4 filter averaged vertically over (2*cy, 2*cy+1). Block: 32x8 (256T) -> 64x16 pixels.
__global__ __launch_bounds__(256)
void k_finalize_chunk_rgb_f16_to_yuv420p_bt709(
    const __half* __restrict__ chunk_acc_f16, const __half* __restrict__ prev_tail_f16, uint8_t* __restrict__ dst_yuv420p_u8,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames)
{
    __shared__ float s_right[8][32][3];
    const int32_t k  = static_cast<int32_t>(blockIdx.z);
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t cw = out_w >> 1;
    const int32_t ch = out_h >> 1;
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * 32 + tx;
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * 8 + ty;
    const bool active = (k < emit_frames && cx < cw && cy < ch);

    const int64_t frame_pixels = static_cast<int64_t>(out_h) * out_w;
    const int64_t frame_bytes  = (frame_pixels * 3) >> 1;
    const __half* cur_frame = chunk_acc_f16 + static_cast<int64_t>(frame_pre_pad + k) * frame_pixels * 3;
    const bool do_blend = (k < prev_tail_frames && prev_tail_f16 != nullptr);
    const __half* prv_frame = do_blend ? (prev_tail_f16 + static_cast<int64_t>(k) * frame_pixels * 3) : nullptr;
    const float a   = do_blend ? (static_cast<float>(k + 1) / static_cast<float>(prev_tail_frames + 1)) : 1.0f;
    const float oma = 1.0f - a;

    float Rm_L = 0.0f, Gm_L = 0.0f, Bm_L = 0.0f;
    float Rm_R = 0.0f, Gm_R = 0.0f, Bm_R = 0.0f;
    const int32_t x0 = cx << 1;
    const int32_t x1 = (x0 + 1 < out_w) ? (x0 + 1) : (out_w - 1);
    const int32_t y0 = cy << 1;
    const int32_t y1 = (y0 + 1 < out_h) ? (y0 + 1) : (out_h - 1);

    uint8_t* dst_y = dst_yuv420p_u8 + static_cast<int64_t>(k) * frame_bytes;
    if (active) {
        float R0, G0, B0, R1, G1, B1;
        load_final_rgb_f16(cur_frame, prv_frame, out_w, y0, x0, do_blend, oma, a, R0, G0, B0);
        load_final_rgb_f16(cur_frame, prv_frame, out_w, y0, x1, do_blend, oma, a, R1, G1, B1);
        const uint8_t yy00 = bt709_y_u8(R0, G0, B0);
        const uint8_t yy01 = bt709_y_u8(R1, G1, B1);
        *reinterpret_cast<uint16_t*>(dst_y + static_cast<int64_t>(y0) * out_w + x0) =
            static_cast<uint16_t>(yy00) | (static_cast<uint16_t>(yy01) << 8);
        Rm_L = 0.5f * R0; Gm_L = 0.5f * G0; Bm_L = 0.5f * B0;
        Rm_R = 0.5f * R1; Gm_R = 0.5f * G1; Bm_R = 0.5f * B1;

        load_final_rgb_f16(cur_frame, prv_frame, out_w, y1, x0, do_blend, oma, a, R0, G0, B0);
        load_final_rgb_f16(cur_frame, prv_frame, out_w, y1, x1, do_blend, oma, a, R1, G1, B1);
        const uint8_t yy10 = bt709_y_u8(R0, G0, B0);
        const uint8_t yy11 = bt709_y_u8(R1, G1, B1);
        *reinterpret_cast<uint16_t*>(dst_y + static_cast<int64_t>(y1) * out_w + x0) =
            static_cast<uint16_t>(yy10) | (static_cast<uint16_t>(yy11) << 8);
        Rm_L = fmaf(0.5f, R0, Rm_L); Gm_L = fmaf(0.5f, G0, Gm_L); Bm_L = fmaf(0.5f, B0, Bm_L);
        Rm_R = fmaf(0.5f, R1, Rm_R); Gm_R = fmaf(0.5f, G1, Gm_R); Bm_R = fmaf(0.5f, B1, Bm_R);
    }
    s_right[ty][tx][0] = Rm_R;
    s_right[ty][tx][1] = Gm_R;
    s_right[ty][tx][2] = Bm_R;
    lds_barrier_gfx12();
    if (!active) return;

    float Rm_prev, Gm_prev, Bm_prev;
    if (tx > 0) {
        Rm_prev = s_right[ty][tx - 1][0];
        Gm_prev = s_right[ty][tx - 1][1];
        Bm_prev = s_right[ty][tx - 1][2];
    } else if (x0 == 0) {
        Rm_prev = Rm_L;
        Gm_prev = Gm_L;
        Bm_prev = Bm_L;
    } else {
        float Rp0, Gp0, Bp0, Rp1, Gp1, Bp1;
        load_final_rgb_f16(cur_frame, prv_frame, out_w, y0, x0 - 1, do_blend, oma, a, Rp0, Gp0, Bp0);
        load_final_rgb_f16(cur_frame, prv_frame, out_w, y1, x0 - 1, do_blend, oma, a, Rp1, Gp1, Bp1);
        Rm_prev = 0.5f * (Rp0 + Rp1);
        Gm_prev = 0.5f * (Gp0 + Gp1);
        Bm_prev = 0.5f * (Bp0 + Bp1);
    }

    const float Rc = fmaf(0.25f, Rm_prev + Rm_R, 0.5f * Rm_L);
    const float Gc = fmaf(0.25f, Gm_prev + Gm_R, 0.5f * Gm_L);
    const float Bc = fmaf(0.25f, Bm_prev + Bm_R, 0.5f * Bm_L);
    const float cb = fmaf(224.0f, fmaf(-0.114572106f, Rc, fmaf(-0.385427894f, Gc, 0.5f * Bc)), 128.0f);
    const float cr = fmaf(224.0f, fmaf(0.5f, Rc, fmaf(-0.454152908f, Gc, -0.045847092f * Bc)), 128.0f);
    const int64_t c_idx = static_cast<int64_t>(cy) * cw + cx;
    uint8_t* dst_u = dst_y + frame_pixels;
    uint8_t* dst_v = dst_u + static_cast<int64_t>(ch) * cw;
    dst_u[c_idx] = static_cast<uint8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(cb), 16.0f), 240.0f)));
    dst_v[c_idx] = static_cast<uint8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(cr), 16.0f), 240.0f)));
}

__global__ __launch_bounds__(256)
void k_gather_denorm_post_quant_to_tokens_bf16(
    const float* __restrict__ d_z_full_ncthw,
    const VaeTileGatherDesc* __restrict__ d_tile_descs,
    const VaeChunkBatchCursor* __restrict__ d_cursor,
    int32_t h_t0_fallback,
    int32_t h_tile_offset_fallback,
    const float* __restrict__ latents_mean,
    const float* __restrict__ latents_std,
    const float* __restrict__ post_quant_w_f32,
    const float* __restrict__ post_quant_b_f32,
    __hip_bfloat16* __restrict__ out_tokens_bf16,
    int32_t c_in,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    r9700::kernels::FastDivmod fd_cout,
    r9700::kernels::FastDivmod fd_lx,
    r9700::kernels::FastDivmod fd_ly,
    r9700::kernels::FastDivmod fd_ct,
    uint32_t total)
{
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (idx >= total) return;

    uint32_t rem = 0u, co_u = 0u, dx_u = 0u, dy_u = 0u, dt_u = 0u, bi_u = 0u;
    fd_cout.divmod(idx, rem, co_u);
    fd_lx.divmod(rem, rem, dx_u);
    fd_ly.divmod(rem, rem, dy_u);
    fd_ct.divmod(rem, bi_u, dt_u);

    const int32_t co = static_cast<int32_t>(co_u);
    const int32_t dx = static_cast<int32_t>(dx_u);
    const int32_t dy = static_cast<int32_t>(dy_u);
    const int32_t dt = static_cast<int32_t>(dt_u);
    const int32_t bi = static_cast<int32_t>(bi_u);

    const int32_t t0 = (d_cursor != nullptr) ? d_cursor->t0 : h_t0_fallback;
    const int32_t tile_offset = (d_cursor != nullptr) ? d_cursor->tile_offset : h_tile_offset_fallback;
    const VaeTileGatherDesc td = d_tile_descs[tile_offset + bi];
    const int32_t src_t = (t0 + dt < latent_t) ? (t0 + dt) : (latent_t - 1);
    const int32_t src_y = td.ly0 + dy;
    const int32_t src_x = td.lx0 + dx;

    const int64_t thw_full = static_cast<int64_t>(latent_t) * latent_h * latent_w;
    const int64_t sp_full = (static_cast<int64_t>(src_t) * latent_h + src_y) * latent_w + src_x;
    const float* z_sp = d_z_full_ncthw + sp_full;
    const float* w_row = post_quant_w_f32 + static_cast<int64_t>(co) * c_in;

    float acc = post_quant_b_f32 ? post_quant_b_f32[co] : 0.0f;
    for (int32_t ci = 0; ci < c_in; ++ci) {
        const float z_raw = fmaf(z_sp[static_cast<int64_t>(ci) * thw_full], latents_std[ci], latents_mean[ci]);
        acc = fmaf(z_raw, w_row[ci], acc);
    }
    out_tokens_bf16[idx] = __float2bfloat16(acc);
}

} // namespace

void launch_vit3d_rmsnorm_convrot_quant_i8(
    __hip_bfloat16* x_inout, const __hip_bfloat16* res_delta, const __hip_bfloat16* res_scale,
    const __hip_bfloat16* norm_w, __hip_bfloat16* fallback_norm_buf, int8_t* out_q_i8, float* out_scale_f32,
    int32_t M, int32_t D, int32_t group_size, float eps, bool tiled_a, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if (D <= 2048 && ((D & 7) == 0)) {
        const int32_t grid_rows = tiled_a ? (((M + kTileM - 1) / kTileM) * kTileM) : M;
        const uint32_t grid_x = static_cast<uint32_t>((grid_rows + 3) / 4);
        const float inv_D = 1.0f / static_cast<float>(D);
        if (res_delta != nullptr) {
            hipLaunchKernelGGL(k_vit3d_rmsnorm_convrot_quant_i8<true>, dim3(grid_x), dim3(256), 0, stream,
                               x_inout, res_delta, res_scale, norm_w, out_q_i8, out_scale_f32,
                               M, grid_rows, D, inv_D, group_size, eps, tiled_a);
        } else {
            hipLaunchKernelGGL(k_vit3d_rmsnorm_convrot_quant_i8<false>, dim3(grid_x), dim3(256), 0, stream,
                               x_inout, res_delta, res_scale, norm_w, out_q_i8, out_scale_f32,
                               M, grid_rows, D, inv_D, group_size, eps, tiled_a);
        }
        return;
    }
    if (res_delta != nullptr) launch_scaled_residual_vec8_bf16(x_inout, res_delta, res_scale, M, D, stream);
    launch_rmsnorm_bf16(x_inout, norm_w, fallback_norm_buf, M, D, eps, stream);
    r9700::kernels::launch_convrot_quant_i8(fallback_norm_buf, out_q_i8, out_scale_f32, M, D, group_size, false, tiled_a, stream);
}

void launch_vit3d_convrot_quant_d2048_i8(
    const __hip_bfloat16* x, int8_t* out_q_i8, float* out_scale_f32,
    int32_t M, int32_t D, int32_t group_size, bool tiled_a, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if (D == 2048) {
        const int32_t grid_rows = tiled_a ? (((M + kTileM - 1) / kTileM) * kTileM) : M;
        hipLaunchKernelGGL(k_vit3d_convrot_quant_d2048_i8, dim3(static_cast<uint32_t>(grid_rows)), dim3(256), 0, stream,
                           x, out_q_i8, out_scale_f32, M, group_size, tiled_a);
        return;
    }
    r9700::kernels::launch_convrot_quant_i8(x, out_q_i8, out_scale_f32, M, D, group_size, false, tiled_a, stream);
}

void launch_vit3d_convrot_quant_f8192_i8(
    const __hip_bfloat16* x, int8_t* out_q_i8, float* out_scale_f32,
    int32_t M, int32_t D, int32_t group_size, bool tiled_a, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if (D == 8192 && group_size == 256 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_q_i8) & 15u) == 0u)) {
        const int32_t grid_rows = tiled_a ? (((M + kTileM - 1) / kTileM) * kTileM) : M;
        hipLaunchKernelGGL(k_vit3d_convrot_quant_f8192_i8, dim3(static_cast<uint32_t>(grid_rows)), dim3(512), 0, stream,
                           x, out_q_i8, out_scale_f32, M, tiled_a);
        return;
    }
    r9700::kernels::launch_convrot_quant_i8(x, out_q_i8, out_scale_f32, M, D, group_size, false, tiled_a, stream);
}

void launch_scaled_residual_vec8_bf16(
    __hip_bfloat16* residual_inout, const __hip_bfloat16* delta, const __hip_bfloat16* scale_vec,
    int32_t M, int32_t D, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if ((D & 7) == 0) {
        const int64_t total_vec8 = static_cast<int64_t>(M) * (D >> 3);
        hipLaunchKernelGGL(k_scaled_residual_vec8_bf16, dim3(static_cast<uint32_t>((total_vec8 + 255) / 256)), dim3(256), 0, stream,
                           residual_inout, delta, scale_vec, total_vec8, D >> 3);
        return;
    }
    launch_scaled_residual_add_bf16(residual_inout, delta, scale_vec, M, D, stream);
}

void launch_vit3d_qk_norm_rope_d64_fast_bf16(
    __hip_bfloat16* qkv_bf16, const float* cos_f32, const float* sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim, float eps, hipStream_t stream)
{
    if (batch <= 0 || S <= 0 || H <= 0 || D_head <= 0) return;
    if (D_head == 64 && (rot_dim % 8 == 0) && rot_dim <= 64) {
        const int64_t total_pairs = static_cast<int64_t>(batch) * S * H;
        hipLaunchKernelGGL(k_vit3d_qk_norm_rope_d64_fast_bf16, dim3(static_cast<uint32_t>((total_pairs + 7) / 8)), dim3(256), 0, stream,
                           qkv_bf16, cos_f32, sin_f32, total_pairs, S, H, rot_dim, eps);
        return;
    }
    launch_qk_unit_rmsnorm_3d_rope_bf16(qkv_bf16, cos_f32, sin_f32, batch, S, H, D_head, rot_dim, eps, stream);
}

void launch_vit3d_flash_attn_d64_wmma_bf16_batched(
    const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16,
    int32_t B_tiles, int32_t S, int32_t H, float scale, hipStream_t stream)
{
    if (B_tiles <= 0 || S <= 0 || H <= 0) return;
    dim3 grid(static_cast<uint32_t>((S + 127) / 128), static_cast<uint32_t>(H), static_cast<uint32_t>(B_tiles));
    hipLaunchKernelGGL(k_vit3d_flash_attn_d64_wmma_bf16_batched, grid, dim3(256), 0, stream, qkv_bf16, out_bf16, S, H, scale);
}

void launch_blend_spatial_tiles_rgb_f32(
    const float* tile_rgb, const SpatialTileGpuDesc* descs, const float* tile_weights, const float* inv_wsum,
    float* chunk_acc, int32_t b_cur, int32_t clip_frames, int32_t py_len, int32_t px_len,
    int32_t out_h, int32_t out_w, bool first_batch, bool last_batch, hipStream_t stream,
    int32_t frame_start, int32_t frame_count)
{
    if (b_cur <= 0 || clip_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    if (frame_start < 0) frame_start = 0;
    if (frame_start >= clip_frames) return;
    const int32_t n_frames = (frame_count < 0)
                                 ? (clip_frames - frame_start)
                                 : std::min(frame_count, clip_frames - frame_start);
    if (n_frames <= 0) return;
    dim3 grid(static_cast<uint32_t>((out_w + 15) / 16), static_cast<uint32_t>((out_h + 15) / 16), static_cast<uint32_t>(n_frames));
    hipLaunchKernelGGL(k_blend_spatial_tiles_rgb_f32, grid, dim3(256), 0, stream,
                       tile_rgb, descs, tile_weights, inv_wsum, chunk_acc, b_cur, clip_frames, py_len, px_len,
                       out_h, out_w, first_batch, last_batch, frame_start);
}

void launch_finalize_chunk_rgb_f32(
    const float* chunk_acc, const float* prev_tail, float* dst_rgb,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames, hipStream_t stream)
{
    if (emit_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    const int64_t frame_pixels = static_cast<int64_t>(out_h) * out_w;
    hipLaunchKernelGGL(k_finalize_chunk_rgb_f32, dim3(static_cast<uint32_t>((frame_pixels + 255) / 256), static_cast<uint32_t>(emit_frames)), dim3(256), 0, stream,
                       chunk_acc, prev_tail, dst_rgb, frame_pixels, emit_frames, frame_pre_pad, prev_tail_frames);
}

void launch_finalize_chunk_rgb_u8(
    const float* chunk_acc, const float* prev_tail, uint8_t* dst_rgb_u8,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames, hipStream_t stream)
{
    if (emit_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    const int64_t frame_pixels = static_cast<int64_t>(out_h) * out_w;
    hipLaunchKernelGGL(k_finalize_chunk_rgb_u8, dim3(static_cast<uint32_t>((frame_pixels + 255) / 256), static_cast<uint32_t>(emit_frames)), dim3(256), 0, stream,
                       chunk_acc, prev_tail, dst_rgb_u8, frame_pixels, emit_frames, frame_pre_pad, prev_tail_frames);
}

void launch_blend_spatial_tiles_rgb_f16(
    const __half* tile_rgb_f16, const SpatialTileGpuDesc* descs, const float* tile_weights, const float* inv_wsum,
    __half* chunk_acc_f16, int32_t b_cur, int32_t tile_frames, int32_t py_len, int32_t px_len,
    int32_t out_h, int32_t out_w, bool first_batch, bool last_batch, hipStream_t stream,
    int32_t src_frame_offset, int32_t dst_frame_start, int32_t frame_count)
{
    if (b_cur <= 0 || tile_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    if (src_frame_offset < 0) src_frame_offset = 0;
    if (src_frame_offset >= tile_frames) return;
    const int32_t n_frames = (frame_count < 0)
                                 ? (tile_frames - src_frame_offset)
                                 : std::min(frame_count, tile_frames - src_frame_offset);
    if (n_frames <= 0) return;
    dim3 grid(static_cast<uint32_t>((out_w + 15) / 16), static_cast<uint32_t>((out_h + 15) / 16), static_cast<uint32_t>(n_frames));
    hipLaunchKernelGGL(k_blend_spatial_tiles_rgb_f16, grid, dim3(256), 0, stream,
                       tile_rgb_f16, descs, tile_weights, inv_wsum, chunk_acc_f16, b_cur, tile_frames, py_len, px_len,
                       out_h, out_w, first_batch, last_batch, src_frame_offset, dst_frame_start);
}

void launch_finalize_chunk_rgb_f16_to_f32(
    const __half* chunk_acc_f16, const __half* prev_tail_f16, float* dst_rgb,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames, hipStream_t stream)
{
    if (emit_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    const int64_t frame_pixels = static_cast<int64_t>(out_h) * out_w;
    hipLaunchKernelGGL(k_finalize_chunk_rgb_f16_to_f32,
                       dim3(static_cast<uint32_t>((frame_pixels + 255) / 256), static_cast<uint32_t>(emit_frames)),
                       dim3(256), 0, stream,
                       chunk_acc_f16, prev_tail_f16, dst_rgb, frame_pixels, emit_frames, frame_pre_pad, prev_tail_frames);
}

void launch_finalize_chunk_rgb_f16_to_u8(
    const __half* chunk_acc_f16, const __half* prev_tail_f16, uint8_t* dst_rgb_u8,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames, hipStream_t stream)
{
    if (emit_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    const int64_t frame_pixels = static_cast<int64_t>(out_h) * out_w;
    hipLaunchKernelGGL(k_finalize_chunk_rgb_f16_to_u8,
                       dim3(static_cast<uint32_t>((frame_pixels + 255) / 256), static_cast<uint32_t>(emit_frames)),
                       dim3(256), 0, stream,
                       chunk_acc_f16, prev_tail_f16, dst_rgb_u8, frame_pixels, emit_frames, frame_pre_pad, prev_tail_frames);
}

void launch_finalize_chunk_rgb_f16_to_yuv420p_bt709(
    const __half* chunk_acc_f16, const __half* prev_tail_f16, uint8_t* dst_yuv420p_u8,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames, hipStream_t stream)
{
    if (emit_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    const int32_t cw = out_w >> 1;
    const int32_t ch = out_h >> 1;
    if (cw <= 0 || ch <= 0) return;
    dim3 grid(static_cast<uint32_t>((cw + 31) / 32), static_cast<uint32_t>((ch + 7) / 8), static_cast<uint32_t>(emit_frames));
    dim3 block(32, 8, 1);
    hipLaunchKernelGGL(k_finalize_chunk_rgb_f16_to_yuv420p_bt709, grid, block, 0, stream,
                       chunk_acc_f16, prev_tail_f16, dst_yuv420p_u8, out_h, out_w, emit_frames, frame_pre_pad, prev_tail_frames);
}

void launch_gather_denorm_post_quant_to_tokens_bf16(
    const float* d_z_full_ncthw,
    const VaeTileGatherDesc* d_tile_descs,
    const VaeChunkBatchCursor* d_cursor,
    int32_t h_t0_fallback,
    int32_t h_tile_offset_fallback,
    const float* latents_mean,
    const float* latents_std,
    const float* post_quant_w_f32,
    const float* post_quant_b_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t b_cur, int32_t c_in, int32_t c_out,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t clip_t, int32_t ly_len, int32_t lx_len,
    hipStream_t stream)
{
    const int64_t total64 = static_cast<int64_t>(b_cur) * clip_t * ly_len * lx_len * c_out;
    if (total64 <= 0 || c_in <= 0 || c_out <= 0 || latent_t <= 0 || latent_h <= 0 || latent_w <= 0) return;
    const uint32_t total = static_cast<uint32_t>(total64);
    const auto fd_cout = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(c_out));
    const auto fd_lx   = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(lx_len));
    const auto fd_ly   = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(ly_len));
    const auto fd_ct   = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(clip_t));
    hipLaunchKernelGGL(k_gather_denorm_post_quant_to_tokens_bf16,
                       dim3((total + 255u) / 256u), dim3(256), 0, stream,
                       d_z_full_ncthw, d_tile_descs, d_cursor, h_t0_fallback, h_tile_offset_fallback,
                       latents_mean, latents_std, post_quant_w_f32, post_quant_b_f32, out_tokens_bf16,
                       c_in, latent_t, latent_h, latent_w, fd_cout, fd_lx, fd_ly, fd_ct, total);
}

} // namespace r9700::video_vae::kernels

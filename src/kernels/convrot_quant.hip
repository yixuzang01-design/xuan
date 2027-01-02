#include "r9700/kernels.hpp"
#include "r9700/arch_traits.hpp"

#include <cstdio>
#include <utility>

namespace r9700::kernels {

namespace {

constexpr int32_t kTileM = 128;
constexpr int32_t kTileK = 64;
constexpr float   kInv127 = 1.0f / 127.0f;

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

__device__ __forceinline__ void unpack_bf16x2_nolicm(
    uint32_t packed, int32_t loop_dep, float& lo, float& hi)
{
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    uint32_t lo_u, hi_u;
    asm volatile(
        "v_lshlrev_b32 %0, 16, %2\n\t"
        "v_and_b32 %1, 0xffff0000, %2"
        : "=&v"(lo_u), "=v"(hi_u)
        : "v"(packed), "s"(loop_dep));
    lo = __builtin_bit_cast(float, lo_u);
    hi = __builtin_bit_cast(float, hi_u);
#else
    (void)loop_dep;
    lo = __builtin_bit_cast(float, packed << 16);
    hi = __builtin_bit_cast(float, packed & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ void apply_rmsnorm_mod_u4(
    float (&reg)[8], float rstd, uint4 pw, uint4 psc, uint4 psh, int32_t loop_dep)
{
    const uint32_t pw_w[4]  = {pw.x, pw.y, pw.z, pw.w};
    const uint32_t psc_w[4] = {psc.x, psc.y, psc.z, psc.w};
    const uint32_t psh_w[4] = {psh.x, psh.y, psh.z, psh.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float nw0, nw1, sc0, sc1, sh0, sh1;
        unpack_bf16x2_nolicm(pw_w[p], loop_dep, nw0, nw1);
        float h0 = (reg[2 * p]     * rstd) * nw0;
        float h1 = (reg[2 * p + 1] * rstd) * nw1;
        unpack_bf16x2_nolicm(psc_w[p], loop_dep, sc0, sc1);
        unpack_bf16x2_nolicm(psh_w[p], loop_dep, sh0, sh1);
        h0 = fmaf(h0, 1.0f + sc0, sh0);
        h1 = fmaf(h1, 1.0f + sc1, sh1);
        asm volatile("" : "+v"(h0), "+v"(h1));
        reg[2 * p]     = h0;
        reg[2 * p + 1] = h1;
    }
}

__device__ __forceinline__ void apply_rmsnorm_nomod_u4(
    float (&reg)[8], float rstd, uint4 pw, int32_t loop_dep)
{
    const uint32_t pw_w[4] = {pw.x, pw.y, pw.z, pw.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float nw0, nw1;
        unpack_bf16x2_nolicm(pw_w[p], loop_dep, nw0, nw1);
        float h0 = (reg[2 * p]     * rstd) * nw0;
        float h1 = (reg[2 * p + 1] * rstd) * nw1;
        asm volatile("" : "+v"(h0), "+v"(h1));
        reg[2 * p]     = h0;
        reg[2 * p + 1] = h1;
    }
}

struct alignas(8) I8x8 {
    int8_t v[8];
};

__device__ __forceinline__ float readfirstlane_f32(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float inv = __builtin_amdgcn_rcpf(x);
    inv = inv * fmaf(-x, inv, 2.0f);
    inv = inv * fmaf(-x, inv, 2.0f);
    return inv;
}

__device__ __forceinline__ float fast_silu_exact(float g) {
    const float denom = 1.0f + __expf(-g);
    float inv = __builtin_amdgcn_rcpf(denom);
    inv = inv * fmaf(-denom, inv, 2.0f);
    return (g < -80.0f) ? 0.0f : (g * inv);
}

__device__ __forceinline__ void hadamard4_inplace(float& x0, float& x1, float& x2, float& x3) {
    float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
    float s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3;
    x1 = s - 2.0f * a2;
    x2 = s - 2.0f * a1;
    x3 = s - 2.0f * a0;
}

__device__ __forceinline__ float lane_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor4(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor6(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x166, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor8(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}
__device__ __forceinline__ float lane_xor24(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += lane_xor1(v);
    v += lane_xor2(v);
    v += lane_xor4(v);
    v += lane_xor8(v);
    v += lane_xor16(v);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, lane_xor1(v));
    v = fmaxf(v, lane_xor2(v));
    v = fmaxf(v, lane_xor4(v));
    v = fmaxf(v, lane_xor8(v));
    v = fmaxf(v, lane_xor16(v));
    return v;
}

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier();
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float block256_sum(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_sum(v);
    if (lane == 0) s_red[wave_id] = v;
    lds_barrier_gfx12();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv += lane_xor1(wv);
    wv += lane_xor2(wv);
    wv += lane_xor4(wv);
    return readfirstlane_f32(wv);
}

__device__ __forceinline__ float block256_max(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_max(v);
    if (lane == 0) s_red[wave_id] = v;
    lds_barrier_gfx12();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv = fmaxf(wv, lane_xor1(wv));
    wv = fmaxf(wv, lane_xor2(wv));
    wv = fmaxf(wv, lane_xor4(wv));
    return readfirstlane_f32(wv);
}

__device__ __forceinline__ int32_t find_segment_mod_row(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row)
{
    if (segs == nullptr || n_segments <= 0) {
        return -1;
    }
    if (n_segments <= 8) {
        for (int32_t i = 0; i < n_segments; ++i) {
            if (row >= segs[i].start && row < segs[i].stop) {
                return segs[i].mod_row;
            }
        }
        return -1;
    }
    int32_t lo = 0, hi = n_segments - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        if (row < segs[mid].start) hi = mid - 1;
        else if (row >= segs[mid].stop) lo = mid + 1;
        else return segs[mid].mod_row;
    }
    return -1;
}

// Transform 256 elements (or up to 4 independent G=64 groups) inside one Wave32
// purely in registers via Wave32 DPP/permlane (ZERO LDS, ZERO ds_bpermute).
// Input/Output: x[0..7] in lane `lane` holds contiguous elements [8*lane .. 8*lane+7].
__device__ __forceinline__ void wave32_convrot_256(
    float (&x)[8],
    int32_t group_size)
{
    if (group_size != 64 && group_size != 256) {
        return;
    }

    // Stage 0: stride 1 (d0 in-register)
    hadamard4_inplace(x[0], x[1], x[2], x[3]);
    hadamard4_inplace(x[4], x[5], x[6], x[7]);

    // Stage 1: stride 4 (d1 = ((lane & 1) << 1) | (i >> 2))
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float lo = x[r];
        float hi = x[r + 4];
        float opp_lo = lane_xor1(lo);
        float opp_hi = lane_xor1(hi);
        float s = (lo + hi) + (opp_lo + opp_hi);
        x[r]     = s - 2.0f * opp_hi;
        x[r + 4] = s - 2.0f * opp_lo;
    }

    // Stage 2: stride 16 (d2 = (lane >> 1) & 3)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i];
        float s = v + lane_xor2(v);
        s += lane_xor4(s);
        float u_opp = lane_xor6(v);
        float out = s - 2.0f * u_opp;
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }

    // Stage 3: stride 64 (d3 = (lane >> 3) & 3), G=256 only
    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = x[i];
            float s = v + lane_xor8(v);
            s += lane_xor16(s);
            float u_opp = lane_xor24(v);
            x[i] = (s - 2.0f * u_opp) * 0.0625f;
        }
    }
}

__device__ __forceinline__ uint32_t quant_i8x4_u32(
    float v0, float v1, float v2, float v3, float inv_scale)
{
    auto qbyte = [inv_scale](float v) __attribute__((always_inline)) -> uint32_t {
        float q = rintf(v * inv_scale);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
    };
    return qbyte(v0) | (qbyte(v1) << 8) | (qbyte(v2) << 16) | (qbyte(v3) << 24);
}

__device__ __forceinline__ uint64_t quant_i8x8_u64(const float (&v)[8], float inv_scale) {
    const uint32_t lo = quant_i8x4_u32(v[0], v[1], v[2], v[3], inv_scale);
    const uint32_t hi = quant_i8x4_u32(v[4], v[5], v[6], v[7], inv_scale);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ void store_q_u64(
    int8_t* __restrict__ out_q_i8,
    int32_t row,
    int32_t col,
    int32_t K,
    bool tiled_a,
    bool preswizzle_a,
    uint64_t packed)
{
    if (tiled_a && ((K & (kTileK - 1)) == 0)) {
        const int32_t m_blk = row >> 7;
        const int32_t m_in  = row & 127;
        const int32_t k_blk = col >> 6;
        const int32_t logical_k8 = (col & 63) >> 3;
#if defined(__gfx1100__)
        const int32_t phys_k8 = preswizzle_a ? (logical_k8 ^ (m_in & 6)) : logical_k8;
#else
        const int32_t phys_k8 = preswizzle_a ? (logical_k8 ^ ((m_in >> 1) & 7)) : logical_k8;
#endif
        const int32_t num_k_tiles = K >> 6;
        const int64_t tile_base = (static_cast<int64_t>(m_blk) * num_k_tiles + k_blk) << 13;
        *reinterpret_cast<uint64_t*>(out_q_i8 + tile_base + (m_in << 6) + (phys_k8 << 3)) = packed;
    } else {
        *reinterpret_cast<uint64_t*>(out_q_i8 + static_cast<int64_t>(row) * K + col) = packed;
    }
}

// Multi-row LDS-coalesced global_store_b128 tiled_a kernel (requires tiled_a && (K % 64 == 0)).
// Uses strictly 16,384 B LDS (4 CTAs/WGP = 8 waves/SIMD32 on gfx1201) with zero LDS bank conflicts.
// Mode 0: plain / silu convrot quant
// Mode 1: swiglu convrot quant (Gate at col, Up at K + col with custom in_stride)
// Mode 2: rmsnorm + mod + convrot quant
template <int MODE, bool APPLY_SILU, int MAX_ITERS, int ROWS_PER_CTA>
__global__ __launch_bounds__(256)
void fused_convrot_quant_tiled_multirow_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int64_t in_stride,
    int32_t group_size,
    float inv_K,
    float eps,
    int32_t row_offset,
    bool preswizzle_a)
{
    static_assert(ROWS_PER_CTA == 2 || ROWS_PER_CTA == 4, "ROWS_PER_CTA must be 2 or 4");
    // Direct-staged LDS chunk: R=4 uses 1 iter (32 k-tiles = 8,192 B + 256 B red = 8,448 B <= 16 KiB);
    // R=2 uses 3 iters (96 k-tiles = 12,288 B + 128 B red = 12,416 B <= 16 KiB).
    // Both stay strictly <= 16 KiB LDS (4 CTAs/WGP = 8 waves/SIMD32 on gfx1201) with 0 bank conflicts,
    // while spilling it < kChunkIters directly to LDS to keep VGPR <= 96 (R=4) and <= 128 (R=2).
    constexpr int32_t kChunkIters   = (ROWS_PER_CTA == 4) ? 1 : 3;
    constexpr int32_t kFirstChunk   = (MAX_ITERS < kChunkIters) ? MAX_ITERS : kChunkIters;
    constexpr int32_t kChunkKTiles  = kChunkIters * 32; // 32 (R=4) or 96 (R=2)
    constexpr int32_t kNumPasses    = (MAX_ITERS + kChunkIters - 1) / kChunkIters;
    constexpr int32_t kBufIters     = (MAX_ITERS > kChunkIters) ? (MAX_ITERS - kChunkIters) : 1;
    constexpr int32_t kVecsPerKTile = ROWS_PER_CTA * 4; // 16 (R=4) or 8 (R=2)
    constexpr int32_t kTilesPerStep = 256 / kVecsPerKTile;
    constexpr int32_t kFlushSteps   = kChunkKTiles / kTilesPerStep;

    struct alignas(16) SharedStorage {
        uint64_t tile[kChunkKTiles][ROWS_PER_CTA][8]; // 8,192 B (R=4) or 12,288 B (R=2)
        float red_sum[2][8];
        float red_max[2][8];
    };
    static_assert(sizeof(SharedStorage) <= 16384, "SharedStorage must stay <= 16 KiB for 4 CTAs/WGP");
    __shared__ SharedStorage sh;

    const int32_t row_base    = static_cast<int32_t>(blockIdx.x) * ROWS_PER_CTA;
    const int32_t m_blk       = row_base >> 7;
    const int32_t m_in_base   = row_base & 127;
    const int32_t num_k_tiles = K >> 6;
    const int32_t wave_id     = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane        = static_cast<int32_t>(threadIdx.x & 31);

    // Full-padding CTA fast path: coalesced 16B zero-fill without touching LDS or out_scale_f32.
    if (row_base >= S) {
        const int32_t pad_tid_k    = static_cast<int32_t>(threadIdx.x) / kVecsPerKTile;
        const int32_t pad_rem      = static_cast<int32_t>(threadIdx.x) & (kVecsPerKTile - 1);
        const int32_t pad_r_log    = pad_rem >> 2;
        const int32_t pad_c16      = pad_rem & 3;
        const int32_t pad_m_in_out = m_in_base + pad_r_log;
        const ulong2 z16{0ULL, 0ULL};
        for (int32_t k_blk = pad_tid_k; k_blk < num_k_tiles; k_blk += kTilesPerStep) {
            const int64_t tile_base = (static_cast<int64_t>(m_blk) * num_k_tiles + k_blk) << 13;
            *reinterpret_cast<ulong2*>(
                out_q_i8 + tile_base + (static_cast<int64_t>(pad_m_in_out) << 6) + (pad_c16 << 4)) = z16;
        }
        return;
    }

    uint64_t q_buf0[kBufIters];
    uint64_t q_buf1[kBufIters];
    uint64_t q_buf2[(ROWS_PER_CTA == 4) ? kBufIters : 1];
    uint64_t q_buf3[(ROWS_PER_CTA == 4) ? kBufIters : 1];

    const int32_t logical_k8 = lane & 7;
    const int32_t lane_k_off = wave_id * 4 + (lane >> 3);

    // Wave-uniform full-block classification to enable clean s_clause load bursts on hot paths.
    const int32_t wave_col0  = wave_id * 256;
    const int32_t lane_col0  = wave_col0 + lane * 8;
    const bool wave_all_full = (wave_col0 + (MAX_ITERS - 1) * 2048 + 256 <= K);
    const bool wave_m1_full  =
        (MAX_ITERS >= 2) &&
        !wave_all_full &&
        (wave_col0 + (MAX_ITERS - 2) * 2048 + 256 <= K) &&
        (wave_col0 + (MAX_ITERS - 1) * 2048 >= K);

    // Hoist row-invariant norm_w (and for ROWS_PER_CTA==4, uniform-segment scale; shift only for MAX_ITERS<=2
    // so MAX_ITERS==3 stays <= 110 VGPR for 12 waves/SIMD on gfx1201) as packed BF16x8 (uint4) out of the
    // r=0..ROWS_PER_CTA-1 loop; keeps 0 ULP bit-exactness with 0 VGPR spills across all MAX_ITERS instantiations.
    constexpr bool kHoistMod   = (MODE == 2) && (ROWS_PER_CTA == 4);
    constexpr bool kHoistShift = kHoistMod && (MAX_ITERS <= 2);
    int32_t mod_rows[ROWS_PER_CTA];
    bool hoist_mod = false;
    uint4 pw_cache[(MODE == 2) ? MAX_ITERS : 1];
    uint4 psc_cache[kHoistMod ? MAX_ITERS : 1];
    uint4 psh_cache[kHoistShift ? MAX_ITERS : 1];
    if constexpr (MODE == 2) {
        bool uniform_mod = true;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) {
            const int32_t row = row_base + r;
            int32_t mr = (row < S) ? find_segment_mod_row(segments_dev, n_segments, row + row_offset) : -1;
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
            mr = __builtin_amdgcn_readfirstlane(mr);
#endif
            mod_rows[r] = mr;
            if (r > 0 && row < S && mr != mod_rows[0]) {
                uniform_mod = false;
            }
        }
        if constexpr (kHoistMod) {
            hoist_mod = uniform_mod && (mod_rows[0] >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
        }
        const int64_t hoist_mod_base = hoist_mod ? (static_cast<int64_t>(mod_rows[0]) * K) : 0;

        if (wave_all_full) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                pw_cache[it] = *reinterpret_cast<const uint4*>(norm_w + lane_col0 + it * 2048);
            }
            if constexpr (kHoistMod) {
                if (hoist_mod) {
                    const __hip_bfloat16* sc_base = scale_table + hoist_mod_base;
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS; ++it) {
                        psc_cache[it] = *reinterpret_cast<const uint4*>(sc_base + lane_col0 + it * 2048);
                    }
                    if constexpr (kHoistShift) {
                        const __hip_bfloat16* sh_base = shift_table + hoist_mod_base;
                        #pragma unroll
                        for (int it = 0; it < MAX_ITERS; ++it) {
                            psh_cache[it] = *reinterpret_cast<const uint4*>(sh_base + lane_col0 + it * 2048);
                        }
                    }
                }
            }
        } else if (wave_m1_full) {
            if constexpr (MAX_ITERS >= 2) {
                #pragma unroll
                for (int it = 0; it < MAX_ITERS - 1; ++it) {
                    pw_cache[it] = *reinterpret_cast<const uint4*>(norm_w + lane_col0 + it * 2048);
                }
                if constexpr (kHoistMod) {
                    if (hoist_mod) {
                        const __hip_bfloat16* sc_base = scale_table + hoist_mod_base;
                        #pragma unroll
                        for (int it = 0; it < MAX_ITERS - 1; ++it) {
                            psc_cache[it] = *reinterpret_cast<const uint4*>(sc_base + lane_col0 + it * 2048);
                        }
                        if constexpr (kHoistShift) {
                            const __hip_bfloat16* sh_base = shift_table + hoist_mod_base;
                            #pragma unroll
                            for (int it = 0; it < MAX_ITERS - 1; ++it) {
                                psh_cache[it] = *reinterpret_cast<const uint4*>(sh_base + lane_col0 + it * 2048);
                            }
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                const int32_t col = lane_col0 + it * 2048;
                if (col < K) {
                    pw_cache[it] = *reinterpret_cast<const uint4*>(norm_w + col);
                    if constexpr (kHoistMod) {
                        if (hoist_mod) {
                            psc_cache[it] = *reinterpret_cast<const uint4*>(scale_table + hoist_mod_base + col);
                            if constexpr (kHoistShift) {
                                psh_cache[it] = *reinterpret_cast<const uint4*>(shift_table + hoist_mod_base + col);
                            }
                        }
                    }
                }
            }
        }
    }

    #pragma nounroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
        const int32_t row     = row_base + r;
        const int32_t m_in    = m_in_base + r;
#if defined(__gfx1100__)
        const int32_t swiz    = preswizzle_a ? (m_in & 6) : 0;
#else
        const int32_t swiz    = preswizzle_a ? ((m_in >> 1) & 7) : 0;
#endif
        const int32_t phys_k8 = logical_k8 ^ swiz;

        if (row >= S) {
            #pragma unroll
            for (int it = 0; it < kFirstChunk; ++it) {
                const int32_t col = lane_col0 + it * 2048;
                if (col < K) {
                    const int32_t k_local = it * 32 + lane_k_off;
                    const int32_t r_phys  = r ^ (k_local & 1);
                    sh.tile[k_local][r_phys][phys_k8] = 0ULL;
                }
            }
            if constexpr (MAX_ITERS > kChunkIters) {
                #pragma unroll
                for (int bi = 0; bi < kBufIters; ++bi) {
                    if (r == 0) q_buf0[bi] = 0ULL;
                    else if (r == 1) q_buf1[bi] = 0ULL;
                    else if constexpr (ROWS_PER_CTA == 4) {
                        if (r == 2) q_buf2[bi] = 0ULL;
                        else q_buf3[bi] = 0ULL;
                    }
                }
            }
            continue;
        }

        const int32_t mod_row = (MODE == 2) ? mod_rows[r] : -1;

        float regs[MAX_ITERS][8];
        float sum_sq = 0.0f;

        const int64_t rb = static_cast<int64_t>(row) * in_stride;
        if (wave_all_full) {
            if constexpr (MODE == 1) {
                BF16x8 pg[MAX_ITERS];
                BF16x8 pu[MAX_ITERS];
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    pg[it] = *reinterpret_cast<const BF16x8*>(x + rb + lane_col0 + it * 2048);
                    pu[it] = *reinterpret_cast<const BF16x8*>(x + rb + K + lane_col0 + it * 2048);
                }
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float g = __bfloat162float(pg[it].v[i]);
                        float u = __bfloat162float(pu[it].v[i]);
                        regs[it][i] = fast_silu_exact(g) * u;
                    }
                }
            } else {
                BF16x8 px[MAX_ITERS];
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    px[it] = *reinterpret_cast<const BF16x8*>(x + rb + lane_col0 + it * 2048);
                }
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = __bfloat162float(px[it].v[i]);
                        if constexpr (MODE == 0 && APPLY_SILU) {
                            v = fast_silu_exact(v);
                        } else if constexpr (MODE == 2) {
                            sum_sq = fmaf(v, v, sum_sq);
                        }
                        regs[it][i] = v;
                    }
                }
            }
        } else if (wave_m1_full) {
            if constexpr (MAX_ITERS >= 2) {
                if constexpr (MODE == 1) {
                    BF16x8 pg[MAX_ITERS - 1];
                    BF16x8 pu[MAX_ITERS - 1];
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS - 1; ++it) {
                        pg[it] = *reinterpret_cast<const BF16x8*>(x + rb + lane_col0 + it * 2048);
                        pu[it] = *reinterpret_cast<const BF16x8*>(x + rb + K + lane_col0 + it * 2048);
                    }
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS - 1; ++it) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float g = __bfloat162float(pg[it].v[i]);
                            float u = __bfloat162float(pu[it].v[i]);
                            regs[it][i] = fast_silu_exact(g) * u;
                        }
                    }
                } else {
                    BF16x8 px[MAX_ITERS - 1];
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS - 1; ++it) {
                        px[it] = *reinterpret_cast<const BF16x8*>(x + rb + lane_col0 + it * 2048);
                    }
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS - 1; ++it) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float v = __bfloat162float(px[it].v[i]);
                            if constexpr (MODE == 0 && APPLY_SILU) {
                                v = fast_silu_exact(v);
                            } else if constexpr (MODE == 2) {
                                sum_sq = fmaf(v, v, sum_sq);
                            }
                            regs[it][i] = v;
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) regs[MAX_ITERS - 1][i] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                const int32_t col = lane_col0 + it * 2048;
                if (col < K) {
                    if constexpr (MODE == 1) {
                        BF16x8 pg = *reinterpret_cast<const BF16x8*>(x + rb + col);
                        BF16x8 pu = *reinterpret_cast<const BF16x8*>(x + rb + K + col);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float g = __bfloat162float(pg.v[i]);
                            float u = __bfloat162float(pu.v[i]);
                            regs[it][i] = fast_silu_exact(g) * u;
                        }
                    } else {
                        BF16x8 px = *reinterpret_cast<const BF16x8*>(x + rb + col);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float v = __bfloat162float(px.v[i]);
                            if constexpr (MODE == 0 && APPLY_SILU) {
                                v = fast_silu_exact(v);
                            } else if constexpr (MODE == 2) {
                                sum_sq = fmaf(v, v, sum_sq);
                            }
                            regs[it][i] = v;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) regs[it][i] = 0.0f;
                }
            }
        }

        if constexpr (MODE == 2) {
            const float total_sq = block256_sum(sum_sq, sh.red_sum[r & 1], wave_id, lane);
            const float rstd = readfirstlane_f32(rsqrtf(fmaf(total_sq, inv_K, eps)));
            const bool has_mod = (mod_row >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
            const int64_t mod_base = has_mod ? (static_cast<int64_t>(mod_row) * K) : 0;

            if constexpr (kHoistMod) {
                if (hoist_mod) {
                    if (wave_all_full) {
                        const __hip_bfloat16* sh_base = shift_table + mod_base;
                        #pragma unroll
                        for (int it = 0; it < MAX_ITERS; ++it) {
                            const uint4 psh = [&]() __attribute__((always_inline)) {
                                if constexpr (kHoistShift) {
                                    return psh_cache[it];
                                } else {
                                    return *reinterpret_cast<const uint4*>(sh_base + lane_col0 + it * 2048);
                                }
                            }();
                            apply_rmsnorm_mod_u4(regs[it], rstd, pw_cache[it], psc_cache[it], psh, r);
                        }
                    } else if (wave_m1_full) {
                        if constexpr (MAX_ITERS >= 2) {
                            const __hip_bfloat16* sh_base = shift_table + mod_base;
                            #pragma unroll
                            for (int it = 0; it < MAX_ITERS - 1; ++it) {
                                const uint4 psh = [&]() __attribute__((always_inline)) {
                                    if constexpr (kHoistShift) {
                                        return psh_cache[it];
                                    } else {
                                        return *reinterpret_cast<const uint4*>(sh_base + lane_col0 + it * 2048);
                                    }
                                }();
                                apply_rmsnorm_mod_u4(regs[it], rstd, pw_cache[it], psc_cache[it], psh, r);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int it = 0; it < MAX_ITERS; ++it) {
                            const int32_t col = lane_col0 + it * 2048;
                            if (col < K) {
                                const uint4 psh = [&]() __attribute__((always_inline)) {
                                    if constexpr (kHoistShift) {
                                        return psh_cache[it];
                                    } else {
                                        return *reinterpret_cast<const uint4*>(shift_table + mod_base + col);
                                    }
                                }();
                                apply_rmsnorm_mod_u4(regs[it], rstd, pw_cache[it], psc_cache[it], psh, r);
                            }
                        }
                    }
                } else if (has_mod) {
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS; ++it) {
                        const int32_t col = lane_col0 + it * 2048;
                        if (col < K) {
                            const uint4 psc = *reinterpret_cast<const uint4*>(scale_table + mod_base + col);
                            const uint4 psh = *reinterpret_cast<const uint4*>(shift_table + mod_base + col);
                            apply_rmsnorm_mod_u4(regs[it], rstd, pw_cache[it], psc, psh, r);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS; ++it) {
                        const int32_t col = lane_col0 + it * 2048;
                        if (col < K) {
                            apply_rmsnorm_nomod_u4(regs[it], rstd, pw_cache[it], r);
                        }
                    }
                }
            } else if (has_mod) {
                if (wave_all_full) {
                    const __hip_bfloat16* sc_base = scale_table + mod_base;
                    const __hip_bfloat16* sh_base = shift_table + mod_base;
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS; ++it) {
                        const uint4 psc = *reinterpret_cast<const uint4*>(sc_base + lane_col0 + it * 2048);
                        const uint4 psh = *reinterpret_cast<const uint4*>(sh_base + lane_col0 + it * 2048);
                        apply_rmsnorm_mod_u4(regs[it], rstd, pw_cache[it], psc, psh, r);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS; ++it) {
                        const int32_t col = lane_col0 + it * 2048;
                        if (col < K) {
                            const uint4 psc = *reinterpret_cast<const uint4*>(scale_table + mod_base + col);
                            const uint4 psh = *reinterpret_cast<const uint4*>(shift_table + mod_base + col);
                            apply_rmsnorm_mod_u4(regs[it], rstd, pw_cache[it], psc, psh, r);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    const int32_t col = lane_col0 + it * 2048;
                    if (col < K) {
                        apply_rmsnorm_nomod_u4(regs[it], rstd, pw_cache[it], r);
                    }
                }
            }
        }

        float local_max = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int32_t wave_col = it * 2048 + wave_id * 256;
            if (wave_col < K) {
                wave32_convrot_256(regs[it], group_size);
                const int32_t col = wave_col + lane * 8;
                if (col < K) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        local_max = fmaxf(local_max, fabsf(regs[it][i]));
                    }
                }
            }
        }

        const float row_max   = block256_max(local_max, sh.red_max[r & 1], wave_id, lane);
        const float row_scale = readfirstlane_f32(fmaxf(row_max * kInv127, 1e-30f));
        const float inv_scale = readfirstlane_f32(fast_rcp_f32(row_scale));
        if (threadIdx.x == 0) {
            out_scale_f32[row] = row_scale;
        }

        #pragma unroll
        for (int it = 0; it < kFirstChunk; ++it) {
            const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
            if (col < K) {
                const uint64_t qp = quant_i8x8_u64(regs[it], inv_scale);
                const int32_t k_local = it * 32 + lane_k_off;
                const int32_t r_phys  = r ^ (k_local & 1);
                sh.tile[k_local][r_phys][phys_k8] = qp;
            }
        }
        if constexpr (MAX_ITERS > kChunkIters) {
            #pragma unroll
            for (int bi = 0; bi < kBufIters; ++bi) {
                const int32_t it  = kChunkIters + bi;
                const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
                const uint64_t qp = (col < K) ? quant_i8x8_u64(regs[it], inv_scale) : 0ULL;
                if (r == 0) q_buf0[bi] = qp;
                else if (r == 1) q_buf1[bi] = qp;
                else if constexpr (ROWS_PER_CTA == 4) {
                    if (r == 2) q_buf2[bi] = qp;
                    else q_buf3[bi] = qp;
                }
            }
        }
    }

    // Derive flush indices after the r-loop so they do not occupy VGPRs across the hot quantization loop.
    int32_t flush_tid = static_cast<int32_t>(threadIdx.x);
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    asm volatile("" : "+v"(flush_tid));
#endif
    const int32_t tid_k    = flush_tid / kVecsPerKTile;
    const int32_t rem      = flush_tid & (kVecsPerKTile - 1);
    const int32_t r_log    = rem >> 2;
    const int32_t c16      = rem & 3;
    const int32_t m_in_out = m_in_base + r_log;

    // Flush Pass 0 (already staged directly in sh.tile) via 100% coalesced 16B global_store_b128.
    lds_barrier_gfx12();
    #pragma unroll
    for (int step = 0; step < kFlushSteps; ++step) {
        const int32_t k_local = step * kTilesPerStep + tid_k;
        if (k_local < num_k_tiles) {
            const int32_t r_phys = r_log ^ (k_local & 1);
            const ulong2 v16 = *reinterpret_cast<const ulong2*>(
                &sh.tile[k_local][r_phys][c16 * 2]);
            const int64_t tile_base = (static_cast<int64_t>(m_blk) * num_k_tiles + k_local) << 13;
            *reinterpret_cast<ulong2*>(
                out_q_i8 + tile_base + (static_cast<int64_t>(m_in_out) << 6) + (c16 << 4)) = v16;
        }
    }

    // Flush remaining passes from q_buf through sh.tile (<= 16 KiB LDS, 0 bank conflicts).
    if constexpr (kNumPasses > 1) {
        #pragma unroll
        for (int pass = 1; pass < kNumPasses; ++pass) {
            const int32_t it_base    = pass * kChunkIters;
            const int32_t k_blk_base = it_base * 32;
            if (k_blk_base < num_k_tiles) {
                lds_barrier_gfx12();
                #pragma unroll
                for (int d = 0; d < kChunkIters; ++d) {
                    const int32_t it = it_base + d;
                    if (it < MAX_ITERS) {
                        const int32_t bi  = (it < MAX_ITERS) ? (it - kChunkIters) : 0;
                        const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
                        if (col < K) {
                            const int32_t k_local = d * 32 + lane_k_off;
#if defined(__gfx1100__)
                            const int32_t sw0 = preswizzle_a ? ((m_in_base + 0) & 6) : 0;
                            const int32_t sw1 = preswizzle_a ? ((m_in_base + 1) & 6) : 0;
                            sh.tile[k_local][0 ^ (k_local & 1)][logical_k8 ^ sw0] = q_buf0[bi];
                            sh.tile[k_local][1 ^ (k_local & 1)][logical_k8 ^ sw1] = q_buf1[bi];
                            if constexpr (ROWS_PER_CTA == 4) {
                                const int32_t sw2 = preswizzle_a ? ((m_in_base + 2) & 6) : 0;
                                const int32_t sw3 = preswizzle_a ? ((m_in_base + 3) & 6) : 0;
                                sh.tile[k_local][2 ^ (k_local & 1)][logical_k8 ^ sw2] = q_buf2[bi];
                                sh.tile[k_local][3 ^ (k_local & 1)][logical_k8 ^ sw3] = q_buf3[bi];
                            }
#else
                            const int32_t sw0 = preswizzle_a ? (((m_in_base + 0) >> 1) & 7) : 0;
                            const int32_t sw1 = preswizzle_a ? (((m_in_base + 1) >> 1) & 7) : 0;
                            sh.tile[k_local][0 ^ (k_local & 1)][logical_k8 ^ sw0] = q_buf0[bi];
                            sh.tile[k_local][1 ^ (k_local & 1)][logical_k8 ^ sw1] = q_buf1[bi];
                            if constexpr (ROWS_PER_CTA == 4) {
                                const int32_t sw2 = preswizzle_a ? (((m_in_base + 2) >> 1) & 7) : 0;
                                const int32_t sw3 = preswizzle_a ? (((m_in_base + 3) >> 1) & 7) : 0;
                                sh.tile[k_local][2 ^ (k_local & 1)][logical_k8 ^ sw2] = q_buf2[bi];
                                sh.tile[k_local][3 ^ (k_local & 1)][logical_k8 ^ sw3] = q_buf3[bi];
                            }
#endif
                        }
                    }
                }
                lds_barrier_gfx12();
                #pragma unroll
                for (int step = 0; step < kFlushSteps; ++step) {
                    const int32_t k_local = step * kTilesPerStep + tid_k;
                    const int32_t k_blk   = k_blk_base + k_local;
                    if (k_blk < num_k_tiles) {
                        const int32_t r_phys = r_log ^ (k_local & 1);
                        const ulong2 v16 = *reinterpret_cast<const ulong2*>(
                            &sh.tile[k_local][r_phys][c16 * 2]);
                        const int64_t tile_base = (static_cast<int64_t>(m_blk) * num_k_tiles + k_blk) << 13;
                        *reinterpret_cast<ulong2*>(
                            out_q_i8 + tile_base + (static_cast<int64_t>(m_in_out) << 6) + (c16 << 4)) = v16;
                    }
                }
            }
        }
    }
}

// Single-row register-resident kernel for non-tiled or unaligned-K (K % 8 == 0, K <= 16384).
template <int MODE, bool APPLY_SILU, int MAX_ITERS>
__global__ __launch_bounds__(256)
void fused_convrot_quant_reg_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int64_t in_stride,
    int32_t group_size,
    float inv_K,
    float eps,
    int32_t row_offset)
{
    __shared__ float s_red_sum[8];
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

    if (row >= S) {
        return;
    }

    int32_t mod_row = -1;
    if constexpr (MODE == 2) {
        mod_row = find_segment_mod_row(segments_dev, n_segments, row + row_offset);
    }

    float regs[MAX_ITERS][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
        if (col < K) {
            if constexpr (MODE == 1) {
                const int64_t rb = static_cast<int64_t>(row) * in_stride;
                BF16x8 pg = *reinterpret_cast<const BF16x8*>(x + rb + col);
                BF16x8 pu = *reinterpret_cast<const BF16x8*>(x + rb + K + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float g = __bfloat162float(pg.v[i]);
                    float u = __bfloat162float(pu.v[i]);
                    regs[it][i] = fast_silu_exact(g) * u;
                }
            } else {
                const int64_t off = static_cast<int64_t>(row) * in_stride + col;
                BF16x8 px = *reinterpret_cast<const BF16x8*>(x + off);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = __bfloat162float(px.v[i]);
                    if constexpr (MODE == 0 && APPLY_SILU) {
                        v = fast_silu_exact(v);
                    } else if constexpr (MODE == 2) {
                        sum_sq = fmaf(v, v, sum_sq);
                    }
                    regs[it][i] = v;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) regs[it][i] = 0.0f;
        }
    }

    if constexpr (MODE == 2) {
        const float total_sq = block256_sum(sum_sq, s_red_sum, wave_id, lane);
        const float rstd = readfirstlane_f32(rsqrtf(fmaf(total_sq, inv_K, eps)));
        const bool has_mod = (mod_row >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
        const int64_t mod_base = has_mod ? (static_cast<int64_t>(mod_row) * K) : 0;

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
            if (col < K) {
                BF16x8 pw = *reinterpret_cast<const BF16x8*>(norm_w + col);
                if (has_mod) {
                    BF16x8 psc = *reinterpret_cast<const BF16x8*>(scale_table + mod_base + col);
                    BF16x8 psh = *reinterpret_cast<const BF16x8*>(shift_table + mod_base + col);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float nw = __bfloat162float(pw.v[i]);
                        float sc = __bfloat162float(psc.v[i]);
                        float sh = __bfloat162float(psh.v[i]);
                        float h = (regs[it][i] * rstd) * nw;
                        regs[it][i] = fmaf(h, 1.0f + sc, sh);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float nw = __bfloat162float(pw.v[i]);
                        regs[it][i] = (regs[it][i] * rstd) * nw;
                    }
                }
            }
        }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t wave_col = it * 2048 + wave_id * 256;
        if (wave_col < K) {
            wave32_convrot_256(regs[it], group_size);
            const int32_t col = wave_col + lane * 8;
            if (col < K) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    local_max = fmaxf(local_max, fabsf(regs[it][i]));
                }
            }
        }
    }

    const float row_max   = block256_max(local_max, s_red_max, wave_id, lane);
    const float row_scale = readfirstlane_f32(fmaxf(row_max * kInv127, 1e-30f));
    const float inv_scale = readfirstlane_f32(fast_rcp_f32(row_scale));
    if (threadIdx.x == 0) {
        out_scale_f32[row] = row_scale;
    }

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
        if (col < K) {
            const uint64_t packed = quant_i8x8_u64(regs[it], inv_scale);
            *reinterpret_cast<uint64_t*>(out_q_i8 + static_cast<int64_t>(row) * K + col) = packed;
        }
    }
}

// Fallback 2-pass kernel for arbitrarily large K (> 16384).
template <int MODE, bool APPLY_SILU>
__global__ __launch_bounds__(256)
void fused_convrot_quant_2pass_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int64_t in_stride,
    int32_t group_size,
    float inv_K,
    float eps,
    bool tiled_a,
    bool preswizzle_a,
    int32_t row_offset)
{
    __shared__ float s_red_sum[8];
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

    if (row >= S) {
        for (int32_t col = static_cast<int32_t>(threadIdx.x) * 8; col < K; col += 2048) {
            if (col + 8 <= K) {
                store_q_u64(out_q_i8, row, col, K, tiled_a, preswizzle_a, 0ULL);
            }
        }
        return;
    }

    float rstd = 1.0f;
    int64_t mod_base = 0;
    bool has_mod = false;
    if constexpr (MODE == 2) {
        int32_t mr = find_segment_mod_row(segments_dev, n_segments, row + row_offset);
        has_mod = (mr >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
        mod_base = has_mod ? (static_cast<int64_t>(mr) * K) : 0;
        float sum_sq = 0.0f;
        for (int32_t col = static_cast<int32_t>(threadIdx.x) * 8; col < K; col += 2048) {
            BF16x8 px = *reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * in_stride + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(px.v[i]);
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        const float total_sq = block256_sum(sum_sq, s_red_sum, wave_id, lane);
        rstd = readfirstlane_f32(rsqrtf(fmaf(total_sq, inv_K, eps)));
    }

    auto load_and_rot = [&](int32_t wave_col, float (&vals)[8]) {
        const bool active = (wave_col < K);
        const int32_t col = wave_col + lane * 8;
        if (active && col < K) {
            if constexpr (MODE == 1) {
                const int64_t rb = static_cast<int64_t>(row) * in_stride;
                BF16x8 pg = *reinterpret_cast<const BF16x8*>(x + rb + col);
                BF16x8 pu = *reinterpret_cast<const BF16x8*>(x + rb + K + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = fast_silu_exact(__bfloat162float(pg.v[i])) * __bfloat162float(pu.v[i]);
                }
            } else {
                BF16x8 px = *reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * in_stride + col);
                if constexpr (MODE == 0) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = __bfloat162float(px.v[i]);
                        if constexpr (APPLY_SILU) {
                            v = fast_silu_exact(v);
                        }
                        vals[i] = v;
                    }
                } else {
                    BF16x8 pw = *reinterpret_cast<const BF16x8*>(norm_w + col);
                    if (has_mod) {
                        BF16x8 psc = *reinterpret_cast<const BF16x8*>(scale_table + mod_base + col);
                        BF16x8 psh = *reinterpret_cast<const BF16x8*>(shift_table + mod_base + col);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float h = (__bfloat162float(px.v[i]) * rstd) * __bfloat162float(pw.v[i]);
                            vals[i] = fmaf(h, 1.0f + __bfloat162float(psc.v[i]), __bfloat162float(psh.v[i]));
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] = (__bfloat162float(px.v[i]) * rstd) * __bfloat162float(pw.v[i]);
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
        }
        if (active) {
            wave32_convrot_256(vals, group_size);
        }
    };

    float local_max = 0.0f;
    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_and_rot(wave_col, vals);
        if (wave_col + lane * 8 < K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(vals[i]));
        }
    }

    const float row_max   = block256_max(local_max, s_red_max, wave_id, lane);
    const float row_scale = readfirstlane_f32(fmaxf(row_max * kInv127, 1e-30f));
    const float inv_scale = readfirstlane_f32(fast_rcp_f32(row_scale));
    if (threadIdx.x == 0) out_scale_f32[row] = row_scale;

    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_and_rot(wave_col, vals);
        const int32_t col = wave_col + lane * 8;
        if (col < K) {
            const uint64_t packed = quant_i8x8_u64(vals, inv_scale);
            store_q_u64(out_q_i8, row, col, K, tiled_a, preswizzle_a, packed);
        }
    }
}

template <int MODE, bool APPLY_SILU>
void dispatch_convrot(
    const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M,
    int32_t K,
    int64_t in_stride,
    int32_t group_size,
    float eps,
    bool tiled_a,
    bool preswizzle_a,
    hipStream_t stream,
    int32_t row_offset = 0)
{
    if (M <= 0 || K <= 0) return;
    const bool valid_group =
        (group_size == 0) ||
        ((group_size == 64 || group_size == 256) && (K % group_size == 0));
    if ((K & 7) != 0 || !valid_group) {
        std::fprintf(stderr,
                     "[r9700::kernels::convrot_quant] Invalid arguments: M=%d K=%d group_size=%d "
                     "(requires K %% 8 == 0 and group_size in {0, 64, 256} dividing K)\n",
                     M, K, group_size);
        return;
    }
    const bool use_tiled_a = tiled_a && ((K & (kTileK - 1)) == 0);
    const int32_t grid_rows = use_tiled_a ? ((M + kTileM - 1) & ~(kTileM - 1)) : M;
    const float inv_K = static_cast<float>(1.0 / static_cast<double>(K));
    const dim3 block(256);

    if (use_tiled_a && K <= 16384) {
        if (K <= 4096) {
            const dim3 grid(static_cast<uint32_t>(grid_rows / 4));
            hipLaunchKernelGGL((fused_convrot_quant_tiled_multirow_kernel<MODE, APPLY_SILU, 2, 4>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset, preswizzle_a);
        } else if (K <= 6144) {
            const dim3 grid(static_cast<uint32_t>(grid_rows / 4));
            hipLaunchKernelGGL((fused_convrot_quant_tiled_multirow_kernel<MODE, APPLY_SILU, 3, 4>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset, preswizzle_a);
        } else if (K <= 8192) {
            const dim3 grid(static_cast<uint32_t>(grid_rows / 4));
            hipLaunchKernelGGL((fused_convrot_quant_tiled_multirow_kernel<MODE, APPLY_SILU, 4, 4>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset, preswizzle_a);
        } else if (K <= 14336) {
            const dim3 grid(static_cast<uint32_t>(grid_rows / 2));
            hipLaunchKernelGGL((fused_convrot_quant_tiled_multirow_kernel<MODE, APPLY_SILU, 7, 2>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset, preswizzle_a);
        } else {
            const dim3 grid(static_cast<uint32_t>(grid_rows / 2));
            hipLaunchKernelGGL((fused_convrot_quant_tiled_multirow_kernel<MODE, APPLY_SILU, 8, 2>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset, preswizzle_a);
        }
        return;
    }

    const dim3 grid(static_cast<uint32_t>(grid_rows));
    if (!use_tiled_a && K <= 16384) {
        if (K <= 4096) {
            hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, APPLY_SILU, 2>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset);
        } else if (K <= 6144) {
            hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, APPLY_SILU, 3>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset);
        } else if (K <= 8192) {
            hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, APPLY_SILU, 4>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset);
        } else if (K <= 14336) {
            hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, APPLY_SILU, 7>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset);
        } else {
            hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, APPLY_SILU, 8>), grid, block, 0, stream,
                x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, row_offset);
        }
    } else {
        hipLaunchKernelGGL((fused_convrot_quant_2pass_kernel<MODE, APPLY_SILU>), grid, block, 0, stream,
            x, norm_w, shift_table, scale_table, segments_dev, n_segments,
            out_q_i8, out_scale_f32, M, K, in_stride, group_size, inv_K, eps, tiled_a, preswizzle_a, row_offset);
    }
}

} // namespace

void launch_fused_rmsnorm_mod_convrot_quant_i8(
    const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size,
    float eps, bool tiled_a, hipStream_t stream,
    int32_t row_offset,
    bool preswizzle_a)
{
    dispatch_convrot<2, false>(x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                               out_q_i8, out_scale_f32, S, K, static_cast<int64_t>(K),
                               group_size, eps, tiled_a, preswizzle_a, stream, row_offset);
}

void launch_fused_swiglu_convrot_quant_i8(
    const __hip_bfloat16* fc1_bf16,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K_out, int32_t group_size,
    bool tiled_a, hipStream_t stream,
    int64_t in_row_stride_elems,
    bool preswizzle_a)
{
    const int64_t in_stride = (in_row_stride_elems > 0) ? in_row_stride_elems : (2LL * static_cast<int64_t>(K_out));
    dispatch_convrot<1, false>(fc1_bf16, nullptr, nullptr, nullptr, nullptr, 0,
                               out_q_i8, out_scale_f32, S, K_out, in_stride,
                               group_size, 0.0f, tiled_a, preswizzle_a, stream);
}

void launch_convrot_quant_i8(
    const __hip_bfloat16* x,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M, int32_t K, int32_t group_size,
    bool apply_silu, bool tiled_a, hipStream_t stream,
    int64_t in_row_stride_elems,
    bool preswizzle_a)
{
    const int64_t in_stride = (in_row_stride_elems > 0) ? in_row_stride_elems : static_cast<int64_t>(K);
    if (apply_silu) {
        dispatch_convrot<0, true>(x, nullptr, nullptr, nullptr, nullptr, 0,
                                  out_q_i8, out_scale_f32, M, K, in_stride,
                                  group_size, 0.0f, tiled_a, preswizzle_a, stream);
    } else {
        dispatch_convrot<0, false>(x, nullptr, nullptr, nullptr, nullptr, 0,
                                   out_q_i8, out_scale_f32, M, K, in_stride,
                                   group_size, 0.0f, tiled_a, preswizzle_a, stream);
    }
}

} // namespace r9700::kernels

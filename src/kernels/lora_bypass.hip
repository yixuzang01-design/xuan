#include "r9700/lora_bypass.hpp"
#include "r9700/arch_traits.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>

namespace r9700::kernels {

namespace {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));
using i32x2  = int    __attribute__((ext_vector_type(2)));
using i32x8  = int    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier();
#else
    __syncthreads();
#endif
}

#if defined(__gfx1201__) || defined(__gfx1200__)
__device__ __forceinline__ uint32_t pack_2xf32_to_bf16_u32(float a, float b) {
    const uint32_t ua = __float_as_uint(a);
    const uint32_t ub = __float_as_uint(b);
    const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
    const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
#if defined(__gfx1201__) || defined(__gfx1200__)
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
#else
    return (ra >> 16) | (rb & 0xFFFF0000u);
#endif
}
#endif

#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)

__device__ __forceinline__ ulong2 load_i8_row16_safe(
    const int8_t* __restrict__ base,
    int32_t row,
    int32_t col,
    int32_t max_rows,
    int32_t K)
{
    if (row >= max_rows || col >= K) {
        return ulong2{0ULL, 0ULL};
    }
    const int8_t* ptr = base + static_cast<int64_t>(row) * K + col;
    if (col + 16 <= K && ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL)) {
        return *reinterpret_cast<const ulong2*>(ptr);
    }
    const int32_t rem = K - col;
    const int32_t cnt = rem < 16 ? rem : 16;
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        if (i < cnt) {
            lo |= static_cast<uint64_t>(static_cast<uint8_t>(ptr[i])) << (i * 8);
        }
        if (i + 8 < cnt) {
            hi |= static_cast<uint64_t>(static_cast<uint8_t>(ptr[i + 8])) << (i * 8);
        }
    }
    return ulong2{lo, hi};
}

template <int32_t ROWS>
__device__ __forceinline__ void smem_store_i8_tile16(
    uint64_t (&smem)[ROWS][8],
    int32_t row,
    int32_t c16,
    ulong2 val)
{
    const int32_t phys_c16 = c16 ^ ((row >> 2) & 3);
    const int32_t swap_lo  = (row >> 1) & 1;
    const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
    *reinterpret_cast<ulong2*>(&smem[row][phys_c16 * 2]) = sv;
}
#endif

// Hadamard-rotated INT8 Stage 1 zero-reread WMMA kernel:
// Directly consumes act_q_i8 [M_pad, K] + act_scale_f32 [M] from the preceding convrot_quant_i8
// kernel and computes lora_tmp_bf16[M, R_pad] = (act_q_i8 @ a_rot_i8^T) * act_scale * a_scale.
// Macro-tile: BM=128, BR=32, BK=64. 8 Wave32s (8 M-waves x 1 R-wave -> 16x32 / wave, 1x2 WMMAs).
// Direct coalesced b128 (uint4) store to lora_tmp_bf16[gm, r_base + wr*16 + half*8 .. +7] with zero epilogue LDS.
template <bool A_TILED, bool A_PRESWIZ, bool K_ALIGNED64>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#endif
void lora_stage1_rot_i8_wmma_kernel(
    const int8_t* __restrict__ act_q_i8,
    const float* __restrict__ act_scale_f32,
    const int8_t* __restrict__ a_rot_i8,
    const float* __restrict__ a_scale_f32,
    __hip_bfloat16* __restrict__ lora_tmp_bf16,
    int32_t M,
    int32_t K,
    int32_t R_pad,
    int32_t num_k_tiles)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    struct alignas(16) SharedRotStage1 {
        uint64_t sAct[128][8]; // 8,192 B
        uint64_t sArot[32][8]; // 2,048 B
    };
    static_assert(sizeof(SharedRotStage1) == 10240, "SharedRotStage1 must be 10240 B");
    __shared__ SharedRotStage1 sh;

    const int32_t r_base = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t pid_m  = static_cast<int32_t>(blockIdx.y);
    const int32_t m_base = pid_m * 128;
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const uint32_t v_off = static_cast<uint32_t>(tid) << 4;

    const int32_t lin0 = tid;
    const int32_t lin1 = tid + 256;
    const int32_t r0   = lin0 >> 2; // 0..63
    const int32_t r1   = lin1 >> 2; // 64..127
    const int32_t c0   = lin0 & 3;  // 0..3
    const int32_t c1   = lin1 & 3;  // 0..3

    const int32_t ar   = tid >> 2;  // 0..31 when tid < 128
    const int32_t ac   = tid & 3;
    const int32_t gr_load = r_base + ar;

    const int8_t* act_tile_kt = act_q_i8 + static_cast<int64_t>(pid_m) * num_k_tiles * 8192;

    auto fetch_act = [&](int32_t kt, const int8_t* p_tile, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED && K_ALIGNED64) {
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else if constexpr (K_ALIGNED64) {
            const int32_t gm0 = m_base + r0;
            const int32_t gm1 = m_base + r1;
            const int32_t gk0 = kt * 64 + c0 * 16;
            const int32_t gk1 = kt * 64 + c1 * 16;
            v0 = (gm0 < M) ? *reinterpret_cast<const ulong2*>(act_q_i8 + static_cast<int64_t>(gm0) * K + gk0)
                           : ulong2{0ULL, 0ULL};
            v1 = (gm1 < M) ? *reinterpret_cast<const ulong2*>(act_q_i8 + static_cast<int64_t>(gm1) * K + gk1)
                           : ulong2{0ULL, 0ULL};
        } else {
            v0 = load_i8_row16_safe(act_q_i8, m_base + r0, kt * 64 + c0 * 16, M, K);
            v1 = load_i8_row16_safe(act_q_i8, m_base + r1, kt * 64 + c1 * 16, M, K);
        }
    };

    auto fetch_arot = [&](int32_t kt) __attribute__((always_inline)) -> ulong2 {
        if (tid >= 128) return ulong2{0ULL, 0ULL};
        if constexpr (K_ALIGNED64) {
            if (gr_load < R_pad) {
                return *reinterpret_cast<const ulong2*>(a_rot_i8 + static_cast<int64_t>(gr_load) * K + kt * 64 + ac * 16);
            }
            return ulong2{0ULL, 0ULL};
        } else {
            return load_i8_row16_safe(a_rot_i8, gr_load, kt * 64 + ac * 16, R_pad, K);
        }
    };

    auto store_tiles = [&](ulong2 v0, ulong2 v1, ulong2 va) __attribute__((always_inline)) {
        if constexpr (A_TILED && A_PRESWIZ && K_ALIGNED64) {
            uint8_t* smem = reinterpret_cast<uint8_t*>(sh.sAct);
            *reinterpret_cast<ulong2*>(smem + v_off + 4096u) = v1;
            *reinterpret_cast<ulong2*>(smem + v_off)         = v0;
        } else {
            smem_store_i8_tile16<128>(sh.sAct, r1, c1, v1);
            smem_store_i8_tile16<128>(sh.sAct, r0, c0, v0);
        }
        if (tid < 128) {
            smem_store_i8_tile16<32>(sh.sArot, ar, ac, va);
        }
    };

    const int32_t wave_id = tid >> 5;         // 0..7 -> M-wave
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;        // 0 or 1
    const int32_t idx16   = lane & 15;        // 0..15
    const int32_t rAct0   = wave_id * 16 + idx16;
    const uint32_t sAct_base  = static_cast<uint32_t>(rAct0 * 64 + ((half ^ ((rAct0 >> 1) & 7)) << 3));
    const uint32_t sArot_base = static_cast<uint32_t>(idx16 * 64 + ((half ^ ((idx16 >> 1) & 7)) << 3));

    const bool has_wr1 = (r_base + 16 < R_pad);
    i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    // Prologue: load kt = 0
    {
        ulong2 v0, v1;
        fetch_act(0, act_tile_kt, v0, v1);
        const ulong2 va = fetch_arot(0);
        store_tiles(v0, v1, va);
    }
    lds_barrier_gfx12();

    const uint8_t* smemAct  = reinterpret_cast<const uint8_t*>(sh.sAct);
    const uint8_t* smemArot = reinterpret_cast<const uint8_t*>(sh.sArot);

    for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const bool has_next = (kt + 1 < num_k_tiles);
        const int32_t next_kt = has_next ? (kt + 1) : kt;
        if constexpr (A_TILED && K_ALIGNED64) {
            act_tile_kt += has_next ? 8192 : 0;
        }
        ulong2 nv0, nv1;
        fetch_act(next_kt, act_tile_kt, nv0, nv1);
        const ulong2 nva = fetch_arot(next_kt);
        __builtin_amdgcn_sched_barrier(0);

        // 4 WMMA K-steps of 16 bytes (BK=64)
        // Arg0 = a_rot (R -> half*8 + 0..7), Arg1 = act (M -> idx16)
        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t offAct  = sAct_base  ^ (kk << 4);
            const uint32_t offArot = sArot_base ^ (kk << 4);
            const i32x2 act_f = *reinterpret_cast<const i32x2*>(smemAct  + offAct);
            const i32x2 a_f0  = *reinterpret_cast<const i32x2*>(smemArot + offArot);
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_f0, true, act_f, acc0, false);
            if (has_wr1) {
                const i32x2 a_f1 = *reinterpret_cast<const i32x2*>(smemArot + offArot + 1024u);
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_f1, true, act_f, acc1, false);
            }
        }
        lds_barrier_gfx12();
        if (has_next) {
            store_tiles(nv0, nv1, nva);
            lds_barrier_gfx12();
        }
    }

    const int32_t gm = m_base + wave_id * 16 + idx16;
    if (gm < M) {
        const float act_s = act_scale_f32[gm];
        __hip_bfloat16* dst = lora_tmp_bf16 + static_cast<int64_t>(gm) * R_pad;

        auto store_vec8 = [&](int32_t gr0, const i32x8& acc) __attribute__((always_inline)) {
            const float4 sc_lo = *reinterpret_cast<const float4*>(a_scale_f32 + gr0);
            const float4 sc_hi = *reinterpret_cast<const float4*>(a_scale_f32 + gr0 + 4);
            const uint4 pk = make_uint4(
                pack_2xf32_to_bf16_u32(static_cast<float>(acc[0]) * (act_s * sc_lo.x),
                                       static_cast<float>(acc[1]) * (act_s * sc_lo.y)),
                pack_2xf32_to_bf16_u32(static_cast<float>(acc[2]) * (act_s * sc_lo.z),
                                       static_cast<float>(acc[3]) * (act_s * sc_lo.w)),
                pack_2xf32_to_bf16_u32(static_cast<float>(acc[4]) * (act_s * sc_hi.x),
                                       static_cast<float>(acc[5]) * (act_s * sc_hi.y)),
                pack_2xf32_to_bf16_u32(static_cast<float>(acc[6]) * (act_s * sc_hi.z),
                                       static_cast<float>(acc[7]) * (act_s * sc_hi.w)));
            *reinterpret_cast<uint4*>(dst + gr0) = pk;
        };

        const int32_t gr0 = r_base + half * 8;
        if (gr0 + 8 <= R_pad) {
            store_vec8(gr0, acc0);
        }
        if (has_wr1) {
            const int32_t gr1 = r_base + 16 + half * 8;
            if (gr1 + 8 <= R_pad) {
                store_vec8(gr1, acc1);
            }
        }
    }
#elif defined(__gfx1100__)
    struct alignas(16) SharedRotStage1 {
        uint64_t sAct[128][8]; // 8,192 B
        uint64_t sArot[32][8]; // 2,048 B
    };
    static_assert(sizeof(SharedRotStage1) == 10240, "SharedRotStage1 must be 10240 B");
    __shared__ SharedRotStage1 sh;

    const int32_t r_base = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t pid_m  = static_cast<int32_t>(blockIdx.y);
    const int32_t m_base = pid_m * 128;
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const uint32_t v_off = static_cast<uint32_t>(tid) << 4;

    const int32_t lin0 = tid;
    const int32_t lin1 = tid + 256;
    const int32_t r0   = lin0 >> 2;
    const int32_t r1   = lin1 >> 2;
    const int32_t c0   = lin0 & 3;
    const int32_t c1   = lin1 & 3;

    const int32_t ar   = tid >> 2;
    const int32_t ac   = tid & 3;
    const int32_t gr_load = r_base + ar;

    const int8_t* act_tile_kt = act_q_i8 + static_cast<int64_t>(pid_m) * num_k_tiles * 8192;

    auto fetch_act = [&](int32_t kt, const int8_t* p_tile, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED && K_ALIGNED64) {
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else if constexpr (K_ALIGNED64) {
            const int32_t gm0 = m_base + r0;
            const int32_t gm1 = m_base + r1;
            const int32_t gk0 = kt * 64 + c0 * 16;
            const int32_t gk1 = kt * 64 + c1 * 16;
            v0 = (gm0 < M) ? *reinterpret_cast<const ulong2*>(act_q_i8 + static_cast<int64_t>(gm0) * K + gk0)
                           : ulong2{0ULL, 0ULL};
            v1 = (gm1 < M) ? *reinterpret_cast<const ulong2*>(act_q_i8 + static_cast<int64_t>(gm1) * K + gk1)
                           : ulong2{0ULL, 0ULL};
        } else {
            v0 = load_i8_row16_safe(act_q_i8, m_base + r0, kt * 64 + c0 * 16, M, K);
            v1 = load_i8_row16_safe(act_q_i8, m_base + r1, kt * 64 + c1 * 16, M, K);
        }
    };

    auto fetch_arot = [&](int32_t kt) __attribute__((always_inline)) -> ulong2 {
        if (tid >= 128) return ulong2{0ULL, 0ULL};
        if constexpr (K_ALIGNED64) {
            if (gr_load < R_pad) {
                return *reinterpret_cast<const ulong2*>(a_rot_i8 + static_cast<int64_t>(gr_load) * K + kt * 64 + ac * 16);
            }
            return ulong2{0ULL, 0ULL};
        } else {
            return load_i8_row16_safe(a_rot_i8, gr_load, kt * 64 + ac * 16, R_pad, K);
        }
    };

    auto store_tiles = [&](ulong2 v0, ulong2 v1, ulong2 va) __attribute__((always_inline)) {
        if constexpr (A_TILED && A_PRESWIZ && K_ALIGNED64) {
            uint8_t* smem = reinterpret_cast<uint8_t*>(sh.sAct);
            *reinterpret_cast<ulong2*>(smem + v_off + 4096u) = v1;
            *reinterpret_cast<ulong2*>(smem + v_off)         = v0;
        } else {
            smem_store_i8_tile16<128>(sh.sAct, r1, c1, v1);
            smem_store_i8_tile16<128>(sh.sAct, r0, c0, v0);
        }
        if (tid < 128) {
            smem_store_i8_tile16<32>(sh.sArot, ar, ac, va);
        }
    };

    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;
    const int32_t rAct0   = wave_id * 16 + idx16;
    const bool swap_act   = ((rAct0 >> 1) & 1) != 0;
    const bool swap_arot  = ((idx16 >> 1) & 1) != 0;
    const uint32_t sAct_base16  = static_cast<uint32_t>(rAct0 * 64 + (((rAct0 >> 2) & 3) << 4));
    const uint32_t sArot_base16 = static_cast<uint32_t>(idx16 * 64 + (((idx16 >> 2) & 3) << 4));

    const bool has_wr1 = (r_base + 16 < R_pad);
    r9700::arch::i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    r9700::arch::i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    {
        ulong2 v0, v1;
        fetch_act(0, act_tile_kt, v0, v1);
        const ulong2 va = fetch_arot(0);
        store_tiles(v0, v1, va);
    }
    r9700::arch::lds_barrier();

    const uint8_t* smemAct  = reinterpret_cast<const uint8_t*>(sh.sAct);
    const uint8_t* smemArot = reinterpret_cast<const uint8_t*>(sh.sArot);

    for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const bool has_next = (kt + 1 < num_k_tiles);
        const int32_t next_kt = has_next ? (kt + 1) : kt;
        if constexpr (A_TILED && K_ALIGNED64) {
            act_tile_kt += has_next ? 8192 : 0;
        }
        ulong2 nv0, nv1;
        fetch_act(next_kt, act_tile_kt, nv0, nv1);
        const ulong2 nva = fetch_arot(next_kt);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t offAct  = sAct_base16  ^ (kk << 4);
            const uint32_t offArot = sArot_base16 ^ (kk << 4);
            ulong2 raw_act = *reinterpret_cast<const ulong2*>(smemAct + offAct);
            if (swap_act) raw_act = ulong2{raw_act.y, raw_act.x};
            ulong2 raw_a0 = *reinterpret_cast<const ulong2*>(smemArot + offArot);
            if (swap_arot) raw_a0 = ulong2{raw_a0.y, raw_a0.x};
            const r9700::arch::i32x4 act_f = __builtin_bit_cast(r9700::arch::i32x4, raw_act);
            const r9700::arch::i32x4 a_f0  = __builtin_bit_cast(r9700::arch::i32x4, raw_a0);
            acc0 = r9700::arch::wmma_i32_16x16x16_iu8(a_f0, act_f, acc0);
            if (has_wr1) {
                ulong2 raw_a1 = *reinterpret_cast<const ulong2*>(smemArot + offArot + 1024u);
                if (swap_arot) raw_a1 = ulong2{raw_a1.y, raw_a1.x};
                const r9700::arch::i32x4 a_f1 = __builtin_bit_cast(r9700::arch::i32x4, raw_a1);
                acc1 = r9700::arch::wmma_i32_16x16x16_iu8(a_f1, act_f, acc1);
            }
        }
        if (has_next) {
            r9700::arch::lds_barrier();
            store_tiles(nv0, nv1, nva);
            r9700::arch::lds_barrier();
        }
    }

    const int32_t gm = m_base + rAct0;
    if (gm < M) {
        const float act_s = act_scale_f32[gm];
        __hip_bfloat16* dst = lora_tmp_bf16 + static_cast<int64_t>(gm) * R_pad;
        auto store_tile = [&](int32_t r_off, const r9700::arch::i32x8& acc) __attribute__((always_inline)) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t gr = r_off + r9700::arch::wmma_acc_row(half, r);
                if (gr < R_pad) {
                    dst[gr] = __float2bfloat16(static_cast<float>(acc[r]) * (act_s * a_scale_f32[gr]));
                }
            }
        };
        store_tile(r_base, acc0);
        if (has_wr1) {
            store_tile(r_base + 16, acc1);
        }
    }
#endif
}

__device__ __forceinline__ float wave32_sum_f32(float v) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xb1b1b1b1u, 0xb1b1b1b1u, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x4e4e4e4eu, 0x4e4e4e4eu, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    return v;
#else
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ int32_t find_mod_row(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row)
{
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
        const int32_t mid = (lo + hi) >> 1;
        const int32_t st = segs[mid].start;
        const int32_t sp = segs[mid].stop;
        if (row < st) {
            hi = mid - 1;
        } else if (row >= sp) {
            lo = mid + 1;
        } else {
            return segs[mid].mod_row;
        }
    }
    return -1;
}

// Compute per-row inv_rms[m] = rsqrt(mean(x[m,:]^2) + eps).
// Grid: (M, 1, 1), Block: 256 (8 Wave32).
__global__ __launch_bounds__(256)
void lora_inv_rms_kernel(
    const __hip_bfloat16* __restrict__ x,
    float* __restrict__ out_inv_rms,
    int32_t M,
    int32_t K,
    float inv_K,
    float eps)
{
    __shared__ float s_sum[8];
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* row = x + static_cast<int64_t>(m) * K;
    float acc = 0.0f;
    for (int32_t c = tid * 4; c < K; c += 1024) {
        if (c + 4 <= K) {
            const uint2 raw = *reinterpret_cast<const uint2*>(row + c);
            const __hip_bfloat16* p = reinterpret_cast<const __hip_bfloat16*>(&raw);
            const float v0 = __bfloat162float(p[0]);
            const float v1 = __bfloat162float(p[1]);
            const float v2 = __bfloat162float(p[2]);
            const float v3 = __bfloat162float(p[3]);
            acc = __builtin_fmaf(v0, v0, acc);
            acc = __builtin_fmaf(v1, v1, acc);
            acc = __builtin_fmaf(v2, v2, acc);
            acc = __builtin_fmaf(v3, v3, acc);
        } else {
            for (int32_t j = c; j < K; ++j) {
                const float v = __bfloat162float(row[j]);
                acc = __builtin_fmaf(v, v, acc);
            }
        }
    }
    acc = wave32_sum_f32(acc);
    if (lane == 0) s_sum[wave_id] = acc;
    lds_barrier_gfx12();
    if (tid == 0) {
        float total = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3])
                    + (s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]);
        out_inv_rms[m] = rsqrtf(total * inv_K + eps);
    }
}

// Stage 1: tmp[M, R] = (input(x)[M, K] @ A[R, K]^T) * scale[R]
// Mode 0: plain BF16 input (with in_stride)
// Mode 1: SwiGLU input: silu(x[m, k]) * x[m, K + k] (with in_stride)
// Mode 2: RMSNorm + Segmented AdaLN Mod input
// Grid: ((R + 31) / 32, (M + 63) / 64, 1), Block: 256 (8 Wave32 = 4 M-waves x 2 R-waves).
template <int MODE>
__global__ __launch_bounds__(256)
void lora_stage1_wmma_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    const float* __restrict__ inv_rms_f32,
    const __hip_bfloat16* __restrict__ a_bf16,
    const float* __restrict__ rank_scale_f32,
    __hip_bfloat16* __restrict__ tmp_bf16,
    int32_t M,
    int32_t K,
    int32_t R,
    int64_t in_stride,
    int32_t row_offset)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ __bf16 smem_x[64][32]; // 4,096 B
    __shared__ __bf16 smem_a[32][32]; // 2,048 B
    __shared__ int32_t s_mod_row[64]; // 256 B
    __shared__ float   s_inv_rms[64]; // 256 B

    const int32_t r_base  = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    if constexpr (MODE == 2) {
        if (tid < 64) {
            const int32_t gm = m_base + tid;
            if (gm < M) {
                s_mod_row[tid] = find_mod_row(segments_dev, n_segments, gm + row_offset);
                s_inv_rms[tid] = inv_rms_f32[gm];
            } else {
                s_mod_row[tid] = -1;
                s_inv_rms[tid] = 0.0f;
            }
        }
        lds_barrier_gfx12();
    }

    const int32_t wm_off = (wave_id >> 1) * 16; // 0, 16, 32, 48
    const int32_t wr_off = (wave_id & 1) * 16;  // 0, 16

    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 256 threads load [64, 32] of X (8 elements/thread = 2 rows? No: 64*32 = 2048 elems -> 8 elems/thread)
    // tid -> row = tid >> 2 (0..63), col_base = (tid & 3) * 8 (0, 8, 16, 24)
    const int32_t lx_r = tid >> 2;
    const int32_t lx_c = (tid & 3) << 3;
    // 256 threads load [32, 32] of A (1024 elems -> 4 elems/thread)
    // tid -> r = tid >> 3 (0..31), c = (tid & 7) * 4 (0..28)
    const int32_t la_r = tid >> 3;
    const int32_t la_c = (tid & 7) << 2;

    const int32_t gm_load = m_base + lx_r;
    const int32_t gr_load = r_base + la_r;
    const int32_t mod_row = (MODE == 2) ? s_mod_row[lx_r] : -1;
    const float   irms    = (MODE == 2) ? s_inv_rms[lx_r] : 1.0f;

    for (int32_t kb = 0; kb < K; kb += 32) {
        // Load X tile [64, 32]
        if (gm_load < M) {
            const __hip_bfloat16* x_row = x + static_cast<int64_t>(gm_load) * in_stride;
            if constexpr (MODE == 0) {
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = kb + lx_c + i;
                    smem_x[lx_r][lx_c + i] = (gk < K)
                        ? __builtin_bit_cast(__bf16, x_row[gk])
                        : static_cast<__bf16>(0.0f);
                }
            } else if constexpr (MODE == 1) {
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = kb + lx_c + i;
                    float v = 0.0f;
                    if (gk < K) {
                        const float g = __bfloat162float(x_row[gk]);
                        const float u = __bfloat162float(x_row[K + gk]);
                        const float sg = g / (1.0f + __expf(-g));
                        v = sg * u;
                    }
                    smem_x[lx_r][lx_c + i] = static_cast<__bf16>(v);
                }
            } else {
                const __hip_bfloat16* sh_row = (mod_row >= 0) ? (shift_table + static_cast<int64_t>(mod_row) * K) : nullptr;
                const __hip_bfloat16* sc_row = (mod_row >= 0) ? (scale_table + static_cast<int64_t>(mod_row) * K) : nullptr;
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = kb + lx_c + i;
                    float v = 0.0f;
                    if (gk < K) {
                        float xn = __bfloat162float(x_row[gk]) * irms;
                        if (norm_w != nullptr) {
                            xn *= __bfloat162float(norm_w[gk]);
                        }
                        if (mod_row >= 0) {
                            const float sc = __bfloat162float(sc_row[gk]);
                            const float sh = __bfloat162float(sh_row[gk]);
                            v = __builtin_fmaf(xn, 1.0f + sc, sh);
                        } else {
                            v = xn;
                        }
                    }
                    smem_x[lx_r][lx_c + i] = static_cast<__bf16>(v);
                }
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_x[lx_r][lx_c + i] = static_cast<__bf16>(0.0f);
            }
        }

        // Load A tile [32, 32]
        if (gr_load < R) {
            const __bf16* a_row = reinterpret_cast<const __bf16*>(a_bf16 + static_cast<int64_t>(gr_load) * K);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t gk = kb + la_c + i;
                smem_a[la_r][la_c + i] = (gk < K) ? a_row[gk] : static_cast<__bf16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                smem_a[la_r][la_c + i] = static_cast<__bf16>(0.0f);
            }
        }
        lds_barrier_gfx12();

        // 2 WMMA K-steps of 16
        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_off = ks * 16 + half * 8;
            const bf16x8 x_frag = *reinterpret_cast<const bf16x8*>(&smem_x[wm_off + idx16][k_off]);
            const bf16x8 a_frag = *reinterpret_cast<const bf16x8*>(&smem_a[wr_off + idx16][k_off]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, x_frag, acc);
        }
        lds_barrier_gfx12();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t gr0 = r_base + wr_off + half * 8;
        __hip_bfloat16* dst = tmp_bf16 + static_cast<int64_t>(gm) * R;
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t gr = gr0 + i;
            if (gr < R) {
                float v = acc[i];
                if (rank_scale_f32 != nullptr) {
                    v *= rank_scale_f32[gr];
                }
                dst[gr] = __float2bfloat16(v);
            }
        }
    }
#elif defined(__gfx1100__)
    __shared__ short   smem_x[64][32]; // 4,096 B
    __shared__ short   smem_a[32][32]; // 2,048 B
    __shared__ int32_t s_mod_row[64];  // 256 B
    __shared__ float   s_inv_rms[64];  // 256 B

    const int32_t r_base  = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    if constexpr (MODE == 2) {
        if (tid < 64) {
            const int32_t gm = m_base + tid;
            if (gm < M) {
                s_mod_row[tid] = find_mod_row(segments_dev, n_segments, gm + row_offset);
                s_inv_rms[tid] = inv_rms_f32[gm];
            } else {
                s_mod_row[tid] = -1;
                s_inv_rms[tid] = 0.0f;
            }
        }
        r9700::arch::lds_barrier();
    }

    const int32_t wm_off = (wave_id >> 1) * 16;
    const int32_t wr_off = (wave_id & 1) * 16;

    r9700::arch::f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t lx_r = tid >> 2;
    const int32_t lx_c = (tid & 3) << 3;
    const int32_t la_r = tid >> 3;
    const int32_t la_c = (tid & 7) << 2;

    const int32_t gm_load = m_base + lx_r;
    const int32_t gr_load = r_base + la_r;
    const int32_t mod_row = (MODE == 2) ? s_mod_row[lx_r] : -1;
    const float   irms    = (MODE == 2) ? s_inv_rms[lx_r] : 1.0f;

    for (int32_t kb = 0; kb < K; kb += 32) {
        if (gm_load < M) {
            const __hip_bfloat16* x_row = x + static_cast<int64_t>(gm_load) * in_stride;
            if constexpr (MODE == 0) {
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = kb + lx_c + i;
                    smem_x[lx_r][lx_c + i] = (gk < K)
                        ? __builtin_bit_cast(short, x_row[gk])
                        : static_cast<short>(0);
                }
            } else if constexpr (MODE == 1) {
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = kb + lx_c + i;
                    float v = 0.0f;
                    if (gk < K) {
                        const float g = __bfloat162float(x_row[gk]);
                        const float u = __bfloat162float(x_row[K + gk]);
                        const float sg = g / (1.0f + __expf(-g));
                        v = sg * u;
                    }
                    smem_x[lx_r][lx_c + i] = __builtin_bit_cast(short, __float2bfloat16(v));
                }
            } else {
                const __hip_bfloat16* sh_row = (mod_row >= 0) ? (shift_table + static_cast<int64_t>(mod_row) * K) : nullptr;
                const __hip_bfloat16* sc_row = (mod_row >= 0) ? (scale_table + static_cast<int64_t>(mod_row) * K) : nullptr;
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = kb + lx_c + i;
                    float v = 0.0f;
                    if (gk < K) {
                        float xn = __bfloat162float(x_row[gk]) * irms;
                        if (norm_w != nullptr) {
                            xn *= __bfloat162float(norm_w[gk]);
                        }
                        if (mod_row >= 0) {
                            const float sc = __bfloat162float(sc_row[gk]);
                            const float sh = __bfloat162float(sh_row[gk]);
                            v = __builtin_fmaf(xn, 1.0f + sc, sh);
                        } else {
                            v = xn;
                        }
                    }
                    smem_x[lx_r][lx_c + i] = __builtin_bit_cast(short, __float2bfloat16(v));
                }
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_x[lx_r][lx_c + i] = static_cast<short>(0);
            }
        }

        if (gr_load < R) {
            const short* a_row = reinterpret_cast<const short*>(a_bf16 + static_cast<int64_t>(gr_load) * K);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t gk = kb + la_c + i;
                smem_a[la_r][la_c + i] = (gk < K) ? a_row[gk] : static_cast<short>(0);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                smem_a[la_r][la_c + i] = static_cast<short>(0);
            }
        }
        r9700::arch::lds_barrier();

        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_off = ks * 16;
            const r9700::arch::s16x16 x_frag = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_x[wm_off + idx16][k_off]);
            const r9700::arch::s16x16 a_frag = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_a[wr_off + idx16][k_off]);
            acc = r9700::arch::wmma_f32_16x16x16_bf16(a_frag, x_frag, acc);
        }
        r9700::arch::lds_barrier();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t gr0 = r_base + wr_off;
        __hip_bfloat16* dst = tmp_bf16 + static_cast<int64_t>(gm) * R;
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t gr = gr0 + r9700::arch::wmma_acc_row(half, i);
            if (gr < R) {
                float v = acc[i];
                if (rank_scale_f32 != nullptr) {
                    v *= rank_scale_f32[gr];
                }
                dst[gr] = __float2bfloat16(v);
            }
        }
    }
#endif
}

// Stage 2: y[m, n] += (tmp[m, :] @ B[n, :]^T)  [or x[m, n] += gate[seg, n] * delta]
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 256 (8 Wave32 = 4 M-waves x 2 N-waves, 16x32/wave).
template <bool GatedRes>
__global__ __launch_bounds__(256)
void lora_stage2_wmma_kernel(
    const __hip_bfloat16* __restrict__ tmp_bf16,
    const __hip_bfloat16* __restrict__ b_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    const __hip_bfloat16* __restrict__ gate_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int32_t M,
    int32_t N,
    int32_t R,
    int64_t out_stride,
    int32_t row_offset)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ __bf16 smem_t[64][32]; // 4,096 B
    __shared__ __bf16 smem_b[64][32]; // 4,096 B

    const int32_t n_base  = static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 16; // 0, 16, 32, 48
    const int32_t wn_off = (wave_id & 1) * 32;  // 0, 32

    f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t lr = tid >> 2;       // 0..63
    const int32_t lc = (tid & 3) << 3; // 0, 8, 16, 24
    const int32_t gm_load = m_base + lr;
    const int32_t gn_load = n_base + lr;

    for (int32_t rb = 0; rb < R; rb += 32) {
        if (gm_load < M) {
            const __bf16* t_row = reinterpret_cast<const __bf16*>(tmp_bf16 + static_cast<int64_t>(gm_load) * R);
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t gr = rb + lc + i;
                smem_t[lr][lc + i] = (gr < R) ? t_row[gr] : static_cast<__bf16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_t[lr][lc + i] = static_cast<__bf16>(0.0f);
            }
        }

        if (gn_load < N) {
            const __bf16* b_row = reinterpret_cast<const __bf16*>(b_bf16 + static_cast<int64_t>(gn_load) * R);
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t gr = rb + lc + i;
                smem_b[lr][lc + i] = (gr < R) ? b_row[gr] : static_cast<__bf16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_b[lr][lc + i] = static_cast<__bf16>(0.0f);
            }
        }
        lds_barrier_gfx12();

        #pragma unroll
        for (int32_t rs = 0; rs < 2; ++rs) {
            const int32_t r_off = rs * 16 + half * 8;
            const bf16x8 t_frag  = *reinterpret_cast<const bf16x8*>(&smem_t[wm_off + idx16][r_off]);
            const bf16x8 b_frag0 = *reinterpret_cast<const bf16x8*>(&smem_b[wn_off + idx16][r_off]);
            const bf16x8 b_frag1 = *reinterpret_cast<const bf16x8*>(&smem_b[wn_off + 16 + idx16][r_off]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b_frag0, t_frag, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b_frag1, t_frag, acc1);
        }
        lds_barrier_gfx12();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t n0_base = n_base + wn_off + half * 8;
        const int32_t n1_base = n0_base + 16;
        __hip_bfloat16* dst_row = out_bf16 + static_cast<int64_t>(gm) * out_stride;
        const __hip_bfloat16* gate_row = nullptr;
        if constexpr (GatedRes) {
            const int32_t mod_row = find_mod_row(segments_dev, n_segments, gm + row_offset);
            if (mod_row >= 0) {
                gate_row = gate_table + static_cast<int64_t>(mod_row) * N;
            }
        }
        auto apply_8 = [&](int32_t nb, const f32x8& acc) __attribute__((always_inline)) {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t gn = nb + i;
                if (gn < N) {
                    float d = acc[i];
                    if constexpr (GatedRes) {
                        if (gate_row != nullptr) {
                            d *= __bfloat162float(gate_row[gn]);
                        }
                    }
                    const float cur = __bfloat162float(dst_row[gn]);
                    dst_row[gn] = __float2bfloat16(cur + d);
                }
            }
        };
        apply_8(n0_base, acc0);
        apply_8(n1_base, acc1);
    }
#elif defined(__gfx1100__)
    __shared__ short smem_t[64][32]; // 4,096 B
    __shared__ short smem_b[64][32]; // 4,096 B

    const int32_t n_base  = static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 16;
    const int32_t wn_off = (wave_id & 1) * 32;

    r9700::arch::f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    r9700::arch::f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t lr = tid >> 2;
    const int32_t lc = (tid & 3) << 3;
    const int32_t gm_load = m_base + lr;
    const int32_t gn_load = n_base + lr;

    for (int32_t rb = 0; rb < R; rb += 32) {
        if (gm_load < M) {
            const short* t_row = reinterpret_cast<const short*>(tmp_bf16 + static_cast<int64_t>(gm_load) * R);
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t gr = rb + lc + i;
                smem_t[lr][lc + i] = (gr < R) ? t_row[gr] : static_cast<short>(0);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_t[lr][lc + i] = static_cast<short>(0);
            }
        }

        if (gn_load < N) {
            const short* b_row = reinterpret_cast<const short*>(b_bf16 + static_cast<int64_t>(gn_load) * R);
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t gr = rb + lc + i;
                smem_b[lr][lc + i] = (gr < R) ? b_row[gr] : static_cast<short>(0);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_b[lr][lc + i] = static_cast<short>(0);
            }
        }
        r9700::arch::lds_barrier();

        #pragma unroll
        for (int32_t rs = 0; rs < 2; ++rs) {
            const int32_t r_off = rs * 16;
            const r9700::arch::s16x16 t_frag  = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_t[wm_off + idx16][r_off]);
            const r9700::arch::s16x16 b_frag0 = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_b[wn_off + idx16][r_off]);
            const r9700::arch::s16x16 b_frag1 = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_b[wn_off + 16 + idx16][r_off]);
            acc0 = r9700::arch::wmma_f32_16x16x16_bf16(b_frag0, t_frag, acc0);
            acc1 = r9700::arch::wmma_f32_16x16x16_bf16(b_frag1, t_frag, acc1);
        }
        r9700::arch::lds_barrier();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t n0_base = n_base + wn_off;
        const int32_t n1_base = n0_base + 16;
        __hip_bfloat16* dst_row = out_bf16 + static_cast<int64_t>(gm) * out_stride;
        const __hip_bfloat16* gate_row = nullptr;
        if constexpr (GatedRes) {
            const int32_t mod_row = find_mod_row(segments_dev, n_segments, gm + row_offset);
            if (mod_row >= 0) {
                gate_row = gate_table + static_cast<int64_t>(mod_row) * N;
            }
        }
        auto apply_8 = [&](int32_t nb, const r9700::arch::f32x8& acc) __attribute__((always_inline)) {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t gn = nb + r9700::arch::wmma_acc_row(half, i);
                if (gn < N) {
                    float d = acc[i];
                    if constexpr (GatedRes) {
                        if (gate_row != nullptr) {
                            d *= __bfloat162float(gate_row[gn]);
                        }
                    }
                    const float cur = __bfloat162float(dst_row[gn]);
                    dst_row[gn] = __float2bfloat16(cur + d);
                }
            }
        };
        apply_8(n0_base, acc0);
        apply_8(n1_base, acc1);
    }
#endif
}

void dispatch_stage2(
    const __hip_bfloat16* tmp_bf16,
    const LoraBypassView& w,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    int64_t out_row_stride_elems,
    const GemmFusedGatedResidualDesc* gated_res,
    hipStream_t stream)
{
    const dim3 grid(
        static_cast<uint32_t>((w.N + 63) / 64),
        static_cast<uint32_t>((M + 63) / 64),
        1u);
    if (gated_res != nullptr && gated_res->x_inout != nullptr) {
        const int64_t stride = static_cast<int64_t>(w.N);
        hipLaunchKernelGGL(
            (lora_stage2_wmma_kernel<true>), grid, dim3(256), 0, stream,
            tmp_bf16, w.b_bf16, gated_res->x_inout,
            gated_res->gate_table, gated_res->segments_dev, gated_res->n_segments,
            M, w.N, w.R, stride, gated_res->row_offset);
    } else if (y_inout_bf16 != nullptr) {
        const int64_t stride = (out_row_stride_elems > 0) ? out_row_stride_elems : static_cast<int64_t>(w.N);
        hipLaunchKernelGGL(
            (lora_stage2_wmma_kernel<false>), grid, dim3(256), 0, stream,
            tmp_bf16, w.b_bf16, y_inout_bf16,
            nullptr, nullptr, 0,
            M, w.N, w.R, stride, 0);
    }
}

} // namespace

void launch_lora_bypass_plain_bf16(
    const __hip_bfloat16* x_bf16,
    const LoraBypassView& w,
    __hip_bfloat16* tmp_bf16,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    hipStream_t stream,
    int64_t in_row_stride_elems,
    int64_t out_row_stride_elems,
    const GemmFusedGatedResidualDesc* gated_res)
{
    if (!w.active() || !x_bf16 || !tmp_bf16 || M <= 0) return;
    const int64_t in_stride = (in_row_stride_elems > 0) ? in_row_stride_elems : static_cast<int64_t>(w.K);
    const dim3 g1(static_cast<uint32_t>((w.R + 31) / 32), static_cast<uint32_t>((M + 63) / 64), 1u);
    hipLaunchKernelGGL(
        (lora_stage1_wmma_kernel<0>), g1, dim3(256), 0, stream,
        x_bf16, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
        w.a_bf16, w.scale_f32, tmp_bf16,
        M, w.K, w.R, in_stride, 0);
    dispatch_stage2(tmp_bf16, w, y_inout_bf16, M, out_row_stride_elems, gated_res, stream);
}

void launch_lora_bypass_rmsnorm_mod_bf16(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const LoraBypassView& w,
    float* inv_rms_f32,
    __hip_bfloat16* tmp_bf16,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    float eps,
    hipStream_t stream,
    int32_t row_offset,
    int64_t out_row_stride_elems)
{
    if (!w.active() || !x_bf16 || !inv_rms_f32 || !tmp_bf16 || !y_inout_bf16 || M <= 0) return;
    const float inv_K = 1.0f / static_cast<float>(w.K);
    lora_inv_rms_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        x_bf16, inv_rms_f32, M, w.K, inv_K, eps);
    const dim3 g1(static_cast<uint32_t>((w.R + 31) / 32), static_cast<uint32_t>((M + 63) / 64), 1u);
    hipLaunchKernelGGL(
        (lora_stage1_wmma_kernel<2>), g1, dim3(256), 0, stream,
        x_bf16, norm_w, shift_table, scale_table, segments_dev, n_segments, inv_rms_f32,
        w.a_bf16, w.scale_f32, tmp_bf16,
        M, w.K, w.R, static_cast<int64_t>(w.K), row_offset);
    dispatch_stage2(tmp_bf16, w, y_inout_bf16, M, out_row_stride_elems, nullptr, stream);
}

void launch_lora_bypass_swiglu_bf16(
    const __hip_bfloat16* fc1_bf16,
    const LoraBypassView& w,
    __hip_bfloat16* tmp_bf16,
    __hip_bfloat16* y_inout_bf16,
    int32_t M,
    hipStream_t stream,
    int64_t in_row_stride_elems,
    int64_t out_row_stride_elems,
    const GemmFusedGatedResidualDesc* gated_res)
{
    if (!w.active() || !fc1_bf16 || !tmp_bf16 || M <= 0) return;
    const int64_t in_stride = (in_row_stride_elems > 0) ? in_row_stride_elems : (2LL * static_cast<int64_t>(w.K));
    const dim3 g1(static_cast<uint32_t>((w.R + 31) / 32), static_cast<uint32_t>((M + 63) / 64), 1u);
    hipLaunchKernelGGL(
        (lora_stage1_wmma_kernel<1>), g1, dim3(256), 0, stream,
        fc1_bf16, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
        w.a_bf16, w.scale_f32, tmp_bf16,
        M, w.K, w.R, in_stride, 0);
    dispatch_stage2(tmp_bf16, w, y_inout_bf16, M, out_row_stride_elems, gated_res, stream);
}

void launch_lora_stage1_rot_i8(
    const int8_t* act_q_i8,
    const float* act_scale_f32,
    const LoraBypassView& w,
    __hip_bfloat16* lora_tmp_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    bool a_preswizzled)
{
    if (!w.rot_i8_active() || !act_q_i8 || !act_scale_f32 || !lora_tmp_bf16 || M <= 0) return;
    const int32_t num_k_tiles = (w.K + 63) / 64;
    const bool k_aligned64 = ((w.K & 63) == 0);
    const dim3 grid(
        static_cast<uint32_t>((w.R_pad + 31) / 32),
        static_cast<uint32_t>((M + 127) / 128),
        1u);
    const dim3 block(256);
    if (k_aligned64) {
        if (a_tiled) {
            if (a_preswizzled) {
                hipLaunchKernelGGL(
                    (lora_stage1_rot_i8_wmma_kernel<true, true, true>), grid, block, 0, stream,
                    act_q_i8, act_scale_f32, w.a_rot_i8, w.a_scale, lora_tmp_bf16,
                    M, w.K, w.R_pad, num_k_tiles);
            } else {
                hipLaunchKernelGGL(
                    (lora_stage1_rot_i8_wmma_kernel<true, false, true>), grid, block, 0, stream,
                    act_q_i8, act_scale_f32, w.a_rot_i8, w.a_scale, lora_tmp_bf16,
                    M, w.K, w.R_pad, num_k_tiles);
            }
        } else {
            hipLaunchKernelGGL(
                (lora_stage1_rot_i8_wmma_kernel<false, false, true>), grid, block, 0, stream,
                act_q_i8, act_scale_f32, w.a_rot_i8, w.a_scale, lora_tmp_bf16,
                M, w.K, w.R_pad, num_k_tiles);
        }
    } else {
        hipLaunchKernelGGL(
            (lora_stage1_rot_i8_wmma_kernel<false, false, false>), grid, block, 0, stream,
            act_q_i8, act_scale_f32, w.a_rot_i8, w.a_scale, lora_tmp_bf16,
            M, w.K, w.R_pad, num_k_tiles);
    }
}

} // namespace r9700::kernels

#include "r9700/kernels.hpp"
#include "r9700/cache_hints.cuh"
#include "r9700/lora_bypass.hpp"

#include <algorithm>

namespace r9700::kernels {

namespace {

constexpr int32_t kTileM = 128;
constexpr int32_t kTileN = 64;
constexpr int32_t kTileK = 64;

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

union PairedSwigluShared {
    struct {
        alignas(16) uint64_t sA[128][8];  // 8,192 B
        alignas(16) uint64_t sBg[64][8];  // 4,096 B
        alignas(16) uint64_t sBu[64][8];  // 4,096 B
    } main;                               // = 16,384 B EXACT
    alignas(16) BF16x8 epilogue[8][16][4]; // 8 waves * [16 rows][32 BF16] = 8,192 B
};
static_assert(sizeof(PairedSwigluShared) == 16384, "PairedSwigluShared must be exactly 16384 B");
static_assert(offsetof(PairedSwigluShared, main.sA) == 0, "sA offset must be 0");
static_assert(offsetof(PairedSwigluShared, main.sBg) == 8192, "sBg offset must be 8192");
static_assert(offsetof(PairedSwigluShared, main.sBu) == 12288, "sBu offset must be 12288");

struct PairedSwizzleDesc {
    FastDivmod fd_group;     // d = group_m * grid_n
    FastDivmod fd_gm;        // d = group_m
    FastDivmod fd_tail_gm;   // d = tail_group_m
    uint32_t group_m = 1;
    uint32_t n_full_strips = 0;
};

struct Frag6 {
    i32x2 a0, a1;
    i32x2 bg0, bg1;
    i32x2 bu0, bu1;
};

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void wave_lds_fence_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    __syncthreads();
#endif
}

// Bit-exact RNE FP32 -> BF16 for finite / +/-0 values (0 v_cmp / 0 cndmask).
__device__ __forceinline__ __hip_bfloat16 fast_f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    __hip_bfloat16_raw raw{static_cast<uint16_t>(r >> 16)};
    return __hip_bfloat16(raw);
}

// Matches __bfloat162float(__float2bfloat16(f)) for all finite values without cndmask.
__device__ __forceinline__ float round_to_bf16_f32(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(r);
}

// 1-NR rcpf SiLU with underflow guard (g < -80.0f -> 0.0f, 0 NaN, 0 IEEE div).
__device__ __forceinline__ float fast_silu_exact(float g) {
    const float neg_g = fminf(-g, 80.0f);
    const float denom = 1.0f + __expf(neg_g);
    float inv = __builtin_amdgcn_rcpf(denom);
    inv = inv * fmaf(-denom, inv, 2.0f);
    return (g < -80.0f) ? 0.0f : (g * inv);
}

template <int ROWS, bool PRE_SWIZZLED>
__device__ __forceinline__ void smem_store_tile16(
    uint64_t (&smem)[ROWS][8],
    int32_t row,
    int32_t c16,
    ulong2 val)
{
    if constexpr (PRE_SWIZZLED) {
        *reinterpret_cast<ulong2*>(&smem[row][c16 * 2]) = val;
    } else {
        const int32_t phys_c16 = c16 ^ ((row >> 2) & 3);
        const int32_t swap_lo  = (row >> 1) & 1;
        const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
        *reinterpret_cast<ulong2*>(&smem[row][phys_c16 * 2]) = sv;
    }
}

template <int ROWS>
__device__ __forceinline__ void smem_store_tile16_rt(
    uint64_t (&smem)[ROWS][8],
    int32_t row,
    int32_t c16,
    ulong2 val,
    bool preswizzled)
{
    if (preswizzled) {
        *reinterpret_cast<ulong2*>(&smem[row][c16 * 2]) = val;
    } else {
        const int32_t phys_c16 = c16 ^ ((row >> 2) & 3);
        const int32_t swap_lo  = (row >> 1) & 1;
        const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
        *reinterpret_cast<ulong2*>(&smem[row][phys_c16 * 2]) = sv;
    }
}

// Native gfx1201 Wave32 WMMA 16x16x16 Paired Gate+Up INT8 GEMM + SwiGLU -> BF16 [M, F]
// Single-stage 16 KiB LDS (R9700_LAUNCH_BOUNDS_W12 -> 12 waves/SIMD32),
// 24-VGPR ping-pong ds_load, 1-barrier-exposed kk=3 pipeline, FastDivmod 2D L3 swizzle,
// and wave-private BF16x8 coalesced epilogue.
// Macro-tile: BM=128, BN=64 (64 Gate + 64 Up), BK=64. 8 Wave32s (4 in M x 2 in N).
template <bool A_TILED, bool B_TILED, bool BOTH_PRESWIZ, bool INTERLEAVED = false, bool NT_STORE = false>
__global__ R9700_LAUNCH_BOUNDS_W12
void gemm_i8_paired_swiglu_128x64x64_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    PairedSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    const int32_t* __restrict__ d_runtime_m)
{
    __shared__ PairedSwigluShared sh;

    // Zero-division FastDivmod CTA tile coordinates with adaptive 2D L3 swizzle
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    uint32_t group_id = 0u, pid_in_group = 0u;
    swizzle.fd_group.divmod(pid, group_id, pid_in_group);
    const uint32_t first_pid_m = group_id * swizzle.group_m;
    const uint32_t rem_m = static_cast<uint32_t>(grid_m) - first_pid_m;
    const FastDivmod fd_m = (rem_m < swizzle.group_m) ? swizzle.fd_tail_gm : swizzle.fd_gm;
    const uint32_t full_strip_pids = fd_m.d * swizzle.n_full_strips;
    uint32_t pid_n_u = 0u, local_m_u = 0u;
    if (pid_in_group < full_strip_pids) {
        uint32_t strip_id = 0u;
        fd_m.divmod(pid_in_group >> 2u, strip_id, local_m_u);
        pid_n_u = (strip_id << 2u) | (pid_in_group & 3u);
    } else {
        uint32_t rem_n = 0u;
        fd_m.divmod(pid_in_group - full_strip_pids, rem_n, local_m_u);
        pid_n_u = swizzle.n_full_strips + rem_n;
    }
    const int32_t pid_m = static_cast<int32_t>(first_pid_m + local_m_u);
    const int32_t pid_n = static_cast<int32_t>(pid_n_u);

    // 5-instruction scalar early-out for device-side dynamic M (0 VGPR cost)
    if (d_runtime_m != nullptr) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int32_t rm = __builtin_amdgcn_readfirstlane(*d_runtime_m);
#else
        const int32_t rm = *d_runtime_m;
#endif
        if (pid_m * 128 >= rm) return;
        M = rm;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    uint32_t v_off = static_cast<uint32_t>(tid) << 4;
    uint32_t row_v_off = 0u;
    if constexpr (!A_TILED || !B_TILED) {
        row_v_off = static_cast<uint32_t>((tid >> 2) * K + (tid & 3) * 16);
    }

    const int8_t* a_tile_kt = nullptr;
    const int8_t* a_tile_kt_hi = nullptr;
    if constexpr (A_TILED) {
        a_tile_kt = a_i8 + static_cast<int64_t>(pid_m) * num_k_tiles * 8192;
    } else {
        a_tile_kt = a_i8 + static_cast<int64_t>(pid_m * 128) * K;
        a_tile_kt_hi = a_tile_kt + static_cast<int64_t>(64) * K;
    }
    const int8_t* bg_tile_kt = nullptr;
    const int8_t* bu_tile_kt = nullptr;
    if constexpr (B_TILED) {
        if constexpr (INTERLEAVED) {
            bg_tile_kt = b_i8 + static_cast<int64_t>(pid_n) * num_k_tiles * 8192;
            bu_tile_kt = bg_tile_kt + 4096;
        } else {
            const int32_t gate_n_blk = pid_n >> 1;
            const int32_t up_n_blk   = (F >> 7) + gate_n_blk;
            const int64_t half_n_off = static_cast<int64_t>(pid_n & 1) * 4096;
            bg_tile_kt =
                b_i8 + static_cast<int64_t>(gate_n_blk) * num_k_tiles * 8192 + half_n_off;
            bu_tile_kt =
                b_i8 + static_cast<int64_t>(up_n_blk) * num_k_tiles * 8192 + half_n_off;
        }
    } else {
        const int32_t gng0 = INTERLEAVED ? (pid_n * 128) : (pid_n * 64);
        const int32_t gnu0 = INTERLEAVED ? (gng0 + 64) : (F + gng0);
        bg_tile_kt = b_i8 + static_cast<int64_t>(gng0) * K;
        bu_tile_kt = b_i8 + static_cast<int64_t>(gnu0) * K;
    }

    const int32_t m_rem = M - pid_m * 128;
    auto fetch_a = [&](const int8_t* p_tile, const int8_t* p_tile_hi, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED) {
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else {
            const int32_t r0 = tid >> 2;
            v0 = (r0 < m_rem) ? *reinterpret_cast<const ulong2*>(p_tile + row_v_off)
                              : ulong2{0ULL, 0ULL};
            v1 = (r0 + 64 < m_rem) ? *reinterpret_cast<const ulong2*>(p_tile_hi + row_v_off)
                                   : ulong2{0ULL, 0ULL};
        }
    };

    auto fetch_b_gu = [&](const int8_t* pg, const int8_t* pu, ulong2& vg, ulong2& vu) __attribute__((always_inline)) {
        if constexpr (B_TILED) {
            if constexpr (INTERLEAVED) {
                vg = *reinterpret_cast<const ulong2*>(pg + v_off);
                vu = *reinterpret_cast<const ulong2*>(pg + v_off + 4096u);
            } else {
                vg = *reinterpret_cast<const ulong2*>(pg + v_off);
                vu = *reinterpret_cast<const ulong2*>(pu + v_off);
            }
        } else {
            vg = *reinterpret_cast<const ulong2*>(pg + row_v_off);
            vu = *reinterpret_cast<const ulong2*>(pu + row_v_off);
        }
    };

    // Store in reverse fetch order (bu, bg, a1, a0) so FIFO VMEM drains with a single s_wait_loadcnt 0x0.
    auto store_ab_to_lds = [&](ulong2 a0, ulong2 a1, ulong2 bg, ulong2 bu) __attribute__((always_inline)) {
        if constexpr (BOTH_PRESWIZ) {
            uint8_t* smem = reinterpret_cast<uint8_t*>(sh.main.sA);
            *reinterpret_cast<ulong2*>(smem + v_off + 12288u) = bu;
            *reinterpret_cast<ulong2*>(smem + v_off + 8192u)  = bg;
            *reinterpret_cast<ulong2*>(smem + v_off + 4096u)  = a1;
            *reinterpret_cast<ulong2*>(smem + v_off)          = a0;
        } else {
            const int32_t r0 = tid >> 2;
            const int32_t r1 = r0 + 64;
            const int32_t c0 = tid & 3;
            if constexpr (B_TILED) {
                smem_store_tile16_rt<64>(sh.main.sBu, r0, c0, bu, b_preswiz_rt);
                smem_store_tile16_rt<64>(sh.main.sBg, r0, c0, bg, b_preswiz_rt);
            } else {
                smem_store_tile16<64, false>(sh.main.sBu, r0, c0, bu);
                smem_store_tile16<64, false>(sh.main.sBg, r0, c0, bg);
            }
            if constexpr (A_TILED) {
                smem_store_tile16_rt<128>(sh.main.sA, r1, c0, a1, a_preswiz_rt);
                smem_store_tile16_rt<128>(sh.main.sA, r0, c0, a0, a_preswiz_rt);
            } else {
                smem_store_tile16<128, false>(sh.main.sA, r1, c0, a1);
                smem_store_tile16<128, false>(sh.main.sA, r0, c0, a0);
            }
        }
    };

    i32x8 acc_g[2][2];
    i32x8 acc_u[2][2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc_g[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // Prologue: load kt = 0 into 16 KiB single-stage LDS
    {
        ulong2 a0, a1, bg, bu;
        fetch_a(a_tile_kt, a_tile_kt_hi, a0, a1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b_gu(bg_tile_kt, bu_tile_kt, bg, bu);
        __builtin_amdgcn_sched_barrier(0);
        store_ab_to_lds(a0, a1, bg, bu);
    }
    lds_barrier_gfx12();

    // Keep only 2 persistent LDS read base offsets (sA_base, sB_base) across K-loop.
    uint32_t sA_base, sB_base;
    {
        const int32_t k_wave  = tid >> 5;
        const int32_t k_half  = (tid >> 4) & 1;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 32 + k_idx16;
        sA_base = static_cast<uint32_t>(rA0 * 64 + ((k_half ^ ((rA0 >> 1) & 7)) << 3));
        sB_base = static_cast<uint32_t>(rB0 * 64 + ((k_half ^ ((rB0 >> 1) & 7)) << 3));
    }

    auto load_frag = [&](uint32_t kk, Frag6& f) __attribute__((always_inline)) {
        const uint8_t* smemA  = reinterpret_cast<const uint8_t*>(sh.main.sA);
        const uint8_t* smemBg = reinterpret_cast<const uint8_t*>(sh.main.sBg);
        const uint32_t offA = sA_base ^ (kk << 4);
        const uint32_t offB = sB_base ^ (kk << 4);
        f.a0  = *reinterpret_cast<const i32x2*>(smemA  + offA);
        f.a1  = *reinterpret_cast<const i32x2*>(smemA  + offA + 1024u);
        f.bg0 = *reinterpret_cast<const i32x2*>(smemBg + offB);
        f.bg1 = *reinterpret_cast<const i32x2*>(smemBg + offB + 1024u);
        f.bu0 = *reinterpret_cast<const i32x2*>(smemBg + offB + 4096u);
        f.bu1 = *reinterpret_cast<const i32x2*>(smemBg + offB + 5120u);
    };

    auto mma_step = [&](const Frag6& f) __attribute__((always_inline)) {
        acc_g[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bg0, acc_g[0][0], false);
        acc_g[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bg1, acc_g[0][1], false);
        acc_g[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bg0, acc_g[1][0], false);
        acc_g[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bg1, acc_g[1][1], false);
        acc_u[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bu0, acc_u[0][0], false);
        acc_u[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bu1, acc_u[0][1], false);
        acc_u[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bu0, acc_u[1][0], false);
        acc_u[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bu1, acc_u[1][1], false);
    };

    // Main pipelined K-loop (kt = 0 .. num_k_tiles - 2): zero branch inside loop, 1-barrier-exposed kk=3.
    for (int32_t kt = 0; kt + 1 < num_k_tiles; ++kt) {
        ulong2 ga0, ga1, gbg, gbu;
        if constexpr (A_TILED) {
            a_tile_kt += 8192;
        } else {
            a_tile_kt += 64;
            a_tile_kt_hi += 64;
        }
        if constexpr (B_TILED) {
            bg_tile_kt += 8192;
            bu_tile_kt += 8192;
        } else {
            bg_tile_kt += 64;
            bu_tile_kt += 64;
        }
#if defined(__gfx1201__)
        if constexpr (A_TILED || B_TILED) {
            asm("" : "+v"(v_off));
        }
        if constexpr (!A_TILED || !B_TILED) {
            asm("" : "+v"(row_v_off));
        }
#endif
        fetch_a(a_tile_kt, a_tile_kt_hi, ga0, ga1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b_gu(bg_tile_kt, bu_tile_kt, gbg, gbu);
        __builtin_amdgcn_sched_barrier(0);

        // 24-VGPR ping-pong ds_load across kk=0..3
        Frag6 f0, f1;
        load_frag(0u, f0);
        __builtin_amdgcn_sched_barrier(0);

        load_frag(1u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);

        load_frag(2u, f0);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);

        load_frag(3u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);

        // Barrier #1: drains kk=3 ds_loads into f1 before overwriting sA/sBg/sBu
        lds_barrier_gfx12();
        store_ab_to_lds(ga0, ga1, gbg, gbu);
        __builtin_amdgcn_sched_barrier(0);
        // Overlap kk=3's 8 WMMAs with 4x ds_store_b128 latency
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        // Barrier #2: next_kt LDS tile ready for all waves
        lds_barrier_gfx12();
    }

    // Final K-tile (kt = num_k_tiles - 1), already staged in LDS.
    if (num_k_tiles > 0) {
        Frag6 f0, f1;
        load_frag(0u, f0);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(1u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(2u, f0);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(3u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
    }

    // Ensure all waves finish reading sA/sBg/sBu before reusing LDS for wave-private BF16x8 epilogue.
    lds_barrier_gfx12();

    // Derive epilogue wave/lane indices after K-loop so they don't occupy VGPRs across the K-loop.
    int32_t ep_tid = tid;
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("" : "+v"(ep_tid));
#endif
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane = ep_tid & 31;
    const int32_t wave_m_base = (wave_id >> 1) * 32;
    const int32_t wave_n_base = (wave_id & 1) * 32;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    // Wave-private 1 KiB LDS-staged coalesced BF16x8 (global_store_b128) epilogue.
    BF16x8 (&wave_lds)[16][4] = sh.epilogue[wave_id];
    const int32_t tile_n_base = pid_n * 64 + wave_n_base;
    const int32_t cta_m0 = pid_m * 128;
    const bool full_m_tile = (cta_m0 + 128 <= M);
    const int32_t base_vec8 = (idx16 >> 3) ^ (half << 1);
    const int32_t elem_in_vec8 = idx16 & 7;
    const int32_t read_r_off = lane >> 2;   // 0..7
    const int32_t read_c_vec8 = lane & 3;   // 0..3
    const int32_t gn_base = tile_n_base + read_c_vec8 * 8;
    const bool fast_vec8_store =
        ((ldc & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_mid_bf16) & 15ULL) == 0ULL);

    // Wave-coalesced 32-row a_scale load (1 float/lane -> broadcast via wave_lds as 2x float4)
    const int32_t gm_as = cta_m0 + wave_m_base + lane;
    const float raw_as = a_scale[(gm_as < M) ? gm_as : (M - 1)];
    const float my_a_scale = (gm_as < M) ? raw_as : 0.0f;

    // Non-unrolled wm=0..1 + wn=0..1 shift-register epilogue: consumes acc_g/acc_u[0][0] in-place (<= 128 VGPRs).
    #pragma nounroll
    for (int wm = 0; wm < 2; ++wm) {
        float* lds_as = reinterpret_cast<float*>(&wave_lds[0][0]);
        lds_as[lane] = my_a_scale;
        wave_lds_fence_gfx12();
        const float4 a0 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8);
        const float4 a1 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8 + 4);
        wave_lds_fence_gfx12();
        const float as[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};

        #pragma nounroll
        for (int wn = 0; wn < 2; ++wn) {
            const int32_t gn = tile_n_base + wn * 16 + idx16;
            const int32_t s_idx_g = INTERLEAVED ? (gn + pid_n * 64) : gn;
            const int32_t s_idx_u = INTERLEAVED ? (s_idx_g + 64) : (F + gn);
            uint16_t raw_bg = 0u;
            uint16_t raw_bu = 0u;
            if (bias != nullptr) {
                raw_bg = reinterpret_cast<const uint16_t*>(bias)[s_idx_g];
                raw_bu = reinterpret_cast<const uint16_t*>(bias)[s_idx_u];
            }
            __builtin_amdgcn_sched_barrier(0);
            const float sg = b_scale[s_idx_g];
            const float su = b_scale[s_idx_u];
            __builtin_amdgcn_sched_barrier(0);
            const float zg = __uint_as_float(static_cast<uint32_t>(raw_bg) << 16);
            const float zu = __uint_as_float(static_cast<uint32_t>(raw_bu) << 16);

            const i32x8 cg = acc_g[0][0];
            const i32x8 cu = acc_u[0][0];
            const int32_t phys_vec8 = base_vec8 ^ (wn << 1);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sm = as[r];
                const float g = round_to_bf16_f32(static_cast<float>(cg[r]) * (sm * sg) + zg);
                const float u = round_to_bf16_f32(static_cast<float>(cu[r]) * (sm * su) + zu);
                wave_lds[half * 8 + r][phys_vec8].v[elem_in_vec8] =
                    fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int r = 4; r < 8; ++r) {
                const float sm = as[r];
                const float g = round_to_bf16_f32(static_cast<float>(cg[r]) * (sm * sg) + zg);
                const float u = round_to_bf16_f32(static_cast<float>(cu[r]) * (sm * su) + zu);
                wave_lds[half * 8 + r][phys_vec8].v[elem_in_vec8] =
                    fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
            }
            acc_g[0][0] = acc_g[0][1];
            acc_u[0][0] = acc_u[0][1];
        }
        wave_lds_fence_gfx12();

        const int32_t tile_m_base = cta_m0 + wave_m_base + wm * 16;
        if (fast_vec8_store && full_m_tile) {
            __hip_bfloat16* dst_base =
                out_mid_bf16 + static_cast<int64_t>(tile_m_base + read_r_off) * ldc + gn_base;
            const u32x4 pak0 = *reinterpret_cast<const u32x4*>(&wave_lds[read_r_off][read_c_vec8]);
            const u32x4 pak1 = *reinterpret_cast<const u32x4*>(&wave_lds[8 + read_r_off][read_c_vec8 ^ 2]);
            if constexpr (NT_STORE) {
                __builtin_nontemporal_store(pak0, reinterpret_cast<u32x4*>(dst_base));
                __builtin_nontemporal_store(pak1, reinterpret_cast<u32x4*>(dst_base + ldc * 8));
            } else {
                *reinterpret_cast<u32x4*>(dst_base) = pak0;
                *reinterpret_cast<u32x4*>(dst_base + ldc * 8) = pak1;
            }
        } else {
            #pragma nounroll
            for (int p = 0; p < 2; ++p) {
                const int32_t row16 = p * 8 + read_r_off;
                const int32_t gm = tile_m_base + row16;
                if (gm < M) {
                    const int32_t col_slot = read_c_vec8 ^ (p << 1);
                    __hip_bfloat16* dst = out_mid_bf16 + static_cast<int64_t>(gm) * ldc + gn_base;
                    if (fast_vec8_store) {
                        const u32x4 pak = *reinterpret_cast<const u32x4*>(&wave_lds[row16][col_slot]);
                        if constexpr (NT_STORE) {
                            __builtin_nontemporal_store(pak, reinterpret_cast<u32x4*>(dst));
                        } else {
                            *reinterpret_cast<u32x4*>(dst) = pak;
                        }
                    } else {
                        #pragma nounroll
                        for (int i = 0; i < 8; ++i) {
                            dst[i] = wave_lds[row16][col_slot].v[i];
                        }
                    }
                }
            }
        }
        acc_g[0][0] = acc_g[1][0];
        acc_g[0][1] = acc_g[1][1];
        acc_u[0][0] = acc_u[1][0];
        acc_u[0][1] = acc_u[1][1];
        if (wm == 0) {
            wave_lds_fence_gfx12();
        }
    }
}

// Load logical 16-byte chunk at (row, k) from tiled [num_tiles, num_k_tiles, 128, 64] buffer
// (unswizzling phys_c16 + swap_lo when preswizzled == true).
__device__ __forceinline__ ulong2 load_tiled_logical16(
    const int8_t* __restrict__ base,
    int32_t row,
    int32_t k,
    int32_t num_k_tiles,
    bool preswizzled)
{
    const int32_t r_blk = row >> 7;
    const int32_t r_in  = row & 127;
    const int32_t kb    = k >> 6;
    const int32_t c16   = (k & 63) >> 4;
    const int32_t phys_c16 = preswizzled ? (c16 ^ ((r_in >> 2) & 3)) : c16;
    const int64_t off =
        (static_cast<int64_t>(r_blk) * num_k_tiles + kb) * (128LL * 64LL) +
        r_in * 64 + (phys_c16 << 4);
    const ulong2 raw = *reinterpret_cast<const ulong2*>(base + off);
    if (preswizzled && ((r_in >> 1) & 1)) {
        return ulong2{raw.y, raw.x};
    }
    return raw;
}

__device__ __forceinline__ int8_t load_i8_elem(
    const int8_t* __restrict__ ptr,
    int32_t row,
    int32_t col,
    int32_t K,
    int32_t num_k_tiles,
    bool tiled,
    bool preswizzled)
{
    if (tiled) {
        const int32_t r_blk = row >> 7;
        const int32_t r_in  = row & 127;
        const int32_t k_blk = col >> 6;
        const int32_t k_in  = col & 63;
        const int32_t logical_k8 = k_in >> 3;
        const int32_t phys_k8 = preswizzled ? (logical_k8 ^ ((r_in >> 1) & 7)) : logical_k8;
        const int64_t off =
            (static_cast<int64_t>(r_blk) * num_k_tiles + k_blk) * (128LL * 64LL) +
            r_in * 64 + (phys_k8 << 3) + (k_in & 7);
        return ptr[off];
    }
    return ptr[static_cast<int64_t>(row) * K + col];
}

__device__ __forceinline__ int32_t wave32_sum_i32_dpp(int32_t sum) {
    sum += __builtin_amdgcn_mov_dpp(sum, 0xB1, 0xf, 0xf, true);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x4E, 0xf, 0xf, true);
    uint32_t u = static_cast<uint32_t>(sum);
    sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = static_cast<uint32_t>(sum);
    sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    u = static_cast<uint32_t>(sum);
    sum += static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return sum;
}

__device__ __forceinline__ int32_t sdot4_u64_pair(uint64_t a, uint64_t b, int32_t acc) {
    const int32_t a_lo = static_cast<int32_t>(a & 0xFFFFFFFFULL);
    const int32_t a_hi = static_cast<int32_t>(a >> 32);
    const int32_t b_lo = static_cast<int32_t>(b & 0xFFFFFFFFULL);
    const int32_t b_hi = static_cast<int32_t>(b >> 32);
    acc = __builtin_amdgcn_sudot4(true, a_lo, true, b_lo, acc, false);
    acc = __builtin_amdgcn_sudot4(true, a_hi, true, b_hi, acc, false);
    return acc;
}

// Clean Wave32 DPP/sdot4 fallback for M <= 8 or unaligned F/K.
// Honors a_tiled, b_tiled, a_preswizzled, b_preswizzled, and custom out_row_stride_elems (ldc).
__global__ __launch_bounds__(256)
void gemm_i8_paired_swiglu_fallback_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    int64_t ldc,
    bool a_tiled,
    bool b_tiled,
    bool a_preswizzled,
    bool b_preswizzled,
    bool interleaved_gate_up,
    const int32_t* __restrict__ d_runtime_m)
{
    if (d_runtime_m != nullptr) {
        M = *d_runtime_m;
    }
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t m  = static_cast<int32_t>(blockIdx.y);
    const int32_t fn = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (m >= M || fn >= F) return;

    const int32_t num_k_tiles = (K + 63) >> 6;
    const int32_t g_row = interleaved_gate_up ? (((fn >> 6) << 7) | (fn & 63)) : fn;
    const int32_t u_row = interleaved_gate_up ? (g_row + 64) : (F + fn);

    int32_t acc_g = 0;
    int32_t acc_u = 0;
    const bool aligned16 = ((K & 15) == 0) &&
                           (a_tiled || ((reinterpret_cast<uintptr_t>(a_i8) & 15ULL) == 0ULL)) &&
                           (b_tiled || ((reinterpret_cast<uintptr_t>(b_i8) & 15ULL) == 0ULL));
    if (aligned16) {
        const int8_t* a_row  = a_i8 + static_cast<int64_t>(m) * K;
        const int8_t* bg_row = b_i8 + static_cast<int64_t>(g_row) * K;
        const int8_t* bu_row = b_i8 + static_cast<int64_t>(u_row) * K;
        for (int32_t k = lane * 16; k < K; k += 32 * 16) {
            const ulong2 va = a_tiled
                ? load_tiled_logical16(a_i8, m, k, num_k_tiles, a_preswizzled)
                : *reinterpret_cast<const ulong2*>(a_row + k);
            const ulong2 vbg = b_tiled
                ? load_tiled_logical16(b_i8, g_row, k, num_k_tiles, b_preswizzled)
                : *reinterpret_cast<const ulong2*>(bg_row + k);
            const ulong2 vbu = b_tiled
                ? load_tiled_logical16(b_i8, u_row, k, num_k_tiles, b_preswizzled)
                : *reinterpret_cast<const ulong2*>(bu_row + k);
            acc_g = sdot4_u64_pair(va.x, vbg.x, acc_g);
            acc_g = sdot4_u64_pair(va.y, vbg.y, acc_g);
            acc_u = sdot4_u64_pair(va.x, vbu.x, acc_u);
            acc_u = sdot4_u64_pair(va.y, vbu.y, acc_u);
        }
    } else {
        for (int32_t k = lane; k < K; k += 32) {
            const int32_t av  = static_cast<int32_t>(load_i8_elem(a_i8, m, k, K, num_k_tiles, a_tiled, a_preswizzled));
            const int32_t bgv = static_cast<int32_t>(load_i8_elem(b_i8, g_row, k, K, num_k_tiles, b_tiled, b_preswizzled));
            const int32_t buv = static_cast<int32_t>(load_i8_elem(b_i8, u_row, k, K, num_k_tiles, b_tiled, b_preswizzled));
            acc_g += av * bgv;
            acc_u += av * buv;
        }
    }
    acc_g = wave32_sum_i32_dpp(acc_g);
    acc_u = wave32_sum_i32_dpp(acc_u);

    if (lane == 0) {
        const float as = a_scale[m];
        const float bzg = (bias != nullptr) ? __bfloat162float(bias[g_row]) : 0.0f;
        const float bzu = (bias != nullptr) ? __bfloat162float(bias[u_row]) : 0.0f;
        const float g = round_to_bf16_f32(static_cast<float>(acc_g) * (as * b_scale[g_row]) + bzg);
        const float u = round_to_bf16_f32(static_cast<float>(acc_u) * (as * b_scale[u_row]) + bzu);
        out_mid_bf16[static_cast<int64_t>(m) * ldc + fn] =
            fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
    }
}

// W0-A: Direct row-major [2*F, K] -> 64-row interleaved [Gate_64, Up_64] B-tiled repack.
template <bool PRESWIZZLE>
__global__ __launch_bounds__(256)
void repack_weight_i8_paired_interleaved_kernel(
    const int8_t* __restrict__ w_rowmajor,
    int8_t* __restrict__ w_tiled,
    int32_t F,
    int32_t K,
    int32_t num_k_tiles)
{
    const int32_t n_blk = static_cast<int32_t>(blockIdx.y); // 0 .. F/64 - 1
    const int32_t k_blk = static_cast<int32_t>(blockIdx.x);
    const int64_t tile_base =
        (static_cast<int64_t>(n_blk) * num_k_tiles + k_blk) * (128LL * 64LL);
    ulong2* __restrict__ dst16 = reinterpret_cast<ulong2*>(w_tiled + tile_base);

    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t lin16 = static_cast<int32_t>(threadIdx.x) + p * 256; // 0..511
        const int32_t r = lin16 >> 2;  // 0..127: 0..63 = Gate, 64..127 = Up
        const int32_t c16 = lin16 & 3; // 0..3
        const int32_t src_row = (r < 64) ? (n_blk * 64 + r) : (F + n_blk * 64 + (r - 64));
        const int32_t gk = k_blk * 64 + c16 * 16;
        ulong2 val{0ULL, 0ULL};
        if (src_row < 2 * F && gk + 16 <= K) {
            val = *reinterpret_cast<const ulong2*>(w_rowmajor + static_cast<int64_t>(src_row) * K + gk);
        } else if (src_row < 2 * F) {
            int8_t tmp[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                tmp[i] = (gk + i < K) ? w_rowmajor[static_cast<int64_t>(src_row) * K + gk + i] : int8_t(0);
            }
            val = *reinterpret_cast<const ulong2*>(tmp);
        }
        if constexpr (PRESWIZZLE) {
            const int32_t phys_c16 = c16 ^ ((r >> 2) & 3);
            const int32_t swap_lo = (r >> 1) & 1;
            const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
            dst16[r * 4 + phys_c16] = sv;
        } else {
            dst16[lin16] = val;
        }
    }
}

// W0-A: Zero-scratch in-place B-tiled [Gate_F, Up_F] <-> [Gate_64, Up_64] riffle permutation.
// Grid: (num_k_tiles, 4), Block: 64 -> each CTA owns 1024 B slice of the 4096 B half-tile.
__global__ __launch_bounds__(64)
void interleave_btiled_gate_up_64_inplace_kernel(
    int8_t* __restrict__ w_tiled,
    int32_t G,
    int32_t num_k_tiles,
    bool inverse)
{
    const int32_t kb = static_cast<int32_t>(blockIdx.x);
    const int32_t slice = static_cast<int32_t>(blockIdx.y); // 0..3
    const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..63
    const int32_t byte_in_half = (slice * 64 + tid) * 16;    // 0..4080
    const int32_t total_halves = 2 * G;

    // Up to 2048 half-tiles (F <= 65536)
    __shared__ uint32_t visited[64];
    visited[tid] = 0u;
    lds_barrier_gfx12();

    auto half_ptr = [&](int32_t h_idx) __attribute__((always_inline)) -> ulong2* {
        const int64_t off =
            (static_cast<int64_t>(h_idx >> 1) * num_k_tiles + kb) * 8192LL +
            static_cast<int64_t>(h_idx & 1) * 4096LL + byte_in_half;
        return reinterpret_cast<ulong2*>(w_tiled + off);
    };
    // prev_idx(cur) returns the source index whose value moves into cur.
    auto prev_idx = [&](int32_t cur) __attribute__((always_inline)) -> int32_t {
        if (!inverse) {
            // Forward: dst = (src < G) ? 2*src : 2*(src-G)+1 => src = (cur&1)==0 ? cur>>1 : G+(cur>>1)
            return ((cur & 1) == 0) ? (cur >> 1) : (G + (cur >> 1));
        } else {
            // Inverse: dst = (src&1)==0 ? src>>1 : G+(src>>1) => src = (cur < G) ? 2*cur : 2*(cur-G)+1
            return (cur < G) ? (cur << 1) : (((cur - G) << 1) | 1);
        }
    };

    for (int32_t start = 0; start < total_halves; ++start) {
        if ((visited[start >> 5] >> (start & 31)) & 1u) continue;
        const int32_t p0 = prev_idx(start);
        if (p0 == start) {
            if (tid == 0) visited[start >> 5] |= (1u << (start & 31));
            lds_barrier_gfx12();
            continue;
        }
        const ulong2 saved = *half_ptr(start);
        int32_t cur = start;
        for (;;) {
            if (tid == 0) visited[cur >> 5] |= (1u << (cur & 31));
            const int32_t prev = prev_idx(cur);
            if (prev == start) {
                *half_ptr(cur) = saved;
                break;
            }
            *half_ptr(cur) = *half_ptr(prev);
            cur = prev;
        }
        lds_barrier_gfx12();
    }
}

// W0-A: Zero-scratch in-place row de-interleave [Gate_64, Up_64] -> [Gate_F, Up_F] for BF16 [M, ldc].
// 1 Wave32 per row (8 rows per 256-thread CTA); each lane handles 4 B (2 BF16) of a 128 B (64 BF16) block.
__global__ __launch_bounds__(256)
void deinterleave_bf16_rows_64_inplace_kernel(
    __hip_bfloat16* __restrict__ buf,
    int32_t M,
    int32_t G,
    int64_t ldc)
{
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t m = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (m >= M) return;

    const int32_t total_blocks = 2 * G;
    __shared__ uint32_t visited[8][64]; // up to 2048 blocks (F <= 65536)
    visited[wave_id][lane] = 0u;
    visited[wave_id][lane + 32] = 0u;
    wave_lds_fence_gfx12();

    uint32_t* row_u32 = reinterpret_cast<uint32_t*>(buf + static_cast<int64_t>(m) * ldc);
    auto prev_idx = [&](int32_t cur) __attribute__((always_inline)) -> int32_t {
        // Inverse riffle: dst[cur] = src[prev], where src is [Gate_64, Up_64] and dst is [Gate_F, Up_F].
        return (cur < G) ? (cur << 1) : (((cur - G) << 1) | 1);
    };

    for (int32_t start = 0; start < total_blocks; ++start) {
        if ((visited[wave_id][start >> 5] >> (start & 31)) & 1u) continue;
        const int32_t p0 = prev_idx(start);
        if (p0 == start) {
            if (lane == 0) visited[wave_id][start >> 5] |= (1u << (start & 31));
            wave_lds_fence_gfx12();
            continue;
        }
        const uint32_t saved = row_u32[start * 32 + lane];
        int32_t cur = start;
        for (;;) {
            if (lane == 0) visited[wave_id][cur >> 5] |= (1u << (cur & 31));
            const int32_t prev = prev_idx(cur);
            if (prev == start) {
                row_u32[cur * 32 + lane] = saved;
                break;
            }
            row_u32[cur * 32 + lane] = row_u32[prev * 32 + lane];
            cur = prev;
        }
        wave_lds_fence_gfx12();
    }
}

// W0-A: Zero-scratch in-place 1D [Gate_F, Up_F] <-> [Gate_64, Up_64] permutation for scale [2*F] and bias [2*F].
__global__ __launch_bounds__(64)
void interleave_1d_gate_up_64_inplace_kernel(
    float* __restrict__ scale_opt,
    __hip_bfloat16* __restrict__ bias_opt,
    int32_t G,
    bool inverse)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..63
    const int32_t total_blocks = 2 * G;
    __shared__ uint32_t visited[64];
    visited[tid] = 0u;
    lds_barrier_gfx12();

    auto prev_idx = [&](int32_t cur) __attribute__((always_inline)) -> int32_t {
        if (!inverse) {
            return ((cur & 1) == 0) ? (cur >> 1) : (G + (cur >> 1));
        } else {
            return (cur < G) ? (cur << 1) : (((cur - G) << 1) | 1);
        }
    };

    for (int32_t start = 0; start < total_blocks; ++start) {
        if ((visited[start >> 5] >> (start & 31)) & 1u) continue;
        const int32_t p0 = prev_idx(start);
        if (p0 == start) {
            if (tid == 0) visited[start >> 5] |= (1u << (start & 31));
            lds_barrier_gfx12();
            continue;
        }
        const float saved_s = scale_opt ? scale_opt[start * 64 + tid] : 0.0f;
        const __hip_bfloat16 saved_b = bias_opt ? bias_opt[start * 64 + tid] : __hip_bfloat16{};
        int32_t cur = start;
        for (;;) {
            if (tid == 0) visited[cur >> 5] |= (1u << (cur & 31));
            const int32_t prev = prev_idx(cur);
            if (prev == start) {
                if (scale_opt) scale_opt[cur * 64 + tid] = saved_s;
                if (bias_opt) bias_opt[cur * 64 + tid] = saved_b;
                break;
            }
            if (scale_opt) scale_opt[cur * 64 + tid] = scale_opt[prev * 64 + tid];
            if (bias_opt) bias_opt[cur * 64 + tid] = bias_opt[prev * 64 + tid];
            cur = prev;
        }
        lds_barrier_gfx12();
    }
}

} // namespace

void launch_repack_weight_i8_paired_interleaved(
    const int8_t* w_rowmajor,
    int8_t* w_tiled_interleaved,
    int32_t N, int32_t K, hipStream_t stream,
    bool preswizzle)
{
    if (!w_rowmajor || !w_tiled_interleaved || N <= 0 || K <= 0 || (N & 127) != 0) {
        return;
    }
    const int32_t F = N >> 1;
    if ((F & 63) != 0) return;
    const int32_t num_n_tiles = F / 64;
    const int32_t num_k_tiles = (K + kTileK - 1) / kTileK;
    const dim3 grid(static_cast<uint32_t>(num_k_tiles), static_cast<uint32_t>(num_n_tiles), 1);
    if (preswizzle) {
        hipLaunchKernelGGL((repack_weight_i8_paired_interleaved_kernel<true>), grid, dim3(256), 0, stream,
                           w_rowmajor, w_tiled_interleaved, F, K, num_k_tiles);
    } else {
        hipLaunchKernelGGL((repack_weight_i8_paired_interleaved_kernel<false>), grid, dim3(256), 0, stream,
                           w_rowmajor, w_tiled_interleaved, F, K, num_k_tiles);
    }
}

void launch_interleave_btiled_gate_up_64_inplace(
    int8_t* w_tiled,
    int32_t N, int32_t K, bool inverse, hipStream_t stream,
    float* scale_opt,
    __hip_bfloat16* bias_opt)
{
    if (!w_tiled || N <= 0 || K <= 0 || (N & 255) != 0 || (K & 63) != 0) {
        return;
    }
    const int32_t F = N >> 1;
    const int32_t G = F >> 6;
    if (G <= 1 || G > 1024) return;
    const int32_t num_k_tiles = K >> 6;
    const dim3 grid(static_cast<uint32_t>(num_k_tiles), 4u, 1u);
    hipLaunchKernelGGL(interleave_btiled_gate_up_64_inplace_kernel, grid, dim3(64), 0, stream,
                       w_tiled, G, num_k_tiles, inverse);
    if (scale_opt != nullptr || bias_opt != nullptr) {
        hipLaunchKernelGGL(interleave_1d_gate_up_64_inplace_kernel, dim3(1u), dim3(64), 0, stream,
                           scale_opt, bias_opt, G, inverse);
    }
}

void launch_deinterleave_bf16_rows_64_inplace(
    __hip_bfloat16* buf_bf16,
    int32_t M, int32_t F, int64_t row_stride_elems, hipStream_t stream)
{
    if (!buf_bf16 || M <= 0 || F <= 0 || (F & 127) != 0) {
        return;
    }
    const int32_t G = F >> 6;
    if (G <= 1 || G > 1024) return;
    const int64_t ldc = (row_stride_elems > 0) ? row_stride_elems : static_cast<int64_t>(2 * F);
    const dim3 grid(static_cast<uint32_t>((M + 7) / 8), 1u, 1u);
    hipLaunchKernelGGL(deinterleave_bf16_rows_64_inplace_kernel, grid, dim3(256), 0, stream,
                       buf_bf16, M, G, ldc);
}

void launch_gemm_i8_paired_swiglu_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w_gate_up,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    bool a_preswizzled,
    int64_t out_row_stride_elems,
    bool interleaved_gate_up,
    const int32_t* d_runtime_m,
    bool nt_store_out)
{
    if (M <= 0 || w_gate_up.N <= 0 || (w_gate_up.N & 1) != 0 || w_gate_up.K <= 0 ||
        a_i8 == nullptr || w_gate_up.qdata == nullptr || a_scale_f32 == nullptr ||
        w_gate_up.scale == nullptr || out_mid_bf16 == nullptr) {
        return;
    }

    const int32_t F = w_gate_up.N >> 1;
    const int32_t K = w_gate_up.K;
    const int64_t ldc = (out_row_stride_elems > 0) ? out_row_stride_elems : static_cast<int64_t>(F);
    const bool k_aligned64 = ((K & 63) == 0);
    const bool a_tiled_eff = a_tiled && k_aligned64;
    const bool a_preswiz_eff = a_tiled_eff && a_preswizzled;
    const bool b_preswiz_eff = w_gate_up.weight_tiled && w_gate_up.weight_preswizzled;

    if (M > 8 && (F & 127) == 0 && k_aligned64) {
        const int32_t grid_m = (M + kTileM - 1) / kTileM;
        const int32_t grid_n = F / kTileN;
        const int32_t num_k_tiles = K / kTileK;
        const dim3 grid(static_cast<uint32_t>(grid_m * grid_n));
        const dim3 block(256);

        int32_t group_m = 8;
        if (grid_m >= 32 && grid_n >= 64) {
            group_m = std::min<int32_t>(64, grid_m);
            const int32_t rem64 = grid_m % group_m;
            if (rem64 > 0 && rem64 < 16) {
                int32_t chosen = 0;
                for (int32_t cand : {48, 32}) {
                    if (cand <= grid_m) {
                        const int32_t r = grid_m % cand;
                        if (r == 0 || r >= 16) {
                            chosen = cand;
                            break;
                        }
                    }
                }
                if (chosen > 0) {
                    group_m = chosen;
                } else {
                    const int32_t n_groups = (grid_m + 63) / 64;
                    const int32_t balanced = (grid_m + n_groups - 1) / n_groups;
                    const int32_t r_bal = grid_m % balanced;
                    if (balanced >= 32 && balanced <= 64 && (r_bal == 0 || r_bal >= 16)) {
                        group_m = balanced;
                    }
                }
            }
        }
        if (group_m > grid_m) {
            group_m = grid_m;
        }
        const int32_t rem_m_raw = grid_m % group_m;
        const int32_t tail_group_m = (rem_m_raw == 0) ? group_m : rem_m_raw;

        PairedSwizzleDesc swizzle{};
        swizzle.fd_group = FastDivmod::make(static_cast<uint32_t>(group_m * grid_n));
        swizzle.fd_gm = FastDivmod::make(static_cast<uint32_t>(group_m));
        swizzle.fd_tail_gm = FastDivmod::make(static_cast<uint32_t>(tail_group_m));
        swizzle.group_m = static_cast<uint32_t>(group_m);
        // W0-A: Lower N-strip threshold from 24576 to 12288 on F (so F=14336 enables 4-wide N-strips)
        swizzle.n_full_strips = (F >= 12288 && grid_n >= 4) ? (static_cast<uint32_t>(grid_n) & ~3u) : 0u;

        auto launch_wmma = [&]<bool ILV, bool NT>() {
            if (a_tiled_eff && w_gate_up.weight_tiled) {
                if (a_preswiz_eff && b_preswiz_eff) {
                    hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_kernel<true, true, true, ILV, NT>), grid, block, 0, stream,
                        a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                        M, F, K, ldc, grid_m, num_k_tiles, swizzle, true, true, d_runtime_m);
                } else {
                    hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_kernel<true, true, false, ILV, NT>), grid, block, 0, stream,
                        a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                        M, F, K, ldc, grid_m, num_k_tiles, swizzle, a_preswiz_eff, b_preswiz_eff, d_runtime_m);
                }
            } else if (!a_tiled_eff && w_gate_up.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_kernel<false, true, false, ILV, false>), grid, block, 0, stream,
                    a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                    M, F, K, ldc, grid_m, num_k_tiles, swizzle, false, b_preswiz_eff, d_runtime_m);
            } else if (a_tiled_eff && !w_gate_up.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_kernel<true, false, false, ILV, false>), grid, block, 0, stream,
                    a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                    M, F, K, ldc, grid_m, num_k_tiles, swizzle, a_preswiz_eff, false, d_runtime_m);
            } else {
                hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_kernel<false, false, false, ILV, false>), grid, block, 0, stream,
                    a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                    M, F, K, ldc, grid_m, num_k_tiles, swizzle, false, false, d_runtime_m);
            }
        };
        if (interleaved_gate_up) {
            if (nt_store_out) {
                launch_wmma.template operator()<true, true>();
            } else {
                launch_wmma.template operator()<true, false>();
            }
        } else {
            if (nt_store_out) {
                launch_wmma.template operator()<false, true>();
            } else {
                launch_wmma.template operator()<false, false>();
            }
        }
        return;
    }

    const dim3 fb_grid(static_cast<uint32_t>((F + 7) / 8), static_cast<uint32_t>(M));
    hipLaunchKernelGGL(gemm_i8_paired_swiglu_fallback_kernel, fb_grid, dim3(256), 0, stream,
        a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
        M, F, K, ldc, a_tiled_eff, w_gate_up.weight_tiled, a_preswiz_eff, b_preswiz_eff,
        interleaved_gate_up, d_runtime_m);
}

namespace {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));

union PairedSwigluLoraShared {
    struct {
        alignas(16) uint64_t sA[128][8];  // 8,192 B
        alignas(16) uint64_t sBg[64][8];  // 4,096 B
        alignas(16) uint64_t sBu[64][8];  // 4,096 B
    } main;                               // = 16,384 B EXACT
    struct {
        alignas(16) __bf16 sTmp[128][16];   // 4,096 B: retired-LDS LoRA tmp[BM=128, BR=16]
        alignas(16) __bf16 sLoraB[128][16]; // 4,096 B: [0..63]=Gate B, [64..127]=Up B (<= 8 KiB total)
    } lora;
    alignas(16) BF16x8 epilogue[8][16][4];  // 8 waves * [16 rows][32 BF16] = 8,192 B
};
static_assert(sizeof(PairedSwigluLoraShared) == 16384, "PairedSwigluLoraShared must be 16384 B");
static_assert(sizeof(PairedSwigluLoraShared::lora) == 8192, "PairedSwigluLoraShared::lora must be 8192 B");

// Standalone Paired Gate+Up INT8 WMMA 128x64x64 + retired-LDS Multi-LoRA Stage 2 + SwiGLU kernel.
// Appended separately so existing no-LoRA kernels are untouched.
template <bool A_TILED, bool B_TILED, bool BOTH_PRESWIZ, bool INTERLEAVED = false, bool NT_STORE = false>
__global__ R9700_LAUNCH_BOUNDS_W12
void gemm_i8_paired_swiglu_128x64x64_lora_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    PairedSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    const int32_t* __restrict__ d_runtime_m,
    PairedSwiGluLoraDesc lora_desc)
{
    __shared__ PairedSwigluLoraShared sh;

    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    uint32_t group_id = 0u, pid_in_group = 0u;
    swizzle.fd_group.divmod(pid, group_id, pid_in_group);
    const uint32_t first_pid_m = group_id * swizzle.group_m;
    const uint32_t rem_m = static_cast<uint32_t>(grid_m) - first_pid_m;
    const FastDivmod fd_m = (rem_m < swizzle.group_m) ? swizzle.fd_tail_gm : swizzle.fd_gm;
    const uint32_t full_strip_pids = fd_m.d * swizzle.n_full_strips;
    uint32_t pid_n_u = 0u, local_m_u = 0u;
    if (pid_in_group < full_strip_pids) {
        uint32_t strip_id = 0u;
        fd_m.divmod(pid_in_group >> 2u, strip_id, local_m_u);
        pid_n_u = (strip_id << 2u) | (pid_in_group & 3u);
    } else {
        uint32_t rem_n = 0u;
        fd_m.divmod(pid_in_group - full_strip_pids, rem_n, local_m_u);
        pid_n_u = swizzle.n_full_strips + rem_n;
    }
    const int32_t pid_m = static_cast<int32_t>(first_pid_m + local_m_u);
    const int32_t pid_n = static_cast<int32_t>(pid_n_u);

    if (d_runtime_m != nullptr) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int32_t rm = __builtin_amdgcn_readfirstlane(*d_runtime_m);
#else
        const int32_t rm = *d_runtime_m;
#endif
        if (pid_m * 128 >= rm) return;
        M = rm;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    uint32_t v_off = static_cast<uint32_t>(tid) << 4;
    uint32_t row_v_off = 0u;
    if constexpr (!A_TILED || !B_TILED) {
        row_v_off = static_cast<uint32_t>((tid >> 2) * K + (tid & 3) * 16);
    }

    const int8_t* a_tile_kt = nullptr;
    const int8_t* a_tile_kt_hi = nullptr;
    if constexpr (A_TILED) {
        a_tile_kt = a_i8 + static_cast<int64_t>(pid_m) * num_k_tiles * 8192;
    } else {
        a_tile_kt = a_i8 + static_cast<int64_t>(pid_m * 128) * K;
        a_tile_kt_hi = a_tile_kt + static_cast<int64_t>(64) * K;
    }
    const int8_t* bg_tile_kt = nullptr;
    const int8_t* bu_tile_kt = nullptr;
    if constexpr (B_TILED) {
        if constexpr (INTERLEAVED) {
            bg_tile_kt = b_i8 + static_cast<int64_t>(pid_n) * num_k_tiles * 8192;
            bu_tile_kt = bg_tile_kt + 4096;
        } else {
            const int32_t gate_n_blk = pid_n >> 1;
            const int32_t up_n_blk   = (F >> 7) + gate_n_blk;
            const int64_t half_n_off = static_cast<int64_t>(pid_n & 1) * 4096;
            bg_tile_kt =
                b_i8 + static_cast<int64_t>(gate_n_blk) * num_k_tiles * 8192 + half_n_off;
            bu_tile_kt =
                b_i8 + static_cast<int64_t>(up_n_blk) * num_k_tiles * 8192 + half_n_off;
        }
    } else {
        const int32_t gng0 = INTERLEAVED ? (pid_n * 128) : (pid_n * 64);
        const int32_t gnu0 = INTERLEAVED ? (gng0 + 64) : (F + gng0);
        bg_tile_kt = b_i8 + static_cast<int64_t>(gng0) * K;
        bu_tile_kt = b_i8 + static_cast<int64_t>(gnu0) * K;
    }

    const int32_t m_rem = M - pid_m * 128;
    auto fetch_a = [&](const int8_t* p_tile, const int8_t* p_tile_hi, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED) {
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else {
            const int32_t r0 = tid >> 2;
            v0 = (r0 < m_rem) ? *reinterpret_cast<const ulong2*>(p_tile + row_v_off)
                              : ulong2{0ULL, 0ULL};
            v1 = (r0 + 64 < m_rem) ? *reinterpret_cast<const ulong2*>(p_tile_hi + row_v_off)
                                   : ulong2{0ULL, 0ULL};
        }
    };

    auto fetch_b_gu = [&](const int8_t* pg, const int8_t* pu, ulong2& vg, ulong2& vu) __attribute__((always_inline)) {
        if constexpr (B_TILED) {
            if constexpr (INTERLEAVED) {
                vg = *reinterpret_cast<const ulong2*>(pg + v_off);
                vu = *reinterpret_cast<const ulong2*>(pg + v_off + 4096u);
            } else {
                vg = *reinterpret_cast<const ulong2*>(pg + v_off);
                vu = *reinterpret_cast<const ulong2*>(pu + v_off);
            }
        } else {
            vg = *reinterpret_cast<const ulong2*>(pg + row_v_off);
            vu = *reinterpret_cast<const ulong2*>(pu + row_v_off);
        }
    };

    auto store_ab_to_lds = [&](ulong2 a0, ulong2 a1, ulong2 bg, ulong2 bu) __attribute__((always_inline)) {
        if constexpr (BOTH_PRESWIZ) {
            uint8_t* smem = reinterpret_cast<uint8_t*>(sh.main.sA);
            *reinterpret_cast<ulong2*>(smem + v_off + 12288u) = bu;
            *reinterpret_cast<ulong2*>(smem + v_off + 8192u)  = bg;
            *reinterpret_cast<ulong2*>(smem + v_off + 4096u)  = a1;
            *reinterpret_cast<ulong2*>(smem + v_off)          = a0;
        } else {
            const int32_t r0 = tid >> 2;
            const int32_t r1 = r0 + 64;
            const int32_t c0 = tid & 3;
            if constexpr (B_TILED) {
                smem_store_tile16_rt<64>(sh.main.sBu, r0, c0, bu, b_preswiz_rt);
                smem_store_tile16_rt<64>(sh.main.sBg, r0, c0, bg, b_preswiz_rt);
            } else {
                smem_store_tile16<64, false>(sh.main.sBu, r0, c0, bu);
                smem_store_tile16<64, false>(sh.main.sBg, r0, c0, bg);
            }
            if constexpr (A_TILED) {
                smem_store_tile16_rt<128>(sh.main.sA, r1, c0, a1, a_preswiz_rt);
                smem_store_tile16_rt<128>(sh.main.sA, r0, c0, a0, a_preswiz_rt);
            } else {
                smem_store_tile16<128, false>(sh.main.sA, r1, c0, a1);
                smem_store_tile16<128, false>(sh.main.sA, r0, c0, a0);
            }
        }
    };

    i32x8 acc_g[2][2];
    i32x8 acc_u[2][2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc_g[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    {
        ulong2 a0, a1, bg, bu;
        fetch_a(a_tile_kt, a_tile_kt_hi, a0, a1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b_gu(bg_tile_kt, bu_tile_kt, bg, bu);
        __builtin_amdgcn_sched_barrier(0);
        store_ab_to_lds(a0, a1, bg, bu);
    }
    lds_barrier_gfx12();

    uint32_t sA_base, sB_base;
    {
        const int32_t k_wave  = tid >> 5;
        const int32_t k_half  = (tid >> 4) & 1;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 32 + k_idx16;
        sA_base = static_cast<uint32_t>(rA0 * 64 + ((k_half ^ ((rA0 >> 1) & 7)) << 3));
        sB_base = static_cast<uint32_t>(rB0 * 64 + ((k_half ^ ((rB0 >> 1) & 7)) << 3));
    }

    auto load_frag = [&](uint32_t kk, Frag6& f) __attribute__((always_inline)) {
        const uint8_t* smemA  = reinterpret_cast<const uint8_t*>(sh.main.sA);
        const uint8_t* smemBg = reinterpret_cast<const uint8_t*>(sh.main.sBg);
        const uint32_t offA = sA_base ^ (kk << 4);
        const uint32_t offB = sB_base ^ (kk << 4);
        f.a0  = *reinterpret_cast<const i32x2*>(smemA  + offA);
        f.a1  = *reinterpret_cast<const i32x2*>(smemA  + offA + 1024u);
        f.bg0 = *reinterpret_cast<const i32x2*>(smemBg + offB);
        f.bg1 = *reinterpret_cast<const i32x2*>(smemBg + offB + 1024u);
        f.bu0 = *reinterpret_cast<const i32x2*>(smemBg + offB + 4096u);
        f.bu1 = *reinterpret_cast<const i32x2*>(smemBg + offB + 5120u);
    };

    auto mma_step = [&](const Frag6& f) __attribute__((always_inline)) {
        acc_g[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bg0, acc_g[0][0], false);
        acc_g[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bg1, acc_g[0][1], false);
        acc_g[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bg0, acc_g[1][0], false);
        acc_g[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bg1, acc_g[1][1], false);
        acc_u[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bu0, acc_u[0][0], false);
        acc_u[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bu1, acc_u[0][1], false);
        acc_u[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bu0, acc_u[1][0], false);
        acc_u[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bu1, acc_u[1][1], false);
    };

    for (int32_t kt = 0; kt + 1 < num_k_tiles; ++kt) {
        ulong2 ga0, ga1, gbg, gbu;
        if constexpr (A_TILED) {
            a_tile_kt += 8192;
        } else {
            a_tile_kt += 64;
            a_tile_kt_hi += 64;
        }
        if constexpr (B_TILED) {
            bg_tile_kt += 8192;
            bu_tile_kt += 8192;
        } else {
            bg_tile_kt += 64;
            bu_tile_kt += 64;
        }
#if defined(__gfx1201__)
        if constexpr (A_TILED || B_TILED) {
            asm("" : "+v"(v_off));
        }
        if constexpr (!A_TILED || !B_TILED) {
            asm("" : "+v"(row_v_off));
        }
#endif
        fetch_a(a_tile_kt, a_tile_kt_hi, ga0, ga1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b_gu(bg_tile_kt, bu_tile_kt, gbg, gbu);
        __builtin_amdgcn_sched_barrier(0);

        Frag6 f0, f1;
        load_frag(0u, f0);
        __builtin_amdgcn_sched_barrier(0);

        load_frag(1u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);

        load_frag(2u, f0);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);

        load_frag(3u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);

        lds_barrier_gfx12();
        store_ab_to_lds(ga0, ga1, gbg, gbu);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        lds_barrier_gfx12();
    }

    if (num_k_tiles > 0) {
        Frag6 f0, f1;
        load_frag(0u, f0);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(1u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(2u, f0);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(3u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
    }

    // Retire sA/sBg/sBu before reusing LDS for dequant a_scale broadcast + LoRA Stage 2 + epilogue.
    lds_barrier_gfx12();

    int32_t ep_tid = tid;
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("" : "+v"(ep_tid));
#endif
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane = ep_tid & 31;
    const int32_t wave_m_base = (wave_id >> 1) * 32;
    const int32_t wave_n_base = (wave_id & 1) * 32;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    BF16x8 (&wave_lds)[16][4] = sh.epilogue[wave_id];
    const int32_t tile_n_base = pid_n * 64 + wave_n_base;
    const int32_t cta_m0 = pid_m * 128;
    const bool has_bias = (bias != nullptr);
    const uint16_t* const bias_u16 = has_bias
        ? reinterpret_cast<const uint16_t*>(bias)
        : reinterpret_cast<const uint16_t*>(b_scale);

    // Step 1: Dequantize acc_g/acc_u -> FP32 facc_g/facc_u in-place (reusing the 64 accumulator VGPRs).
    f32x8 facc_g[2][2];
    f32x8 facc_u[2][2];
    {
        const int32_t gm_as = cta_m0 + wave_m_base + lane;
        const float raw_as = a_scale[(gm_as < M) ? gm_as : (M - 1)];
        const float my_a_scale = (gm_as < M) ? raw_as : 0.0f;
        float* lds_as = reinterpret_cast<float*>(&wave_lds[0][0]);
        lds_as[lane] = my_a_scale;
        wave_lds_fence_gfx12();

        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const float4 a0 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8);
            const float4 a1 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8 + 4);
            const float as[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const int32_t gn = tile_n_base + wn * 16 + idx16;
                const int32_t s_idx_g = INTERLEAVED ? (gn + pid_n * 64) : gn;
                const int32_t s_idx_u = INTERLEAVED ? (s_idx_g + 64) : (F + gn);
                const float sg = b_scale[s_idx_g];
                const float su = b_scale[s_idx_u];
                const uint16_t raw_bg = bias_u16[s_idx_g];
                const uint16_t raw_bu = bias_u16[s_idx_u];
                __builtin_amdgcn_sched_barrier(0);
                const float zg = has_bias ? __uint_as_float(static_cast<uint32_t>(raw_bg) << 16) : 0.0f;
                const float zu = has_bias ? __uint_as_float(static_cast<uint32_t>(raw_bu) << 16) : 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float sm = as[r];
                    facc_g[wm][wn][r] = static_cast<float>(acc_g[wm][wn][r]) * (sm * sg) + zg;
                    facc_u[wm][wn][r] = static_cast<float>(acc_u[wm][wn][r]) * (sm * su) + zu;
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    // CTA-wide barrier before overwriting sh.epilogue (lds_as) with sh.lora (8 KiB).
    lds_barrier_gfx12();

    // Step 2: Retired-LDS fused Multi-LoRA Stage 2 over r = 0..R_pad-1 (step 16, BF16 WMMA).
#if defined(__gfx1201__) || defined(__gfx1200__)
    {
        const int32_t R_pad = lora_desc.R_pad;
        const int32_t l_row = ep_tid >> 1;      // 0..127 (0..63=Gate B, 64..127=Up B)
        const int32_t l_c8  = (ep_tid & 1) * 8; // 0 or 8
        const int32_t l_phys_c8 = l_c8 ^ (((l_row ^ (l_row >> 2)) & 1) * 8);
        const int32_t gm_lora = cta_m0 + l_row;
        const int32_t gn_lora = pid_n * 64 + (l_row & 63);
        const __hip_bfloat16* const b_src = (l_row < 64)
            ? lora_desc.b_gate_pad_bf16
            : lora_desc.b_up_pad_bf16;

        const int32_t rM0 = wave_m_base + idx16;
        const int32_t rN0 = wave_n_base + idx16;
        const int32_t c_swiz_m = (half * 8) ^ (((rM0 ^ (rM0 >> 2)) & 1) * 8);
        const int32_t c_swiz_n = (half * 8) ^ (((rN0 ^ (rN0 >> 2)) & 1) * 8);

        for (int32_t rb = 0; rb < R_pad; rb += 16) {
            const uint4 v_tmp = (gm_lora < M)
                ? *reinterpret_cast<const uint4*>(lora_desc.tmp_bf16 + static_cast<int64_t>(gm_lora) * R_pad + rb + l_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v_lb = (gn_lora < F)
                ? *reinterpret_cast<const uint4*>(b_src + static_cast<int64_t>(gn_lora) * R_pad + rb + l_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.lora.sTmp[l_row][l_phys_c8]) = v_tmp;
            *reinterpret_cast<uint4*>(&sh.lora.sLoraB[l_row][l_phys_c8]) = v_lb;
            lds_barrier_gfx12();

            const bf16x8 t0 = *reinterpret_cast<const bf16x8*>(&sh.lora.sTmp[rM0][c_swiz_m]);
            const bf16x8 t1 = *reinterpret_cast<const bf16x8*>(&sh.lora.sTmp[rM0 + 16][c_swiz_m]);
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const bf16x8 lbg = *reinterpret_cast<const bf16x8*>(&sh.lora.sLoraB[rN0 + wn * 16][c_swiz_n]);
                facc_g[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t0, lbg, facc_g[0][wn]);
                facc_g[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t1, lbg, facc_g[1][wn]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const bf16x8 lbu = *reinterpret_cast<const bf16x8*>(&sh.lora.sLoraB[64 + rN0 + wn * 16][c_swiz_n]);
                facc_u[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t0, lbu, facc_u[0][wn]);
                facc_u[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t1, lbu, facc_u[1][wn]);
            }
            lds_barrier_gfx12();
        }
    }
#endif

    // Step 3: SwiGLU (bf16(silu(gate)) * up) + wave-private LDS coalesced b128 (or NT) store.
    const bool full_m_tile = (cta_m0 + 128 <= M);
    const int32_t base_vec8 = (idx16 >> 3) ^ (half << 1);
    const int32_t elem_in_vec8 = idx16 & 7;
    const int32_t read_r_off = lane >> 2;   // 0..7
    const int32_t read_c_vec8 = lane & 3;   // 0..3
    const int32_t gn_base = tile_n_base + read_c_vec8 * 8;
    const bool fast_vec8_store =
        ((ldc & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_mid_bf16) & 15ULL) == 0ULL);

    #pragma nounroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma nounroll
        for (int wn = 0; wn < 2; ++wn) {
            const f32x8 fg = facc_g[0][0];
            const f32x8 fu = facc_u[0][0];
            const int32_t phys_vec8 = base_vec8 ^ (wn << 1);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float g = round_to_bf16_f32(fg[r]);
                const float u = round_to_bf16_f32(fu[r]);
                wave_lds[half * 8 + r][phys_vec8].v[elem_in_vec8] =
                    fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int r = 4; r < 8; ++r) {
                const float g = round_to_bf16_f32(fg[r]);
                const float u = round_to_bf16_f32(fu[r]);
                wave_lds[half * 8 + r][phys_vec8].v[elem_in_vec8] =
                    fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
            }
            facc_g[0][0] = facc_g[0][1];
            facc_u[0][0] = facc_u[0][1];
        }
        wave_lds_fence_gfx12();

        const int32_t tile_m_base = cta_m0 + wave_m_base + wm * 16;
        if (fast_vec8_store && full_m_tile) {
            __hip_bfloat16* dst_base =
                out_mid_bf16 + static_cast<int64_t>(tile_m_base + read_r_off) * ldc + gn_base;
            const u32x4 pak0 = *reinterpret_cast<const u32x4*>(&wave_lds[read_r_off][read_c_vec8]);
            const u32x4 pak1 = *reinterpret_cast<const u32x4*>(&wave_lds[8 + read_r_off][read_c_vec8 ^ 2]);
            if constexpr (NT_STORE) {
                r9700::cache::store_b128_nt(dst_base, pak0);
                r9700::cache::store_b128_nt(dst_base + ldc * 8, pak1);
            } else {
                *reinterpret_cast<u32x4*>(dst_base) = pak0;
                *reinterpret_cast<u32x4*>(dst_base + ldc * 8) = pak1;
            }
        } else {
            #pragma nounroll
            for (int p = 0; p < 2; ++p) {
                const int32_t row16 = p * 8 + read_r_off;
                const int32_t gm = tile_m_base + row16;
                if (gm < M) {
                    const int32_t col_slot = read_c_vec8 ^ (p << 1);
                    __hip_bfloat16* dst = out_mid_bf16 + static_cast<int64_t>(gm) * ldc + gn_base;
                    if (fast_vec8_store) {
                        const u32x4 pak = *reinterpret_cast<const u32x4*>(&wave_lds[row16][col_slot]);
                        if constexpr (NT_STORE) {
                            r9700::cache::store_b128_nt(dst, pak);
                        } else {
                            *reinterpret_cast<u32x4*>(dst) = pak;
                        }
                    } else {
                        #pragma nounroll
                        for (int i = 0; i < 8; ++i) {
                            dst[i] = wave_lds[row16][col_slot].v[i];
                        }
                    }
                }
            }
        }
        facc_g[0][0] = facc_g[1][0];
        facc_g[0][1] = facc_g[1][1];
        facc_u[0][0] = facc_u[1][0];
        facc_u[0][1] = facc_u[1][1];
        if (wm == 0) {
            wave_lds_fence_gfx12();
        }
    }
}

// Fallback for M <= 8 or unaligned F/K with fused Multi-LoRA Stage 2.
__global__ __launch_bounds__(256)
void gemm_i8_paired_swiglu_lora_fallback_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    int64_t ldc,
    bool a_tiled,
    bool b_tiled,
    bool a_preswizzled,
    bool b_preswizzled,
    bool interleaved_gate_up,
    const int32_t* __restrict__ d_runtime_m,
    PairedSwiGluLoraDesc lora_desc)
{
    if (d_runtime_m != nullptr) {
        M = *d_runtime_m;
    }
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t m  = static_cast<int32_t>(blockIdx.y);
    const int32_t fn = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (m >= M || fn >= F) return;

    const int32_t num_k_tiles = (K + 63) >> 6;
    const int32_t g_row = interleaved_gate_up ? (((fn >> 6) << 7) | (fn & 63)) : fn;
    const int32_t u_row = interleaved_gate_up ? (g_row + 64) : (F + fn);
    int32_t acc_g = 0;
    int32_t acc_u = 0;
    if ((K & 15) == 0) {
        const int32_t k16_total = K >> 4;
        for (int32_t k16 = lane; k16 < k16_total; k16 += 32) {
            const int32_t k = k16 << 4;
            const ulong2 av = a_tiled
                ? load_tiled_logical16(a_i8, m, k, num_k_tiles, a_preswizzled)
                : *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(m) * K + k);
            const ulong2 bgv = b_tiled
                ? load_tiled_logical16(b_i8, g_row, k, num_k_tiles, b_preswizzled)
                : *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(g_row) * K + k);
            const ulong2 buv = b_tiled
                ? load_tiled_logical16(b_i8, u_row, k, num_k_tiles, b_preswizzled)
                : *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(u_row) * K + k);
            acc_g = sdot4_u64_pair(av.x, bgv.x, acc_g);
            acc_g = sdot4_u64_pair(av.y, bgv.y, acc_g);
            acc_u = sdot4_u64_pair(av.x, buv.x, acc_u);
            acc_u = sdot4_u64_pair(av.y, buv.y, acc_u);
        }
    } else {
        for (int32_t k = lane; k < K; k += 32) {
            const int32_t av  = static_cast<int32_t>(load_i8_elem(a_i8, m, k, K, num_k_tiles, a_tiled, a_preswizzled));
            const int32_t bgv = static_cast<int32_t>(load_i8_elem(b_i8, g_row, k, K, num_k_tiles, b_tiled, b_preswizzled));
            const int32_t buv = static_cast<int32_t>(load_i8_elem(b_i8, u_row, k, K, num_k_tiles, b_tiled, b_preswizzled));
            acc_g += av * bgv;
            acc_u += av * buv;
        }
    }
    acc_g = wave32_sum_i32_dpp(acc_g);
    acc_u = wave32_sum_i32_dpp(acc_u);

    if (lane == 0) {
        const float as = a_scale[m];
        const float bzg = (bias != nullptr) ? __bfloat162float(bias[g_row]) : 0.0f;
        const float bzu = (bias != nullptr) ? __bfloat162float(bias[u_row]) : 0.0f;
        float g_f32 = static_cast<float>(acc_g) * (as * b_scale[g_row]) + bzg;
        float u_f32 = static_cast<float>(acc_u) * (as * b_scale[u_row]) + bzu;
        const int32_t R_pad = lora_desc.R_pad;
        const __hip_bfloat16* t_row = lora_desc.tmp_bf16 + static_cast<int64_t>(m) * R_pad;
        const __hip_bfloat16* bg_row = lora_desc.b_gate_pad_bf16 + static_cast<int64_t>(fn) * R_pad;
        const __hip_bfloat16* bu_row = lora_desc.b_up_pad_bf16 + static_cast<int64_t>(fn) * R_pad;
        for (int32_t r = 0; r < R_pad; ++r) {
            const float tv = __bfloat162float(t_row[r]);
            g_f32 += tv * __bfloat162float(bg_row[r]);
            u_f32 += tv * __bfloat162float(bu_row[r]);
        }
        const float g = round_to_bf16_f32(g_f32);
        const float u = round_to_bf16_f32(u_f32);
        out_mid_bf16[static_cast<int64_t>(m) * ldc + fn] =
            fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
    }
}

} // namespace

void launch_gemm_i8_paired_swiglu_bf16_lora(
    const int8_t* a_i8,
    const QuantWeightView& w_gate_up,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    bool a_preswizzled,
    int64_t out_row_stride_elems,
    bool interleaved_gate_up,
    const int32_t* d_runtime_m,
    bool nt_store_out,
    const PairedSwiGluLoraDesc* lora_desc)
{
    if (lora_desc == nullptr || !lora_desc->active()) {
        launch_gemm_i8_paired_swiglu_bf16(
            a_i8, w_gate_up, a_scale_f32, out_mid_bf16,
            M, a_tiled, stream, a_preswizzled, out_row_stride_elems,
            interleaved_gate_up, d_runtime_m, nt_store_out);
        return;
    }
    if (M <= 0 || w_gate_up.N <= 0 || (w_gate_up.N & 1) != 0 || w_gate_up.K <= 0 ||
        a_i8 == nullptr || w_gate_up.qdata == nullptr || a_scale_f32 == nullptr ||
        w_gate_up.scale == nullptr || out_mid_bf16 == nullptr) {
        return;
    }

    const int32_t F = w_gate_up.N >> 1;
    const int32_t K = w_gate_up.K;
    const int64_t ldc = (out_row_stride_elems > 0) ? out_row_stride_elems : static_cast<int64_t>(F);
    const bool k_aligned64 = ((K & 63) == 0);
    const bool a_tiled_eff = a_tiled && k_aligned64;
    const bool a_preswiz_eff = a_tiled_eff && a_preswizzled;
    const bool b_preswiz_eff = w_gate_up.weight_tiled && w_gate_up.weight_preswizzled;
    const PairedSwiGluLoraDesc desc = *lora_desc;

    if (M > 8 && (F & 127) == 0 && k_aligned64 && (desc.R_pad & 15) == 0) {
        const int32_t grid_m = (M + kTileM - 1) / kTileM;
        const int32_t grid_n = F / kTileN;
        const int32_t num_k_tiles = K / kTileK;
        const dim3 grid(static_cast<uint32_t>(grid_m * grid_n));
        const dim3 block(256);

        int32_t group_m = 8;
        if (grid_m >= 32 && grid_n >= 64) {
            group_m = std::min<int32_t>(64, grid_m);
            const int32_t rem64 = grid_m % group_m;
            if (rem64 > 0 && rem64 < 16) {
                int32_t chosen = 0;
                for (int32_t cand : {48, 32}) {
                    if (cand <= grid_m) {
                        const int32_t r = grid_m % cand;
                        if (r == 0 || r >= 16) {
                            chosen = cand;
                            break;
                        }
                    }
                }
                if (chosen > 0) {
                    group_m = chosen;
                } else {
                    const int32_t n_groups = (grid_m + 63) / 64;
                    const int32_t balanced = (grid_m + n_groups - 1) / n_groups;
                    const int32_t r_bal = grid_m % balanced;
                    if (balanced >= 32 && balanced <= 64 && (r_bal == 0 || r_bal >= 16)) {
                        group_m = balanced;
                    }
                }
            }
        }
        if (group_m > grid_m) {
            group_m = grid_m;
        }
        const int32_t rem_m_raw = grid_m % group_m;
        const int32_t tail_group_m = (rem_m_raw == 0) ? group_m : rem_m_raw;

        PairedSwizzleDesc swizzle{};
        swizzle.fd_group = FastDivmod::make(static_cast<uint32_t>(group_m * grid_n));
        swizzle.fd_gm = FastDivmod::make(static_cast<uint32_t>(group_m));
        swizzle.fd_tail_gm = FastDivmod::make(static_cast<uint32_t>(tail_group_m));
        swizzle.group_m = static_cast<uint32_t>(group_m);
        swizzle.n_full_strips = (F >= 12288 && grid_n >= 4) ? (static_cast<uint32_t>(grid_n) & ~3u) : 0u;

        auto launch_wmma = [&]<bool ILV, bool NT>() {
            if (a_tiled_eff && w_gate_up.weight_tiled) {
                if (a_preswiz_eff && b_preswiz_eff) {
                    hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_lora_kernel<true, true, true, ILV, NT>), grid, block, 0, stream,
                        a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                        M, F, K, ldc, grid_m, num_k_tiles, swizzle, true, true, d_runtime_m, desc);
                } else {
                    hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_lora_kernel<true, true, false, ILV, NT>), grid, block, 0, stream,
                        a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                        M, F, K, ldc, grid_m, num_k_tiles, swizzle, a_preswiz_eff, b_preswiz_eff, d_runtime_m, desc);
                }
            } else if (!a_tiled_eff && w_gate_up.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_lora_kernel<false, true, false, ILV, NT>), grid, block, 0, stream,
                    a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                    M, F, K, ldc, grid_m, num_k_tiles, swizzle, false, b_preswiz_eff, d_runtime_m, desc);
            } else if (a_tiled_eff && !w_gate_up.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_lora_kernel<true, false, false, ILV, NT>), grid, block, 0, stream,
                    a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                    M, F, K, ldc, grid_m, num_k_tiles, swizzle, a_preswiz_eff, false, d_runtime_m, desc);
            } else {
                hipLaunchKernelGGL((gemm_i8_paired_swiglu_128x64x64_lora_kernel<false, false, false, ILV, NT>), grid, block, 0, stream,
                    a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
                    M, F, K, ldc, grid_m, num_k_tiles, swizzle, false, false, d_runtime_m, desc);
            }
        };
        if (interleaved_gate_up) {
            if (nt_store_out) {
                launch_wmma.template operator()<true, true>();
            } else {
                launch_wmma.template operator()<true, false>();
            }
        } else {
            if (nt_store_out) {
                launch_wmma.template operator()<false, true>();
            } else {
                launch_wmma.template operator()<false, false>();
            }
        }
        return;
    }

    const dim3 fb_grid(static_cast<uint32_t>((F + 7) / 8), static_cast<uint32_t>(M));
    hipLaunchKernelGGL(gemm_i8_paired_swiglu_lora_fallback_kernel, fb_grid, dim3(256), 0, stream,
        a_i8, w_gate_up.qdata, a_scale_f32, w_gate_up.scale, w_gate_up.bias, out_mid_bf16,
        M, F, K, ldc, a_tiled_eff, w_gate_up.weight_tiled, a_preswiz_eff, b_preswiz_eff,
        interleaved_gate_up, d_runtime_m, desc);
}

} // namespace r9700::kernels

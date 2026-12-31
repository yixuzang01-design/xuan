#include "video_vae.hpp"
#include "r9700/cache_hints.cuh"

namespace r9700::video_vae::kernels {

namespace {

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x8 = int __attribute__((ext_vector_type(8)));

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

struct FfnCtaSwizzle {
    r9700::kernels::FastDivmod fd_group;
    r9700::kernels::FastDivmod fd_gm;
    r9700::kernels::FastDivmod fd_tail_gm;
    uint32_t group_m = 8;
};

struct FfnFrag6 {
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
    __threadfence_block();
#endif
}

__device__ __forceinline__ __hip_bfloat16 fast_f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    __hip_bfloat16_raw raw{static_cast<uint16_t>(r >> 16)};
    return __hip_bfloat16(raw);
}

__device__ __forceinline__ float fast_silu_exact(float g) {
    const float denom = 1.0f + __expf(-g);
    float inv = __builtin_amdgcn_rcpf(denom);
    inv = inv * (2.0f - denom * inv);
    return g * inv;
}

template <int ROWS, bool PRE_SWIZZLED>
__device__ __forceinline__ void smem_store_tile16(
    uint64_t smem[ROWS][8],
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

union FfnSwigluShared {
    struct {
        alignas(16) uint64_t sA[128][8];  // 8,192 B
        alignas(16) uint64_t sBg[64][8];  // 4,096 B
        alignas(16) uint64_t sBu[64][8];  // 4,096 B
    } main;                               // = 16,384 B
    alignas(16) BF16x8 epilogue[8][16][4]; // 8 waves * [16 rows][32 BF16] = 8,192 B
};
static_assert(sizeof(FfnSwigluShared) == 16384, "FfnSwigluShared must stay exactly 16384 B");

// Fused ViT3D FF1 (Gate + Up INT8 WMMA) + SwiGLU -> BF16 [M, F]
// Single-stage 16 KiB LDS (4 CTAs/WGP = 8 waves/SIMD32 on gfx1201), 24-VGPR ping-pong ds_load,
// kk=3 WMMA overlap across ds_store_b128, FastDivmod L3 swizzle, and wave-private BF16x8 epilogue.
// Macro-tile: BM=128, BN=64 (64 gate + 64 up), BK=64. 256 threads (4x2 Wave32s).
template <bool A_TILED, bool B_TILED, bool B_PRESWIZZLED, bool INTERLEAVED, bool NT_STORE>
__global__ R9700_LAUNCH_BOUNDS_W12
void vit3d_ff1_swiglu_128x64x64_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    int32_t grid_m,
    int32_t num_k_tiles,
    FfnCtaSwizzle swizzle)
{
    (void)K;
    __shared__ FfnSwigluShared sh;

    // Zero-division FastDivmod CTA tile coordinates with adaptive 2D L3 swizzle
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    uint32_t group_id = 0u, pid_in_group = 0u;
    swizzle.fd_group.divmod(pid, group_id, pid_in_group);
    const uint32_t first_pid_m = group_id * swizzle.group_m;
    const uint32_t rem_m = static_cast<uint32_t>(grid_m) - first_pid_m;
    const r9700::kernels::FastDivmod fd_m =
        (rem_m < swizzle.group_m) ? swizzle.fd_tail_gm : swizzle.fd_gm;
    uint32_t pid_n_u = 0u, local_m_u = 0u;
    fd_m.divmod(pid_in_group, pid_n_u, local_m_u);
    const int32_t pid_m = static_cast<int32_t>(first_pid_m + local_m_u);
    const int32_t pid_n = static_cast<int32_t>(pid_n_u);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t v_off = static_cast<uint32_t>(tid) << 4;
    const int32_t r0 = tid >> 2;
    const int32_t r1 = r0 + 64;
    const int32_t c0 = tid & 3;

    const int8_t* a_tile_kt = A_TILED
        ? (a_i8 + static_cast<int64_t>(pid_m) * num_k_tiles * 8192)
        : nullptr;
    const int32_t gate_n_blk = pid_n >> 1;
    const int32_t up_n_blk   = (F >> 7) + gate_n_blk;
    const int64_t half_n_off = static_cast<int64_t>(pid_n & 1) * 4096;
    const int8_t* bg_tile_kt = B_TILED
        ? (INTERLEAVED
            ? (b_i8 + static_cast<int64_t>(pid_n) * num_k_tiles * 8192)
            : (b_i8 + static_cast<int64_t>(gate_n_blk) * num_k_tiles * 8192 + half_n_off))
        : nullptr;
    const int8_t* bu_tile_kt = (B_TILED && !INTERLEAVED)
        ? (b_i8 + static_cast<int64_t>(up_n_blk) * num_k_tiles * 8192 + half_n_off)
        : nullptr;

    auto fetch_a = [&](int32_t kt, const int8_t* p_tile, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED) {
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else {
            const int32_t gm0 = pid_m * 128 + r0;
            const int32_t gm1 = pid_m * 128 + r1;
            const int32_t gk  = kt * 64 + c0 * 16;
            v0 = (gm0 < M) ? *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(gm0) * K + gk)
                           : ulong2{0ULL, 0ULL};
            v1 = (gm1 < M) ? *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(gm1) * K + gk)
                           : ulong2{0ULL, 0ULL};
        }
    };

    auto fetch_b_gu = [&](int32_t kt, const int8_t* pg_tile, const int8_t* pu_tile, ulong2& vg, ulong2& vu) __attribute__((always_inline)) {
        if constexpr (B_TILED) {
            if constexpr (INTERLEAVED) {
                vg = *reinterpret_cast<const ulong2*>(pg_tile + v_off);
                vu = *reinterpret_cast<const ulong2*>(pg_tile + v_off + 4096u);
            } else {
                vg = *reinterpret_cast<const ulong2*>(pg_tile + v_off);
                vu = *reinterpret_cast<const ulong2*>(pu_tile + v_off);
            }
        } else {
            const int32_t gng = pid_n * 64 + r0;
            const int32_t gnu = F + gng;
            const int32_t gk  = kt * 64 + c0 * 16;
            vg = *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(gng) * K + gk);
            vu = *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(gnu) * K + gk);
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

    // Prologue: load kt = 0 into 16 KiB LDS
    {
        ulong2 a0, a1, bg, bu;
        fetch_a(0, a_tile_kt, a0, a1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b_gu(0, bg_tile_kt, bu_tile_kt, bg, bu);
        __builtin_amdgcn_sched_barrier(0);
        smem_store_tile16<128, false>(sh.main.sA, r0, c0, a0);
        smem_store_tile16<128, false>(sh.main.sA, r1, c0, a1);
        smem_store_tile16<64, B_PRESWIZZLED>(sh.main.sBg, r0, c0, bg);
        smem_store_tile16<64, B_PRESWIZZLED>(sh.main.sBu, r0, c0, bu);
    }
    lds_barrier_gfx12();

    // Persistent byte base offsets for swizzled LDS reads (only 2 VGPRs across K-loop)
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

    auto load_frag = [&](uint32_t kk, FfnFrag6& f) __attribute__((always_inline)) {
        const uint8_t* smemA  = reinterpret_cast<const uint8_t*>(sh.main.sA);
        const uint8_t* smemBg = reinterpret_cast<const uint8_t*>(sh.main.sBg);
        const uint8_t* smemBu = reinterpret_cast<const uint8_t*>(sh.main.sBu);
        const uint32_t offA = sA_base ^ (kk << 4);
        const uint32_t offB = sB_base ^ (kk << 4);
        f.a0  = *reinterpret_cast<const i32x2*>(smemA  + offA);
        f.a1  = *reinterpret_cast<const i32x2*>(smemA  + offA + 1024u);
        f.bg0 = *reinterpret_cast<const i32x2*>(smemBg + offB);
        f.bg1 = *reinterpret_cast<const i32x2*>(smemBg + offB + 1024u);
        f.bu0 = *reinterpret_cast<const i32x2*>(smemBu + offB);
        f.bu1 = *reinterpret_cast<const i32x2*>(smemBu + offB + 1024u);
    };

    auto mma_step = [&](const FfnFrag6& f) __attribute__((always_inline)) {
        acc_g[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bg0, acc_g[0][0], false);
        acc_g[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bg1, acc_g[0][1], false);
        acc_g[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bg0, acc_g[1][0], false);
        acc_g[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bg1, acc_g[1][1], false);
        acc_u[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bu0, acc_u[0][0], false);
        acc_u[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.bu1, acc_u[0][1], false);
        acc_u[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bu0, acc_u[1][0], false);
        acc_u[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.bu1, acc_u[1][1], false);
    };

    // Main pipelined K-loop (kt = 0 .. num_k_tiles - 2): branchless VMEM prefetch, 24-VGPR ping-pong ds_load,
    // kk=3 8x WMMA overlapped between barrier #1 + 4x ds_store_b128 and barrier #2.
    for (int32_t kt = 0; kt + 1 < num_k_tiles; ++kt) {
        ulong2 ga0, ga1, gbg, gbu;
        if constexpr (A_TILED) {
            a_tile_kt += 8192;
        }
        if constexpr (B_TILED) {
            bg_tile_kt += 8192;
            if constexpr (!INTERLEAVED) {
                bu_tile_kt += 8192;
            }
        }
        const int32_t next_kt = kt + 1;
        fetch_a(next_kt, a_tile_kt, ga0, ga1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b_gu(next_kt, bg_tile_kt, bu_tile_kt, gbg, gbu);
        __builtin_amdgcn_sched_barrier(0);

        FfnFrag6 f0, f1;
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

        // Barrier #1: ensure all waves finished kk=3 ds_load into f1 before overwriting LDS
        lds_barrier_gfx12();
        smem_store_tile16<128, false>(sh.main.sA, r0, c0, ga0);
        smem_store_tile16<128, false>(sh.main.sA, r1, c0, ga1);
        smem_store_tile16<64, B_PRESWIZZLED>(sh.main.sBg, r0, c0, gbg);
        smem_store_tile16<64, B_PRESWIZZLED>(sh.main.sBu, r0, c0, gbu);
        __builtin_amdgcn_sched_barrier(0);
        // Overlap kk=3's 8 WMMAs with 4x ds_store_b128 latency
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        // Barrier #2: next_kt LDS tile ready
        lds_barrier_gfx12();
    }

    // Final K-tile (kt = num_k_tiles - 1), already staged in LDS.
    if (num_k_tiles > 0) {
        FfnFrag6 f0, f1;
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

    // Ensure all waves finish reading sh.main before reusing LDS for wave-private BF16x8 epilogue.
    lds_barrier_gfx12();

    int32_t ep_tid = tid;
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("" : "+v"(ep_tid));
#endif
    const int32_t wave_id     = ep_tid >> 5;
    const int32_t lane        = ep_tid & 31;
    const int32_t wave_m_base = (wave_id >> 1) * 32;
    const int32_t wave_n_base = (wave_id & 1) * 32;
    const int32_t half        = lane >> 4;
    const int32_t idx16       = lane & 15;

    // Preload wave-coalesced a_scale + both wn gate/up scales & biases upfront (1 s_wait_loadcnt)
    const int32_t cta_m0 = pid_m * 128;
    const int32_t gm_as  = cta_m0 + wave_m_base + lane;
    const float raw_as   = a_scale[(gm_as < M) ? gm_as : (M - 1)];
    const float my_as    = (gm_as < M) ? raw_as : 0.0f;

    const int32_t gn0 = pid_n * 64 + wave_n_base + idx16;
    const int32_t gn1 = gn0 + 16;
    const float bsg0 = b_scale[gn0];
    const float bsu0 = b_scale[F + gn0];
    const float bsg1 = b_scale[gn1];
    const float bsu1 = b_scale[F + gn1];
    uint16_t raw_bg0 = 0u, raw_bu0 = 0u, raw_bg1 = 0u, raw_bu1 = 0u;
    if (bias != nullptr) {
        const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(bias);
        raw_bg0 = b_u16[gn0];
        raw_bu0 = b_u16[F + gn0];
        raw_bg1 = b_u16[gn1];
        raw_bu1 = b_u16[F + gn1];
    }
    __builtin_amdgcn_sched_barrier(0);

    const float bsg[2] = {bsg0, bsg1};
    const float bsu[2] = {bsu0, bsu1};
    const float bzg[2] = {
        __uint_as_float(static_cast<uint32_t>(raw_bg0) << 16),
        __uint_as_float(static_cast<uint32_t>(raw_bg1) << 16)
    };
    const float bzu[2] = {
        __uint_as_float(static_cast<uint32_t>(raw_bu0) << 16),
        __uint_as_float(static_cast<uint32_t>(raw_bu1) << 16)
    };

    BF16x8 (&wave_lds)[16][4] = sh.epilogue[wave_id];
    float* lds_as = reinterpret_cast<float*>(&wave_lds[0][0]);
    lds_as[lane] = my_as;
    wave_lds_fence_gfx12();
    const float4 a00 = *reinterpret_cast<const float4*>(lds_as + half * 8);
    const float4 a01 = *reinterpret_cast<const float4*>(lds_as + half * 8 + 4);
    const float4 a10 = *reinterpret_cast<const float4*>(lds_as + 16 + half * 8);
    const float4 a11 = *reinterpret_cast<const float4*>(lds_as + 16 + half * 8 + 4);
    wave_lds_fence_gfx12();
    const float as[2][8] = {
        {a00.x, a00.y, a00.z, a00.w, a01.x, a01.y, a01.z, a01.w},
        {a10.x, a10.y, a10.z, a10.w, a11.x, a11.y, a11.z, a11.w}
    };

    const int32_t elem_in_v8 = idx16 & 7;
    const int32_t base_v8    = (idx16 >> 3) ^ (half << 1);
    const int32_t read_r8    = lane >> 2; // 0..7
    const int32_t read_c4    = lane & 3;  // 0..3
    const int32_t gn_store   = pid_n * 64 + wave_n_base + read_c4 * 8;

    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int32_t slot_base = base_v8 ^ (wn << 1);
            const float sg = bsg[wn];
            const float su = bsu[wn];
            const float zg = bzg[wn];
            const float zu = bzu[wn];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float sm = as[wm][r];
                const float g = static_cast<float>(acc_g[wm][wn][r]) * (sm * sg) + zg;
                const float u = static_cast<float>(acc_u[wm][wn][r]) * (sm * su) + zu;
                wave_lds[half * 8 + r][slot_base ^ (r & 3)].v[elem_in_v8] =
                    fast_f32_to_bf16_rne(fast_silu_exact(g) * u);
            }
        }
        wave_lds_fence_gfx12();

        const int32_t tile_m_base = cta_m0 + wave_m_base + wm * 16;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int32_t row16 = p * 8 + read_r8;
            const int32_t gm = tile_m_base + row16;
            if (gm < M) {
                const int32_t sw = (row16 & 3) ^ ((row16 >> 2) & 2);
                const r9700::cache::u32x4 pak = *reinterpret_cast<const r9700::cache::u32x4*>(&wave_lds[row16][read_c4 ^ sw]);
                __hip_bfloat16* dst_ptr = out_mid_bf16 + static_cast<int64_t>(gm) * F + gn_store;
                if constexpr (NT_STORE) {
                    r9700::cache::store_b128_nt(dst_ptr, pak);
                } else {
                    *reinterpret_cast<r9700::cache::u32x4*>(dst_ptr) = pak;
                }
            }
        }
        if (wm == 0) {
            wave_lds_fence_gfx12();
        }
    }
}

__device__ __forceinline__ int8_t load_i8_elem(
    const int8_t* __restrict__ ptr,
    int32_t row,
    int32_t col,
    int32_t K,
    bool tiled,
    bool preswizzled,
    int32_t tile_rows)
{
    if (tiled && ((K & 63) == 0)) {
        const int32_t r_blk = row / tile_rows;
        const int32_t r_in  = row % tile_rows;
        const int32_t k_blk = col >> 6;
        const int32_t k_in  = col & 63;
        int32_t phys_k = k_in;
        if (preswizzled) {
            const int32_t c16 = k_in >> 4;
            const int32_t in16 = k_in & 15;
            const int32_t phys_c16 = c16 ^ ((r_in >> 2) & 3);
            const int32_t swap_lo = (r_in >> 1) & 1;
            const int32_t phys_in16 = swap_lo ? (in16 ^ 8) : in16;
            phys_k = (phys_c16 << 4) | phys_in16;
        }
        const int32_t num_k_tiles = K >> 6;
        const int64_t off = (static_cast<int64_t>(r_blk) * num_k_tiles + k_blk) * (tile_rows * 64) + r_in * 64 + phys_k;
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

__global__ __launch_bounds__(256)
void vit3d_ff1_swiglu_fallback_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    bool a_tiled,
    bool b_tiled,
    bool b_preswizzled,
    bool interleaved_gate_up)
{
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    const int32_t total = M * F;
    if (idx >= total) return;

    const int32_t m = idx / F;
    const int32_t fn = idx % F;
    const int32_t g_row = (b_tiled && interleaved_gate_up) ? (((fn >> 6) << 7) | (fn & 63)) : fn;
    const int32_t u_row = (b_tiled && interleaved_gate_up) ? (g_row + 64) : (F + fn);

    int32_t acc_g = 0;
    int32_t acc_u = 0;
    for (int32_t k = lane; k < K; k += 32) {
        const int32_t av = static_cast<int32_t>(load_i8_elem(a_i8, m, k, K, a_tiled, false, 128));
        const int32_t wg = static_cast<int32_t>(load_i8_elem(b_i8, g_row, k, K, b_tiled, b_preswizzled, 128));
        const int32_t wu = static_cast<int32_t>(load_i8_elem(b_i8, u_row, k, K, b_tiled, b_preswizzled, 128));
        acc_g += av * wg;
        acc_u += av * wu;
    }

    acc_g = wave32_sum_i32_dpp(acc_g);
    acc_u = wave32_sum_i32_dpp(acc_u);
    if (lane == 0) {
        const float as = a_scale[m];
        const float bzg = (bias != nullptr) ? __bfloat162float(bias[fn]) : 0.0f;
        const float bzu = (bias != nullptr) ? __bfloat162float(bias[F + fn]) : 0.0f;
        const float g = static_cast<float>(acc_g) * (as * b_scale[fn]) + bzg;
        const float u = static_cast<float>(acc_u) * (as * b_scale[F + fn]) + bzu;
        out_mid_bf16[static_cast<int64_t>(m) * F + fn] = __float2bfloat16(fast_silu_exact(g) * u);
    }
}

} // namespace

void launch_vit3d_ff1_swiglu_bf16(
    const int8_t* a_i8,
    const r9700::QuantWeightView& w_ff1,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    bool interleaved_gate_up,
    bool nt_store_out)
{
    const int32_t F = w_ff1.N >> 1;
    const int32_t K = w_ff1.K;
    if (M <= 0 || F <= 0 || K <= 0) return;

    const bool b_preswiz = w_ff1.weight_tiled && w_ff1.weight_preswizzled;
    const bool b_ilv     = w_ff1.weight_tiled && interleaved_gate_up;

    if (M > 8 && (w_ff1.N == 2 * F) && ((F & 127) == 0) && ((K & 63) == 0)) {
        const int32_t grid_m = (M + 127) / 128;
        const int32_t grid_n = F / 64;
        const int32_t num_k_tiles = K / 64;
        int32_t group_m = (grid_m >= 32 && grid_n >= 64) ? 32 : 8;
        if (group_m > grid_m) {
            group_m = grid_m;
        }
        const int32_t rem_m_raw = grid_m % group_m;
        const int32_t tail_group_m = (rem_m_raw == 0) ? group_m : rem_m_raw;

        FfnCtaSwizzle swizzle{};
        swizzle.fd_group   = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(group_m * grid_n));
        swizzle.fd_gm      = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(group_m));
        swizzle.fd_tail_gm = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(tail_group_m));
        swizzle.group_m    = static_cast<uint32_t>(group_m);

        const dim3 grid(static_cast<uint32_t>(grid_m * grid_n));
        const dim3 block(256);
        if (a_tiled && w_ff1.weight_tiled) {
            if (b_preswiz && b_ilv) {
                if (nt_store_out) {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, true, true, true>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                } else {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, true, true, false>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                }
            } else if (b_preswiz) {
                if (nt_store_out) {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, true, false, true>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                } else {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, true, false, false>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                }
            } else if (b_ilv) {
                if (nt_store_out) {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, false, true, true>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                } else {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, false, true, false>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                }
            } else {
                if (nt_store_out) {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, false, false, true>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                } else {
                    hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true, false, false, false>), grid, block, 0, stream,
                        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                        M, F, K, grid_m, num_k_tiles, swizzle);
                }
            }
            return;
        } else if (!a_tiled && w_ff1.weight_tiled && !b_preswiz && !b_ilv) {
            hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<false, true, false, false, false>), grid, block, 0, stream,
                a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                M, F, K, grid_m, num_k_tiles, swizzle);
            return;
        }
    }

    const int64_t total = static_cast<int64_t>(M) * F;
    const uint32_t blocks = static_cast<uint32_t>((total + 7) / 8);
    hipLaunchKernelGGL(vit3d_ff1_swiglu_fallback_kernel, dim3(blocks), dim3(256), 0, stream,
        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
        M, F, K, a_tiled, w_ff1.weight_tiled, b_preswiz, b_ilv);
}

} // namespace r9700::video_vae::kernels

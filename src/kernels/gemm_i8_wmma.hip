#include "r9700/kernels.hpp"
#include "r9700/arch_traits.hpp"
#include "r9700/lora_bypass.hpp"

#include <algorithm>
#include <limits>

namespace r9700::kernels {

namespace {

constexpr int32_t kTileM = 128;
constexpr int32_t kTileN = 128;
constexpr int32_t kTileK = 64;

using i32x2  = int    __attribute__((ext_vector_type(2)));
using i32x8  = int    __attribute__((ext_vector_type(8)));
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

// Bit-exact RNE FP32 -> BF16 for all finite, +/-0, and +/-Inf values (0 v_cmp_u_f32 / 0 cndmask).
__device__ __forceinline__ __hip_bfloat16 fast_f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    __hip_bfloat16_raw raw{static_cast<uint16_t>(r >> 16)};
    return __hip_bfloat16(raw);
}

__device__ __forceinline__ uint32_t pack_2xf32_to_bf16_u32(float a, float b) {
    const uint32_t ua = __float_as_uint(a);
    const uint32_t ub = __float_as_uint(b);
    const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
    const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
#else
    return (ra >> 16) | (rb & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t pk) {
    return __uint_as_float(pk << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t pk) {
    return __uint_as_float(pk & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t fused_res_pair_u32(uint32_t px_pk, uint32_t pd_pk, float g0, float g1) {
    const float o0 = bf16_lo_to_f32(px_pk) + bf16_lo_to_f32(pd_pk) * g0;
    const float o1 = bf16_hi_to_f32(px_pk) + bf16_hi_to_f32(pd_pk) * g1;
    return pack_2xf32_to_bf16_u32(o0, o1);
}

__device__ __forceinline__ uint4 fused_res_vec8_u4(uint4 px, uint4 pd, uint4 pg) {
    return make_uint4(
        fused_res_pair_u32(px.x, pd.x, bf16_lo_to_f32(pg.x), bf16_hi_to_f32(pg.x)),
        fused_res_pair_u32(px.y, pd.y, bf16_lo_to_f32(pg.y), bf16_hi_to_f32(pg.y)),
        fused_res_pair_u32(px.z, pd.z, bf16_lo_to_f32(pg.z), bf16_hi_to_f32(pg.z)),
        fused_res_pair_u32(px.w, pd.w, bf16_lo_to_f32(pg.w), bf16_hi_to_f32(pg.w)));
}

union GemmSharedStorage {
    struct {
        alignas(16) uint64_t sA[128][8];
        alignas(16) uint64_t sB[128][8];
    } main;
    struct {
        alignas(16) __bf16 sTmp[128][16];   // 4,096 B: retired-LDS LoRA Stage 2 tmp[BM=128, BR=16]
        alignas(16) __bf16 sLoraB[128][16]; // 4,096 B: retired-LDS LoRA Stage 2 B[BN=128, BR=16]
    } lora;
    alignas(16) BF16x8 epilogue[8][16][8]; // 8 waves x 16 rows x 64 bf16 (2 KiB/wave = 16 KiB)
};
static_assert(sizeof(GemmSharedStorage) == 16384, "GemmSharedStorage must stay exactly 16384 B");

struct CtaSwizzleDesc {
    FastDivmod fd_group;     // d = group_m * grid_n
    FastDivmod fd_gm;        // d = group_m
    FastDivmod fd_tail_gm;   // d = tail_group_m
    uint32_t group_m = 1;
    uint32_t n_full_strips = 0; // (N >= 24576 && grid_n >= 4) ? (grid_n & ~3u) : 0u
};

struct Frag6 {
    i32x2 a0, a1;
    i32x2 b0, b1, b2, b3;
};

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier();
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void wave_lds_fence_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::wave_lds_fence();
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ ulong2 load_row16_safe(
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

template <bool PRESWIZZLE>
__global__ __launch_bounds__(256)
void repack_weight_i8_tiled_kernel(
    const int8_t* __restrict__ w_rowmajor,
    int8_t* __restrict__ w_tiled,
    int32_t N,
    int32_t K,
    int32_t num_k_tiles)
{
    const int32_t n_blk = static_cast<int32_t>(blockIdx.y);
    const int32_t k_blk = static_cast<int32_t>(blockIdx.x);
    const int64_t tile_base =
        (static_cast<int64_t>(n_blk) * num_k_tiles + k_blk) * (kTileN * kTileK);
    ulong2* __restrict__ dst16 = reinterpret_cast<ulong2*>(w_tiled + tile_base);

    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t lin16 = static_cast<int32_t>(threadIdx.x) + p * 256; // 0..511
        const int32_t r = lin16 >> 2;        // 0..127
        const int32_t c16 = lin16 & 3;       // 0..3
        const int32_t gn = n_blk * kTileN + r;
        const int32_t gk = k_blk * kTileK + c16 * 16;
        const ulong2 val = load_row16_safe(w_rowmajor, gn, gk, N, K);
        if constexpr (PRESWIZZLE) {
#if defined(__gfx1100__)
            const int32_t phys_c16 = c16 ^ ((r >> 1) & 3);
            dst16[r * 4 + phys_c16] = val;
#else
            const int32_t phys_c16 = c16 ^ ((r >> 2) & 3);
            const int32_t swap_lo  = (r >> 1) & 1;
            const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
            dst16[r * 4 + phys_c16] = sv;
#endif
        } else {
            dst16[lin16] = val;
        }
    }
}

__device__ __forceinline__ int32_t find_mod_row_range_gemm(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row_lo,
    int32_t row_hi)
{
    static_assert(sizeof(ModSegment) == 12, "ModSegment must be 3x int32_t");
    if (segs == nullptr || n_segments <= 0) {
        return -1;
    }
    int32_t lo = 0;
    int32_t hi = n_segments;
    int32_t best_stop = -1;
    int32_t best_mod = -1;
    #pragma nounroll
    while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        const int3 seg = *reinterpret_cast<const int3*>(segs + mid);
        const bool ge = (row_lo >= seg.x);
        lo = ge ? (mid + 1) : lo;
        hi = ge ? hi : mid;
        best_stop = ge ? seg.y : best_stop;
        best_mod  = ge ? seg.z : best_mod;
    }
    return (row_hi < best_stop) ? best_mod : -1;
}

__device__ __forceinline__ int32_t find_mod_row_gemm(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row)
{
    return find_mod_row_range_gemm(segs, n_segments, row, row);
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
#if defined(__gfx1100__)
    const int32_t phys_c16 = preswizzled ? (c16 ^ ((r_in >> 1) & 3)) : c16;
    const int64_t off =
        (static_cast<int64_t>(r_blk) * num_k_tiles + kb) * (kTileN * kTileK) +
        r_in * kTileK + (phys_c16 << 4);
    return *reinterpret_cast<const ulong2*>(base + off);
#else
    const int32_t phys_c16 = preswizzled ? (c16 ^ ((r_in >> 2) & 3)) : c16;
    const int64_t off =
        (static_cast<int64_t>(r_blk) * num_k_tiles + kb) * (kTileN * kTileK) +
        r_in * kTileK + (phys_c16 << 4);
    const ulong2 raw = *reinterpret_cast<const ulong2*>(base + off);
    if (preswizzled && ((r_in >> 1) & 1)) {
        return ulong2{raw.y, raw.x};
    }
    return raw;
#endif
}

// High-bandwidth GEMV path for M <= 8 (e.g., adaln_proj: [3, 2688] x [96768, 2688]^T).
// 8 Wave32s per CTA -> 8 output rows `n` per CTA.
// Stages entire A[M, K] into LDS when M * K <= 24576 bytes (e.g., 3 * 2688 = 8064 B),
// allowing barrier-free streaming of W across K with hardware v_dot4_i32_iu8.
template <bool FUSED_RES = false>
__global__ __launch_bounds__(256)
void gemv_i8_bf16_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t ldc,
    bool a_tiled,
    bool b_tiled,
    bool a_preswizzled,
    bool b_preswizzled,
    GemmFusedGatedResidualDesc res_desc,
    const int32_t* __restrict__ d_runtime_m)
{
    if (d_runtime_m != nullptr) {
        const int32_t rm = *d_runtime_m;
        if (rm <= 0) return;
        M = rm;
    }
    constexpr int32_t kMaxSmemBytes = 24576;
    __shared__ alignas(16) int8_t s_a[kMaxSmemBytes];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;

    const int32_t total_a_bytes = M * K;
    const bool use_smem_a = (total_a_bytes <= kMaxSmemBytes) && ((K & 15) == 0);
    const int32_t num_k_tiles = (K + kTileK - 1) / kTileK;

    if (use_smem_a) {
        const int32_t total_vec16 = total_a_bytes >> 4;
        ulong2* dst_a = reinterpret_cast<ulong2*>(s_a);
        for (int32_t idx16 = tid; idx16 < total_vec16; idx16 += 256) {
            const int32_t byte_off = idx16 << 4;
            const int32_t m = byte_off / K;
            const int32_t k = byte_off - m * K;
            if (a_tiled && ((K & 63) == 0)) {
                dst_a[idx16] = load_tiled_logical16(a_i8, m, k, num_k_tiles, a_preswizzled);
            } else {
                dst_a[idx16] = *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(m) * K + k);
            }
        }
        lds_barrier_gfx12();
    }

    if (n >= N) return;

    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((K & 15) == 0) {
        for (int32_t k = lane * 16; k < K; k += 32 * 16) {
            int4 wv;
            if (b_tiled) {
                wv = __builtin_bit_cast(int4, load_tiled_logical16(b_i8, n, k, num_k_tiles, b_preswizzled));
            } else {
                wv = *reinterpret_cast<const int4*>(b_i8 + static_cast<int64_t>(n) * K + k);
            }

            for (int32_t m = 0; m < M; ++m) {
                int4 av;
                if (use_smem_a) {
                    av = *reinterpret_cast<const int4*>(s_a + m * K + k);
                } else if (a_tiled && ((K & 63) == 0)) {
                    av = __builtin_bit_cast(int4, load_tiled_logical16(a_i8, m, k, num_k_tiles, a_preswizzled));
                } else {
                    av = *reinterpret_cast<const int4*>(a_i8 + static_cast<int64_t>(m) * K + k);
                }
                acc[m] = __builtin_amdgcn_sudot4(true, av.x, true, wv.x, acc[m], false);
                acc[m] = __builtin_amdgcn_sudot4(true, av.y, true, wv.y, acc[m], false);
                acc[m] = __builtin_amdgcn_sudot4(true, av.z, true, wv.z, acc[m], false);
                acc[m] = __builtin_amdgcn_sudot4(true, av.w, true, wv.w, acc[m], false);
            }
        }
    } else {
        for (int32_t k = lane; k < K; k += 32) {
            int32_t w_val = static_cast<int32_t>(b_i8[static_cast<int64_t>(n) * K + k]);
            for (int32_t m = 0; m < M; ++m) {
                int32_t a_val = static_cast<int32_t>(a_i8[static_cast<int64_t>(m) * K + k]);
                acc[m] += a_val * w_val;
            }
        }
    }

    const float ws = b_scale[n];
    const float bz = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;

    for (int32_t m = 0; m < M; ++m) {
        int32_t sum = acc[m];
        sum += __builtin_amdgcn_mov_dpp(sum, 0xB1, 0xf, 0xf, true);
        sum += __builtin_amdgcn_mov_dpp(sum, 0x4E, 0xf, 0xf, true);
        uint32_t u = static_cast<uint32_t>(sum);
        sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
        u = static_cast<uint32_t>(sum);
        sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
        u = static_cast<uint32_t>(sum);
        sum += static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
        if (lane == 0) {
            float val = static_cast<float>(sum) * (a_scale[m] * ws) + bz;
            const __hip_bfloat16 d_bf16 = __float2bfloat16(val);
            if constexpr (FUSED_RES) {
                const int32_t mod_row = find_mod_row_gemm(
                    res_desc.segments_dev, res_desc.n_segments, m + res_desc.row_offset);
                if (mod_row >= 0) {
                    const int64_t x_off = static_cast<int64_t>(m) * N + n;
                    const float xv = __bfloat162float(res_desc.x_inout[x_off]);
                    const float dv = __bfloat162float(d_bf16);
                    const float gv = __bfloat162float(
                        res_desc.gate_table[static_cast<int64_t>(mod_row) * N + n]);
                    res_desc.x_inout[x_off] = __float2bfloat16(xv + dv * gv);
                }
            } else {
                out_bf16[static_cast<int64_t>(m) * ldc + n] = d_bf16;
            }
        }
    }
}

// Native gfx1201 Wave32 WMMA 16x16x16 INT8 GEMM with single-stage 16 KiB LDS,
// 24-VGPR ping-pong ds_load, 1-barrier-exposed kk=3 pipeline, FastDivmod 2D L3 swizzle,
// optional retired-LDS in-place LoRA Stage 2 fusion (HAS_LORA=true), and compact vectorized epilogue.
// Macro-tile: BM=128, BN=128, BK=64. 8 Wave32s (4 in M x 2 in N) -> each wave 32x64 (2x4 WMMAs).
template <bool A_TILED, bool B_TILED, bool K_ALIGNED64, bool FUSED_RES = false, bool BOTH_PRESWIZ = false, bool HAS_LORA = false>
__device__ __forceinline__
void gemm_i8_wmma_128x128x64_impl(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    CtaSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    GemmFusedGatedResidualDesc res_desc,
    GemmFusedLoraDesc lora_desc,
    const int32_t* __restrict__ d_runtime_m)
{
    __builtin_assume(num_k_tiles > 0);
    __shared__ GemmSharedStorage sh;

    // Zero-division FastDivmod CTA tile coordinates with dimension-aware 2D L3 swizzle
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
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
        const int32_t rm = __builtin_amdgcn_readfirstlane(*d_runtime_m);
#else
        const int32_t rm = *d_runtime_m;
#endif
        if (pid_m * 128 >= rm) return;
        M = rm;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int8_t* a_tile_kt = a_i8 + static_cast<int64_t>(pid_m) * num_k_tiles * 8192;
    const int8_t* b_tile_kt = b_i8 + static_cast<int64_t>(pid_n) * num_k_tiles * 8192;
    const int64_t k_stride64 = static_cast<int64_t>(K) * 64;

    auto fetch_a = [&](int32_t kt, const int8_t* p_tile, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED && K_ALIGNED64) {
            const uint32_t v_off = static_cast<uint32_t>(tid) << 4;
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else if constexpr (K_ALIGNED64) {
            const int32_t r0 = tid >> 2;
            const int32_t c0 = tid & 3;
            const int32_t gm0 = pid_m * 128 + r0;
            const int32_t gm1 = gm0 + 64;
            const int8_t* p0 = a_i8 + static_cast<int64_t>(gm0) * K + (kt * 64 + c0 * 16);
            v0 = (gm0 < M) ? *reinterpret_cast<const ulong2*>(p0) : ulong2{0ULL, 0ULL};
            v1 = (gm1 < M) ? *reinterpret_cast<const ulong2*>(p0 + k_stride64) : ulong2{0ULL, 0ULL};
        } else {
            const int32_t r0 = tid >> 2;
            const int32_t c0 = tid & 3;
            const int32_t gk = kt * 64 + c0 * 16;
            v0 = load_row16_safe(a_i8, pid_m * 128 + r0, gk, M, K);
            v1 = load_row16_safe(a_i8, pid_m * 128 + r0 + 64, gk, M, K);
        }
    };

    auto fetch_b = [&](int32_t kt, const int8_t* p_tile, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (B_TILED) {
            const uint32_t v_off = static_cast<uint32_t>(tid) << 4;
            v0 = *reinterpret_cast<const ulong2*>(p_tile + v_off);
            v1 = *reinterpret_cast<const ulong2*>(p_tile + v_off + 4096u);
        } else if constexpr (K_ALIGNED64) {
            const int32_t r0 = tid >> 2;
            const int32_t c0 = tid & 3;
            const int32_t gn0 = pid_n * 128 + r0;
            const int32_t gn1 = gn0 + 64;
            const int8_t* p0 = b_i8 + static_cast<int64_t>(gn0) * K + (kt * 64 + c0 * 16);
            v0 = (gn0 < N) ? *reinterpret_cast<const ulong2*>(p0) : ulong2{0ULL, 0ULL};
            v1 = (gn1 < N) ? *reinterpret_cast<const ulong2*>(p0 + k_stride64) : ulong2{0ULL, 0ULL};
        } else {
            const int32_t r0 = tid >> 2;
            const int32_t c0 = tid & 3;
            const int32_t gk = kt * 64 + c0 * 16;
            v0 = load_row16_safe(b_i8, pid_n * 128 + r0, gk, N, K);
            v1 = load_row16_safe(b_i8, pid_n * 128 + r0 + 64, gk, N, K);
        }
    };

    // Store in reverse fetch order (b1, b0, a1, a0) so FIFO VMEM loadcnt drains with a single s_wait_loadcnt 0x0.
    // Uses a single shared swizzled byte offset (r0+64 has identical phys_c16 & swap_lo -> +4096 B immediate).
    auto store_ab_to_lds = [&](ulong2 a0, ulong2 a1, ulong2 b0, ulong2 b1) __attribute__((always_inline)) {
        uint8_t* smem = reinterpret_cast<uint8_t*>(sh.main.sA);
        if constexpr (BOTH_PRESWIZ) {
            const uint32_t v_off = static_cast<uint32_t>(tid) << 4;
            *reinterpret_cast<ulong2*>(smem + v_off + 12288u) = b1;
            __builtin_amdgcn_sched_barrier(0);
            *reinterpret_cast<ulong2*>(smem + v_off + 8192u)  = b0;
            *reinterpret_cast<ulong2*>(smem + v_off + 4096u)  = a1;
            *reinterpret_cast<ulong2*>(smem + v_off)          = a0;
        } else {
            const uint32_t u_tid = static_cast<uint32_t>(tid);
            const uint32_t r0 = u_tid >> 2;
            const uint32_t c0 = u_tid & 3u;
            const uint32_t lin_off = u_tid << 4;
#if defined(__gfx1100__)
            const uint32_t swiz_off = (r0 << 6) | ((c0 ^ ((r0 >> 1) & 3u)) << 4);
            const uint32_t b_off = (B_TILED && b_preswiz_rt) ? lin_off : swiz_off;
            *reinterpret_cast<ulong2*>(smem + b_off + 12288u) = b1;
            __builtin_amdgcn_sched_barrier(0);
            *reinterpret_cast<ulong2*>(smem + b_off + 8192u)  = b0;
            const uint32_t a_off = (A_TILED && K_ALIGNED64 && a_preswiz_rt) ? lin_off : swiz_off;
            *reinterpret_cast<ulong2*>(smem + a_off + 4096u)  = a1;
            *reinterpret_cast<ulong2*>(smem + a_off)          = a0;
#else
            const uint32_t swiz_off = (r0 << 6) | ((c0 ^ ((r0 >> 2) & 3u)) << 4);
            const bool swap_lo = ((r0 >> 1) & 1u) != 0u;
            const uint32_t b_off = (B_TILED && b_preswiz_rt) ? lin_off : swiz_off;
            const bool b_swap = !(B_TILED && b_preswiz_rt) && swap_lo;
            *reinterpret_cast<ulong2*>(smem + b_off + 12288u) = b_swap ? ulong2{b1.y, b1.x} : b1;
            __builtin_amdgcn_sched_barrier(0);
            *reinterpret_cast<ulong2*>(smem + b_off + 8192u)  = b_swap ? ulong2{b0.y, b0.x} : b0;
            const uint32_t a_off = (A_TILED && K_ALIGNED64 && a_preswiz_rt) ? lin_off : swiz_off;
            const bool a_swap = !(A_TILED && K_ALIGNED64 && a_preswiz_rt) && swap_lo;
            *reinterpret_cast<ulong2*>(smem + a_off + 4096u)  = a_swap ? ulong2{a1.y, a1.x} : a1;
            *reinterpret_cast<ulong2*>(smem + a_off)          = a_swap ? ulong2{a0.y, a0.x} : a0;
#endif
        }
    };

    i32x8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // Prologue: load kt = 0 into 16 KiB LDS (sched_barrier preserves FIFO order -> 1 s_wait_loadcnt)
    {
        ulong2 a0, a1, b0, b1;
        fetch_a(0, a_tile_kt, a0, a1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b(0, b_tile_kt, b0, b1);
        __builtin_amdgcn_sched_barrier(0);
        store_ab_to_lds(a0, a1, b0, b1);
    }
    lds_barrier_gfx12();

    // Keep only 2 persistent LDS read base offsets (sA_base, sB_base) across K-loop.
#if defined(__gfx1100__)
    struct Frag6Gfx11 {
        r9700::arch::i32x4 a0, a1;
        r9700::arch::i32x4 b0, b1, b2, b3;
    };

    uint32_t sA_base, sB_base;
    {
        const int32_t k_wave = tid >> 5;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 64 + k_idx16;
        sA_base = static_cast<uint32_t>(rA0 * 64 + (((rA0 >> 1) & 3) << 4));
        sB_base = static_cast<uint32_t>(rB0 * 64 + (((rB0 >> 1) & 3) << 4));
    }

    auto load_frag = [&](uint32_t kk, Frag6Gfx11& f) __attribute__((always_inline)) {
        const uint8_t* smemA = reinterpret_cast<const uint8_t*>(sh.main.sA);
        const uint8_t* smemB = reinterpret_cast<const uint8_t*>(sh.main.sB);
        const uint32_t offA = sA_base ^ (kk << 4);
        const uint32_t offB = sB_base ^ (kk << 4);
        f.a0 = *reinterpret_cast<const r9700::arch::i32x4*>(smemA + offA);
        f.a1 = *reinterpret_cast<const r9700::arch::i32x4*>(smemA + offA + 1024u);
        f.b0 = *reinterpret_cast<const r9700::arch::i32x4*>(smemB + offB);
        f.b1 = *reinterpret_cast<const r9700::arch::i32x4*>(smemB + offB + 1024u);
        f.b2 = *reinterpret_cast<const r9700::arch::i32x4*>(smemB + offB + 2048u);
        f.b3 = *reinterpret_cast<const r9700::arch::i32x4*>(smemB + offB + 3072u);
    };

    auto mma_step = [&](const Frag6Gfx11& f) __attribute__((always_inline)) {
        acc[0][0] = r9700::arch::wmma_i32_16x16x16_iu8(f.a0, f.b0, acc[0][0]);
        acc[0][1] = r9700::arch::wmma_i32_16x16x16_iu8(f.a0, f.b1, acc[0][1]);
        acc[0][2] = r9700::arch::wmma_i32_16x16x16_iu8(f.a0, f.b2, acc[0][2]);
        acc[0][3] = r9700::arch::wmma_i32_16x16x16_iu8(f.a0, f.b3, acc[0][3]);
        acc[1][0] = r9700::arch::wmma_i32_16x16x16_iu8(f.a1, f.b0, acc[1][0]);
        acc[1][1] = r9700::arch::wmma_i32_16x16x16_iu8(f.a1, f.b1, acc[1][1]);
        acc[1][2] = r9700::arch::wmma_i32_16x16x16_iu8(f.a1, f.b2, acc[1][2]);
        acc[1][3] = r9700::arch::wmma_i32_16x16x16_iu8(f.a1, f.b3, acc[1][3]);
    };

    for (int32_t next_kt = 1; next_kt < num_k_tiles; ++next_kt) {
        if constexpr (A_TILED && K_ALIGNED64) {
            a_tile_kt += 8192;
        }
        if constexpr (B_TILED) {
            b_tile_kt += 8192;
        }
        ulong2 ga0, ga1, gb0, gb1;
        fetch_a(next_kt, a_tile_kt, ga0, ga1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b(next_kt, b_tile_kt, gb0, gb1);
        __builtin_amdgcn_sched_barrier(0);

        Frag6Gfx11 f0, f1;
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

        r9700::arch::lds_barrier();
        store_ab_to_lds(ga0, ga1, gb0, gb1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        r9700::arch::lds_barrier();
    }

    {
        Frag6Gfx11 f0, f1;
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
#else
    uint32_t sA_base, sB_base;
    {
        const int32_t k_wave = tid >> 5;
        const int32_t k_half = (tid >> 4) & 1;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 64 + k_idx16;
        sA_base = static_cast<uint32_t>(rA0 * 64 + ((k_half ^ ((rA0 >> 1) & 7)) << 3));
        sB_base = static_cast<uint32_t>(rB0 * 64 + ((k_half ^ ((rB0 >> 1) & 7)) << 3));
    }

    auto load_frag = [&](uint32_t kk, Frag6& f) __attribute__((always_inline)) {
        const uint8_t* smemA = reinterpret_cast<const uint8_t*>(sh.main.sA);
        const uint8_t* smemB = reinterpret_cast<const uint8_t*>(sh.main.sB);
        const uint32_t offA = sA_base ^ (kk << 4);
        const uint32_t offB = sB_base ^ (kk << 4);
        f.a0 = *reinterpret_cast<const i32x2*>(smemA + offA);
        f.a1 = *reinterpret_cast<const i32x2*>(smemA + offA + 1024u);
        f.b0 = *reinterpret_cast<const i32x2*>(smemB + offB);
        f.b1 = *reinterpret_cast<const i32x2*>(smemB + offB + 1024u);
        f.b2 = *reinterpret_cast<const i32x2*>(smemB + offB + 2048u);
        f.b3 = *reinterpret_cast<const i32x2*>(smemB + offB + 3072u);
    };

    auto mma_step = [&](const Frag6& f) __attribute__((always_inline)) {
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.b0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.b1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.b2, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a0, true, f.b3, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.b0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.b1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.b2, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, f.a1, true, f.b3, acc[1][3], false);
    };

    // Main pipelined K-loop (next_kt = 1 .. num_k_tiles - 1): zero inner-loop bounds branches,
    // 1-barrier-exposed kk=3, 24-VGPR ping-pong ds_load, 0 phantom waits.
    for (int32_t next_kt = 1; next_kt < num_k_tiles; ++next_kt) {
        if constexpr (A_TILED && K_ALIGNED64) {
            a_tile_kt += 8192;
        }
        if constexpr (B_TILED) {
            b_tile_kt += 8192;
        }
        ulong2 ga0, ga1, gb0, gb1;
        fetch_a(next_kt, a_tile_kt, ga0, ga1);
        __builtin_amdgcn_sched_barrier(0);
        fetch_b(next_kt, b_tile_kt, gb0, gb1);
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

        // Barrier #1: s_wait_dscnt 0x0 completes kk=3 loads into f1 before overwriting sA/sB
        lds_barrier_gfx12();
        store_ab_to_lds(ga0, ga1, gb0, gb1);
        __builtin_amdgcn_sched_barrier(0);
        // Overlap kk=3 WMMAs with 4x ds_store_b128 latency
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        // Barrier #2: next_kt LDS tile ready
        lds_barrier_gfx12();
    }

    // Peeled final K-tile (kt = num_k_tiles - 1), already staged in LDS.
    {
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
#endif
    // Ensure all waves finish reading sA/sB before reusing LDS for wave-private epilogue / LoRA.
    lds_barrier_gfx12();

    // Derive epilogue wave/lane indices after K-loop so they don't occupy VGPRs across the K-loop.
    int32_t ep_tid = tid;
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    asm volatile("" : "+v"(ep_tid));
#endif
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane = ep_tid & 31;
    const int32_t wave_m_base = (wave_id >> 1) * 32;
    const int32_t wave_n_base = (wave_id & 1) * 64;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    // Wave-private 2 KiB LDS-staged coalesced BF16x8 (global_store_b128) epilogue.
    BF16x8 (&wave_lds)[16][8] = sh.epilogue[wave_id];
    const int32_t tile_n_base = pid_n * 128 + wave_n_base;
    const bool full_n_tile = (pid_n * 128 + 128 <= N);
    const int32_t n_last = N - 1;
    const int32_t cta_m0 = pid_m * 128;
    const bool full_m_tile = (cta_m0 + 128 <= M);

    const int32_t gm_as = cta_m0 + wave_m_base + lane;
    const bool has_bias = (bias != nullptr);
    const uint16_t* const bias_u16 = has_bias
        ? reinterpret_cast<const uint16_t*>(bias)
        : reinterpret_cast<const uint16_t*>(b_scale);

    // Retired-LDS in-place LoRA Stage 2 fusion when HAS_LORA=true.
    // Done BEFORE computing epilogue-only indices/gv_u4 so they don't occupy VGPRs across LoRA.
    f32x8 facc[2][4];
    float my_a_scale = 0.0f;
    if constexpr (HAS_LORA) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const float raw_as_lora = a_scale[(gm_as < M) ? gm_as : (M - 1)];
        const float my_as_lora = (gm_as < M) ? raw_as_lora : 0.0f;
        float* lds_as = reinterpret_cast<float*>(&wave_lds[0][0]);
        lds_as[lane] = my_as_lora;
        wave_lds_fence_gfx12();

        // Convert acc[2][4] -> facc[2][4] one wm slice at a time, with sched_barrier per wn
        // so only 8 a_scale floats + 1 w_scale/w_bias pair are live (reuses acc VGPRs -> <= 118 VGPR).
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const float4 a0 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8);
            const float4 a1 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8 + 4);
            const float as[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int32_t gn = tile_n_base + wn * 16 + idx16;
                const bool valid_n = (gn < N);
                const int32_t gn_safe = valid_n ? gn : n_last;
                const float raw_s = b_scale[gn_safe];
                const uint16_t raw_b_u16 = bias_u16[gn_safe];
                __builtin_amdgcn_sched_barrier(0);
                const float w_bias = (valid_n && has_bias)
                    ? __uint_as_float(static_cast<uint32_t>(raw_b_u16) << 16)
                    : 0.0f;
                const float w_scale = valid_n ? raw_s : 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    facc[wm][wn][r] = static_cast<float>(acc[wm][wn][r]) * (as[r] * w_scale) + w_bias;
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        // Guardrail #1: CTA-wide barrier after all waves finish reading lds_as before writing sTmp/sLoraB.
        lds_barrier_gfx12();

        const int32_t R_pad = lora_desc.R_pad;
        const int32_t l_row = ep_tid >> 1;      // 0..127
        const int32_t l_c8  = (ep_tid & 1) * 8; // 0 or 8
        // Guardrail #2: XOR column index by (((row & 1) ^ ((row >> 2) & 1)) * 8) -> 0-way bank conflict
        // on both b128 LDS store and b128 WMMA fragment load across all 128 rows.
        const int32_t l_phys_c8 = l_c8 ^ (((l_row ^ (l_row >> 2)) & 1) * 8);
        const int32_t gm_lora = cta_m0 + l_row;
        const int32_t gn_lora = pid_n * 128 + l_row;
        const int32_t rM0 = wave_m_base + idx16;
        const int32_t rN0 = wave_n_base + idx16;
        // Invariant under +16 row offset because bit 0 and bit 2 are unchanged.
        const int32_t c_swiz_m = (half * 8) ^ (((rM0 ^ (rM0 >> 2)) & 1) * 8);
        const int32_t c_swiz_n = (half * 8) ^ (((rN0 ^ (rN0 >> 2)) & 1) * 8);

        for (int32_t rb = 0; rb < R_pad; rb += 16) {
            const uint4 v_tmp = (gm_lora < M)
                ? *reinterpret_cast<const uint4*>(lora_desc.tmp_bf16 + static_cast<int64_t>(gm_lora) * R_pad + rb + l_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v_lb = (gn_lora < N)
                ? *reinterpret_cast<const uint4*>(lora_desc.b_bf16 + static_cast<int64_t>(gn_lora) * R_pad + rb + l_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.lora.sTmp[l_row][l_phys_c8]) = v_tmp;
            *reinterpret_cast<uint4*>(&sh.lora.sLoraB[l_row][l_phys_c8]) = v_lb;
            lds_barrier_gfx12();

            const bf16x8 t0 = *reinterpret_cast<const bf16x8*>(&sh.lora.sTmp[rM0][c_swiz_m]);
            const bf16x8 t1 = *reinterpret_cast<const bf16x8*>(&sh.lora.sTmp[rM0 + 16][c_swiz_m]);
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const bf16x8 lb = *reinterpret_cast<const bf16x8*>(&sh.lora.sLoraB[rN0 + wn * 16][c_swiz_n]);
                // Swapped operand order (t_frag[wm], lb_frag[wn]) preserves M=half*8+r, N=idx16 layout.
                facc[0][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t0, lb, facc[0][wn]);
                facc[1][wn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t1, lb, facc[1][wn]);
            }
            lds_barrier_gfx12();
        }
#elif defined(__gfx1100__)
        const float raw_as_lora = a_scale[(gm_as < M) ? gm_as : (M - 1)];
        const float my_as_lora = (gm_as < M) ? raw_as_lora : 0.0f;
        float* lds_as = reinterpret_cast<float*>(&wave_lds[0][0]);
        lds_as[lane] = my_as_lora;
        r9700::arch::wave_lds_fence();

        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            float as[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                as[r] = lds_as[wm * 16 + r9700::arch::wmma_acc_row(half, r)];
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int32_t gn = tile_n_base + wn * 16 + idx16;
                const bool valid_n = (gn < N);
                const int32_t gn_safe = valid_n ? gn : n_last;
                const float raw_s = b_scale[gn_safe];
                const uint16_t raw_b_u16 = bias_u16[gn_safe];
                __builtin_amdgcn_sched_barrier(0);
                const float w_bias = (valid_n && has_bias)
                    ? __uint_as_float(static_cast<uint32_t>(raw_b_u16) << 16)
                    : 0.0f;
                const float w_scale = valid_n ? raw_s : 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    facc[wm][wn][r] = static_cast<float>(acc[wm][wn][r]) * (as[r] * w_scale) + w_bias;
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        r9700::arch::lds_barrier();

        const int32_t R_pad = lora_desc.R_pad;
        const int32_t l_row = ep_tid >> 1;
        const int32_t l_c8  = (ep_tid & 1) * 8;
        const int32_t gm_lora = cta_m0 + l_row;
        const int32_t gn_lora = pid_n * 128 + l_row;
        const int32_t rM0 = wave_m_base + idx16;
        const int32_t rN0 = wave_n_base + idx16;

        for (int32_t rb = 0; rb < R_pad; rb += 16) {
            const uint4 v_tmp = (gm_lora < M)
                ? *reinterpret_cast<const uint4*>(lora_desc.tmp_bf16 + static_cast<int64_t>(gm_lora) * R_pad + rb + l_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v_lb = (gn_lora < N)
                ? *reinterpret_cast<const uint4*>(lora_desc.b_bf16 + static_cast<int64_t>(gn_lora) * R_pad + rb + l_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.lora.sTmp[l_row][l_c8]) = v_tmp;
            *reinterpret_cast<uint4*>(&sh.lora.sLoraB[l_row][l_c8]) = v_lb;
            r9700::arch::lds_barrier();

            const r9700::arch::s16x16 t0 = *reinterpret_cast<const r9700::arch::s16x16*>(&sh.lora.sTmp[rM0][0]);
            const r9700::arch::s16x16 t1 = *reinterpret_cast<const r9700::arch::s16x16*>(&sh.lora.sTmp[rM0 + 16][0]);
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const r9700::arch::s16x16 lb = *reinterpret_cast<const r9700::arch::s16x16*>(&sh.lora.sLoraB[rN0 + wn * 16][0]);
                facc[0][wn] = r9700::arch::wmma_f32_16x16x16_bf16(t0, lb, facc[0][wn]);
                facc[1][wn] = r9700::arch::wmma_f32_16x16x16_bf16(t1, lb, facc[1][wn]);
            }
            r9700::arch::lds_barrier();
        }
#endif
    }

    [[maybe_unused]] const int32_t base_vec8 = (idx16 >> 3) ^ (half << 2);
    const int32_t elem_in_vec8 = idx16 & 7;
    const int32_t read_r_off = lane >> 3;   // 0..3
    const int32_t read_c_vec8 = lane & 7;   // 0..7
    const int32_t gn_base = tile_n_base + read_c_vec8 * 8;

    const bool fast_vec8_store = [&]() __attribute__((always_inline)) {
        if constexpr (FUSED_RES) {
            return full_n_tile &&
                   ((N & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(res_desc.x_inout) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(res_desc.gate_table) & 15ULL) == 0ULL);
        } else {
            return full_n_tile &&
                   ((ldc & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL);
        }
    }();

    // CTA-uniform ModSegment fast check & single BF16x8 gate preload (>99.3% of CTAs),
    // batched with wave-coalesced 32-row a_scale load when !HAS_LORA -> 1 s_wait_loadcnt for both.
    bool fast_uniform_fused = false;
    uint4 gv_u4{0u, 0u, 0u, 0u};
    if constexpr (FUSED_RES) {
        const int32_t cta_m1 = full_m_tile ? (cta_m0 + 127) : (M - 1);
        const int32_t uniform_mod_row = find_mod_row_range_gemm(
            res_desc.segments_dev, res_desc.n_segments,
            cta_m0 + res_desc.row_offset, cta_m1 + res_desc.row_offset);
        fast_uniform_fused = fast_vec8_store && full_m_tile && (uniform_mod_row >= 0);
        if constexpr (!HAS_LORA) {
            const float raw_as = a_scale[(gm_as < M) ? gm_as : (M - 1)];
            my_a_scale = (gm_as < M) ? raw_as : 0.0f;
        }
        if (fast_uniform_fused) {
            gv_u4 = *reinterpret_cast<const uint4*>(
                res_desc.gate_table + static_cast<int64_t>(uniform_mod_row) * N + gn_base);
        }
    } else if constexpr (!HAS_LORA) {
        const float raw_as = a_scale[(gm_as < M) ? gm_as : (M - 1)];
        my_a_scale = (gm_as < M) ? raw_as : 0.0f;
    }

    // Non-unrolled wm=0..1 + wn=0..3 epilogue: consumes acc[0][0..3] (or facc[0][0..3]) in-place.
    #pragma nounroll
    for (int wm = 0; wm < 2; ++wm) {
        if constexpr (HAS_LORA) {
            #pragma nounroll
            for (int wn = 0; wn < 4; ++wn) {
                const f32x8 fv = facc[0][0];
#if defined(__gfx1100__)
                const int32_t col_vec8 = (wn << 1) | (idx16 >> 3);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int32_t row16 = r9700::arch::wmma_acc_row(half, r);
                    const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                    wave_lds[row16][col_vec8 ^ sw].v[elem_in_vec8] = fast_f32_to_bf16_rne(fv[r]);
                }
#else
                const int32_t wn_xor = base_vec8 ^ (wn << 1);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    wave_lds[half * 8 + r][wn_xor ^ r].v[elem_in_vec8] = fast_f32_to_bf16_rne(fv[r]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int r = 4; r < 8; ++r) {
                    wave_lds[half * 8 + r][wn_xor ^ r].v[elem_in_vec8] = fast_f32_to_bf16_rne(fv[r]);
                }
#endif
                facc[0][0] = facc[0][1];
                facc[0][1] = facc[0][2];
                facc[0][2] = facc[0][3];
            }
        } else {
            // Broadcast 32-row wave a_scale through wave-private LDS -> 2x float4 (ds_load_b128) for all M.
            float* lds_as = reinterpret_cast<float*>(&wave_lds[0][0]);
            lds_as[lane] = my_a_scale;
            wave_lds_fence_gfx12();
#if defined(__gfx1100__)
            float as[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                as[r] = lds_as[wm * 16 + r9700::arch::wmma_acc_row(half, r)];
            }
            wave_lds_fence_gfx12();
#else
            const float4 a0 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8);
            const float4 a1 = *reinterpret_cast<const float4*>(lds_as + wm * 16 + half * 8 + 4);
            wave_lds_fence_gfx12();
            const float as[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#endif

            #pragma nounroll
            for (int wn = 0; wn < 4; ++wn) {
                const int32_t gn = tile_n_base + wn * 16 + idx16;
                const bool valid_n = (gn < N);
                const int32_t gn_safe = valid_n ? gn : n_last;
                const float raw_s = b_scale[gn_safe];
                const uint16_t raw_b_u16 = bias_u16[gn_safe];
                __builtin_amdgcn_sched_barrier(0);
                const float w_bias  = (valid_n && has_bias)
                    ? __uint_as_float(static_cast<uint32_t>(raw_b_u16) << 16)
                    : 0.0f;
                const float w_scale = valid_n ? raw_s : 0.0f;
                const i32x8 cv = acc[0][0];
#if defined(__gfx1100__)
                const int32_t col_vec8 = (wn << 1) | (idx16 >> 3);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int32_t row16 = r9700::arch::wmma_acc_row(half, r);
                    const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                    const float val = static_cast<float>(cv[r]) * (as[r] * w_scale) + w_bias;
                    wave_lds[row16][col_vec8 ^ sw].v[elem_in_vec8] = fast_f32_to_bf16_rne(val);
                }
#else
                const int32_t wn_xor = base_vec8 ^ (wn << 1);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float val = static_cast<float>(cv[r]) * (as[r] * w_scale) + w_bias;
                    wave_lds[half * 8 + r][wn_xor ^ r].v[elem_in_vec8] = fast_f32_to_bf16_rne(val);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int r = 4; r < 8; ++r) {
                    const float val = static_cast<float>(cv[r]) * (as[r] * w_scale) + w_bias;
                    wave_lds[half * 8 + r][wn_xor ^ r].v[elem_in_vec8] = fast_f32_to_bf16_rne(val);
                }
#endif
                acc[0][0] = acc[0][1];
                acc[0][1] = acc[0][2];
                acc[0][2] = acc[0][3];
            }
        }
        wave_lds_fence_gfx12();

        const int32_t tile_m_base = cta_m0 + wave_m_base + wm * 16;
        if constexpr (FUSED_RES) {
            if (fast_uniform_fused) {
                __hip_bfloat16* x_base =
                    res_desc.x_inout + static_cast<int64_t>(tile_m_base + read_r_off) * N + gn_base;
                const int64_t row_stride4 = static_cast<int64_t>(N) * 4;
                // Issue all 4x global_load_b128 upfront (px0 newest so 1 s_wait_loadcnt 0x0 drains all 4)
                const uint4 px3 = *reinterpret_cast<const uint4*>(x_base + row_stride4 * 3);
                const uint4 px2 = *reinterpret_cast<const uint4*>(x_base + row_stride4 * 2);
                const uint4 px1 = *reinterpret_cast<const uint4*>(x_base + row_stride4);
                const uint4 px0 = *reinterpret_cast<const uint4*>(x_base);
                __builtin_amdgcn_sched_barrier(0);
                uint4 rx0 = px0, rx1 = px1, rx2 = px2, rx3 = px3;
                #pragma nounroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                    const uint4 pak = *reinterpret_cast<const uint4*>(&wave_lds[row16][read_c_vec8 ^ sw]);
                    *reinterpret_cast<uint4*>(x_base + p * row_stride4) =
                        fused_res_vec8_u4(rx0, pak, gv_u4);
                    rx0 = rx1; rx1 = rx2; rx2 = rx3;
                }
            } else {
                // Compact cold boundary / non-uniform ModSegment path (<0.7% of CTAs)
                #pragma nounroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t gm = tile_m_base + row16;
                    if (gm < M && gn_base < N) {
                        const int32_t mod_row = find_mod_row_gemm(
                            res_desc.segments_dev, res_desc.n_segments, gm + res_desc.row_offset);
                        if (mod_row >= 0) {
                            const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                            const int32_t col_slot = read_c_vec8 ^ sw;
                            __hip_bfloat16* x_ptr = res_desc.x_inout + static_cast<int64_t>(gm) * N + gn_base;
                            const __hip_bfloat16* g_ptr = res_desc.gate_table + static_cast<int64_t>(mod_row) * N + gn_base;
                            #pragma nounroll
                            for (int i = 0; i < 8; ++i) {
                                if (gn_base + i < N) {
                                    const uint16_t raw_g = reinterpret_cast<const uint16_t*>(g_ptr)[i];
                                    __builtin_amdgcn_sched_barrier(0);
                                    const uint16_t raw_x = reinterpret_cast<const uint16_t*>(x_ptr)[i];
                                    __builtin_amdgcn_sched_barrier(0);
                                    const float xv = __uint_as_float(static_cast<uint32_t>(raw_x) << 16);
                                    const float g  = __uint_as_float(static_cast<uint32_t>(raw_g) << 16);
                                    const float dv = __bfloat162float(wave_lds[row16][col_slot].v[i]);
                                    x_ptr[i] = fast_f32_to_bf16_rne(xv + dv * g);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (fast_vec8_store && full_m_tile) {
                __hip_bfloat16* dst_base =
                    out_bf16 + static_cast<int64_t>(tile_m_base + read_r_off) * ldc + gn_base;
                const int64_t row_stride4 = ldc * 4;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                    const uint4 pak = *reinterpret_cast<const uint4*>(&wave_lds[row16][read_c_vec8 ^ sw]);
                    *reinterpret_cast<uint4*>(dst_base + p * row_stride4) = pak;
                }
            } else {
                #pragma nounroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t gm = tile_m_base + row16;
                    if (gm < M && gn_base < N) {
                        const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                        const int32_t col_slot = read_c_vec8 ^ sw;
                        __hip_bfloat16* dst = out_bf16 + static_cast<int64_t>(gm) * ldc + gn_base;
                        #pragma nounroll
                        for (int i = 0; i < 8; ++i) {
                            if (gn_base + i < N) {
                                dst[i] = wave_lds[row16][col_slot].v[i];
                            }
                        }
                    }
                }
            }
        }
        if (wm == 0) {
            if constexpr (HAS_LORA) {
                facc[0][0] = facc[1][0];
                facc[0][1] = facc[1][1];
                facc[0][2] = facc[1][2];
                facc[0][3] = facc[1][3];
            } else {
                acc[0][0] = acc[1][0];
                acc[0][1] = acc[1][1];
                acc[0][2] = acc[1][2];
                acc[0][3] = acc[1][3];
            }
            wave_lds_fence_gfx12();
        }
    }
}

template <bool A_TILED, bool B_TILED, bool K_ALIGNED64, bool FUSED_RES = false, bool BOTH_PRESWIZ = false>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#endif
void gemm_i8_wmma_128x128x64_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    CtaSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    GemmFusedGatedResidualDesc res_desc,
    const int32_t* __restrict__ d_runtime_m)
{
    gemm_i8_wmma_128x128x64_impl<A_TILED, B_TILED, K_ALIGNED64, FUSED_RES, BOTH_PRESWIZ, false>(
        a_i8, b_i8, a_scale, b_scale, bias, out_bf16,
        M, N, K, ldc, grid_m, num_k_tiles, swizzle,
        a_preswiz_rt, b_preswiz_rt, res_desc, GemmFusedLoraDesc{}, d_runtime_m);
}

// Cold fallback for K % 64 != 0: relaxed to 10 waves/EU so load_row16_safe keeps vgpr_spill_count == 0.
template <bool B_TILED, bool FUSED_RES = false>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 10)))
#endif
void gemm_i8_wmma_128x128x64_unaligned_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    CtaSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    GemmFusedGatedResidualDesc res_desc,
    const int32_t* __restrict__ d_runtime_m)
{
    gemm_i8_wmma_128x128x64_impl<false, B_TILED, false, FUSED_RES, false, false>(
        a_i8, b_i8, a_scale, b_scale, bias, out_bf16,
        M, N, K, ldc, grid_m, num_k_tiles, swizzle,
        a_preswiz_rt, b_preswiz_rt, res_desc, GemmFusedLoraDesc{}, d_runtime_m);
}

template <bool A_TILED, bool B_TILED, bool K_ALIGNED64, bool FUSED_RES = false, bool BOTH_PRESWIZ = false>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#endif
void gemm_i8_wmma_128x128x64_lora_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    CtaSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    GemmFusedGatedResidualDesc res_desc,
    GemmFusedLoraDesc lora_desc,
    const int32_t* __restrict__ d_runtime_m)
{
    gemm_i8_wmma_128x128x64_impl<A_TILED, B_TILED, K_ALIGNED64, FUSED_RES, BOTH_PRESWIZ, true>(
        a_i8, b_i8, a_scale, b_scale, bias, out_bf16,
        M, N, K, ldc, grid_m, num_k_tiles, swizzle,
        a_preswiz_rt, b_preswiz_rt, res_desc, lora_desc, d_runtime_m);
}

// Cold LoRA fallback for untiled A/B or K % 64 != 0: relaxed to 10 waves/EU to keep vgpr_spill_count == 0.
template <bool A_TILED, bool B_TILED, bool K_ALIGNED64, bool FUSED_RES = false>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 10)))
#endif
void gemm_i8_wmma_128x128x64_lora_cold_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t ldc,
    int32_t grid_m,
    int32_t num_k_tiles,
    CtaSwizzleDesc swizzle,
    bool a_preswiz_rt,
    bool b_preswiz_rt,
    GemmFusedGatedResidualDesc res_desc,
    GemmFusedLoraDesc lora_desc,
    const int32_t* __restrict__ d_runtime_m)
{
    gemm_i8_wmma_128x128x64_impl<A_TILED, B_TILED, K_ALIGNED64, FUSED_RES, false, true>(
        a_i8, b_i8, a_scale, b_scale, bias, out_bf16,
        M, N, K, ldc, grid_m, num_k_tiles, swizzle,
        a_preswiz_rt, b_preswiz_rt, res_desc, lora_desc, d_runtime_m);
}

} // namespace

size_t tiled_weight_i8_bytes(int32_t N, int32_t K) {
    if (N <= 0 || K <= 0) return 0;
    const uint64_t n_pad = ((static_cast<uint64_t>(N) + kTileN - 1ULL) / kTileN) * kTileN;
    const uint64_t k_pad = ((static_cast<uint64_t>(K) + kTileK - 1ULL) / kTileK) * kTileK;
    if (k_pad > 0 && n_pad > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / k_pad) {
        return 0;
    }
    return static_cast<size_t>(n_pad * k_pad);
}

int32_t tiled_a_padded_rows(int32_t M) {
    if (M <= 0) return 0;
    const int64_t padded = ((static_cast<int64_t>(M) + kTileM - 1) / kTileM) * kTileM;
    if (padded > std::numeric_limits<int32_t>::max()) return 0;
    return static_cast<int32_t>(padded);
}

void launch_repack_weight_i8_tiled(
    const int8_t* w_rowmajor,
    int8_t* w_tiled,
    int32_t N, int32_t K, hipStream_t stream,
    bool preswizzle)
{
    if (N <= 0 || K <= 0) return;
    const int64_t num_n_tiles_64 = (static_cast<int64_t>(N) + kTileN - 1) / kTileN;
    const int64_t num_k_tiles_64 = (static_cast<int64_t>(K) + kTileK - 1) / kTileK;
    if (num_n_tiles_64 <= 0 || num_k_tiles_64 <= 0 ||
        num_n_tiles_64 > std::numeric_limits<int32_t>::max() ||
        num_k_tiles_64 > std::numeric_limits<int32_t>::max()) {
        return;
    }
    const int32_t num_n_tiles = static_cast<int32_t>(num_n_tiles_64);
    const int32_t num_k_tiles = static_cast<int32_t>(num_k_tiles_64);
    dim3 grid(static_cast<uint32_t>(num_k_tiles), static_cast<uint32_t>(num_n_tiles), 1);
    if (preswizzle) {
        hipLaunchKernelGGL(
            (repack_weight_i8_tiled_kernel<true>),
            grid, dim3(256), 0, stream,
            w_rowmajor, w_tiled, N, K, num_k_tiles);
    } else {
        hipLaunchKernelGGL(
            (repack_weight_i8_tiled_kernel<false>),
            grid, dim3(256), 0, stream,
            w_rowmajor, w_tiled, N, K, num_k_tiles);
    }
}

void launch_gemm_i8_bf16_lora(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    const GemmFusedGatedResidualDesc* fused_res,
    bool a_preswizzled,
    int64_t out_row_stride_elems,
    const GemmFusedLoraDesc* lora_desc,
    const int32_t* d_runtime_m)
{
    if (M <= 0 || w.N <= 0 || w.K <= 0) return;

    const bool use_fused_res = (fused_res != nullptr && fused_res->x_inout != nullptr);
    GemmFusedGatedResidualDesc res_desc{};
    if (use_fused_res) {
        if (fused_res->gate_table == nullptr ||
            fused_res->segments_dev == nullptr ||
            fused_res->n_segments <= 0) {
            return;
        }
        res_desc = *fused_res;
    } else if (out_bf16 == nullptr) {
        return;
    }

    const bool has_lora = (lora_desc != nullptr && lora_desc->active() && ((lora_desc->R_pad & 15) == 0));
    GemmFusedLoraDesc l_desc{};
    if (has_lora) {
        l_desc = *lora_desc;
    }

    const int64_t ldc = (out_row_stride_elems > 0) ? out_row_stride_elems : static_cast<int64_t>(w.N);
    const bool k_aligned64 = ((w.K & 63) == 0);
    const bool a_preswiz_eff = a_tiled && k_aligned64 && a_preswizzled;
    const bool b_preswiz_eff = w.weight_tiled && w.weight_preswizzled;

    const bool can_use_gemv =
        !has_lora &&
        (M <= 8) &&
        !((a_tiled || w.weight_tiled) && (((w.K & 15) != 0) || (a_tiled && !k_aligned64)));
    if (can_use_gemv) {
        const int64_t blocks_64 = (static_cast<int64_t>(w.N) + 7) / 8;
        if (blocks_64 <= 0 || blocks_64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            return;
        }
        const uint32_t blocks = static_cast<uint32_t>(blocks_64);
        if (use_fused_res) {
            hipLaunchKernelGGL(
                (gemv_i8_bf16_kernel<true>),
                dim3(blocks), dim3(256), 0, stream,
                a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16,
                M, w.N, w.K, ldc, a_tiled, w.weight_tiled, a_preswiz_eff, b_preswiz_eff, res_desc, d_runtime_m);
        } else {
            hipLaunchKernelGGL(
                (gemv_i8_bf16_kernel<false>),
                dim3(blocks), dim3(256), 0, stream,
                a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16,
                M, w.N, w.K, ldc, a_tiled, w.weight_tiled, a_preswiz_eff, b_preswiz_eff, res_desc, d_runtime_m);
        }
        return;
    }

    const int64_t grid_m_64 = (static_cast<int64_t>(M) + kTileM - 1) / kTileM;
    const int64_t grid_n_64 = (static_cast<int64_t>(w.N) + kTileN - 1) / kTileN;
    const int64_t num_k_tiles_64 = (static_cast<int64_t>(w.K) + kTileK - 1) / kTileK;
    if (grid_m_64 <= 0 || grid_n_64 <= 0 || num_k_tiles_64 <= 0 ||
        grid_m_64 > std::numeric_limits<int32_t>::max() ||
        grid_n_64 > std::numeric_limits<int32_t>::max() ||
        num_k_tiles_64 > std::numeric_limits<int32_t>::max()) {
        return;
    }
    const uint64_t total_ctas = static_cast<uint64_t>(grid_m_64) * static_cast<uint64_t>(grid_n_64);
    if (total_ctas == 0 || total_ctas > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return;
    }
    const int32_t grid_m = static_cast<int32_t>(grid_m_64);
    const int32_t grid_n = static_cast<int32_t>(grid_n_64);
    const int32_t num_k_tiles = static_cast<int32_t>(num_k_tiles_64);
    const dim3 grid(static_cast<uint32_t>(total_ctas));
    const dim3 block(256);

    // 192-CTA dimension-aware L3 swizzle parameters + host-precomputed FastDivmod
    int32_t group_m = 8;
    if (grid_m < 32 || grid_n < 16) {
        group_m = 8;
    } else if (w.K >= 20480) {
        group_m = 8;
    } else if (w.K >= 12288) {
        group_m = 16;
    } else if (w.K <= 5376) {
        group_m = std::min<int32_t>(64, grid_m);
    } else if (w.K <= 6144 && grid_n >= 42) {
        group_m = std::min<int32_t>(48, grid_m);
    } else {
        group_m = 32;
    }
    if (group_m > grid_m) {
        group_m = grid_m;
    }
    const int32_t rem_m_raw = grid_m % group_m;
    const int32_t tail_group_m = (rem_m_raw == 0) ? group_m : rem_m_raw;

    const uint64_t group_ctas = static_cast<uint64_t>(group_m) * static_cast<uint64_t>(grid_n);
    if (group_ctas == 0 || group_ctas > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return;
    }
    CtaSwizzleDesc swizzle{};
    swizzle.fd_group = FastDivmod::make(static_cast<uint32_t>(group_ctas));
    swizzle.fd_gm = FastDivmod::make(static_cast<uint32_t>(group_m));
    swizzle.fd_tail_gm = FastDivmod::make(static_cast<uint32_t>(tail_group_m));
    swizzle.group_m = static_cast<uint32_t>(group_m);
    swizzle.n_full_strips = (w.N >= 24576 && grid_n >= 4) ? (static_cast<uint32_t>(grid_n) & ~3u) : 0u;

    auto launch_variant = [&]<bool AT, bool BT, bool KA, bool FUSED, bool PRESWIZ>(bool ap_rt, bool bp_rt) {
        if (has_lora) {
            if constexpr (AT && BT && KA) {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_lora_kernel<AT, BT, KA, FUSED, PRESWIZ>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, ldc,
                    grid_m, num_k_tiles, swizzle, ap_rt, bp_rt, res_desc, l_desc, d_runtime_m);
            } else {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_lora_cold_kernel<AT, BT, KA, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, ldc,
                    grid_m, num_k_tiles, swizzle, ap_rt, bp_rt, res_desc, l_desc, d_runtime_m);
            }
        } else if constexpr (!KA) {
            hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_unaligned_kernel<BT, FUSED>), grid, block, 0, stream,
                a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, ldc,
                grid_m, num_k_tiles, swizzle, ap_rt, bp_rt, res_desc, d_runtime_m);
        } else {
            hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<AT, BT, KA, FUSED, PRESWIZ>), grid, block, 0, stream,
                a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, ldc,
                grid_m, num_k_tiles, swizzle, ap_rt, bp_rt, res_desc, d_runtime_m);
        }
    };

    auto dispatch_wmma = [&]<bool FUSED>() {
        if (k_aligned64) {
            if (a_tiled && w.weight_tiled) {
                if (a_preswiz_eff && b_preswiz_eff) {
                    launch_variant.template operator()<true, true, true, FUSED, true>(true, true);
                } else {
                    launch_variant.template operator()<true, true, true, FUSED, false>(a_preswiz_eff, b_preswiz_eff);
                }
            } else if (!a_tiled && w.weight_tiled) {
                launch_variant.template operator()<false, true, true, FUSED, false>(false, b_preswiz_eff);
            } else if (a_tiled && !w.weight_tiled) {
                launch_variant.template operator()<true, false, true, FUSED, false>(a_preswiz_eff, false);
            } else {
                launch_variant.template operator()<false, false, true, FUSED, false>(false, false);
            }
        } else {
            if (w.weight_tiled) {
                launch_variant.template operator()<false, true, false, FUSED, false>(false, b_preswiz_eff);
            } else {
                launch_variant.template operator()<false, false, false, FUSED, false>(false, false);
            }
        }
    };

    if (use_fused_res) {
        dispatch_wmma.template operator()<true>();
    } else {
        dispatch_wmma.template operator()<false>();
    }
}

void launch_gemm_i8_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    const GemmFusedGatedResidualDesc* fused_res,
    bool a_preswizzled,
    int64_t out_row_stride_elems,
    const int32_t* d_runtime_m)
{
    launch_gemm_i8_bf16_lora(
        a_i8, w, a_scale_f32, out_bf16, M, a_tiled, stream,
        fused_res, a_preswizzled, out_row_stride_elems, nullptr, d_runtime_m);
}

} // namespace r9700::kernels

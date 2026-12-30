#include "r9700/conv3d_wmma.hpp"
#include "r9700/arch_traits.hpp"
#include "r9700/kernels.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace r9700::kernels {

namespace {

using f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using bf16x8 = __bf16   __attribute__((ext_vector_type(8)));
using f32x8  = float    __attribute__((ext_vector_type(8)));

struct alignas(16) Half8 {
    __half v[8];
};
struct alignas(16) BF16_8 {
    __hip_bfloat16 v[8];
};
static_assert(sizeof(Half8) == 16 && sizeof(BF16_8) == 16);
static_assert(sizeof(f16x8) == 16 && sizeof(bf16x8) == 16);

[[maybe_unused]] __device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier();
#else
    __syncthreads();
#endif
}

// Bit-exact RNE FP32 -> BF16 for all finite, +/-0, and +/-Inf values (0 v_cmp_u_f32 / 0 cndmask).
__device__ __forceinline__ __hip_bfloat16 fast_f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    __hip_bfloat16_raw raw{static_cast<uint16_t>(r >> 16)};
    return __hip_bfloat16(raw);
}

__device__ __forceinline__ float fast_f32_round_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return __uint_as_float(r & 0xFFFF0000u);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t pack_2xf32_to_bf16_u32(float a, float b) {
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

__device__ __forceinline__ int32_t reflect_coord_dev(int32_t idx, int32_t len) {
    if (len <= 1) return 0;
    const int32_t period = 2 * (len - 1);
    int32_t a = idx < 0 ? -idx : idx;
    if (a >= period) a %= period;
    return a < len ? a : (period - a);
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float load_bias_f32(const void* bias, DType dt, int32_t idx) {
    if (dt == DType::F32) {
        return static_cast<const float*>(bias)[idx];
    }
    if (dt == DType::BF16) {
        return __bfloat162float(static_cast<const __hip_bfloat16*>(bias)[idx]);
    }
    return __half2float(static_cast<const __half*>(bias)[idx]);
}

template <bool IsBF16>
__device__ __forceinline__ float load_io_elem_f32(const void* ptr, int64_t idx) {
    if constexpr (IsBF16) {
        return __bfloat162float(static_cast<const __hip_bfloat16*>(ptr)[idx]);
    } else {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    }
}

template <bool IsBF16>
__device__ __forceinline__ void store_io_elem_f32(void* ptr, int64_t idx, float v) {
    if constexpr (IsBF16) {
        static_cast<__hip_bfloat16*>(ptr)[idx] = fast_f32_to_bf16_rne(v);
    } else {
        static_cast<__half*>(ptr)[idx] = __float2half(v);
    }
}

template <bool IsBF16>
__device__ __forceinline__ f32x8 wmma_16x16x16_w32(uint4 b_u4, uint4 a_u4, f32x8 acc) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    if constexpr (IsBF16) {
        const bf16x8 bf = __builtin_bit_cast(bf16x8, b_u4);
        const bf16x8 af = __builtin_bit_cast(bf16x8, a_u4);
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bf, af, acc);
    } else {
        const f16x8 bf = __builtin_bit_cast(f16x8, b_u4);
        const f16x8 af = __builtin_bit_cast(f16x8, a_u4);
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bf, af, acc);
    }
#else
    (void)b_u4;
    (void)a_u4;
    return acc;
#endif
}

inline bool is_aligned_16b(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

struct Conv3dWmmaParams {
    const void* input;
    const void* weight;
    const void* bias;
    const void* residual;
    void* output;

    DType bias_dtype;
    uint8_t apply_silu;
    uint8_t round_before_residual;
    uint8_t out_vec8_ok;
    uint8_t res_vec8_ok;

    int32_t batch;
    int32_t in_t;
    int32_t in_h;
    int32_t in_w;
    int32_t c_in;
    int32_t c_in_vec;
    int32_t c_in_tiles;
    int32_t c_out;

    int32_t eff_out_t;
    int32_t out_h;
    int32_t out_w;
    int32_t out_t_start;

    int32_t k_t;
    int32_t k_h;
    int32_t k_w;
    int32_t k_spatial;
    int32_t K;
    int32_t K_vec;
    int32_t M;

    int32_t stride_t;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_t_before;
    int32_t pad_h_before;
    int32_t pad_w_before;

    // Group-M=8 2D CTA L3 Swizzle descriptors
    uint32_t grid_m;
    uint32_t group_m;
    FastDivmod fd_group;
    FastDivmod fd_gm;
    FastDivmod fd_tail_gm;

    // Output coordinate & general K-loop FastDivmods
    FastDivmod fd_ow;
    FastDivmod fd_oh;
    FastDivmod fd_ot;
    FastDivmod fd_kw;
    FastDivmod fd_kh;
    FastDivmod fd_cin;
};

__device__ __forceinline__ void decode_cta_swizzle(
    const Conv3dWmmaParams& p,
    int32_t& pid_m,
    int32_t& pid_n)
{
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    uint32_t group_id = 0u, pid_in_group = 0u;
    p.fd_group.divmod(pid, group_id, pid_in_group);
    const uint32_t first_pid_m = group_id * p.group_m;
    const uint32_t rem_m = p.grid_m - first_pid_m;
    const FastDivmod fd_m = (rem_m < p.group_m) ? p.fd_tail_gm : p.fd_gm;
    uint32_t pid_n_u = 0u, local_m_u = 0u;
    fd_m.divmod(pid_in_group, pid_n_u, local_m_u);
    pid_m = static_cast<int32_t>(first_pid_m + local_m_u);
    pid_n = static_cast<int32_t>(pid_n_u);
}

__device__ __forceinline__ void decode_out_row(
    const Conv3dWmmaParams& p,
    int32_t gm,
    int32_t& b_in_t_base,
    int32_t& ot_s,
    int32_t& oh_s,
    int32_t& ow_s)
{
    uint32_t tmp0 = 0u, tmp1 = 0u, b = 0u, ot_rel = 0u, oh = 0u, ow = 0u;
    p.fd_ow.divmod(static_cast<uint32_t>(gm), tmp0, ow);
    p.fd_oh.divmod(tmp0, tmp1, oh);
    p.fd_ot.divmod(tmp1, b, ot_rel);
    b_in_t_base = static_cast<int32_t>(b) * p.in_t;
    ot_s = (static_cast<int32_t>(ot_rel) + p.out_t_start) * p.stride_t - p.pad_t_before;
    oh_s = static_cast<int32_t>(oh) * p.stride_h - p.pad_h_before;
    ow_s = static_cast<int32_t>(ow) * p.stride_w - p.pad_w_before;
}

template <Conv3dPadMode PadMode>
__device__ __forceinline__ bool resolve_in_coord(
    const Conv3dWmmaParams& p,
    int32_t ot_s, int32_t oh_s, int32_t ow_s,
    int32_t kt, int32_t kh, int32_t kw,
    int32_t& it, int32_t& ih, int32_t& iw)
{
    it = ot_s + kt;
    ih = oh_s + kh;
    iw = ow_s + kw;
    if constexpr (PadMode == Conv3dPadMode::Zero) {
        return (static_cast<uint32_t>(it) < static_cast<uint32_t>(p.in_t)) &&
               (static_cast<uint32_t>(ih) < static_cast<uint32_t>(p.in_h)) &&
               (static_cast<uint32_t>(iw) < static_cast<uint32_t>(p.in_w));
    } else if constexpr (PadMode == Conv3dPadMode::ReflectSpatialZeroTemporal) {
        if (static_cast<uint32_t>(it) >= static_cast<uint32_t>(p.in_t)) return false;
        ih = reflect_coord_dev(ih, p.in_h);
        iw = reflect_coord_dev(iw, p.in_w);
        return true;
    } else {
        if (static_cast<uint32_t>(ih) >= static_cast<uint32_t>(p.in_h) ||
            static_cast<uint32_t>(iw) >= static_cast<uint32_t>(p.in_w)) {
            return false;
        }
        if (it < 0) it = 0;
        else if (it >= p.in_t) it = p.in_t - 1;
        return true;
    }
}

template <bool IsBF16>
__device__ __forceinline__ void store_epilogue_8(
    const Conv3dWmmaParams& p,
    int32_t gm,
    int32_t nb,
    const f32x8& acc,
    const float (&bvec)[8])
{
    if (gm >= p.M || nb >= p.c_out) return;
    const int64_t row_off = static_cast<int64_t>(gm) * p.c_out;
    if (p.out_vec8_ok && (nb + 8 <= p.c_out)) {
        const int64_t vec_idx = (row_off + nb) >> 3;
        if constexpr (IsBF16) {
            BF16_8 res_v{};
            if (p.residual != nullptr && p.res_vec8_ok) {
                res_v = __builtin_bit_cast(BF16_8, reinterpret_cast<const uint4*>(p.residual)[vec_idx]);
            }
            float vals[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                float v = acc[r] + bvec[r];
                if (p.residual != nullptr) {
                    if (p.round_before_residual) {
                        v = fast_f32_round_bf16(v);
                    }
                    v += p.res_vec8_ok ? __bfloat162float(res_v.v[r]) : load_io_elem_f32<true>(p.residual, row_off + nb + r);
                }
                if (p.apply_silu) v = fast_silu(v);
                vals[r] = v;
            }
            const uint4 packed = make_uint4(
                pack_2xf32_to_bf16_u32(vals[0], vals[1]),
                pack_2xf32_to_bf16_u32(vals[2], vals[3]),
                pack_2xf32_to_bf16_u32(vals[4], vals[5]),
                pack_2xf32_to_bf16_u32(vals[6], vals[7]));
            reinterpret_cast<uint4*>(p.output)[vec_idx] = packed;
        } else {
            Half8 res_v{};
            if (p.residual != nullptr && p.res_vec8_ok) {
                res_v = __builtin_bit_cast(Half8, reinterpret_cast<const uint4*>(p.residual)[vec_idx]);
            }
            Half8 out_v{};
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                float v = acc[r] + bvec[r];
                if (p.residual != nullptr) {
                    if (p.round_before_residual) {
                        v = __half2float(__float2half(v));
                    }
                    v += p.res_vec8_ok ? __half2float(res_v.v[r]) : load_io_elem_f32<false>(p.residual, row_off + nb + r);
                }
                if (p.apply_silu) v = fast_silu(v);
                out_v.v[r] = __float2half(v);
            }
            reinterpret_cast<uint4*>(p.output)[vec_idx] = __builtin_bit_cast(uint4, out_v);
        }
    } else {
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t gn = nb + r;
            if (gn < p.c_out) {
                float v = acc[r] + bvec[r];
                if (p.residual != nullptr) {
                    if (p.round_before_residual) {
                        if constexpr (IsBF16) {
                            v = fast_f32_round_bf16(v);
                        } else {
                            v = __half2float(__float2half(v));
                        }
                    }
                    v += load_io_elem_f32<IsBF16>(p.residual, row_off + gn);
                }
                if (p.apply_silu) v = fast_silu(v);
                store_io_elem_f32<IsBF16>(p.output, row_off + gn, v);
            }
        }
    }
}

#if defined(__gfx1100__)
struct U4Pair {
    uint4 lo;
    uint4 hi;
};

template <bool IsBF16>
__device__ __forceinline__ f32x8 wmma_16x16x16_w32_gfx11(
    uint4 b_lo, uint4 b_hi, uint4 a_lo, uint4 a_hi, f32x8 acc)
{
    if constexpr (IsBF16) {
        const r9700::arch::s16x16 bf = __builtin_bit_cast(r9700::arch::s16x16, U4Pair{b_lo, b_hi});
        const r9700::arch::s16x16 af = __builtin_bit_cast(r9700::arch::s16x16, U4Pair{a_lo, a_hi});
        return r9700::arch::wmma_f32_16x16x16_bf16(bf, af, acc);
    } else {
        const r9700::arch::f16x16 bf = __builtin_bit_cast(r9700::arch::f16x16, U4Pair{b_lo, b_hi});
        const r9700::arch::f16x16 af = __builtin_bit_cast(r9700::arch::f16x16, U4Pair{a_lo, a_hi});
        return r9700::arch::wmma_f32_16x16x16_f16(bf, af, acc);
    }
}

template <bool IsBF16>
__device__ __forceinline__ void store_epilogue_8_gfx11(
    const Conv3dWmmaParams& p,
    int32_t gm,
    int32_t n_tile_base,
    int32_t half,
    const f32x8& acc,
    const float (&bvec)[8])
{
    if (gm >= p.M || n_tile_base >= p.c_out) return;
    const int64_t row_off = static_cast<int64_t>(gm) * p.c_out;
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        const int32_t gn = n_tile_base + r9700::arch::wmma_acc_row(half, r);
        if (gn < p.c_out) {
            float v = acc[r] + bvec[r];
            if (p.residual != nullptr) {
                if (p.round_before_residual) {
                    if constexpr (IsBF16) {
                        v = fast_f32_round_bf16(v);
                    } else {
                        v = __half2float(__float2half(v));
                    }
                }
                v += load_io_elem_f32<IsBF16>(p.residual, row_off + gn);
            }
            if (p.apply_silu) v = fast_silu(v);
            store_io_elem_f32<IsBF16>(p.output, row_off + gn, v);
        }
    }
}
#endif

struct Frag6U4 {
    uint4 a0, a1;
    uint4 b0, b1, b2, b3;
};

// High-throughput native gfx1201 Wave32 implicit-GEMM 3D convolution kernel.
// Tile: BM=128, BN=128, BK=32; Block: 256 threads (8 Wave32 = 4 M-waves x 2 N-waves, 32x64/wave = 8 WMMAs/step).
// LDS: 128*32*2B (8 KiB) + 128*32*2B (8 KiB) = 16 KiB conflict-free XOR-swizzled (c ^ ((r >> 1) & 3)).
// Pipelined K-loop: overlaps next-tile global_load_b128 with current-tile LDS loads & 8 WMMAs,
// overlaps 2nd-half 8 WMMAs with ds_store_b128; ZERO FastDivmod inside K-loop; Group-M=8 2D CTA L3 Swizzle.
// Supports:
//   - Is1x1x1=false: arbitrary 3D (kT, kH, kW), stride, PadMode with C_in % 32 == 0.
//   - Is1x1x1=true:  direct 1x1x1 stride=1 pad=0 GEMM fast-path for any C_in % 8 == 0.
template <bool IsBF16, Conv3dPadMode PadMode, bool Is1x1x1>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) __launch_bounds__(256)
#endif
void k_conv3d_wmma_128x128x32(Conv3dWmmaParams p) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ uint4 smem_a[128][4];
    __shared__ uint4 smem_b[128][4];

    int32_t pid_m = 0, pid_n = 0;
    decode_cta_swizzle(p, pid_m, pid_n);
    const int32_t m_base = pid_m * 128;
    const int32_t n_base = pid_n * 128;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r0 = tid >> 2;       // 0..63
    const int32_t r1 = r0 + 64;        // 64..127
    const int32_t c_ld = tid & 3;      // 0..3 (chunk of 8 elements)
    const int32_t swiz_ld = c_ld ^ ((r0 >> 1) & 3);

    const int32_t gm0_ld = m_base + r0;
    const int32_t gm1_ld = m_base + r1;
    const int32_t gn0_ld = n_base + r0;
    const int32_t gn1_ld = n_base + r1;

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* in_vec = reinterpret_cast<const uint4*>(p.input);
    const uint4* w_vec  = reinterpret_cast<const uint4*>(p.weight);

    const uint4* w0_ptr = (gn0_ld < p.c_out) ? (w_vec + static_cast<int64_t>(gn0_ld) * p.K_vec + c_ld) : nullptr;
    const uint4* w1_ptr = (gn1_ld < p.c_out) ? (w_vec + static_cast<int64_t>(gn1_ld) * p.K_vec + c_ld) : nullptr;

    // Output row base coordinates (unused and compiled away when Is1x1x1 == true).
    // bt0/bt1 == -1 encodes out-of-bounds M rows without extra VGPR flags.
    int32_t bt0 = -1, ot0_s = 0, oh0_s = 0, ow0_s = 0;
    int32_t bt1 = -1, ot1_s = 0, oh1_s = 0, ow1_s = 0;
    if constexpr (!Is1x1x1) {
        if (gm0_ld < p.M) decode_out_row(p, gm0_ld, bt0, ot0_s, oh0_s, ow0_s);
        if (gm1_ld < p.M) decode_out_row(p, gm1_ld, bt1, ot1_s, oh1_s, ow1_s);
    }

    auto resolve_tap = [&](int32_t tk, int32_t hk, int32_t wk,
                           const uint4*& pa0, const uint4*& pa1) __attribute__((always_inline)) {
        int32_t it = 0, ih = 0, iw = 0;
        if (bt0 >= 0 && resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, tk, hk, wk, it, ih, iw)) {
            pa0 = in_vec + ((static_cast<int64_t>(bt0 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + c_ld;
        } else {
            pa0 = nullptr;
        }
        if (bt1 >= 0 && resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, tk, hk, wk, it, ih, iw)) {
            pa1 = in_vec + ((static_cast<int64_t>(bt1 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + c_ld;
        } else {
            pa1 = nullptr;
        }
    };

    const uint4* p_a0 = nullptr;
    const uint4* p_a1 = nullptr;
    if constexpr (Is1x1x1) {
        if (gm0_ld < p.M) p_a0 = in_vec + static_cast<int64_t>(gm0_ld) * p.c_in_vec + c_ld;
        if (gm1_ld < p.M) p_a1 = in_vec + static_cast<int64_t>(gm1_ld) * p.c_in_vec + c_ld;
    } else {
        resolve_tap(0, 0, 0, p_a0, p_a1);
    }

    auto store_ab_to_lds = [&](uint4 a0, uint4 a1, uint4 b0, uint4 b1) __attribute__((always_inline)) {
        smem_b[r1][swiz_ld] = b1;
        __builtin_amdgcn_sched_barrier(0);
        smem_b[r0][swiz_ld] = b0;
        smem_a[r1][swiz_ld] = a1;
        smem_a[r0][swiz_ld] = a0;
    };

    const int32_t c_in_tiles = p.c_in_tiles;
    const int32_t total_kt = Is1x1x1 ? c_in_tiles : (p.k_spatial * c_in_tiles);
    __builtin_assume(total_kt > 0);

    // Prologue: load K-tile 0 into 16 KiB LDS
    {
        const bool k0_ok = !Is1x1x1 || (c_ld < p.c_in_vec);
        uint4 a0 = zero_u4, a1 = zero_u4, b0 = zero_u4, b1 = zero_u4;
        if (k0_ok && p_a0) a0 = *p_a0;
        if (k0_ok && p_a1) a1 = *p_a1;
        __builtin_amdgcn_sched_barrier(0);
        if (k0_ok && w0_ptr) b0 = *w0_ptr;
        if (k0_ok && w1_ptr) b1 = *w1_ptr;
        __builtin_amdgcn_sched_barrier(0);
        store_ab_to_lds(a0, a1, b0, b1);
    }
    lds_barrier_gfx12();

    // Only 2 persistent LDS byte offsets across K-loop; ks_sub=1 flips bit 5 (^ 32u).
    uint32_t sA_off0 = 0u, sB_off0 = 0u;
    {
        const int32_t k_wave = tid >> 5;
        const int32_t k_half = (tid >> 4) & 1;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 64 + k_idx16;
        const int32_t col0 = k_half ^ ((k_idx16 >> 1) & 3);
        sA_off0 = static_cast<uint32_t>((rA0 * 4 + col0) * 16);
        sB_off0 = static_cast<uint32_t>((rB0 * 4 + col0) * 16);
    }

    auto load_frag = [&](uint32_t offA, uint32_t offB, Frag6U4& f) __attribute__((always_inline)) {
        const uint8_t* baseA = reinterpret_cast<const uint8_t*>(smem_a);
        const uint8_t* baseB = reinterpret_cast<const uint8_t*>(smem_b);
        f.a0 = *reinterpret_cast<const uint4*>(baseA + offA);
        f.a1 = *reinterpret_cast<const uint4*>(baseA + offA + 1024u);
        f.b0 = *reinterpret_cast<const uint4*>(baseB + offB);
        f.b1 = *reinterpret_cast<const uint4*>(baseB + offB + 1024u);
        f.b2 = *reinterpret_cast<const uint4*>(baseB + offB + 2048u);
        f.b3 = *reinterpret_cast<const uint4*>(baseB + offB + 3072u);
    };

    f32x8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    auto mma_step = [&](const Frag6U4& f) __attribute__((always_inline)) {
        acc[0][0] = wmma_16x16x16_w32<IsBF16>(f.b0, f.a0, acc[0][0]);
        acc[0][1] = wmma_16x16x16_w32<IsBF16>(f.b1, f.a0, acc[0][1]);
        acc[0][2] = wmma_16x16x16_w32<IsBF16>(f.b2, f.a0, acc[0][2]);
        acc[0][3] = wmma_16x16x16_w32<IsBF16>(f.b3, f.a0, acc[0][3]);
        acc[1][0] = wmma_16x16x16_w32<IsBF16>(f.b0, f.a1, acc[1][0]);
        acc[1][1] = wmma_16x16x16_w32<IsBF16>(f.b1, f.a1, acc[1][1]);
        acc[1][2] = wmma_16x16x16_w32<IsBF16>(f.b2, f.a1, acc[1][2]);
        acc[1][3] = wmma_16x16x16_w32<IsBF16>(f.b3, f.a1, acc[1][3]);
    };

    int32_t tk = 0, hk = 0, wk = 0, ci_t = 0;
    int32_t k_vec_cur = c_ld;

    // Branchless pipelined K-loop (matching gemm_i8_wmma.hip:573-617):
    // On the final tile, pointers clamp to the L1-resident last tile so there is only ONE
    // mma_step(f1) path and ONE copy of acc[2][4] in VGPRs.
    for (int32_t tile_idx = 0; tile_idx < total_kt; ++tile_idx) {
        const bool has_next = (tile_idx + 1 < total_kt);
        if (has_next) {
            if (w0_ptr) w0_ptr += 4;
            if (w1_ptr) w1_ptr += 4;
            if constexpr (Is1x1x1) {
                if (p_a0) p_a0 += 4;
                if (p_a1) p_a1 += 4;
                k_vec_cur += 4;
            } else {
                ++ci_t;
                if (ci_t == c_in_tiles) {
                    ci_t = 0;
                    if (++wk == p.k_w) {
                        wk = 0;
                        if (++hk == p.k_h) {
                            hk = 0;
                            ++tk;
                        }
                    }
                    resolve_tap(tk, hk, wk, p_a0, p_a1);
                } else {
                    if (p_a0) p_a0 += 4;
                    if (p_a1) p_a1 += 4;
                }
            }
        }

        const bool kn_ok = !Is1x1x1 || (k_vec_cur < p.c_in_vec);
        uint4 ga0 = zero_u4, ga1 = zero_u4, gb0 = zero_u4, gb1 = zero_u4;
        if (kn_ok && p_a0) ga0 = *p_a0;
        if (kn_ok && p_a1) ga1 = *p_a1;
        __builtin_amdgcn_sched_barrier(0);
        if (kn_ok && w0_ptr) gb0 = *w0_ptr;
        if (kn_ok && w1_ptr) gb1 = *w1_ptr;
        __builtin_amdgcn_sched_barrier(0);

        // Ping-pong LDS loads: overlap kk=1 ds_load_b128 + next-tile global_load_b128 with kk=0 8x WMMA.
        Frag6U4 f0, f1;
        load_frag(sA_off0, sB_off0, f0);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(sA_off0 ^ 32u, sB_off0 ^ 32u, f1);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f0);
        __builtin_amdgcn_sched_barrier(0);

        // Barrier #1: ensure kk=1 ds_load_b128 completes before overwriting smem_a/smem_b
        lds_barrier_gfx12();
        store_ab_to_lds(ga0, ga1, gb0, gb1);
        __builtin_amdgcn_sched_barrier(0);
        // Overlap kk=1 8x WMMAs with 4x ds_store_b128 latency
        mma_step(f1);
        __builtin_amdgcn_sched_barrier(0);
        // Barrier #2: next-tile LDS ready
        lds_barrier_gfx12();
    }

    // Derive epilogue wave/lane indices after K-loop so they do not occupy VGPRs inside the K-loop.
    int32_t ep_tid = tid;
    asm volatile("" : "+v"(ep_tid));
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane    = ep_tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;
    const int32_t gm0     = m_base + (wave_id >> 1) * 32 + idx16;
    const int32_t gm1     = gm0 + 16;
    const int32_t wn_base = n_base + (wave_id & 1) * 64 + half * 8;

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int32_t nb = wn_base + wn * 16;
        float bvec[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (p.bias != nullptr) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                if (nb + r < p.c_out) bvec[r] = load_bias_f32(p.bias, p.bias_dtype, nb + r);
            }
        }
        store_epilogue_8<IsBF16>(p, gm0, nb, acc[0][wn], bvec);
        store_epilogue_8<IsBF16>(p, gm1, nb, acc[1][wn], bvec);
    }
#elif defined(__gfx1100__)
    __shared__ uint4 smem_a[128][4];
    __shared__ uint4 smem_b[128][4];

    int32_t pid_m = 0, pid_n = 0;
    decode_cta_swizzle(p, pid_m, pid_n);
    const int32_t m_base = pid_m * 128;
    const int32_t n_base = pid_n * 128;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r0 = tid >> 2;
    const int32_t r1 = r0 + 64;
    const int32_t c_ld = tid & 3;
    const int32_t swiz_ld = c_ld ^ ((r0 >> 1) & 3);

    const int32_t gm0_ld = m_base + r0;
    const int32_t gm1_ld = m_base + r1;
    const int32_t gn0_ld = n_base + r0;
    const int32_t gn1_ld = n_base + r1;

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* in_vec = reinterpret_cast<const uint4*>(p.input);
    const uint4* w_vec  = reinterpret_cast<const uint4*>(p.weight);

    const uint4* w0_ptr = (gn0_ld < p.c_out) ? (w_vec + static_cast<int64_t>(gn0_ld) * p.K_vec + c_ld) : nullptr;
    const uint4* w1_ptr = (gn1_ld < p.c_out) ? (w_vec + static_cast<int64_t>(gn1_ld) * p.K_vec + c_ld) : nullptr;

    int32_t bt0 = -1, ot0_s = 0, oh0_s = 0, ow0_s = 0;
    int32_t bt1 = -1, ot1_s = 0, oh1_s = 0, ow1_s = 0;
    if constexpr (!Is1x1x1) {
        if (gm0_ld < p.M) decode_out_row(p, gm0_ld, bt0, ot0_s, oh0_s, ow0_s);
        if (gm1_ld < p.M) decode_out_row(p, gm1_ld, bt1, ot1_s, oh1_s, ow1_s);
    }

    auto resolve_tap = [&](int32_t tk, int32_t hk, int32_t wk,
                           const uint4*& pa0, const uint4*& pa1) __attribute__((always_inline)) {
        int32_t it = 0, ih = 0, iw = 0;
        if (bt0 >= 0 && resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, tk, hk, wk, it, ih, iw)) {
            pa0 = in_vec + ((static_cast<int64_t>(bt0 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + c_ld;
        } else {
            pa0 = nullptr;
        }
        if (bt1 >= 0 && resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, tk, hk, wk, it, ih, iw)) {
            pa1 = in_vec + ((static_cast<int64_t>(bt1 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + c_ld;
        } else {
            pa1 = nullptr;
        }
    };

    const uint4* p_a0 = nullptr;
    const uint4* p_a1 = nullptr;
    if constexpr (Is1x1x1) {
        if (gm0_ld < p.M) p_a0 = in_vec + static_cast<int64_t>(gm0_ld) * p.c_in_vec + c_ld;
        if (gm1_ld < p.M) p_a1 = in_vec + static_cast<int64_t>(gm1_ld) * p.c_in_vec + c_ld;
    } else {
        resolve_tap(0, 0, 0, p_a0, p_a1);
    }

    auto store_ab_to_lds = [&](uint4 a0, uint4 a1, uint4 b0, uint4 b1) __attribute__((always_inline)) {
        smem_b[r1][swiz_ld] = b1;
        smem_b[r0][swiz_ld] = b0;
        smem_a[r1][swiz_ld] = a1;
        smem_a[r0][swiz_ld] = a0;
    };

    const int32_t c_in_tiles = p.c_in_tiles;
    const int32_t total_kt = Is1x1x1 ? c_in_tiles : (p.k_spatial * c_in_tiles);
    __builtin_assume(total_kt > 0);

    {
        const bool k0_ok = !Is1x1x1 || (c_ld < p.c_in_vec);
        uint4 a0 = zero_u4, a1 = zero_u4, b0 = zero_u4, b1 = zero_u4;
        if (k0_ok && p_a0) a0 = *p_a0;
        if (k0_ok && p_a1) a1 = *p_a1;
        if (k0_ok && w0_ptr) b0 = *w0_ptr;
        if (k0_ok && w1_ptr) b1 = *w1_ptr;
        store_ab_to_lds(a0, a1, b0, b1);
    }
    r9700::arch::lds_barrier();

    uint32_t sA_off0 = 0u, sB_off0 = 0u;
    {
        const int32_t k_wave  = tid >> 5;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 64 + k_idx16;
        const int32_t col0 = (k_idx16 >> 1) & 3;
        sA_off0 = static_cast<uint32_t>((rA0 * 4 + col0) * 16);
        sB_off0 = static_cast<uint32_t>((rB0 * 4 + col0) * 16);
    }

    f32x8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    auto mma_half = [&](uint32_t xor_k) __attribute__((always_inline)) {
        const uint8_t* baseA = reinterpret_cast<const uint8_t*>(smem_a);
        const uint8_t* baseB = reinterpret_cast<const uint8_t*>(smem_b);
        const uint32_t offA0 = sA_off0 ^ xor_k;
        const uint32_t offA1 = offA0 ^ 16u;
        const uint32_t offB0 = sB_off0 ^ xor_k;
        const uint32_t offB1 = offB0 ^ 16u;
        const uint4 a0_lo = *reinterpret_cast<const uint4*>(baseA + offA0);
        const uint4 a0_hi = *reinterpret_cast<const uint4*>(baseA + offA1);
        const uint4 a1_lo = *reinterpret_cast<const uint4*>(baseA + offA0 + 1024u);
        const uint4 a1_hi = *reinterpret_cast<const uint4*>(baseA + offA1 + 1024u);
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            const uint32_t bo = static_cast<uint32_t>(wn) * 1024u;
            const uint4 b_lo = *reinterpret_cast<const uint4*>(baseB + offB0 + bo);
            const uint4 b_hi = *reinterpret_cast<const uint4*>(baseB + offB1 + bo);
            acc[0][wn] = wmma_16x16x16_w32_gfx11<IsBF16>(b_lo, b_hi, a0_lo, a0_hi, acc[0][wn]);
            acc[1][wn] = wmma_16x16x16_w32_gfx11<IsBF16>(b_lo, b_hi, a1_lo, a1_hi, acc[1][wn]);
        }
    };

    int32_t tk = 0, hk = 0, wk = 0, ci_t = 0;
    int32_t k_vec_cur = c_ld;

    for (int32_t tile_idx = 0; tile_idx < total_kt; ++tile_idx) {
        const bool has_next = (tile_idx + 1 < total_kt);
        if (has_next) {
            if (w0_ptr) w0_ptr += 4;
            if (w1_ptr) w1_ptr += 4;
            if constexpr (Is1x1x1) {
                if (p_a0) p_a0 += 4;
                if (p_a1) p_a1 += 4;
                k_vec_cur += 4;
            } else {
                ++ci_t;
                if (ci_t == c_in_tiles) {
                    ci_t = 0;
                    if (++wk == p.k_w) {
                        wk = 0;
                        if (++hk == p.k_h) {
                            hk = 0;
                            ++tk;
                        }
                    }
                    resolve_tap(tk, hk, wk, p_a0, p_a1);
                } else {
                    if (p_a0) p_a0 += 4;
                    if (p_a1) p_a1 += 4;
                }
            }
        }

        const bool kn_ok = !Is1x1x1 || (k_vec_cur < p.c_in_vec);
        uint4 ga0 = zero_u4, ga1 = zero_u4, gb0 = zero_u4, gb1 = zero_u4;
        if (kn_ok && p_a0) ga0 = *p_a0;
        if (kn_ok && p_a1) ga1 = *p_a1;
        if (kn_ok && w0_ptr) gb0 = *w0_ptr;
        if (kn_ok && w1_ptr) gb1 = *w1_ptr;

        mma_half(0u);
        mma_half(32u);

        r9700::arch::lds_barrier();
        store_ab_to_lds(ga0, ga1, gb0, gb1);
        r9700::arch::lds_barrier();
    }

    int32_t ep_tid = tid;
    asm volatile("" : "+v"(ep_tid));
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane    = ep_tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;
    const int32_t gm0     = m_base + (wave_id >> 1) * 32 + idx16;
    const int32_t gm1     = gm0 + 16;
    const int32_t wn_base = n_base + (wave_id & 1) * 64;

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int32_t n_tile = wn_base + wn * 16;
        float bvec[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (p.bias != nullptr) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t gn = n_tile + r9700::arch::wmma_acc_row(half, r);
                if (gn < p.c_out) bvec[r] = load_bias_f32(p.bias, p.bias_dtype, gn);
            }
        }
        store_epilogue_8_gfx11<IsBF16>(p, gm0, n_tile, half, acc[0][wn], bvec);
        store_epilogue_8_gfx11<IsBF16>(p, gm1, n_tile, half, acc[1][wn], bvec);
    }
#else
    (void)p;
#endif
}

// General native gfx1201 Wave32 implicit-GEMM 3D convolution kernel for C_in % 32 != 0
// (e.g., C_in = 8 padded conv_in, C_in = 24 upscaler conv_in, or arbitrary small C_in).
// Tile: BM=128, BN=64, BK=32; Block: 256 threads; LDS: 12 KiB conflict-free XOR-swizzled.
template <bool IsBF16, bool CInVec8, Conv3dPadMode PadMode>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) __launch_bounds__(256)
#endif
void k_conv3d_wmma_128x64x32(Conv3dWmmaParams p) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ uint4 smem_a[128][4];
    __shared__ uint4 smem_b[64][4];

    int32_t pid_m = 0, pid_n = 0;
    decode_cta_swizzle(p, pid_m, pid_n);
    const int32_t m_base = pid_m * 128;
    const int32_t n_base = pid_n * 64;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 32;
    const int32_t wn_off = (wave_id & 1) * 32;

    f32x8 acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t r_ld = tid >> 2;  // 0..63
    const int32_t c_ld = tid & 3;   // 0..3
    const int32_t r_a0 = r_ld;
    const int32_t r_a1 = r_ld + 64;
    const int32_t swiz_ld = c_ld ^ ((r_ld >> 1) & 3);

    const int32_t gm0_ld = m_base + r_a0;
    const int32_t gm1_ld = m_base + r_a1;
    const bool v_a0 = (gm0_ld < p.M);
    const bool v_a1 = (gm1_ld < p.M);

    int32_t bt0 = 0, ot0_s = 0, oh0_s = 0, ow0_s = 0;
    int32_t bt1 = 0, ot1_s = 0, oh1_s = 0, ow1_s = 0;
    if (v_a0) decode_out_row(p, gm0_ld, bt0, ot0_s, oh0_s, ow0_s);
    if (v_a1) decode_out_row(p, gm1_ld, bt1, ot1_s, oh1_s, ow1_s);

    const int32_t gn_ld = n_base + r_ld;
    const bool v_b = (gn_ld < p.c_out);
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    const uint4* in_vec = reinterpret_cast<const uint4*>(p.input);
    const uint16_t* in_u16 = static_cast<const uint16_t*>(p.input);
    const uint4* w_vec = reinterpret_cast<const uint4*>(p.weight);
    const uint16_t* w_u16 = static_cast<const uint16_t*>(p.weight);
    const int64_t w_row_off = v_b ? (static_cast<int64_t>(gn_ld) * p.K) : 0LL;
    const int64_t w_row_vec = v_b ? (static_cast<int64_t>(gn_ld) * p.K_vec) : 0LL;

    const int32_t ra0 = wm_off + idx16;
    const int32_t ra1 = ra0 + 16;
    const int32_t rb0 = wn_off + idx16;
    const int32_t rb1 = rb0 + 16;
    const int32_t col0 = half ^ ((idx16 >> 1) & 3);
    const int32_t col1 = col0 ^ 2;

    for (int32_t kb = 0; kb < p.K; kb += 32) {
        if constexpr (CInVec8) {
            const int32_t chunk_k = (kb >> 3) + c_ld;
            uint4 va0 = zero_u4;
            uint4 va1 = zero_u4;
            uint4 vb  = zero_u4;
            if (chunk_k < p.K_vec) {
                uint32_t ks = 0u, ci_v = 0u, ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(chunk_k), ks, ci_v);
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                const int32_t kt_i = static_cast<int32_t>(kt);
                const int32_t kh_i = static_cast<int32_t>(kh);
                const int32_t kw_i = static_cast<int32_t>(kw);
                const int32_t civ_i = static_cast<int32_t>(ci_v);

                if (v_a0) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt0 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va0 = in_vec[off];
                    }
                }
                if (v_a1) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt1 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va1 = in_vec[off];
                    }
                }
                if (v_b) {
                    vb = w_vec[w_row_vec + chunk_k];
                }
            }
            smem_a[r_a0][swiz_ld] = va0;
            smem_a[r_a1][swiz_ld] = va1;
            smem_b[r_ld][swiz_ld] = vb;
        } else {
            const int32_t k0 = kb + (c_ld << 3);
            uint16_t a0_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t a1_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t b_buf[8]  = {0, 0, 0, 0, 0, 0, 0, 0};

            if (k0 < p.K) {
                uint32_t ks = 0u, ci = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(k0), ks, ci);
                uint32_t ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                int32_t it0 = 0, ih0 = 0, iw0 = 0, it1 = 0, ih1 = 0, iw1 = 0;
                bool ok0 = v_a0 && resolve_in_coord<PadMode>(
                    p, ot0_s, oh0_s, ow0_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                    it0, ih0, iw0);
                bool ok1 = v_a1 && resolve_in_coord<PadMode>(
                    p, ot1_s, oh1_s, ow1_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                    it1, ih1, iw1);
                int64_t base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                int64_t base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;

                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = k0 + i;
                    if (gk < p.K) {
                        if (ok0) a0_buf[i] = in_u16[base0 + static_cast<int32_t>(ci)];
                        if (ok1) a1_buf[i] = in_u16[base1 + static_cast<int32_t>(ci)];
                        if (v_b) b_buf[i]  = w_u16[w_row_off + gk];
                        ++ci;
                        if (static_cast<int32_t>(ci) == p.c_in && (i + 1 < 8) && (gk + 1 < p.K)) {
                            ci = 0u;
                            ++ks;
                            p.fd_kw.divmod(ks, ks_th, kw);
                            p.fd_kh.divmod(ks_th, kt, kh);
                            ok0 = v_a0 && resolve_in_coord<PadMode>(
                                p, ot0_s, oh0_s, ow0_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                                it0, ih0, iw0);
                            ok1 = v_a1 && resolve_in_coord<PadMode>(
                                p, ot1_s, oh1_s, ow1_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                                it1, ih1, iw1);
                            base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                            base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;
                        }
                    }
                }
            }
            smem_a[r_a0][swiz_ld] = __builtin_bit_cast(uint4, a0_buf);
            smem_a[r_a1][swiz_ld] = __builtin_bit_cast(uint4, a1_buf);
            smem_b[r_ld][swiz_ld] = __builtin_bit_cast(uint4, b_buf);
        }

        lds_barrier_gfx12();

        {
            const uint4 a0 = smem_a[ra0][col0];
            const uint4 a1 = smem_a[ra1][col0];
            const uint4 b0 = smem_b[rb0][col0];
            const uint4 b1 = smem_b[rb1][col0];
            acc00 = wmma_16x16x16_w32<IsBF16>(b0, a0, acc00);
            acc01 = wmma_16x16x16_w32<IsBF16>(b1, a0, acc01);
            acc10 = wmma_16x16x16_w32<IsBF16>(b0, a1, acc10);
            acc11 = wmma_16x16x16_w32<IsBF16>(b1, a1, acc11);
        }
        {
            const uint4 a0 = smem_a[ra0][col1];
            const uint4 a1 = smem_a[ra1][col1];
            const uint4 b0 = smem_b[rb0][col1];
            const uint4 b1 = smem_b[rb1][col1];
            acc00 = wmma_16x16x16_w32<IsBF16>(b0, a0, acc00);
            acc01 = wmma_16x16x16_w32<IsBF16>(b1, a0, acc01);
            acc10 = wmma_16x16x16_w32<IsBF16>(b0, a1, acc10);
            acc11 = wmma_16x16x16_w32<IsBF16>(b1, a1, acc11);
        }

        lds_barrier_gfx12();
    }

    const int32_t n0_base = n_base + wn_off + half * 8;
    const int32_t n1_base = n0_base + 16;
    float bias0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float bias1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (p.bias != nullptr) {
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            if (n0_base + r < p.c_out) bias0[r] = load_bias_f32(p.bias, p.bias_dtype, n0_base + r);
            if (n1_base + r < p.c_out) bias1[r] = load_bias_f32(p.bias, p.bias_dtype, n1_base + r);
        }
    }

    const int32_t gm0 = m_base + wm_off + idx16;
    const int32_t gm1 = gm0 + 16;
    store_epilogue_8<IsBF16>(p, gm0, n0_base, acc00, bias0);
    store_epilogue_8<IsBF16>(p, gm0, n1_base, acc01, bias1);
    store_epilogue_8<IsBF16>(p, gm1, n0_base, acc10, bias0);
    store_epilogue_8<IsBF16>(p, gm1, n1_base, acc11, bias1);
#elif defined(__gfx1100__)
    __shared__ uint4 smem_a[128][4];
    __shared__ uint4 smem_b[64][4];

    int32_t pid_m = 0, pid_n = 0;
    decode_cta_swizzle(p, pid_m, pid_n);
    const int32_t m_base = pid_m * 128;
    const int32_t n_base = pid_n * 64;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 32;
    const int32_t wn_off = (wave_id & 1) * 32;

    f32x8 acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t r_ld = tid >> 2;
    const int32_t c_ld = tid & 3;
    const int32_t r_a0 = r_ld;
    const int32_t r_a1 = r_ld + 64;
    const int32_t swiz_ld = c_ld ^ ((r_ld >> 1) & 3);

    const int32_t gm0_ld = m_base + r_a0;
    const int32_t gm1_ld = m_base + r_a1;
    const bool v_a0 = (gm0_ld < p.M);
    const bool v_a1 = (gm1_ld < p.M);
    int32_t bt0 = 0, ot0_s = 0, oh0_s = 0, ow0_s = 0;
    int32_t bt1 = 0, ot1_s = 0, oh1_s = 0, ow1_s = 0;
    if (v_a0) decode_out_row(p, gm0_ld, bt0, ot0_s, oh0_s, ow0_s);
    if (v_a1) decode_out_row(p, gm1_ld, bt1, ot1_s, oh1_s, ow1_s);

    const int32_t gn_ld = n_base + r_ld;
    const bool v_b = (gn_ld < p.c_out);
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    const uint4* in_vec = reinterpret_cast<const uint4*>(p.input);
    const uint16_t* in_u16 = static_cast<const uint16_t*>(p.input);
    const uint4* w_vec = reinterpret_cast<const uint4*>(p.weight);
    const uint16_t* w_u16 = static_cast<const uint16_t*>(p.weight);
    const int64_t w_row_off = v_b ? (static_cast<int64_t>(gn_ld) * p.K) : 0LL;
    const int64_t w_row_vec = v_b ? (static_cast<int64_t>(gn_ld) * p.K_vec) : 0LL;

    const int32_t ra0 = wm_off + idx16;
    const int32_t ra1 = ra0 + 16;
    const int32_t rb0 = wn_off + idx16;
    const int32_t rb1 = rb0 + 16;
    const int32_t col0 = (idx16 >> 1) & 3;
    const int32_t col1 = col0 ^ 1;
    const int32_t col2 = col0 ^ 2;
    const int32_t col3 = col0 ^ 3;

    for (int32_t kb = 0; kb < p.K; kb += 32) {
        if constexpr (CInVec8) {
            const int32_t chunk_k = (kb >> 3) + c_ld;
            uint4 va0 = zero_u4;
            uint4 va1 = zero_u4;
            uint4 vb  = zero_u4;
            if (chunk_k < p.K_vec) {
                uint32_t ks = 0u, ci_v = 0u, ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(chunk_k), ks, ci_v);
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                const int32_t kt_i = static_cast<int32_t>(kt);
                const int32_t kh_i = static_cast<int32_t>(kh);
                const int32_t kw_i = static_cast<int32_t>(kw);
                const int32_t civ_i = static_cast<int32_t>(ci_v);

                if (v_a0) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt0 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va0 = in_vec[off];
                    }
                }
                if (v_a1) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt1 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va1 = in_vec[off];
                    }
                }
                if (v_b) {
                    vb = w_vec[w_row_vec + chunk_k];
                }
            }
            smem_a[r_a0][swiz_ld] = va0;
            smem_a[r_a1][swiz_ld] = va1;
            smem_b[r_ld][swiz_ld] = vb;
        } else {
            const int32_t k0 = kb + c_ld * 8;
            uint16_t a0_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t a1_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0 < p.K) {
                uint32_t ks = 0u, ci = 0u, ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(k0), ks, ci);
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                int32_t kt_i = static_cast<int32_t>(kt);
                int32_t kh_i = static_cast<int32_t>(kh);
                int32_t kw_i = static_cast<int32_t>(kw);
                int32_t ci_i = static_cast<int32_t>(ci);
                int32_t it0 = 0, ih0 = 0, iw0 = 0;
                int32_t it1 = 0, ih1 = 0, iw1 = 0;
                bool ok0 = v_a0 && resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it0, ih0, iw0);
                bool ok1 = v_a1 && resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it1, ih1, iw1);
                int64_t base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                int64_t base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;

                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    if (k0 + i < p.K) {
                        if (ok0) a0_buf[i] = in_u16[base0 + ci_i];
                        if (ok1) a1_buf[i] = in_u16[base1 + ci_i];
                        if (++ci_i == p.c_in) {
                            ci_i = 0;
                            if (++kw_i == p.k_w) {
                                kw_i = 0;
                                if (++kh_i == p.k_h) {
                                    kh_i = 0;
                                    ++kt_i;
                                }
                            }
                            ok0 = v_a0 && resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it0, ih0, iw0);
                            ok1 = v_a1 && resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it1, ih1, iw1);
                            base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                            base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;
                        }
                    }
                }
            }
            smem_a[r_a0][swiz_ld] = *reinterpret_cast<const uint4*>(a0_buf);
            smem_a[r_a1][swiz_ld] = *reinterpret_cast<const uint4*>(a1_buf);

            uint16_t b_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (v_b && k0 < p.K) {
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = k0 + i;
                    if (gk < p.K) b_buf[i] = w_u16[w_row_off + gk];
                }
            }
            smem_b[r_ld][swiz_ld] = *reinterpret_cast<const uint4*>(b_buf);
        }

        r9700::arch::lds_barrier();

        {
            const uint4 a0_lo = smem_a[ra0][col0], a0_hi = smem_a[ra0][col1];
            const uint4 a1_lo = smem_a[ra1][col0], a1_hi = smem_a[ra1][col1];
            const uint4 b0_lo = smem_b[rb0][col0], b0_hi = smem_b[rb0][col1];
            const uint4 b1_lo = smem_b[rb1][col0], b1_hi = smem_b[rb1][col1];
            acc00 = wmma_16x16x16_w32_gfx11<IsBF16>(b0_lo, b0_hi, a0_lo, a0_hi, acc00);
            acc01 = wmma_16x16x16_w32_gfx11<IsBF16>(b1_lo, b1_hi, a0_lo, a0_hi, acc01);
            acc10 = wmma_16x16x16_w32_gfx11<IsBF16>(b0_lo, b0_hi, a1_lo, a1_hi, acc10);
            acc11 = wmma_16x16x16_w32_gfx11<IsBF16>(b1_lo, b1_hi, a1_lo, a1_hi, acc11);
        }
        {
            const uint4 a0_lo = smem_a[ra0][col2], a0_hi = smem_a[ra0][col3];
            const uint4 a1_lo = smem_a[ra1][col2], a1_hi = smem_a[ra1][col3];
            const uint4 b0_lo = smem_b[rb0][col2], b0_hi = smem_b[rb0][col3];
            const uint4 b1_lo = smem_b[rb1][col2], b1_hi = smem_b[rb1][col3];
            acc00 = wmma_16x16x16_w32_gfx11<IsBF16>(b0_lo, b0_hi, a0_lo, a0_hi, acc00);
            acc01 = wmma_16x16x16_w32_gfx11<IsBF16>(b1_lo, b1_hi, a0_lo, a0_hi, acc01);
            acc10 = wmma_16x16x16_w32_gfx11<IsBF16>(b0_lo, b0_hi, a1_lo, a1_hi, acc10);
            acc11 = wmma_16x16x16_w32_gfx11<IsBF16>(b1_lo, b1_hi, a1_lo, a1_hi, acc11);
        }

        r9700::arch::lds_barrier();
    }

    const int32_t n0_tile = n_base + wn_off;
    const int32_t n1_tile = n0_tile + 16;
    float bias0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float bias1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (p.bias != nullptr) {
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t gn0 = n0_tile + r9700::arch::wmma_acc_row(half, r);
            const int32_t gn1 = n1_tile + r9700::arch::wmma_acc_row(half, r);
            if (gn0 < p.c_out) bias0[r] = load_bias_f32(p.bias, p.bias_dtype, gn0);
            if (gn1 < p.c_out) bias1[r] = load_bias_f32(p.bias, p.bias_dtype, gn1);
        }
    }

    const int32_t gm0 = m_base + wm_off + idx16;
    const int32_t gm1 = gm0 + 16;
    store_epilogue_8_gfx11<IsBF16>(p, gm0, n0_tile, half, acc00, bias0);
    store_epilogue_8_gfx11<IsBF16>(p, gm0, n1_tile, half, acc01, bias1);
    store_epilogue_8_gfx11<IsBF16>(p, gm1, n0_tile, half, acc10, bias0);
    store_epilogue_8_gfx11<IsBF16>(p, gm1, n1_tile, half, acc11, bias1);
#else
    (void)p;
#endif
}

// General 128x128x32 native gfx1201 Wave32 implicit-GEMM 3D convolution kernel for c_out >= 128
// when C_in is not divisible by 32 (supports both CInVec8=true e.g. C_in=8/16/24 and CInVec8=false e.g. C_in=3).
// Tile: BM=128, BN=128, BK=32; Block: 256 threads (8 Wave32 = 4 M-waves x 2 N-waves, 32x64/wave).
// Uses single-stage 16 KiB XOR-swizzled LDS + single live Frag6U4 to keep VGPRs well below spill threshold.
template <bool IsBF16, bool CInVec8, Conv3dPadMode PadMode>
#if defined(__gfx1100__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) __launch_bounds__(256)
#endif
void k_conv3d_wmma_128x128x32_gen(Conv3dWmmaParams p) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ uint4 smem_a[128][4];
    __shared__ uint4 smem_b[128][4];

    int32_t pid_m = 0, pid_n = 0;
    decode_cta_swizzle(p, pid_m, pid_n);
    const int32_t m_base = pid_m * 128;
    const int32_t n_base = pid_n * 128;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r0 = tid >> 2;       // 0..63
    const int32_t r1 = r0 + 64;        // 64..127
    const int32_t c_ld = tid & 3;      // 0..3
    const int32_t swiz_ld = c_ld ^ ((r0 >> 1) & 3);

    const int32_t gm0_ld = m_base + r0;
    const int32_t gm1_ld = m_base + r1;
    const int32_t gn0_ld = n_base + r0;
    const int32_t gn1_ld = n_base + r1;

    // bt0/bt1 == -1 encodes out-of-bounds M rows without extra VGPR flags.
    int32_t bt0 = -1, ot0_s = 0, oh0_s = 0, ow0_s = 0;
    int32_t bt1 = -1, ot1_s = 0, oh1_s = 0, ow1_s = 0;
    if (gm0_ld < p.M) decode_out_row(p, gm0_ld, bt0, ot0_s, oh0_s, ow0_s);
    if (gm1_ld < p.M) decode_out_row(p, gm1_ld, bt1, ot1_s, oh1_s, ow1_s);

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* in_vec = reinterpret_cast<const uint4*>(p.input);
    const uint16_t* in_u16 = static_cast<const uint16_t*>(p.input);
    const uint4* w_vec = reinterpret_cast<const uint4*>(p.weight);
    const uint16_t* w_u16 = static_cast<const uint16_t*>(p.weight);

    const int64_t w0_row_off = (gn0_ld < p.c_out) ? (static_cast<int64_t>(gn0_ld) * p.K) : 0LL;
    const int64_t w1_row_off = (gn1_ld < p.c_out) ? (static_cast<int64_t>(gn1_ld) * p.K) : 0LL;
    const int64_t w0_row_vec = (gn0_ld < p.c_out) ? (static_cast<int64_t>(gn0_ld) * p.K_vec) : 0LL;
    const int64_t w1_row_vec = (gn1_ld < p.c_out) ? (static_cast<int64_t>(gn1_ld) * p.K_vec) : 0LL;

    uint32_t sA_off0 = 0u, sB_off0 = 0u;
    {
        const int32_t k_wave = tid >> 5;
        const int32_t k_half = (tid >> 4) & 1;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 64 + k_idx16;
        const int32_t col0 = k_half ^ ((k_idx16 >> 1) & 3);
        sA_off0 = static_cast<uint32_t>((rA0 * 4 + col0) * 16);
        sB_off0 = static_cast<uint32_t>((rB0 * 4 + col0) * 16);
    }

    auto load_frag = [&](uint32_t offA, uint32_t offB, Frag6U4& f) __attribute__((always_inline)) {
        const uint8_t* baseA = reinterpret_cast<const uint8_t*>(smem_a);
        const uint8_t* baseB = reinterpret_cast<const uint8_t*>(smem_b);
        f.a0 = *reinterpret_cast<const uint4*>(baseA + offA);
        f.a1 = *reinterpret_cast<const uint4*>(baseA + offA + 1024u);
        f.b0 = *reinterpret_cast<const uint4*>(baseB + offB);
        f.b1 = *reinterpret_cast<const uint4*>(baseB + offB + 1024u);
        f.b2 = *reinterpret_cast<const uint4*>(baseB + offB + 2048u);
        f.b3 = *reinterpret_cast<const uint4*>(baseB + offB + 3072u);
    };

    f32x8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    auto mma_step = [&](const Frag6U4& f) __attribute__((always_inline)) {
        acc[0][0] = wmma_16x16x16_w32<IsBF16>(f.b0, f.a0, acc[0][0]);
        acc[0][1] = wmma_16x16x16_w32<IsBF16>(f.b1, f.a0, acc[0][1]);
        acc[0][2] = wmma_16x16x16_w32<IsBF16>(f.b2, f.a0, acc[0][2]);
        acc[0][3] = wmma_16x16x16_w32<IsBF16>(f.b3, f.a0, acc[0][3]);
        acc[1][0] = wmma_16x16x16_w32<IsBF16>(f.b0, f.a1, acc[1][0]);
        acc[1][1] = wmma_16x16x16_w32<IsBF16>(f.b1, f.a1, acc[1][1]);
        acc[1][2] = wmma_16x16x16_w32<IsBF16>(f.b2, f.a1, acc[1][2]);
        acc[1][3] = wmma_16x16x16_w32<IsBF16>(f.b3, f.a1, acc[1][3]);
    };

    for (int32_t kb = 0; kb < p.K; kb += 32) {
        if constexpr (CInVec8) {
            const int32_t chunk_k = (kb >> 3) + c_ld;
            uint4 va0 = zero_u4;
            uint4 va1 = zero_u4;
            uint4 vb0 = zero_u4;
            uint4 vb1 = zero_u4;
            if (chunk_k < p.K_vec) {
                uint32_t ks = 0u, ci_v = 0u, ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(chunk_k), ks, ci_v);
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                const int32_t kt_i = static_cast<int32_t>(kt);
                const int32_t kh_i = static_cast<int32_t>(kh);
                const int32_t kw_i = static_cast<int32_t>(kw);
                const int32_t civ_i = static_cast<int32_t>(ci_v);

                if (bt0 >= 0) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt0 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va0 = in_vec[off];
                    }
                }
                if (bt1 >= 0) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt1 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va1 = in_vec[off];
                    }
                }
                if (gn0_ld < p.c_out) {
                    vb0 = w_vec[w0_row_vec + chunk_k];
                }
                if (gn1_ld < p.c_out) {
                    vb1 = w_vec[w1_row_vec + chunk_k];
                }
            }
            smem_a[r0][swiz_ld] = va0;
            smem_a[r1][swiz_ld] = va1;
            smem_b[r0][swiz_ld] = vb0;
            smem_b[r1][swiz_ld] = vb1;
        } else {
            const int32_t k0 = kb + (c_ld << 3);
            uint16_t a0_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t a1_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0 < p.K) {
                uint32_t ks = 0u, ci = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(k0), ks, ci);
                uint32_t ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                int32_t it0 = 0, ih0 = 0, iw0 = 0, it1 = 0, ih1 = 0, iw1 = 0;
                bool ok0 = (bt0 >= 0) && resolve_in_coord<PadMode>(
                    p, ot0_s, oh0_s, ow0_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                    it0, ih0, iw0);
                bool ok1 = (bt1 >= 0) && resolve_in_coord<PadMode>(
                    p, ot1_s, oh1_s, ow1_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                    it1, ih1, iw1);
                int64_t base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                int64_t base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;

                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = k0 + i;
                    if (gk < p.K) {
                        if (ok0) a0_buf[i] = in_u16[base0 + static_cast<int32_t>(ci)];
                        if (ok1) a1_buf[i] = in_u16[base1 + static_cast<int32_t>(ci)];
                        ++ci;
                        if (static_cast<int32_t>(ci) == p.c_in && (i + 1 < 8) && (gk + 1 < p.K)) {
                            ci = 0u;
                            ++ks;
                            p.fd_kw.divmod(ks, ks_th, kw);
                            p.fd_kh.divmod(ks_th, kt, kh);
                            ok0 = (bt0 >= 0) && resolve_in_coord<PadMode>(
                                p, ot0_s, oh0_s, ow0_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                                it0, ih0, iw0);
                            ok1 = (bt1 >= 0) && resolve_in_coord<PadMode>(
                                p, ot1_s, oh1_s, ow1_s, static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
                                it1, ih1, iw1);
                            base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                            base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;
                        }
                    }
                }
            }
            smem_a[r0][swiz_ld] = *reinterpret_cast<const uint4*>(a0_buf);
            smem_a[r1][swiz_ld] = *reinterpret_cast<const uint4*>(a1_buf);

            uint16_t b0_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t b1_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0 < p.K) {
                const bool vb0_ok = (gn0_ld < p.c_out);
                const bool vb1_ok = (gn1_ld < p.c_out);
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = k0 + i;
                    if (gk < p.K) {
                        if (vb0_ok) b0_buf[i] = w_u16[w0_row_off + gk];
                        if (vb1_ok) b1_buf[i] = w_u16[w1_row_off + gk];
                    }
                }
            }
            smem_b[r0][swiz_ld] = *reinterpret_cast<const uint4*>(b0_buf);
            smem_b[r1][swiz_ld] = *reinterpret_cast<const uint4*>(b1_buf);
        }

        lds_barrier_gfx12();

        Frag6U4 f;
        load_frag(sA_off0, sB_off0, f);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f);
        __builtin_amdgcn_sched_barrier(0);
        load_frag(sA_off0 ^ 32u, sB_off0 ^ 32u, f);
        __builtin_amdgcn_sched_barrier(0);
        mma_step(f);
        __builtin_amdgcn_sched_barrier(0);

        lds_barrier_gfx12();
    }

    // Derive epilogue wave/lane indices after K-loop to minimize live VGPRs inside K-loop.
    int32_t ep_tid = tid;
    asm volatile("" : "+v"(ep_tid));
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane    = ep_tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;
    const int32_t gm0     = m_base + (wave_id >> 1) * 32 + idx16;
    const int32_t gm1     = gm0 + 16;
    const int32_t wn_base = n_base + (wave_id & 1) * 64 + half * 8;

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int32_t nb = wn_base + wn * 16;
        float bvec[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (p.bias != nullptr) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                if (nb + r < p.c_out) bvec[r] = load_bias_f32(p.bias, p.bias_dtype, nb + r);
            }
        }
        store_epilogue_8<IsBF16>(p, gm0, nb, acc[0][wn], bvec);
        store_epilogue_8<IsBF16>(p, gm1, nb, acc[1][wn], bvec);
    }
#elif defined(__gfx1100__)
    __shared__ uint4 smem_a[128][4];
    __shared__ uint4 smem_b[128][4];

    int32_t pid_m = 0, pid_n = 0;
    decode_cta_swizzle(p, pid_m, pid_n);
    const int32_t m_base = pid_m * 128;
    const int32_t n_base = pid_n * 128;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t r0 = tid >> 2;
    const int32_t r1 = r0 + 64;
    const int32_t c_ld = tid & 3;
    const int32_t swiz_ld = c_ld ^ ((r0 >> 1) & 3);

    const int32_t gm0_ld = m_base + r0;
    const int32_t gm1_ld = m_base + r1;
    const int32_t gn0_ld = n_base + r0;
    const int32_t gn1_ld = n_base + r1;

    int32_t bt0 = -1, ot0_s = 0, oh0_s = 0, ow0_s = 0;
    int32_t bt1 = -1, ot1_s = 0, oh1_s = 0, ow1_s = 0;
    if (gm0_ld < p.M) decode_out_row(p, gm0_ld, bt0, ot0_s, oh0_s, ow0_s);
    if (gm1_ld < p.M) decode_out_row(p, gm1_ld, bt1, ot1_s, oh1_s, ow1_s);

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* in_vec = reinterpret_cast<const uint4*>(p.input);
    const uint16_t* in_u16 = static_cast<const uint16_t*>(p.input);
    const uint4* w_vec = reinterpret_cast<const uint4*>(p.weight);
    const uint16_t* w_u16 = static_cast<const uint16_t*>(p.weight);

    const int64_t w0_row_off = (gn0_ld < p.c_out) ? (static_cast<int64_t>(gn0_ld) * p.K) : 0LL;
    const int64_t w1_row_off = (gn1_ld < p.c_out) ? (static_cast<int64_t>(gn1_ld) * p.K) : 0LL;
    const int64_t w0_row_vec = (gn0_ld < p.c_out) ? (static_cast<int64_t>(gn0_ld) * p.K_vec) : 0LL;
    const int64_t w1_row_vec = (gn1_ld < p.c_out) ? (static_cast<int64_t>(gn1_ld) * p.K_vec) : 0LL;

    uint32_t sA_off0 = 0u, sB_off0 = 0u;
    {
        const int32_t k_wave = tid >> 5;
        const int32_t k_idx16 = tid & 15;
        const int32_t rA0 = (k_wave >> 1) * 32 + k_idx16;
        const int32_t rB0 = (k_wave & 1) * 64 + k_idx16;
        const int32_t col0 = (k_idx16 >> 1) & 3;
        sA_off0 = static_cast<uint32_t>((rA0 * 4 + col0) * 16);
        sB_off0 = static_cast<uint32_t>((rB0 * 4 + col0) * 16);
    }

    f32x8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    auto mma_half = [&](uint32_t xor_k) __attribute__((always_inline)) {
        const uint8_t* baseA = reinterpret_cast<const uint8_t*>(smem_a);
        const uint8_t* baseB = reinterpret_cast<const uint8_t*>(smem_b);
        const uint32_t offA0 = sA_off0 ^ xor_k;
        const uint32_t offA1 = offA0 ^ 16u;
        const uint32_t offB0 = sB_off0 ^ xor_k;
        const uint32_t offB1 = offB0 ^ 16u;
        const uint4 a0_lo = *reinterpret_cast<const uint4*>(baseA + offA0);
        const uint4 a0_hi = *reinterpret_cast<const uint4*>(baseA + offA1);
        const uint4 a1_lo = *reinterpret_cast<const uint4*>(baseA + offA0 + 1024u);
        const uint4 a1_hi = *reinterpret_cast<const uint4*>(baseA + offA1 + 1024u);
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            const uint32_t bo = static_cast<uint32_t>(wn) * 1024u;
            const uint4 b_lo = *reinterpret_cast<const uint4*>(baseB + offB0 + bo);
            const uint4 b_hi = *reinterpret_cast<const uint4*>(baseB + offB1 + bo);
            acc[0][wn] = wmma_16x16x16_w32_gfx11<IsBF16>(b_lo, b_hi, a0_lo, a0_hi, acc[0][wn]);
            acc[1][wn] = wmma_16x16x16_w32_gfx11<IsBF16>(b_lo, b_hi, a1_lo, a1_hi, acc[1][wn]);
        }
    };

    for (int32_t kb = 0; kb < p.K; kb += 32) {
        if constexpr (CInVec8) {
            const int32_t chunk_k = (kb >> 3) + c_ld;
            uint4 va0 = zero_u4;
            uint4 va1 = zero_u4;
            uint4 vb0 = zero_u4;
            uint4 vb1 = zero_u4;
            if (chunk_k < p.K_vec) {
                uint32_t ks = 0u, ci_v = 0u, ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(chunk_k), ks, ci_v);
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                const int32_t kt_i = static_cast<int32_t>(kt);
                const int32_t kh_i = static_cast<int32_t>(kh);
                const int32_t kw_i = static_cast<int32_t>(kw);
                const int32_t civ_i = static_cast<int32_t>(ci_v);

                if (bt0 >= 0) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt0 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va0 = in_vec[off];
                    }
                }
                if (bt1 >= 0) {
                    int32_t it = 0, ih = 0, iw = 0;
                    if (resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it, ih, iw)) {
                        const int64_t off = ((static_cast<int64_t>(bt1 + it) * p.in_h + ih) * p.in_w + iw) * p.c_in_vec + civ_i;
                        va1 = in_vec[off];
                    }
                }
                if (gn0_ld < p.c_out) vb0 = w_vec[w0_row_vec + chunk_k];
                if (gn1_ld < p.c_out) vb1 = w_vec[w1_row_vec + chunk_k];
            }
            smem_a[r0][swiz_ld] = va0;
            smem_a[r1][swiz_ld] = va1;
            smem_b[r0][swiz_ld] = vb0;
            smem_b[r1][swiz_ld] = vb1;
        } else {
            const int32_t k0 = kb + c_ld * 8;
            uint16_t a0_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t a1_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0 < p.K) {
                uint32_t ks = 0u, ci = 0u, ks_th = 0u, kw = 0u, kt = 0u, kh = 0u;
                p.fd_cin.divmod(static_cast<uint32_t>(k0), ks, ci);
                p.fd_kw.divmod(ks, ks_th, kw);
                p.fd_kh.divmod(ks_th, kt, kh);
                int32_t kt_i = static_cast<int32_t>(kt);
                int32_t kh_i = static_cast<int32_t>(kh);
                int32_t kw_i = static_cast<int32_t>(kw);
                int32_t ci_i = static_cast<int32_t>(ci);
                int32_t it0 = 0, ih0 = 0, iw0 = 0;
                int32_t it1 = 0, ih1 = 0, iw1 = 0;
                bool ok0 = (bt0 >= 0) && resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it0, ih0, iw0);
                bool ok1 = (bt1 >= 0) && resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it1, ih1, iw1);
                int64_t base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                int64_t base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;

                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    if (k0 + i < p.K) {
                        if (ok0) a0_buf[i] = in_u16[base0 + ci_i];
                        if (ok1) a1_buf[i] = in_u16[base1 + ci_i];
                        if (++ci_i == p.c_in) {
                            ci_i = 0;
                            if (++kw_i == p.k_w) {
                                kw_i = 0;
                                if (++kh_i == p.k_h) {
                                    kh_i = 0;
                                    ++kt_i;
                                }
                            }
                            ok0 = (bt0 >= 0) && resolve_in_coord<PadMode>(p, ot0_s, oh0_s, ow0_s, kt_i, kh_i, kw_i, it0, ih0, iw0);
                            ok1 = (bt1 >= 0) && resolve_in_coord<PadMode>(p, ot1_s, oh1_s, ow1_s, kt_i, kh_i, kw_i, it1, ih1, iw1);
                            base0 = ok0 ? (((static_cast<int64_t>(bt0 + it0) * p.in_h + ih0) * p.in_w + iw0) * p.c_in) : 0LL;
                            base1 = ok1 ? (((static_cast<int64_t>(bt1 + it1) * p.in_h + ih1) * p.in_w + iw1) * p.c_in) : 0LL;
                        }
                    }
                }
            }
            smem_a[r0][swiz_ld] = *reinterpret_cast<const uint4*>(a0_buf);
            smem_a[r1][swiz_ld] = *reinterpret_cast<const uint4*>(a1_buf);

            uint16_t b0_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t b1_buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0 < p.K) {
                const bool vb0_ok = (gn0_ld < p.c_out);
                const bool vb1_ok = (gn1_ld < p.c_out);
                #pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t gk = k0 + i;
                    if (gk < p.K) {
                        if (vb0_ok) b0_buf[i] = w_u16[w0_row_off + gk];
                        if (vb1_ok) b1_buf[i] = w_u16[w1_row_off + gk];
                    }
                }
            }
            smem_b[r0][swiz_ld] = *reinterpret_cast<const uint4*>(b0_buf);
            smem_b[r1][swiz_ld] = *reinterpret_cast<const uint4*>(b1_buf);
        }

        r9700::arch::lds_barrier();

        mma_half(0u);
        mma_half(32u);

        r9700::arch::lds_barrier();
    }

    int32_t ep_tid = tid;
    asm volatile("" : "+v"(ep_tid));
    const int32_t wave_id = ep_tid >> 5;
    const int32_t lane    = ep_tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;
    const int32_t gm0     = m_base + (wave_id >> 1) * 32 + idx16;
    const int32_t gm1     = gm0 + 16;
    const int32_t wn_base = n_base + (wave_id & 1) * 64;

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int32_t n_tile = wn_base + wn * 16;
        float bvec[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (p.bias != nullptr) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t gn = n_tile + r9700::arch::wmma_acc_row(half, r);
                if (gn < p.c_out) bvec[r] = load_bias_f32(p.bias, p.bias_dtype, gn);
            }
        }
        store_epilogue_8_gfx11<IsBF16>(p, gm0, n_tile, half, acc[0][wn], bvec);
        store_epilogue_8_gfx11<IsBF16>(p, gm1, n_tile, half, acc[1][wn], bvec);
    }
#else
    (void)p;
#endif
}

template <bool IsBF16>
void dispatch_128x128_pad_mode(const Conv3dWmmaParams& p, Conv3dPadMode mode, dim3 grid, dim3 block, hipStream_t stream) {
    switch (mode) {
        case Conv3dPadMode::ReflectSpatialZeroTemporal:
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32<IsBF16, Conv3dPadMode::ReflectSpatialZeroTemporal, false>),
                               grid, block, 0, stream, p);
            break;
        case Conv3dPadMode::ReplicateTemporalZeroSpatial:
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32<IsBF16, Conv3dPadMode::ReplicateTemporalZeroSpatial, false>),
                               grid, block, 0, stream, p);
            break;
        case Conv3dPadMode::Zero:
        default:
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32<IsBF16, Conv3dPadMode::Zero, false>),
                               grid, block, 0, stream, p);
            break;
    }
}

template <bool IsBF16, bool CInVec8>
void dispatch_128x128_gen_pad_mode(const Conv3dWmmaParams& p, Conv3dPadMode mode, dim3 grid, dim3 block, hipStream_t stream) {
    switch (mode) {
        case Conv3dPadMode::ReflectSpatialZeroTemporal:
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32_gen<IsBF16, CInVec8, Conv3dPadMode::ReflectSpatialZeroTemporal>),
                               grid, block, 0, stream, p);
            break;
        case Conv3dPadMode::ReplicateTemporalZeroSpatial:
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32_gen<IsBF16, CInVec8, Conv3dPadMode::ReplicateTemporalZeroSpatial>),
                               grid, block, 0, stream, p);
            break;
        case Conv3dPadMode::Zero:
        default:
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32_gen<IsBF16, CInVec8, Conv3dPadMode::Zero>),
                               grid, block, 0, stream, p);
            break;
    }
}

template <bool IsBF16, bool CInVec8>
void dispatch_128x64_pad_mode(const Conv3dWmmaParams& p, Conv3dPadMode mode, dim3 grid, dim3 block, hipStream_t stream) {
    switch (mode) {
        case Conv3dPadMode::ReflectSpatialZeroTemporal:
            hipLaunchKernelGGL((k_conv3d_wmma_128x64x32<IsBF16, CInVec8, Conv3dPadMode::ReflectSpatialZeroTemporal>),
                               grid, block, 0, stream, p);
            break;
        case Conv3dPadMode::ReplicateTemporalZeroSpatial:
            hipLaunchKernelGGL((k_conv3d_wmma_128x64x32<IsBF16, CInVec8, Conv3dPadMode::ReplicateTemporalZeroSpatial>),
                               grid, block, 0, stream, p);
            break;
        case Conv3dPadMode::Zero:
        default:
            hipLaunchKernelGGL((k_conv3d_wmma_128x64x32<IsBF16, CInVec8, Conv3dPadMode::Zero>),
                               grid, block, 0, stream, p);
            break;
    }
}

inline void fill_swizzle_desc(Conv3dWmmaParams& p, uint32_t grid_m, uint32_t grid_n) noexcept {
    const uint32_t group_m = std::min<uint32_t>(8u, std::max<uint32_t>(1u, grid_m));
    const uint32_t rem = grid_m % group_m;
    const uint32_t tail_gm = (rem == 0u) ? group_m : rem;
    p.grid_m = grid_m;
    p.group_m = group_m;
    p.fd_group = FastDivmod::make(group_m * grid_n);
    p.fd_gm = FastDivmod::make(group_m);
    p.fd_tail_gm = FastDivmod::make(tail_gm);
}

} // namespace

bool launch_conv3d_wmma(const Conv3dWmmaDesc& desc, hipStream_t stream) {
    if (!desc.input || !desc.weight || !desc.output) return false;
    if (desc.dtype != DType::F16 && desc.dtype != DType::BF16) return false;
    if (desc.batch <= 0 || desc.in_t <= 0 || desc.in_h <= 0 || desc.in_w <= 0 ||
        desc.c_in <= 0 || desc.c_out <= 0 ||
        desc.k_t <= 0 || desc.k_h <= 0 || desc.k_w <= 0 ||
        desc.stride_t <= 0 || desc.stride_h <= 0 || desc.stride_w <= 0) {
        return false;
    }

    const int32_t full_out_t = conv3d_out_dim(desc.in_t, desc.pad_t_before, desc.pad_t_after, desc.k_t, desc.stride_t);
    const int32_t out_h = conv3d_out_dim(desc.in_h, desc.pad_h_before, desc.pad_h_after, desc.k_h, desc.stride_h);
    const int32_t out_w = conv3d_out_dim(desc.in_w, desc.pad_w_before, desc.pad_w_after, desc.k_w, desc.stride_w);
    if (full_out_t <= 0 || out_h <= 0 || out_w <= 0) return false;

    const int32_t out_t_start = desc.out_t_start;
    const int32_t eff_out_t = (desc.out_t_count > 0) ? desc.out_t_count : full_out_t;
    if (out_t_start < 0 || eff_out_t <= 0 || out_t_start + eff_out_t > full_out_t) return false;

    const int64_t m64 = static_cast<int64_t>(desc.batch) * eff_out_t * out_h * out_w;
    const int64_t k_sp64 = static_cast<int64_t>(desc.k_t) * desc.k_h * desc.k_w;
    const int64_t k64 = k_sp64 * desc.c_in;
    if (m64 <= 0 || k64 <= 0 || m64 > 0x7FFFFFFFLL || k64 > 0x7FFFFFFFLL) return false;

    const bool cin_vec8 = ((desc.c_in & 7) == 0) && is_aligned_16b(desc.input) && is_aligned_16b(desc.weight);
    const bool cin_mod32 = ((desc.c_in & 31) == 0) && is_aligned_16b(desc.input) && is_aligned_16b(desc.weight);
    const bool out_vec8 = ((desc.c_out & 7) == 0) && is_aligned_16b(desc.output);
    const bool res_vec8 = (desc.residual != nullptr) && ((desc.c_out & 7) == 0) && is_aligned_16b(desc.residual);
    const bool is_1x1x1_direct = cin_vec8 &&
        (desc.k_t == 1 && desc.k_h == 1 && desc.k_w == 1) &&
        (desc.stride_t == 1 && desc.stride_h == 1 && desc.stride_w == 1) &&
        (desc.pad_t_before == 0 && desc.pad_t_after == 0 &&
         desc.pad_h_before == 0 && desc.pad_h_after == 0 &&
         desc.pad_w_before == 0 && desc.pad_w_after == 0) &&
        (out_t_start == 0 && eff_out_t == desc.in_t);

    Conv3dWmmaParams p{};
    p.input = desc.input;
    p.weight = desc.weight;
    p.bias = desc.bias;
    p.residual = desc.residual;
    p.output = desc.output;
    p.bias_dtype = desc.bias_dtype;
    p.apply_silu = desc.apply_silu ? 1u : 0u;
    p.round_before_residual = desc.round_before_residual ? 1u : 0u;
    p.out_vec8_ok = out_vec8 ? 1u : 0u;
    p.res_vec8_ok = res_vec8 ? 1u : 0u;

    p.batch = desc.batch;
    p.in_t = desc.in_t;
    p.in_h = desc.in_h;
    p.in_w = desc.in_w;
    p.c_in = desc.c_in;
    p.c_in_vec = desc.c_in >> 3;
    p.c_in_tiles = (desc.c_in + 31) >> 5;
    p.c_out = desc.c_out;

    p.eff_out_t = eff_out_t;
    p.out_h = out_h;
    p.out_w = out_w;
    p.out_t_start = out_t_start;

    p.k_t = desc.k_t;
    p.k_h = desc.k_h;
    p.k_w = desc.k_w;
    p.k_spatial = static_cast<int32_t>(k_sp64);
    p.K = static_cast<int32_t>(k64);
    p.K_vec = p.K >> 3;
    p.M = static_cast<int32_t>(m64);

    p.stride_t = desc.stride_t;
    p.stride_h = desc.stride_h;
    p.stride_w = desc.stride_w;
    p.pad_t_before = desc.pad_t_before;
    p.pad_h_before = desc.pad_h_before;
    p.pad_w_before = desc.pad_w_before;

    p.fd_ow  = FastDivmod::make(static_cast<uint32_t>(out_w));
    p.fd_oh  = FastDivmod::make(static_cast<uint32_t>(out_h));
    p.fd_ot  = FastDivmod::make(static_cast<uint32_t>(eff_out_t));
    p.fd_kw  = FastDivmod::make(static_cast<uint32_t>(desc.k_w));
    p.fd_kh  = FastDivmod::make(static_cast<uint32_t>(desc.k_h));
    p.fd_cin = FastDivmod::make(static_cast<uint32_t>(cin_vec8 ? p.c_in_vec : p.c_in));

    const dim3 block(256, 1, 1);
    const uint32_t grid_m = static_cast<uint32_t>((p.M + 127) / 128);

    if (is_1x1x1_direct) {
        const uint32_t grid_n = static_cast<uint32_t>((p.c_out + 127) / 128);
        fill_swizzle_desc(p, grid_m, grid_n);
        const dim3 grid(grid_m * grid_n, 1, 1);
        if (desc.dtype == DType::BF16) {
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32<true, Conv3dPadMode::Zero, true>), grid, block, 0, stream, p);
        } else {
            hipLaunchKernelGGL((k_conv3d_wmma_128x128x32<false, Conv3dPadMode::Zero, true>), grid, block, 0, stream, p);
        }
        return true;
    }

    if (cin_mod32) {
        const uint32_t grid_n = static_cast<uint32_t>((p.c_out + 127) / 128);
        fill_swizzle_desc(p, grid_m, grid_n);
        const dim3 grid(grid_m * grid_n, 1, 1);
        if (desc.dtype == DType::BF16) {
            dispatch_128x128_pad_mode<true>(p, desc.pad_mode, grid, block, stream);
        } else {
            dispatch_128x128_pad_mode<false>(p, desc.pad_mode, grid, block, stream);
        }
        return true;
    }

    if (p.c_out >= 128) {
        const uint32_t grid_n = static_cast<uint32_t>((p.c_out + 127) / 128);
        fill_swizzle_desc(p, grid_m, grid_n);
        const dim3 grid(grid_m * grid_n, 1, 1);
        if (desc.dtype == DType::BF16) {
            if (cin_vec8) {
                dispatch_128x128_gen_pad_mode<true, true>(p, desc.pad_mode, grid, block, stream);
            } else {
                dispatch_128x128_gen_pad_mode<true, false>(p, desc.pad_mode, grid, block, stream);
            }
        } else {
            if (cin_vec8) {
                dispatch_128x128_gen_pad_mode<false, true>(p, desc.pad_mode, grid, block, stream);
            } else {
                dispatch_128x128_gen_pad_mode<false, false>(p, desc.pad_mode, grid, block, stream);
            }
        }
        return true;
    }

    const uint32_t grid_n = static_cast<uint32_t>((p.c_out + 63) / 64);
    fill_swizzle_desc(p, grid_m, grid_n);
    const dim3 grid(grid_m * grid_n, 1, 1);
    if (desc.dtype == DType::BF16) {
        if (cin_vec8) {
            dispatch_128x64_pad_mode<true, true>(p, desc.pad_mode, grid, block, stream);
        } else {
            dispatch_128x64_pad_mode<true, false>(p, desc.pad_mode, grid, block, stream);
        }
    } else {
        if (cin_vec8) {
            dispatch_128x64_pad_mode<false, true>(p, desc.pad_mode, grid, block, stream);
        } else {
            dispatch_128x64_pad_mode<false, false>(p, desc.pad_mode, grid, block, stream);
        }
    }
    return true;
}

} // namespace r9700::kernels

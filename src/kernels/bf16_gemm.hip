#include "r9700/bf16_gemm.hpp"
#include "r9700/arch_traits.hpp"
#include <hip/hip_fp16.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-copy-with-user-provided-copy"
#include <hipblaslt/hipblaslt.h>
#pragma clang diagnostic pop

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <vector>

namespace r9700::kernels {

namespace {

__device__ __forceinline__ float load_as_f32(const void* ptr, DType dt, int64_t idx) {
    if (dt == DType::F32) {
        return static_cast<const float*>(ptr)[idx];
    }
    if (dt == DType::F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(static_cast<const __hip_bfloat16*>(ptr)[idx]);
}

__global__ __launch_bounds__(256)
void fallback_gemm_f32acc_kernel(
    const void* __restrict__ a,
    DType a_dt,
    const void* __restrict__ b,
    DType b_dt,
    bool b_transposed,
    void* __restrict__ c,
    DType c_dt,
    const void* __restrict__ bias,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta)
{
    const int64_t total = static_cast<int64_t>(M) * N;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += stride) {
        const int32_t m = static_cast<int32_t>(idx / N);
        const int32_t n = static_cast<int32_t>(idx - static_cast<int64_t>(m) * N);
        float acc = 0.0f;
        if (b_transposed) {
            for (int32_t k = 0; k < K; ++k) {
                acc += load_as_f32(a, a_dt, static_cast<int64_t>(m) * K + k) *
                       load_as_f32(b, b_dt, static_cast<int64_t>(n) * K + k);
            }
        } else {
            for (int32_t k = 0; k < K; ++k) {
                acc += load_as_f32(a, a_dt, static_cast<int64_t>(m) * K + k) *
                       load_as_f32(b, b_dt, static_cast<int64_t>(k) * N + n);
            }
        }
        float out_v = alpha * acc;
        if (beta != 0.0f) {
            out_v += beta * load_as_f32(c, c_dt, idx);
        }
        if (bias != nullptr) {
            out_v += load_as_f32(bias, c_dt, n);
        }
        if (c_dt == DType::F32) {
            static_cast<float*>(c)[idx] = out_v;
        } else if (c_dt == DType::F16) {
            static_cast<__half*>(c)[idx] = __float2half(out_v);
        } else {
            static_cast<__hip_bfloat16*>(c)[idx] = __float2bfloat16(out_v);
        }
    }
}

bool map_hip_dtype(DType dt, hipDataType& out) {
    if (dt == DType::F32) {
        out = HIP_R_32F;
        return true;
    }
    if (dt == DType::BF16) {
        out = HIP_R_16BF;
        return true;
    }
    if (dt == DType::F16) {
        out = HIP_R_16F;
        return true;
    }
    return false;
}

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));

[[maybe_unused]] __device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier();
#else
    __syncthreads();
#endif
}

// Fast native gfx1201 Wave32 BF16 WMMA fallback for BF16xBF16 -> {F32, BF16} (e.g., K=16 LoRA GEMMs).
// Grid: ((N + 63) / 64, (M + 63) / 64), Block: 256 (8 Wave32 = 4 M-waves x 2 N-waves, 16x32 per wave).
template <bool BTrans, bool OutF32>
__global__ __launch_bounds__(256)
void fallback_gemm_bf16_wmma_kernel(
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    void* __restrict__ c,
    const void* __restrict__ bias,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ __bf16 smem_a[64][16];
    __shared__ __bf16 smem_b[64][16]; // [n_local][k_local]

    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t n_base  = static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 16; // 0, 16, 32, 48
    const int32_t wn_off = (wave_id & 1) * 32;  // 0, 32

    f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t load_r = tid >> 2;       // 0..63
    const int32_t load_c = (tid & 3) << 2; // 0, 4, 8, 12

    for (int32_t kb = 0; kb < K; kb += 16) {
        const int32_t gm = m_base + load_r;
        if (gm < M) {
            const __bf16* a_row = reinterpret_cast<const __bf16*>(a + static_cast<int64_t>(gm) * K);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t gk = kb + load_c + i;
                smem_a[load_r][load_c + i] = (gk < K) ? a_row[gk] : static_cast<__bf16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                smem_a[load_r][load_c + i] = static_cast<__bf16>(0.0f);
            }
        }

        const int32_t gn = n_base + load_r;
        if constexpr (BTrans) {
            if (gn < N) {
                const __bf16* b_row = reinterpret_cast<const __bf16*>(b + static_cast<int64_t>(gn) * K);
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const int32_t gk = kb + load_c + i;
                    smem_b[load_r][load_c + i] = (gk < K) ? b_row[gk] : static_cast<__bf16>(0.0f);
                }
            } else {
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    smem_b[load_r][load_c + i] = static_cast<__bf16>(0.0f);
                }
            }
        } else {
            // Non-transposed B[K, N]: load coalesced along N (4 rows x 64 cols per pass)
            const int32_t bn_col = tid & 63;   // 0..63
            const int32_t bk_base = tid >> 6;  // 0..3
            const int32_t g_col = n_base + bn_col;
            #pragma unroll
            for (int32_t p = 0; p < 4; ++p) {
                const int32_t bk = bk_base + p * 4;
                const int32_t gk = kb + bk;
                __bf16 val = static_cast<__bf16>(0.0f);
                if (gk < K && g_col < N) {
                    val = reinterpret_cast<const __bf16*>(b)[static_cast<int64_t>(gk) * N + g_col];
                }
                smem_b[bn_col][bk] = val;
            }
        }
        lds_barrier_gfx12();

        const bf16x8 a_frag  = *reinterpret_cast<const bf16x8*>(&smem_a[wm_off + idx16][half * 8]);
        const bf16x8 b_frag0 = *reinterpret_cast<const bf16x8*>(&smem_b[wn_off + idx16][half * 8]);
        const bf16x8 b_frag1 = *reinterpret_cast<const bf16x8*>(&smem_b[wn_off + 16 + idx16][half * 8]);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b_frag0, a_frag, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b_frag1, a_frag, acc1);
        lds_barrier_gfx12();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t n0_base = n_base + wn_off + half * 8;
        const int32_t n1_base = n0_base + 16;
        const int64_t row_off = static_cast<int64_t>(gm) * N;
        auto store_8 = [&](int32_t nb, const f32x8& acc) __attribute__((always_inline)) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t gn = nb + r;
                if (gn < N) {
                    float out_v = alpha * acc[r];
                    const int64_t idx = row_off + gn;
                    if constexpr (OutF32) {
                        if (beta != 0.0f) {
                            out_v += beta * static_cast<const float*>(c)[idx];
                        }
                        if (bias != nullptr) {
                            out_v += static_cast<const float*>(bias)[gn];
                        }
                        static_cast<float*>(c)[idx] = out_v;
                    } else {
                        if (beta != 0.0f) {
                            out_v += beta * __bfloat162float(static_cast<const __hip_bfloat16*>(c)[idx]);
                        }
                        if (bias != nullptr) {
                            out_v += __bfloat162float(static_cast<const __hip_bfloat16*>(bias)[gn]);
                        }
                        static_cast<__hip_bfloat16*>(c)[idx] = __float2bfloat16(out_v);
                    }
                }
            }
        };
        store_8(n0_base, acc0);
        store_8(n1_base, acc1);
    }
#elif defined(__gfx1100__)
    __shared__ short smem_a[64][16];
    __shared__ short smem_b[64][16]; // [n_local][k_local]

    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t n_base  = static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 16; // 0, 16, 32, 48
    const int32_t wn_off = (wave_id & 1) * 32;  // 0, 32

    r9700::arch::f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    r9700::arch::f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t load_r = tid >> 2;       // 0..63
    const int32_t load_c = (tid & 3) << 2; // 0, 4, 8, 12

    for (int32_t kb = 0; kb < K; kb += 16) {
        const int32_t gm = m_base + load_r;
        if (gm < M) {
            const short* a_row = reinterpret_cast<const short*>(a + static_cast<int64_t>(gm) * K);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t gk = kb + load_c + i;
                smem_a[load_r][load_c + i] = (gk < K) ? a_row[gk] : static_cast<short>(0);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                smem_a[load_r][load_c + i] = static_cast<short>(0);
            }
        }

        const int32_t gn = n_base + load_r;
        if constexpr (BTrans) {
            if (gn < N) {
                const short* b_row = reinterpret_cast<const short*>(b + static_cast<int64_t>(gn) * K);
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const int32_t gk = kb + load_c + i;
                    smem_b[load_r][load_c + i] = (gk < K) ? b_row[gk] : static_cast<short>(0);
                }
            } else {
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    smem_b[load_r][load_c + i] = static_cast<short>(0);
                }
            }
        } else {
            const int32_t bn_col = tid & 63;
            const int32_t bk_base = tid >> 6;
            const int32_t g_col = n_base + bn_col;
            #pragma unroll
            for (int32_t p = 0; p < 4; ++p) {
                const int32_t bk = bk_base + p * 4;
                const int32_t gk = kb + bk;
                short val = static_cast<short>(0);
                if (gk < K && g_col < N) {
                    val = reinterpret_cast<const short*>(b)[static_cast<int64_t>(gk) * N + g_col];
                }
                smem_b[bn_col][bk] = val;
            }
        }
        r9700::arch::lds_barrier();

        const r9700::arch::s16x16 a_frag  = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_a[wm_off + idx16][0]);
        const r9700::arch::s16x16 b_frag0 = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_b[wn_off + idx16][0]);
        const r9700::arch::s16x16 b_frag1 = *reinterpret_cast<const r9700::arch::s16x16*>(&smem_b[wn_off + 16 + idx16][0]);
        acc0 = r9700::arch::wmma_f32_16x16x16_bf16(b_frag0, a_frag, acc0);
        acc1 = r9700::arch::wmma_f32_16x16x16_bf16(b_frag1, a_frag, acc1);
        r9700::arch::lds_barrier();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t n0_base = n_base + wn_off;
        const int32_t n1_base = n0_base + 16;
        const int64_t row_off = static_cast<int64_t>(gm) * N;
        auto store_8 = [&](int32_t nb, const r9700::arch::f32x8& acc) __attribute__((always_inline)) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t gn = nb + r9700::arch::wmma_acc_row(half, r);
                if (gn < N) {
                    float out_v = alpha * acc[r];
                    const int64_t idx = row_off + gn;
                    if constexpr (OutF32) {
                        if (beta != 0.0f) {
                            out_v += beta * static_cast<const float*>(c)[idx];
                        }
                        if (bias != nullptr) {
                            out_v += static_cast<const float*>(bias)[gn];
                        }
                        static_cast<float*>(c)[idx] = out_v;
                    } else {
                        if (beta != 0.0f) {
                            out_v += beta * __bfloat162float(static_cast<const __hip_bfloat16*>(c)[idx]);
                        }
                        if (bias != nullptr) {
                            out_v += __bfloat162float(static_cast<const __hip_bfloat16*>(bias)[gn]);
                        }
                        static_cast<__hip_bfloat16*>(c)[idx] = __float2bfloat16(out_v);
                    }
                }
            }
        };
        store_8(n0_base, acc0);
        store_8(n1_base, acc1);
    }
#endif
}

#if defined(XUAN_ARCH_GFX1100)
// Native RDNA3 (gfx1100) Wave32 FP16 WMMA fallback for F16xF16 -> {F32, F16} (0 Tensile deps, 0 spill).
template <bool BTrans, bool OutF32>
__global__ __launch_bounds__(256, 2)
void fallback_gemm_f16_wmma_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    void* __restrict__ c,
    const void* __restrict__ bias,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta)
{
#if defined(__gfx1100__)
    __shared__ _Float16 smem_a[64][16];
    __shared__ _Float16 smem_b[64][16];

    const int32_t m_base  = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t n_base  = static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t wm_off = (wave_id >> 1) * 16;
    const int32_t wn_off = (wave_id & 1) * 32;

    r9700::arch::f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    r9700::arch::f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t load_r = tid >> 2;
    const int32_t load_c = (tid & 3) << 2;

    for (int32_t kb = 0; kb < K; kb += 16) {
        const int32_t gm = m_base + load_r;
        if (gm < M) {
            const _Float16* a_row = reinterpret_cast<const _Float16*>(a + static_cast<int64_t>(gm) * K);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t gk = kb + load_c + i;
                smem_a[load_r][load_c + i] = (gk < K) ? a_row[gk] : static_cast<_Float16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                smem_a[load_r][load_c + i] = static_cast<_Float16>(0.0f);
            }
        }

        const int32_t gn = n_base + load_r;
        if constexpr (BTrans) {
            if (gn < N) {
                const _Float16* b_row = reinterpret_cast<const _Float16*>(b + static_cast<int64_t>(gn) * K);
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const int32_t gk = kb + load_c + i;
                    smem_b[load_r][load_c + i] = (gk < K) ? b_row[gk] : static_cast<_Float16>(0.0f);
                }
            } else {
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    smem_b[load_r][load_c + i] = static_cast<_Float16>(0.0f);
                }
            }
        } else {
            const int32_t bn_col = tid & 63;
            const int32_t bk_base = tid >> 6;
            const int32_t g_col = n_base + bn_col;
            #pragma unroll
            for (int32_t p = 0; p < 4; ++p) {
                const int32_t bk = bk_base + p * 4;
                const int32_t gk = kb + bk;
                _Float16 val = static_cast<_Float16>(0.0f);
                if (gk < K && g_col < N) {
                    val = reinterpret_cast<const _Float16*>(b)[static_cast<int64_t>(gk) * N + g_col];
                }
                smem_b[bn_col][bk] = val;
            }
        }
        r9700::arch::lds_barrier();

        const r9700::arch::f16x16 a_frag  = *reinterpret_cast<const r9700::arch::f16x16*>(&smem_a[wm_off + idx16][0]);
        const r9700::arch::f16x16 b_frag0 = *reinterpret_cast<const r9700::arch::f16x16*>(&smem_b[wn_off + idx16][0]);
        const r9700::arch::f16x16 b_frag1 = *reinterpret_cast<const r9700::arch::f16x16*>(&smem_b[wn_off + 16 + idx16][0]);
        acc0 = r9700::arch::wmma_f32_16x16x16_f16(b_frag0, a_frag, acc0);
        acc1 = r9700::arch::wmma_f32_16x16x16_f16(b_frag1, a_frag, acc1);
        r9700::arch::lds_barrier();
    }

    const int32_t gm = m_base + wm_off + idx16;
    if (gm < M) {
        const int32_t n0_base = n_base + wn_off;
        const int32_t n1_base = n0_base + 16;
        const int64_t row_off = static_cast<int64_t>(gm) * N;
        auto store_8 = [&](int32_t nb, const r9700::arch::f32x8& acc) __attribute__((always_inline)) {
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t gn = nb + r9700::arch::wmma_acc_row(half, r);
                if (gn < N) {
                    float out_v = alpha * acc[r];
                    const int64_t idx = row_off + gn;
                    if constexpr (OutF32) {
                        if (beta != 0.0f) {
                            out_v += beta * static_cast<const float*>(c)[idx];
                        }
                        if (bias != nullptr) {
                            out_v += static_cast<const float*>(bias)[gn];
                        }
                        static_cast<float*>(c)[idx] = out_v;
                    } else {
                        if (beta != 0.0f) {
                            out_v += beta * __half2float(static_cast<const __half*>(c)[idx]);
                        }
                        if (bias != nullptr) {
                            out_v += __half2float(static_cast<const __half*>(bias)[gn]);
                        }
                        static_cast<__half*>(c)[idx] = __float2half(out_v);
                    }
                }
            }
        };
        store_8(n0_base, acc0);
        store_8(n1_base, acc1);
    }
#endif
}
#endif

struct CachedAlgoEntry {
    int32_t M;
    int32_t N;
    int32_t K;
    DType a_dt;
    DType b_dt;
    DType c_dt;
    bool b_trans;
    bool has_bias;
    bool beta_is_zero;
    bool has_algo;
    hipblasLtMatmulAlgo_t algo;
};

struct BlasLtCache {
    std::mutex mu;
    std::vector<CachedAlgoEntry> entries;
};

} // namespace

BlasLtContext::~BlasLtContext() {
    release();
}

bool BlasLtContext::init(size_t workspace_bytes, void* external_workspace, std::string* err) {
    release();
    hipblasLtHandle_t h = nullptr;
    hipblasStatus_t st = hipblasLtCreate(&h);
    if (st != HIPBLAS_STATUS_SUCCESS || !h) {
        if (err) *err = "hipblasLtCreate failed with status " + std::to_string(static_cast<int>(st));
        return false;
    }
    handle_ = reinterpret_cast<void*>(h);
    workspace_bytes_ = workspace_bytes;
    if (external_workspace != nullptr) {
        workspace_ = external_workspace;
        owns_workspace_ = false;
    } else if (workspace_bytes > 0) {
        hipError_t herr = hipMalloc(&workspace_, workspace_bytes);
        if (herr != hipSuccess) {
            hipblasLtDestroy(h);
            handle_ = nullptr;
            workspace_ = nullptr;
            workspace_bytes_ = 0;
            if (err) *err = std::string("hipMalloc workspace failed: ") + hipGetErrorString(herr);
            return false;
        }
        owns_workspace_ = true;
    }
    cache_ = new BlasLtCache();
    return true;
}

void BlasLtContext::release() {
    if (cache_) {
        delete static_cast<BlasLtCache*>(cache_);
        cache_ = nullptr;
    }
    if (owns_workspace_ && workspace_) {
        (void)hipFree(workspace_);
    }
    workspace_ = nullptr;
    workspace_bytes_ = 0;
    owns_workspace_ = false;
    if (handle_) {
        hipblasLtDestroy(reinterpret_cast<hipblasLtHandle_t>(handle_));
        handle_ = nullptr;
    }
}

bool BlasLtContext::gemm(
    const void* a,
    DType a_dtype,
    const void* b,
    DType b_dtype,
    bool b_transposed,
    void* c,
    DType c_dtype,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    float beta,
    const void* bias,
    hipStream_t stream,
    std::string* err) const
{
    if (!handle_) {
        if (err) *err = "BlasLtContext is not initialized";
        return false;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return true;
    }
    if (a_dtype != b_dtype) {
        if (err) *err = "BlasLtContext::gemm requires matching A and B dtypes";
        return false;
    }
    hipDataType ha{}, hb{}, hc{};
    if (!map_hip_dtype(a_dtype, ha) || !map_hip_dtype(b_dtype, hb) || !map_hip_dtype(c_dtype, hc)) {
        if (err) *err = "Unsupported DType in BlasLtContext::gemm";
        return false;
    }
    if (a_dtype == DType::F32 && c_dtype != DType::F32) {
        if (err) *err = "F32 inputs require F32 output in BlasLtContext::gemm";
        return false;
    }

    const bool has_bias = (bias != nullptr);
    bool ok = false;
#if defined(XUAN_ARCH_GFX1100) && defined(R9700_HIPBLASLT_ARCH_READY) && (R9700_HIPBLASLT_ARCH_READY == 0)
    (void)ha;
    (void)hb;
    (void)hc;
#else
    auto h = reinterpret_cast<hipblasLtHandle_t>(handle_);
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t lay_first = nullptr;
    hipblasLtMatrixLayout_t lay_second = nullptr;
    hipblasLtMatrixLayout_t lay_c = nullptr;

    hipblasStatus_t st = hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        if (err) *err = "hipblasLtMatmulDescCreate failed";
        return false;
    }

    hipblasOperation_t op_first = b_transposed ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t op_second = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_first, sizeof(op_first));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_second, sizeof(op_second));

    if (has_bias) {
        hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
        int32_t bias_dt = static_cast<int32_t>(hc);
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }

    const hipblasStatus_t st_l1 = b_transposed
        ? hipblasLtMatrixLayoutCreate(&lay_first, hb, K, N, K)
        : hipblasLtMatrixLayoutCreate(&lay_first, hb, N, K, N);
    const hipblasStatus_t st_l2 = hipblasLtMatrixLayoutCreate(&lay_second, ha, K, M, K);
    const hipblasStatus_t st_lc = hipblasLtMatrixLayoutCreate(&lay_c, hc, N, M, N);
    if (st_l1 != HIPBLAS_STATUS_SUCCESS ||
        st_l2 != HIPBLAS_STATUS_SUCCESS ||
        st_lc != HIPBLAS_STATUS_SUCCESS ||
        !lay_first || !lay_second || !lay_c) {
        if (lay_c) hipblasLtMatrixLayoutDestroy(lay_c);
        if (lay_second) hipblasLtMatrixLayoutDestroy(lay_second);
        if (lay_first) hipblasLtMatrixLayoutDestroy(lay_first);
        hipblasLtMatmulDescDestroy(desc);
        if (err) *err = "hipblasLtMatrixLayoutCreate failed";
        return false;
    }

    const bool beta_is_zero = (beta == 0.0f);
    auto* cache_ptr = static_cast<BlasLtCache*>(cache_);
    CachedAlgoEntry hit_val{};
    bool has_hit = false;
    if (cache_ptr) {
        std::lock_guard<std::mutex> lk(cache_ptr->mu);
        for (const auto& e : cache_ptr->entries) {
            if (e.M == M && e.N == N && e.K == K &&
                e.a_dt == a_dtype && e.b_dt == b_dtype && e.c_dt == c_dtype &&
                e.b_trans == b_transposed && e.has_bias == has_bias &&
                e.beta_is_zero == beta_is_zero) {
                hit_val = e;
                has_hit = true;
                break;
            }
        }
    }

    if (has_hit && hit_val.has_algo) {
        st = hipblasLtMatmul(
            h, desc, &alpha,
            b, lay_first,
            a, lay_second,
            &beta,
            c, lay_c,
            c, lay_c,
            &hit_val.algo,
            workspace_,
            workspace_bytes_,
            stream);
        ok = (st == HIPBLAS_STATUS_SUCCESS);
    }

    if (!ok && (!has_hit || hit_val.has_algo)) {
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS && pref != nullptr) {
            hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_));

            hipblasLtMatmulHeuristicResult_t heur[4];
            int returned = 0;
            st = hipblasLtMatmulAlgoGetHeuristic(
                h, desc, lay_first, lay_second, lay_c, lay_c, pref, 4, heur, &returned);

            CachedAlgoEntry new_entry{M, N, K, a_dtype, b_dtype, c_dtype, b_transposed, has_bias, beta_is_zero, false, {}};
            if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                for (int i = 0; i < returned; ++i) {
                    st = hipblasLtMatmul(
                        h, desc, &alpha,
                        b, lay_first,
                        a, lay_second,
                        &beta,
                        c, lay_c,
                        c, lay_c,
                        &heur[i].algo,
                        workspace_,
                        workspace_bytes_,
                        stream);
                    if (st == HIPBLAS_STATUS_SUCCESS) {
                        ok = true;
                        new_entry.has_algo = true;
                        new_entry.algo = heur[i].algo;
                        break;
                    }
                }
            }
            hipblasLtMatmulPreferenceDestroy(pref);

            if (cache_ptr && !has_hit && (new_entry.has_algo || returned == 0)) {
                std::lock_guard<std::mutex> lk(cache_ptr->mu);
                bool exists = false;
                for (const auto& e : cache_ptr->entries) {
                    if (e.M == M && e.N == N && e.K == K &&
                        e.a_dt == a_dtype && e.b_dt == b_dtype && e.c_dt == c_dtype &&
                        e.b_trans == b_transposed && e.has_bias == has_bias &&
                        e.beta_is_zero == beta_is_zero) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    cache_ptr->entries.push_back(new_entry);
                }
            }
        }
    }

    hipblasLtMatrixLayoutDestroy(lay_c);
    hipblasLtMatrixLayoutDestroy(lay_second);
    hipblasLtMatrixLayoutDestroy(lay_first);
    hipblasLtMatmulDescDestroy(desc);
#endif

    if (!ok) {
        if (a_dtype == DType::BF16 && b_dtype == DType::BF16 &&
            (c_dtype == DType::F32 || c_dtype == DType::BF16)) {
            const dim3 grid(
                static_cast<uint32_t>((N + 63) / 64),
                static_cast<uint32_t>((M + 63) / 64),
                1u);
            const auto* a_bf = static_cast<const __hip_bfloat16*>(a);
            const auto* b_bf = static_cast<const __hip_bfloat16*>(b);
            if (b_transposed) {
                if (c_dtype == DType::F32) {
                    hipLaunchKernelGGL((fallback_gemm_bf16_wmma_kernel<true, true>), grid, dim3(256), 0, stream,
                                       a_bf, b_bf, c, bias, M, N, K, alpha, beta);
                } else {
                    hipLaunchKernelGGL((fallback_gemm_bf16_wmma_kernel<true, false>), grid, dim3(256), 0, stream,
                                       a_bf, b_bf, c, bias, M, N, K, alpha, beta);
                }
            } else {
                if (c_dtype == DType::F32) {
                    hipLaunchKernelGGL((fallback_gemm_bf16_wmma_kernel<false, true>), grid, dim3(256), 0, stream,
                                       a_bf, b_bf, c, bias, M, N, K, alpha, beta);
                } else {
                    hipLaunchKernelGGL((fallback_gemm_bf16_wmma_kernel<false, false>), grid, dim3(256), 0, stream,
                                       a_bf, b_bf, c, bias, M, N, K, alpha, beta);
                }
            }
#if defined(XUAN_ARCH_GFX1100)
        } else if (a_dtype == DType::F16 && b_dtype == DType::F16 &&
                   (c_dtype == DType::F32 || c_dtype == DType::F16)) {
            const dim3 grid(
                static_cast<uint32_t>((N + 63) / 64),
                static_cast<uint32_t>((M + 63) / 64),
                1u);
            const auto* a_f16 = static_cast<const __half*>(a);
            const auto* b_f16 = static_cast<const __half*>(b);
            if (b_transposed) {
                if (c_dtype == DType::F32) {
                    hipLaunchKernelGGL((fallback_gemm_f16_wmma_kernel<true, true>), grid, dim3(256), 0, stream,
                                       a_f16, b_f16, c, bias, M, N, K, alpha, beta);
                } else {
                    hipLaunchKernelGGL((fallback_gemm_f16_wmma_kernel<true, false>), grid, dim3(256), 0, stream,
                                       a_f16, b_f16, c, bias, M, N, K, alpha, beta);
                }
            } else {
                if (c_dtype == DType::F32) {
                    hipLaunchKernelGGL((fallback_gemm_f16_wmma_kernel<false, true>), grid, dim3(256), 0, stream,
                                       a_f16, b_f16, c, bias, M, N, K, alpha, beta);
                } else {
                    hipLaunchKernelGGL((fallback_gemm_f16_wmma_kernel<false, false>), grid, dim3(256), 0, stream,
                                       a_f16, b_f16, c, bias, M, N, K, alpha, beta);
                }
            }
#endif
        } else {
            std::fprintf(stderr,
                         "[r9700::kernels::BlasLtContext] WARNING: hipBLASLt fallback to scalar GEMM kernel "
                         "(M=%d N=%d K=%d a_dt=%d b_dt=%d c_dt=%d bias=%d b_trans=%d)\n",
                         M, N, K, static_cast<int>(a_dtype), static_cast<int>(b_dtype), static_cast<int>(c_dtype),
                         has_bias ? 1 : 0, b_transposed ? 1 : 0);
            if (std::getenv("R9700_UPSCALER_PROFILE")) {
                std::printf("  [BlasLt FALLBACK] M=%d N=%d K=%d bias=%d b_trans=%d\n",
                            M, N, K, has_bias ? 1 : 0, b_transposed ? 1 : 0);
            }
            const uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
            const uint64_t needed_blocks = (total + 255ULL) / 256ULL;
            constexpr uint64_t kMaxGridX = 2147483647ULL;
            const uint32_t blocks = static_cast<uint32_t>(
                needed_blocks > kMaxGridX ? kMaxGridX : needed_blocks);
            fallback_gemm_f32acc_kernel<<<blocks, 256, 0, stream>>>(
                a, a_dtype, b, b_dtype, b_transposed, c, c_dtype, bias, M, N, K, alpha, beta);
        }
    }

    return true;
}

} // namespace r9700::kernels

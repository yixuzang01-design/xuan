#include "attn_common.hpp"

namespace r9700::kernels {

namespace attn_detail {

// Hardware FP32x2 -> FP16x2 packed into uint32_t (v_cvt_pkrtz_f16_f32, zero v_mov_b16_e32)
__device__ __forceinline__ uint32_t pack_2xf32_to_f16_u32(float a, float b) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a, b));
}

// Hardware FP32x2 -> order-preserving FP16 uint16x2 packed into uint32_t (zero v_mov_b16_e32)
__device__ __forceinline__ uint32_t pack_2xf32_to_ordered_u16_u32(float a, float b) {
    const uint32_t pk   = pack_2xf32_to_f16_u32(a, b);
    const uint32_t s    = pk & 0x80008000u;
    const uint32_t mask = (s - (s >> 15)) | 0x80008000u;
    return pk ^ mask;
}

// Stage 1 (R2-4 / W4-SPARK): FP16 WMMA block proxy scores s_blk[h, qb, kb] = (Q_blk_mean * K_blk_mean^T) * (scale * log2e)
// Stored directly as order-preserving FP16 uint16 via coalesced uint4 (8 x uint16) stores.
// Aligned8=true (scores_stride padded to NK_pad8, 16B aligned base) emits pure branchless global_store_b128 (0 global_store_b16).
// Grid: (ceil(NQ_act/64), ceil(NK/64), H), Block: 256 threads (8 Wave32s, 16 KiB XOR-swizzled LDS -> 16 waves/SIMD32).
template <bool Aligned8>
__global__
#if defined(__gfx1100__)
__launch_bounds__(256, 2)
#else
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
#endif
void spark_proxy_scores_u16_wmma_kernel(
    const float* __restrict__ q_blk_mean, // [H, NQ, 128]
    const float* __restrict__ k_blk_mean, // [H, NK, 128]
    uint16_t* __restrict__ spark_scores,  // [H, NQ, scores_stride] (ordered FP16 uint16)
    int32_t NQ, int32_t NK,
    int32_t scores_stride,
    float scale_log2e,
    int32_t qb_start) {
    union alignas(16) SharedProxy16K {
        struct {
            uint4 smem_q[64][8]; // 64 rows x 64 f16 (8 uint4) = 8,192 B
            uint4 smem_k[64][8]; // 64 rows x 64 f16 (8 uint4) = 8,192 B
        } load;
        uint4 smem_out[64][8];   // 64 rows x 64 u16 (8 uint4) = 8,192 B
    };
    __shared__ SharedProxy16K sm;

    const int32_t qb0     = qb_start + static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t kb0     = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t h       = static_cast<int32_t>(blockIdx.z);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x); // 0..255
    const int32_t wave_id = tid >> 5;  // 0..7
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4; // 0..1
    const int32_t idx16   = lane & 15; // 0..15
    const int32_t wq      = wave_id >> 1; // 0..3 (16 Q rows/wave)
    const int32_t wk      = wave_id & 1;  // 0..1 (32 K cols/wave = 2 x 16)
    const int32_t ld_r    = tid >> 3;     // 0..31
    const int32_t ld_c8   = tid & 7;      // 0..7 (8 floats per uint4 f16x8)

    const float* q_base = q_blk_mean + static_cast<size_t>(h) * NQ * kAttnD;
    const float* k_base = k_blk_mean + static_cast<size_t>(h) * NK * kAttnD;

    f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t row_sw = idx16 & 7;

    #pragma unroll
    for (int32_t kc = 0; kc < kAttnD; kc += 64) {
        #pragma unroll
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t r  = ld_r + pass * 32;
            const int32_t pc = ld_c8 ^ (r & 7);
            uint4 q_pk = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pk = make_uint4(0u, 0u, 0u, 0u);
            if (qb0 + r < NQ) {
                const float* qp = q_base + static_cast<size_t>(qb0 + r) * kAttnD + kc + ld_c8 * 8;
                const float4 q0 = *reinterpret_cast<const float4*>(qp);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
                q_pk = make_uint4(
                    pack_2xf32_to_f16_u32(q0.x, q0.y),
                    pack_2xf32_to_f16_u32(q0.z, q0.w),
                    pack_2xf32_to_f16_u32(q1.x, q1.y),
                    pack_2xf32_to_f16_u32(q1.z, q1.w));
            }
            if (kb0 + r < NK) {
                const float* kp = k_base + static_cast<size_t>(kb0 + r) * kAttnD + kc + ld_c8 * 8;
                const float4 k0 = *reinterpret_cast<const float4*>(kp);
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
                k_pk = make_uint4(
                    pack_2xf32_to_f16_u32(k0.x, k0.y),
                    pack_2xf32_to_f16_u32(k0.z, k0.w),
                    pack_2xf32_to_f16_u32(k1.x, k1.y),
                    pack_2xf32_to_f16_u32(k1.z, k1.w));
            }
            sm.load.smem_q[r][pc] = q_pk;
            sm.load.smem_k[r][pc] = k_pk;
        }
        lds_barrier_gfx12();

#if defined(__gfx1100__)
        #pragma unroll
        for (int32_t ds = 0; ds < 4; ++ds) {
            const int32_t col_lo = (ds * 2) ^ row_sw;
            const int32_t col_hi = (ds * 2 + 1) ^ row_sw;
            const uint4 q_pair[2]  = {sm.load.smem_q[wq * 16 + idx16][col_lo],
                                      sm.load.smem_q[wq * 16 + idx16][col_hi]};
            const uint4 k0_pair[2] = {sm.load.smem_k[wk * 32 + idx16][col_lo],
                                      sm.load.smem_k[wk * 32 + idx16][col_hi]};
            const uint4 k1_pair[2] = {sm.load.smem_k[wk * 32 + 16 + idx16][col_lo],
                                      sm.load.smem_k[wk * 32 + 16 + idx16][col_hi]};
            r9700::arch::f16x16 b_q, a_k0, a_k1;
            __builtin_memcpy(&b_q,  q_pair,  sizeof(b_q));
            __builtin_memcpy(&a_k0, k0_pair, sizeof(a_k0));
            __builtin_memcpy(&a_k1, k1_pair, sizeof(a_k1));
            acc0 = r9700::arch::wmma_f32_16x16x16_f16(a_k0, b_q, acc0);
            acc1 = r9700::arch::wmma_f32_16x16x16_f16(a_k1, b_q, acc1);
        }
#else
        #pragma unroll
        for (int32_t ds = 0; ds < 4; ++ds) {
            const int32_t col = (ds * 2 + half) ^ row_sw;
            const f16x8 b_q  = __builtin_bit_cast(f16x8, sm.load.smem_q[wq * 16 + idx16][col]);
            const f16x8 a_k0 = __builtin_bit_cast(f16x8, sm.load.smem_k[wk * 32 + idx16][col]);
            const f16x8 a_k1 = __builtin_bit_cast(f16x8, sm.load.smem_k[wk * 32 + 16 + idx16][col]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k0, b_q, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k1, b_q, acc1);
        }
#endif
        lds_barrier_gfx12();
    }

    // Stage ordered FP16 uint16 scores into 8 KiB LDS union for coalesced global_store_b128
    {
        const int32_t r = wq * 16 + idx16;
#if defined(__gfx1100__)
        const uint32_t u0_0 = pack_2xf32_to_ordered_u16_u32(acc0[0] * scale_log2e, acc0[1] * scale_log2e);
        const uint32_t u0_1 = pack_2xf32_to_ordered_u16_u32(acc0[2] * scale_log2e, acc0[3] * scale_log2e);
        const uint32_t u0_2 = pack_2xf32_to_ordered_u16_u32(acc0[4] * scale_log2e, acc0[5] * scale_log2e);
        const uint32_t u0_3 = pack_2xf32_to_ordered_u16_u32(acc0[6] * scale_log2e, acc0[7] * scale_log2e);
        const uint4 pk0 = deinterleave_8xu16_to_u4_gfx11(u0_0, u0_1, u0_2, u0_3, half);
        const uint32_t u1_0 = pack_2xf32_to_ordered_u16_u32(acc1[0] * scale_log2e, acc1[1] * scale_log2e);
        const uint32_t u1_1 = pack_2xf32_to_ordered_u16_u32(acc1[2] * scale_log2e, acc1[3] * scale_log2e);
        const uint32_t u1_2 = pack_2xf32_to_ordered_u16_u32(acc1[4] * scale_log2e, acc1[5] * scale_log2e);
        const uint32_t u1_3 = pack_2xf32_to_ordered_u16_u32(acc1[6] * scale_log2e, acc1[7] * scale_log2e);
        const uint4 pk1 = deinterleave_8xu16_to_u4_gfx11(u1_0, u1_1, u1_2, u1_3, half);
#else
        const uint4 pk0 = make_uint4(
            pack_2xf32_to_ordered_u16_u32(acc0[0] * scale_log2e, acc0[1] * scale_log2e),
            pack_2xf32_to_ordered_u16_u32(acc0[2] * scale_log2e, acc0[3] * scale_log2e),
            pack_2xf32_to_ordered_u16_u32(acc0[4] * scale_log2e, acc0[5] * scale_log2e),
            pack_2xf32_to_ordered_u16_u32(acc0[6] * scale_log2e, acc0[7] * scale_log2e));
        const uint4 pk1 = make_uint4(
            pack_2xf32_to_ordered_u16_u32(acc1[0] * scale_log2e, acc1[1] * scale_log2e),
            pack_2xf32_to_ordered_u16_u32(acc1[2] * scale_log2e, acc1[3] * scale_log2e),
            pack_2xf32_to_ordered_u16_u32(acc1[4] * scale_log2e, acc1[5] * scale_log2e),
            pack_2xf32_to_ordered_u16_u32(acc1[6] * scale_log2e, acc1[7] * scale_log2e));
#endif
        sm.smem_out[r][(wk * 4 + half) ^ row_sw]     = pk0;
        sm.smem_out[r][(wk * 4 + 2 + half) ^ row_sw] = pk1;
    }
    lds_barrier_gfx12();

    // Coalesced write: 64 rows x 8 uint4 (64 u16) -> 2 uint4 stores per thread
    #pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t r  = ld_r + pass * 32;
        const int32_t qr = qb0 + r;
        const int32_t kc = kb0 + ld_c8 * 8;
        if (qr < NQ && kc < NK) {
            const uint4 pk = sm.smem_out[r][ld_c8 ^ (r & 7)];
            uint16_t* dst = spark_scores + (static_cast<size_t>(h) * NQ + qr) * scores_stride + kc;
            if constexpr (Aligned8) {
                *reinterpret_cast<uint4*>(dst) = pk;
            } else {
                if (kc + 8 <= NK && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                    *reinterpret_cast<uint4*>(dst) = pk;
                } else if (kc + 8 <= NK && ((reinterpret_cast<uintptr_t>(dst) & 3ULL) == 0ULL)) {
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
                    dst32[0] = pk.x;
                    dst32[1] = pk.y;
                    dst32[2] = pk.z;
                    dst32[3] = pk.w;
                } else {
                    const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        if (kc + j < NK) {
                            const uint32_t w = words[j >> 1] >> ((j & 1) * 16);
                            dst[j] = static_cast<uint16_t>(w & 0xFFFFu);
                        }
                    }
                }
            }
        }
    }
}

// Stage 2: Select exact blocks (top-k on non-sink unioned with |kb - (qb + qb_diag_offset)| <= 1
// and [sink_kv0, sink_kv1)) via 2-pass 256-bin radix histogram Top-K on ordered FP16 uint16
// + parallel prefix compaction, and pre-reduce pooled tail (m_tail, l_tail, o_tail[128]) per (h, qb).
// Grid: (ceil(NQ_act/8), H, 1), Block: 256 threads. Supports NK up to 65535 (S_kv <= 4,194,240) in 32 KiB LDS.
static constexpr int32_t kMaxSparkBlocks   = 65535;
static constexpr int32_t kTailKTile        = 2048;
static constexpr int32_t kSparkSelectQTile = 8;

__device__ __forceinline__ float ordered_u16_to_float(uint16_t ou) {
    uint16_t raw = (ou & 0x8000u) ? static_cast<uint16_t>(ou ^ 0x8000u) : static_cast<uint16_t>(~ou);
    return static_cast<float>(__builtin_bit_cast(_Float16, raw));
}

__device__ __forceinline__ float wave32_sum_f32_local(float v) {
    int b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true));
    b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true));
    b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, false));
    b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(b, b, 0xfedcba98u, 0x76543210u, false, false));
    return v + swap_half_wave32(v);
}

__device__ __forceinline__ void wave_ds_fence() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::wave_lds_fence();
#else
    __threadfence_block();
#endif
}

__device__ __forceinline__ void wave32_hist_add(int32_t* __restrict__ hist, uint32_t bin, int32_t lane) {
    const uint32_t fb = __builtin_amdgcn_readfirstlane(bin);
    const uint32_t m  = __builtin_amdgcn_ballot_w32(bin == fb);
    if (bin == fb) {
        if (static_cast<int32_t>(__builtin_ctz(m)) == lane) {
            atomicAdd(&hist[fb], __popc(m));
        }
    } else {
        atomicAdd(&hist[bin], 1);
    }
}

// MaxU4 > 0 (2/4/8/16 -> NK <= 512/1024/2048/4096): 1x single-pass uint4 (8 x uint16) score row read
// into VGPRs + fused l_tail & sm.w16_t staging (eliminates 4-5x redundant global reads of spark_scores).
// MaxU4 == 0: vectorized uint4 streaming fallback supporting NK <= 65535 (never NT: MALL-resident!).
__device__ __forceinline__ uint4 load_scores_u4(
    const uint16_t* __restrict__ scores_row,
    int32_t g_idx, int32_t d4, int32_t NK, int32_t scores_stride, bool scores_u4_ok) {
    if (scores_u4_ok) {
        const uint4* scores_row4 = reinterpret_cast<const uint4*>(scores_row);
        const int32_t max_idx4   = (scores_stride >> 3) - 1;
        const int32_t idx4       = min((g_idx << 5) + d4, max_idx4);
        return scores_row4[idx4];
    }
    const int32_t base = (g_idx << 8) + (d4 << 3);
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const int32_t i0 = base + k * 2;
        const int32_t i1 = i0 + 1;
        const uint32_t lo = (i0 < NK) ? static_cast<uint32_t>(scores_row[i0]) : 0u;
        const uint32_t hi = (i1 < NK) ? static_cast<uint32_t>(scores_row[i1]) : 0u;
        w[k] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int32_t MaxU4>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
void spark_select_and_tail_kernel(
    const uint16_t* __restrict__ spark_scores,    // [H, NQ, scores_stride] (ordered FP16 uint16)
    const float*    __restrict__ v_blk_sum,       // [H, NK, 128]
    uint16_t*       __restrict__ spark_exact_idx, // [H, NQ, exact_idx_stride] (NK <= 65535)
    int32_t*        __restrict__ spark_exact_cnt, // [H, NQ] (-1 sentinel = full dense over all NK)
    float*          __restrict__ spark_tail_ml,   // [H, NQ, 2]
    float*          __restrict__ spark_tail_o,    // [H, NQ, 128]
    int32_t S_kv, int32_t NQ, int32_t NK,
    int32_t scores_stride,
    int32_t exact_idx_stride,
    float topk_ratio,
    const float*    __restrict__ d_topk_ratio,    // optional device scalar (0 Graph recapture)
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail,
    int32_t qb_start,
    int32_t qb_diag_offset,
    int32_t boundary_qb,
    int32_t dense_qb_start,
    int32_t dense_qb_end) {
    // Exact 32 KiB union LDS -> 2 CTAs / CU (8 waves / SIMD32) + tiled Phase-2 supporting NK <= 65535
    union alignas(16) SharedSelect32K {
        struct {
            int32_t hist[kSparkSelectQTile][256]; // 8192 B
            int32_t any_tail;
        } s;
        uint16_t w16_t[kTailKTile][kSparkSelectQTile]; // 32768 B (16B = uint4 per kb, raw FP16 bits)
        float4   s_o4[kSparkSelectQTile][8][32];       // 32768 B
    };
    __shared__ SharedSelect32K sm;

    const int32_t qb_base = qb_start + static_cast<int32_t>(blockIdx.x) * kSparkSelectQTile;
    const int32_t q_cnt   = min(kSparkSelectQTile, NQ - qb_base);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t d4      = tid & 31;  // lane 0..31
    const int32_t w_grp   = tid >> 5;  // wave 0..7

    if (q_cnt <= 0) return;

    const int32_t idx_stride = (exact_idx_stride > 0 && exact_idx_stride < NK) ? exact_idx_stride : NK;
    const int32_t sink0  = max(0, sink_kv0);
    const int32_t sink1  = min(NK, sink_kv1);
    const int32_t n_sink = max(0, sink1 - sink0);
    const float eff_ratio     = (d_topk_ratio != nullptr) ? (*d_topk_ratio) : topk_ratio;
    const float clamped_ratio = !(eff_ratio >= 0.0f) ? 0.0f : (eff_ratio > 1.0f ? 1.0f : eff_ratio);
    const int32_t n_non_sink = max(0, NK - n_sink);
    int32_t k_select = 0;
    if (n_non_sink > 0 && clamped_ratio > 0.0f) {
        k_select = static_cast<int32_t>(ceilf(clamped_ratio * static_cast<float>(n_non_sink)));
        k_select = max(1, min(k_select, n_non_sink));
    }
    if (idx_stride < NK) {
        const int32_t max_non_sink = max(0, idx_stride - n_sink - 3);
        k_select = min(k_select, max_non_sink);
    }
    const int32_t n_u4_iters = (NK + 255) >> 8;

    int32_t  q_k_select = k_select;
    uint16_t thr_u16    = 0xFFFFu;
    float    m_tail     = -1e30f;
    bool     has_tail   = false;
    int32_t  max_ex_kb  = NK;
    uint4    u4_cache[(MaxU4 > 0) ? MaxU4 : 1];
    const bool scores_u4_ok = ((scores_stride & 7) == 0) &&
                              ((reinterpret_cast<uintptr_t>(spark_scores) & 15ULL) == 0ULL);

    auto hist_add_u4_hi = [&](int32_t* my_hist, const uint4& pk4, int32_t base_kb) __attribute__((always_inline)) {
        const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t i0 = base_kb + k * 2;
            const int32_t i1 = i0 + 1;
            if (i0 < NK && !(i0 >= sink0 && i0 < sink1)) {
                wave32_hist_add(my_hist, (words[k] >> 8) & 0xFFu, d4);
            }
            if (i1 < NK && !(i1 >= sink0 && i1 < sink1)) {
                wave32_hist_add(my_hist, words[k] >> 24, d4);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    auto hist_add_u4_lo = [&](int32_t* my_hist, const uint4& pk4, int32_t base_kb, uint32_t thi_u32) __attribute__((always_inline)) {
        const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t i0 = base_kb + k * 2;
            const int32_t i1 = i0 + 1;
            if (i0 < NK && !(i0 >= sink0 && i0 < sink1)) {
                const uint32_t u0 = words[k] & 0xFFFFu;
                if ((u0 >> 8) == thi_u32) {
                    wave32_hist_add(my_hist, u0 & 0xFFu, d4);
                }
            }
            if (i1 < NK && !(i1 >= sink0 && i1 < sink1)) {
                const uint32_t u1 = words[k] >> 16;
                if ((u1 >> 8) == thi_u32) {
                    wave32_hist_add(my_hist, u1 & 0xFFu, d4);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    auto compact_u4_exact = [&](uint16_t* exact_dst, const uint4& pk4, int32_t base_kb,
                                int32_t qb_diag, uint32_t thr_u32,
                                int32_t& exact_cnt, int32_t& local_max_ex, float& m_local) __attribute__((always_inline)) {
        const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
        uint32_t ex_bits = 0u;
        uint32_t lane_cnt = 0u;
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t  i0 = base_kb + k * 2;
            const int32_t  i1 = i0 + 1;
            if (i0 < NK) {
                const uint32_t u0 = words[k] & 0xFFFFu;
                const bool e0 = (q_k_select >= n_non_sink) ||
                                ((i0 >= qb_diag - 1) && (i0 <= qb_diag + 1)) ||
                                ((i0 >= sink0) && (i0 < sink1)) ||
                                (q_k_select > 0 && u0 >= thr_u32);
                if (e0) { ex_bits |= (1u << (k * 2 + 0)); ++lane_cnt; }
            }
            if (i1 < NK) {
                const uint32_t u1 = words[k] >> 16;
                const bool e1 = (q_k_select >= n_non_sink) ||
                                ((i1 >= qb_diag - 1) && (i1 <= qb_diag + 1)) ||
                                ((i1 >= sink0) && (i1 < sink1)) ||
                                (q_k_select > 0 && u1 >= thr_u32);
                if (e1) { ex_bits |= (1u << (k * 2 + 1)); ++lane_cnt; }
            }
        }
        // Strictly ascending Wave32 exclusive prefix sum of 4-bit lane_cnt (0..8) via 4 ballots + 4 mbcnts (0 ds_bpermute)
        const uint32_t b0 = __builtin_amdgcn_ballot_w32((lane_cnt & 1u) != 0u);
        const uint32_t b1 = __builtin_amdgcn_ballot_w32((lane_cnt & 2u) != 0u);
        const uint32_t b2 = __builtin_amdgcn_ballot_w32((lane_cnt & 4u) != 0u);
        const uint32_t b3 = __builtin_amdgcn_ballot_w32((lane_cnt & 8u) != 0u);
        const uint32_t pref = __builtin_amdgcn_mbcnt_lo(b0, 0u)
                            + (__builtin_amdgcn_mbcnt_lo(b1, 0u) << 1)
                            + (__builtin_amdgcn_mbcnt_lo(b2, 0u) << 2)
                            + (__builtin_amdgcn_mbcnt_lo(b3, 0u) << 3);
        int32_t dst = exact_cnt + static_cast<int32_t>(pref);
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t i0 = base_kb + k * 2;
            const int32_t i1 = i0 + 1;
            if ((ex_bits & (1u << (k * 2 + 0))) != 0u) {
                if (dst < idx_stride) {
                    exact_dst[dst] = static_cast<uint16_t>(i0);
                    local_max_ex = i0;
                } else if (i0 < NK) {
                    m_local = fmaxf(m_local, ordered_u16_to_float(static_cast<uint16_t>(words[k] & 0xFFFFu)));
                }
                ++dst;
            } else if (i0 < NK) {
                m_local = fmaxf(m_local, ordered_u16_to_float(static_cast<uint16_t>(words[k] & 0xFFFFu)));
            }
            if ((ex_bits & (1u << (k * 2 + 1))) != 0u) {
                if (dst < idx_stride) {
                    exact_dst[dst] = static_cast<uint16_t>(i1);
                    local_max_ex = i1;
                } else if (i1 < NK) {
                    m_local = fmaxf(m_local, ordered_u16_to_float(static_cast<uint16_t>(words[k] >> 16)));
                }
                ++dst;
            } else if (i1 < NK) {
                m_local = fmaxf(m_local, ordered_u16_to_float(static_cast<uint16_t>(words[k] >> 16)));
            }
        }
        const int32_t wave_add = __popc(b0) + (__popc(b1) << 1) + (__popc(b2) << 2) + (__popc(b3) << 3);
        exact_cnt = min(exact_cnt + wave_add, idx_stride);
        __builtin_amdgcn_sched_barrier(0);
    };

    // Phase 1: All 8 waves independently select 1 query block
    if (w_grp < q_cnt) {
        const int32_t qb         = qb_base + w_grp;
        const int32_t qb_diag    = qb + qb_diag_offset;
        const bool    is_dense_q = (dense_qb_start >= 0 && qb >= dense_qb_start && qb < dense_qb_end);
        const bool    is_bndry_q = (boundary_qb >= 0 && qb_diag == boundary_qb) || is_dense_q;
        const size_t  hq_idx     = static_cast<size_t>(h) * NQ + qb;

        if (is_bndry_q) {
            // Boundary query block forced 100% full-dense via -1 sentinel (never truncated by exact_idx_stride)
            if (d4 == 0) {
                spark_exact_cnt[hq_idx]       = -1;
                spark_tail_ml[hq_idx * 2 + 0] = -1e30f;
                spark_tail_ml[hq_idx * 2 + 1] = 0.0f;
            }
            has_tail = false;
        } else {
            q_k_select = k_select;
            const uint16_t* scores_row = spark_scores + hq_idx * scores_stride;
            int32_t*      my_hist      = sm.s.hist[w_grp];

            if constexpr (MaxU4 > 0) {
                // Single 1x global uint4 pass over scores_row -> cache 8 x uint16 per vector in VGPRs
                if (scores_u4_ok) {
                    const uint4*  scores_row4 = reinterpret_cast<const uint4*>(scores_row);
                    const int32_t max_idx4    = (scores_stride >> 3) - 1;
                    #pragma unroll
                    for (int32_t g = 0; g < MaxU4; ++g) {
                        if ((g << 8) < NK) {
                            u4_cache[g] = scores_row4[min((g << 5) + d4, max_idx4)];
                        } else {
                            u4_cache[g] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int32_t g = 0; g < MaxU4; ++g) {
                        if ((g << 8) < NK) {
                            u4_cache[g] = load_scores_u4(scores_row, g, d4, NK, scores_stride, false);
                        } else {
                            u4_cache[g] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }

            if (q_k_select > 0 && q_k_select < n_non_sink) {
                #pragma unroll
                for (int32_t b = d4; b < 256; b += 32) my_hist[b] = 0;
                wave_ds_fence();

                if constexpr (MaxU4 > 0) {
                    #pragma unroll
                    for (int32_t g = 0; g < MaxU4; ++g) {
                        if ((g << 8) < NK) {
                            hist_add_u4_hi(my_hist, u4_cache[g], (g << 8) + (d4 << 3));
                        }
                    }
                } else {
                    for (int32_t g = 0; g < n_u4_iters; ++g) {
                        const uint4 pk4 = load_scores_u4(scores_row, g, d4, NK, scores_stride, scores_u4_ok);
                        hist_add_u4_hi(my_hist, pk4, (g << 8) + (d4 << 3));
                    }
                }
                wave_ds_fence();

                int32_t target_hi = 0;
                int32_t rem_k     = q_k_select;
                int32_t acc       = 0;
                #pragma nounroll
                for (int32_t c = 0; c < 8; ++c) {
                    const int32_t b         = 255 - (c * 32 + d4);
                    const int32_t cnt       = my_hist[b];
                    const int32_t chunk_sum = wave32_sum_i32(cnt);
                    if (acc + chunk_sum >= q_k_select) {
                        int32_t chosen_hi = 0;
                        int32_t rk        = q_k_select;
                        if (d4 == 0) {
                            int32_t run = acc;
                            #pragma nounroll
                            for (int32_t j = 0; j < 32; ++j) {
                                const int32_t bj = 255 - (c * 32 + j);
                                const int32_t cj = my_hist[bj];
                                if (run + cj >= q_k_select) {
                                    chosen_hi = bj;
                                    rk = q_k_select - run;
                                    break;
                                }
                                run += cj;
                            }
                        }
                        target_hi = __builtin_amdgcn_readfirstlane(chosen_hi);
                        rem_k     = __builtin_amdgcn_readfirstlane(rk);
                        break;
                    }
                    acc += chunk_sum;
                }

                #pragma unroll
                for (int32_t b = d4; b < 256; b += 32) my_hist[b] = 0;
                wave_ds_fence();

                const uint32_t thi_u32 = static_cast<uint32_t>(target_hi);
                if constexpr (MaxU4 > 0) {
                    #pragma unroll
                    for (int32_t g = 0; g < MaxU4; ++g) {
                        if ((g << 8) < NK) {
                            hist_add_u4_lo(my_hist, u4_cache[g], (g << 8) + (d4 << 3), thi_u32);
                        }
                    }
                } else {
                    for (int32_t g = 0; g < n_u4_iters; ++g) {
                        const uint4 pk4 = load_scores_u4(scores_row, g, d4, NK, scores_stride, scores_u4_ok);
                        hist_add_u4_lo(my_hist, pk4, (g << 8) + (d4 << 3), thi_u32);
                    }
                }
                wave_ds_fence();

                int32_t target_lo = 0;
                acc = 0;
                #pragma nounroll
                for (int32_t c = 0; c < 8; ++c) {
                    const int32_t b         = 255 - (c * 32 + d4);
                    const int32_t cnt       = my_hist[b];
                    const int32_t chunk_sum = wave32_sum_i32(cnt);
                    if (acc + chunk_sum >= rem_k) {
                        int32_t chosen_lo = 0;
                        if (d4 == 0) {
                            int32_t run = acc;
                            #pragma nounroll
                            for (int32_t j = 0; j < 32; ++j) {
                                const int32_t bj = 255 - (c * 32 + j);
                                const int32_t cj = my_hist[bj];
                                if (run + cj >= rem_k) {
                                    chosen_lo = bj;
                                    break;
                                }
                                run += cj;
                            }
                        }
                        target_lo = __builtin_amdgcn_readfirstlane(chosen_lo);
                        break;
                    }
                    acc += chunk_sum;
                }
                thr_u16 = static_cast<uint16_t>((target_hi << 8) | target_lo);
            }

            uint16_t* exact_dst = spark_exact_idx + hq_idx * idx_stride;
            const uint32_t thr_u32 = static_cast<uint32_t>(thr_u16);
            int32_t   exact_cnt    = 0;
            int32_t   local_max_ex = -1;
            float     m_local      = -1e30f;
            if constexpr (MaxU4 > 0) {
                #pragma unroll
                for (int32_t g = 0; g < MaxU4; ++g) {
                    if ((g << 8) < NK) {
                        compact_u4_exact(exact_dst, u4_cache[g], (g << 8) + (d4 << 3),
                                         qb_diag, thr_u32, exact_cnt, local_max_ex, m_local);
                    }
                }
            } else {
                for (int32_t g = 0; g < n_u4_iters; ++g) {
                    const uint4 pk4 = load_scores_u4(scores_row, g, d4, NK, scores_stride, scores_u4_ok);
                    compact_u4_exact(exact_dst, pk4, (g << 8) + (d4 << 3),
                                     qb_diag, thr_u32, exact_cnt, local_max_ex, m_local);
                }
            }
            if (d4 == 0) {
                spark_exact_cnt[hq_idx] = exact_cnt;
            }
            if (exact_cnt == idx_stride && idx_stride < NK) {
                max_ex_kb = (idx_stride > 0) ? static_cast<int32_t>(wave32_max_f32(static_cast<float>(local_max_ex))) : -1;
            }

            const int32_t tail_cnt = NK - exact_cnt;
            has_tail = include_tail && (tail_cnt > 0);
            if (!has_tail) {
                if (d4 == 0) {
                    spark_tail_ml[hq_idx * 2 + 0] = -1e30f;
                    spark_tail_ml[hq_idx * 2 + 1] = 0.0f;
                }
            } else {
                // m_tail computed here; l_tail is fused with Phase-2 sm.w16_t staging (0 extra global reads!)
                m_tail = wave32_max_f32(m_local);
            }
        }
    }

    // WAR safety barrier: ensure all waves finish Phase-1 LDS reads before modifying sm.s.any_tail / union
    lds_barrier_gfx12();
    if (tid == 0) sm.s.any_tail = 0;
    lds_barrier_gfx12();
    if (has_tail && d4 == 0) sm.s.any_tail = 1;
    lds_barrier_gfx12();
    const int32_t any_tail = sm.s.any_tail;
    lds_barrier_gfx12();

    if (!include_tail || any_tail == 0) {
        for (int32_t qi = 0; qi < q_cnt; ++qi) {
            if (tid < kAttnD) {
                spark_tail_o[(static_cast<size_t>(h) * NQ + (qb_base + qi)) * kAttnD + tid] = 0.0f;
            }
        }
        return;
    }

    // Phase 2: Stream NK in tiles of kTailKTile (2048) through 32 KiB union LDS w16_t[kTailKTile][8]
    // All 8 waves sweep V_blk_sum once per tile across Q_TILE=8 query blocks using 128-bit LDS weight loads
    const float4* v_sum_head4 = reinterpret_cast<const float4*>(
        v_blk_sum + static_cast<size_t>(h) * NK * kAttnD);
    const uint4* w16_vec = reinterpret_cast<const uint4*>(&sm.w16_t[0][0]);

    float4 o_acc[kSparkSelectQTile];
    #pragma unroll
    for (int32_t qi = 0; qi < kSparkSelectQTile; ++qi) {
        o_acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto accum_kb = [&](const float4& v, const uint4& wp) __attribute__((always_inline)) {
        const f16x2 h01 = __builtin_bit_cast(f16x2, wp.x);
        const f16x2 h23 = __builtin_bit_cast(f16x2, wp.y);
        const f16x2 h45 = __builtin_bit_cast(f16x2, wp.z);
        const f16x2 h67 = __builtin_bit_cast(f16x2, wp.w);
        const float w[8] = {
            static_cast<float>(h01[0]), static_cast<float>(h01[1]),
            static_cast<float>(h23[0]), static_cast<float>(h23[1]),
            static_cast<float>(h45[0]), static_cast<float>(h45[1]),
            static_cast<float>(h67[0]), static_cast<float>(h67[1])
        };
        #pragma unroll
        for (int32_t qi = 0; qi < kSparkSelectQTile; ++qi) {
            o_acc[qi].x = fmaf(w[qi], v.x, o_acc[qi].x);
            o_acc[qi].y = fmaf(w[qi], v.y, o_acc[qi].y);
            o_acc[qi].z = fmaf(w[qi], v.z, o_acc[qi].z);
            o_acc[qi].w = fmaf(w[qi], v.w, o_acc[qi].w);
        }
    };

    auto sweep_v_tile = [&](const float4* v_tile4, int32_t tile_len) __attribute__((always_inline)) {
        int32_t li = w_grp;
        for (; li + 24 < tile_len; li += 32) {
            const uint4 wp0 = w16_vec[li + 0];
            const uint4 wp1 = w16_vec[li + 8];
            const uint4 wp2 = w16_vec[li + 16];
            const uint4 wp3 = w16_vec[li + 24];
            const uint32_t nz0 = __builtin_amdgcn_readfirstlane(wp0.x | wp0.y | wp0.z | wp0.w);
            const uint32_t nz1 = __builtin_amdgcn_readfirstlane(wp1.x | wp1.y | wp1.z | wp1.w);
            const uint32_t nz2 = __builtin_amdgcn_readfirstlane(wp2.x | wp2.y | wp2.z | wp2.w);
            const uint32_t nz3 = __builtin_amdgcn_readfirstlane(wp3.x | wp3.y | wp3.z | wp3.w);
            if (nz0 && nz1 && nz2 && nz3) {
                const float4 v0 = v_tile4[static_cast<size_t>(li + 0)  * 32 + d4];
                const float4 v1 = v_tile4[static_cast<size_t>(li + 8)  * 32 + d4];
                const float4 v2 = v_tile4[static_cast<size_t>(li + 16) * 32 + d4];
                const float4 v3 = v_tile4[static_cast<size_t>(li + 24) * 32 + d4];
                accum_kb(v0, wp0);
                accum_kb(v1, wp1);
                accum_kb(v2, wp2);
                accum_kb(v3, wp3);
            } else if (nz0 | nz1 | nz2 | nz3) {
                if (nz0) accum_kb(v_tile4[static_cast<size_t>(li + 0)  * 32 + d4], wp0);
                if (nz1) accum_kb(v_tile4[static_cast<size_t>(li + 8)  * 32 + d4], wp1);
                if (nz2) accum_kb(v_tile4[static_cast<size_t>(li + 16) * 32 + d4], wp2);
                if (nz3) accum_kb(v_tile4[static_cast<size_t>(li + 24) * 32 + d4], wp3);
            }
        }
        for (; li < tile_len; li += 8) {
            const uint4 wp0 = w16_vec[li];
            if (__builtin_amdgcn_readfirstlane(wp0.x | wp0.y | wp0.z | wp0.w) != 0u) {
                const float4 v0 = v_tile4[static_cast<size_t>(li) * 32 + d4];
                accum_kb(v0, wp0);
            }
        }
    };

    auto stage_u4_tail = [&](const uint4& pk4, int32_t base_li, int32_t kb_tile, int32_t tile_len,
                             int32_t qb_diag, uint32_t thr_u32, float& l_local) __attribute__((always_inline)) {
        const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t li0 = base_li + k * 2;
            const int32_t li1 = li0 + 1;
            if (li0 < tile_len) {
                const int32_t  i0 = kb_tile + li0;
                const uint32_t u0 = words[k] & 0xFFFFu;
                const bool is_diag0 = (i0 >= qb_diag - 1) && (i0 <= qb_diag + 1);
                const bool is_sink0 = (i0 >= sink0) && (i0 < sink1);
                const bool raw_ex0  = (q_k_select >= n_non_sink) || is_diag0 || is_sink0 || (q_k_select > 0 && u0 >= thr_u32);
                const bool ex0      = raw_ex0 && (i0 <= max_ex_kb);
                float w0 = 0.0f;
                if (!ex0) {
                    w0 = __builtin_amdgcn_exp2f(ordered_u16_to_float(static_cast<uint16_t>(u0)) - m_tail);
                    const int32_t len0 = min(64, S_kv - i0 * 64);
                    l_local += static_cast<float>(len0) * w0;
                }
                float w1 = 0.0f;
                if (li1 < tile_len) {
                    const int32_t  i1 = kb_tile + li1;
                    const uint32_t u1 = words[k] >> 16;
                    const bool is_diag1 = (i1 >= qb_diag - 1) && (i1 <= qb_diag + 1);
                    const bool is_sink1 = (i1 >= sink0) && (i1 < sink1);
                    const bool raw_ex1  = (q_k_select >= n_non_sink) || is_diag1 || is_sink1 || (q_k_select > 0 && u1 >= thr_u32);
                    const bool ex1      = raw_ex1 && (i1 <= max_ex_kb);
                    if (!ex1) {
                        w1 = __builtin_amdgcn_exp2f(ordered_u16_to_float(static_cast<uint16_t>(u1)) - m_tail);
                        const int32_t len1 = min(64, S_kv - i1 * 64);
                        l_local += static_cast<float>(len1) * w1;
                    }
                }
                const uint32_t w_pk = pack_2xf32_to_f16_u32(w0, w1);
                sm.w16_t[li0][w_grp] = static_cast<uint16_t>(w_pk & 0xFFFFu);
                if (li1 < tile_len) {
                    sm.w16_t[li1][w_grp] = static_cast<uint16_t>(w_pk >> 16);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    float l_local = 0.0f;
    const int32_t  my_qb      = qb_base + w_grp;
    const int32_t  my_qb_diag = my_qb + qb_diag_offset;
    const size_t   my_hq_idx  = static_cast<size_t>(h) * NQ + my_qb;
    const uint32_t my_thr_u32 = static_cast<uint32_t>(thr_u16);

    auto zero_tail_tile = [&](int32_t tile_len) __attribute__((always_inline)) {
        uint32_t z32 = 0u;
        asm("" : "+v"(z32));
        for (int32_t li = d4; li < tile_len; li += 32) {
            sm.w16_t[li][w_grp] = static_cast<uint16_t>(z32);
        }
    };

    if constexpr (MaxU4 > 0 && MaxU4 <= 8) {
        // Single tile (NK <= 2048): u4_cache dies completely BEFORE sweep_v_tile (zero live-range overlap!)
        if (has_tail) {
            #pragma unroll
            for (int32_t g = 0; g < MaxU4; ++g) {
                if ((g << 8) < NK) {
                    stage_u4_tail(u4_cache[g], (g << 8) + (d4 << 3), 0, NK,
                                  my_qb_diag, my_thr_u32, l_local);
                }
            }
            const float l_tail = wave32_sum_f32_local(l_local);
            if (d4 == 0) {
                spark_tail_ml[my_hq_idx * 2 + 0] = m_tail;
                spark_tail_ml[my_hq_idx * 2 + 1] = l_tail;
            }
        } else {
            zero_tail_tile(NK);
        }
        lds_barrier_gfx12();
        sweep_v_tile(v_sum_head4, NK);
        lds_barrier_gfx12();
    } else if constexpr (MaxU4 > 8) {
        // Two-tile VGPR-cached (2048 < NK <= 4096): u4_cache[0..7] die before tile-0 sweep,
        // u4_cache[8..MaxU4-1] die before tile-1 sweep (no loop back-edge keeping all 16 live!).
        const int32_t tile0_len = min(kTailKTile, NK);
        if (has_tail) {
            #pragma unroll
            for (int32_t g = 0; g < 8; ++g) {
                if ((g << 8) < tile0_len) {
                    stage_u4_tail(u4_cache[g], (g << 8) + (d4 << 3), 0, tile0_len,
                                  my_qb_diag, my_thr_u32, l_local);
                }
            }
        } else {
            zero_tail_tile(tile0_len);
        }
        lds_barrier_gfx12();
        sweep_v_tile(v_sum_head4, tile0_len);
        lds_barrier_gfx12();

        if (NK > kTailKTile) {
            const int32_t tile1_len = NK - kTailKTile;
            if (has_tail) {
                #pragma unroll
                for (int32_t g = 0; g < MaxU4 - 8; ++g) {
                    if ((g << 8) < tile1_len) {
                        stage_u4_tail(u4_cache[8 + g], (g << 8) + (d4 << 3), kTailKTile, tile1_len,
                                      my_qb_diag, my_thr_u32, l_local);
                    }
                }
            } else {
                zero_tail_tile(tile1_len);
            }
            lds_barrier_gfx12();
            sweep_v_tile(v_sum_head4 + static_cast<size_t>(kTailKTile) * 32, tile1_len);
            lds_barrier_gfx12();
        }
        if (has_tail) {
            const float l_tail = wave32_sum_f32_local(l_local);
            if (d4 == 0) {
                spark_tail_ml[my_hq_idx * 2 + 0] = m_tail;
                spark_tail_ml[my_hq_idx * 2 + 1] = l_tail;
            }
        }
    } else {
        // Streaming uint4 fallback (NK > 4096, never NT: MALL-resident!)
        for (int32_t kb_tile = 0; kb_tile < NK; kb_tile += kTailKTile) {
            const int32_t tile_len = min(kTailKTile, NK - kb_tile);
            if (has_tail) {
                const uint16_t* scores_row = spark_scores + my_hq_idx * scores_stride;
                const int32_t   g_base     = kb_tile >> 8;
                const int32_t   tile_u4    = (tile_len + 255) >> 8;
                for (int32_t gl = 0; gl < tile_u4; ++gl) {
                    const uint4 pk4 = load_scores_u4(scores_row, g_base + gl, d4, NK, scores_stride, scores_u4_ok);
                    stage_u4_tail(pk4, (gl << 8) + (d4 << 3), kb_tile, tile_len,
                                  my_qb_diag, my_thr_u32, l_local);
                }
            } else {
                zero_tail_tile(tile_len);
            }
            lds_barrier_gfx12();
            sweep_v_tile(v_sum_head4 + static_cast<size_t>(kb_tile) * 32, tile_len);
            lds_barrier_gfx12();
        }
        if (has_tail) {
            const float l_tail = wave32_sum_f32_local(l_local);
            if (d4 == 0) {
                spark_tail_ml[my_hq_idx * 2 + 0] = m_tail;
                spark_tail_ml[my_hq_idx * 2 + 1] = l_tail;
            }
        }
    }

    #pragma unroll
    for (int32_t qi = 0; qi < kSparkSelectQTile; ++qi) {
        sm.s_o4[qi][w_grp][d4] = o_acc[qi];
    }
    lds_barrier_gfx12();

    if (w_grp < q_cnt) {
        float4 sum4 = sm.s_o4[w_grp][0][d4];
        #pragma unroll
        for (int32_t g = 1; g < 8; ++g) {
            float4 v = sm.s_o4[w_grp][g][d4];
            sum4.x += v.x;
            sum4.y += v.y;
            sum4.z += v.z;
            sum4.w += v.w;
        }
        const size_t out_hq = static_cast<size_t>(h) * NQ + (qb_base + w_grp);
        reinterpret_cast<float4*>(spark_tail_o + out_hq * kAttnD)[d4] = sum4;
    }
}

// Stage 2b (R2-6 / v0.5.0 K2-5): Odd-layer (2l+1) exact-mask reuse tail kernel with Wave32 FP16 WMMA.
// Computes Q_blk_mean[16, 128] @ K_blk_mean[16, 128]^T via native v_wmma_f32_16x16x16_f16 (8 WMMAs / 16 K blocks)
// while preserving exact FP32 online-softmax & V_blk_sum accumulation (13.8 KiB LDS -> 16 waves/SIMD32).
// Grid: (ceil(NQ_act/16), H, 1), Block: 256 threads (8 Wave32s).
static constexpr int32_t kTailMaskQTile = 16;

__global__
#if defined(__gfx1100__)
__launch_bounds__(256, 2)
#else
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 12)))
#endif
void spark_tail_from_mask_kernel(
    const float*    __restrict__ q_blk_mean,      // [H, NQ, 128]
    const float*    __restrict__ k_blk_mean,      // [H, NK, 128]
    const float*    __restrict__ v_blk_sum,       // [H, NK, 128]
    const uint16_t* __restrict__ spark_exact_idx, // [H, NQ, exact_idx_stride] (sorted ascending)
    const int32_t*  __restrict__ spark_exact_cnt, // [H, NQ]
    float*          __restrict__ spark_tail_ml,   // [H, NQ, 2]
    float*          __restrict__ spark_tail_o,    // [H, NQ, 128]
    int32_t S_kv, int32_t NQ, int32_t NK,
    int32_t exact_idx_stride,
    float scale_log2e,
    int32_t qb_start) {
    union alignas(16) SharedTailMask16K {
        struct {
            uint32_t ex_bits[kTailMaskQTile][64]; // 4,096 B (2048 bits/qb * 16 qbs)
            float    w[8][16][kTailMaskQTile];    // 8,192 B (8 waves * 16 K * 16 Q)
            float    alpha[8][kTailMaskQTile];    //   512 B (8 waves * 16 Q rescale)
        } work;                                   // 12,800 B
        struct {
            float4 o4[2][8][32];                  // 8,192 B (2 qbs * 8 waves * 32 float4)
        } red;
    };
    __shared__ SharedTailMask16K sm;
    __shared__ float sm_m[kTailMaskQTile][8];     // 512 B
    __shared__ float sm_l[kTailMaskQTile][8];     // 512 B (total 13,824 B <= 16 KiB)

    const int32_t qb_base = qb_start + static_cast<int32_t>(blockIdx.x) * kTailMaskQTile;
    const int32_t q_cnt   = min(kTailMaskQTile, NQ - qb_base);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t d4      = tid & 31;   // lane 0..31 -> channels d4*4 .. d4*4+3
    const int32_t w_grp   = tid >> 5;   // wave 0..7
    const int32_t half    = d4 >> 4;    // 0..1
    const int32_t idx16   = d4 & 15;    // 0..15

    if (q_cnt <= 0) return;

    const int32_t idx_stride = (exact_idx_stride > 0 && exact_idx_stride < NK) ? exact_idx_stride : NK;
    const float*  q_head  = q_blk_mean + static_cast<size_t>(h) * NQ * kAttnD;
    const float*  k_head  = k_blk_mean + static_cast<size_t>(h) * NK * kAttnD;
    const float4* v_head4 = reinterpret_cast<const float4*>(v_blk_sum + static_cast<size_t>(h) * NK * kAttnD);

#if defined(__gfx1100__)
    r9700::arch::f16x16 q_reg[8];
    if (idx16 < q_cnt) {
        const float* qp = q_head + static_cast<size_t>(qb_base + idx16) * kAttnD;
        #pragma unroll
        for (int32_t ds = 0; ds < 8; ++ds) {
            const float4 q0 = *reinterpret_cast<const float4*>(qp + ds * 16 + 0);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + ds * 16 + 4);
            const float4 q2 = *reinterpret_cast<const float4*>(qp + ds * 16 + 8);
            const float4 q3 = *reinterpret_cast<const float4*>(qp + ds * 16 + 12);
            const uint32_t pk[8] = {
                pack_2xf32_to_f16_u32(q0.x, q0.y),
                pack_2xf32_to_f16_u32(q0.z, q0.w),
                pack_2xf32_to_f16_u32(q1.x, q1.y),
                pack_2xf32_to_f16_u32(q1.z, q1.w),
                pack_2xf32_to_f16_u32(q2.x, q2.y),
                pack_2xf32_to_f16_u32(q2.z, q2.w),
                pack_2xf32_to_f16_u32(q3.x, q3.y),
                pack_2xf32_to_f16_u32(q3.z, q3.w)
            };
            __builtin_memcpy(&q_reg[ds], pk, sizeof(q_reg[ds]));
        }
    } else {
        const uint32_t z[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        #pragma unroll
        for (int32_t ds = 0; ds < 8; ++ds) {
            __builtin_memcpy(&q_reg[ds], z, sizeof(q_reg[ds]));
        }
    }
#else
    // Preload Q_blk_mean[qb_base + idx16, 0..127] ONCE into FP16 WMMA B-fragments (32 VGPRs, 0 LDS)
    f16x8 q_reg[8];
    if (idx16 < q_cnt) {
        const float* qp = q_head + static_cast<size_t>(qb_base + idx16) * kAttnD + half * 8;
        #pragma unroll
        for (int32_t ds = 0; ds < 8; ++ds) {
            const float4 q0 = *reinterpret_cast<const float4*>(qp + ds * 16);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + ds * 16 + 4);
            const uint4  pk = make_uint4(
                pack_2xf32_to_f16_u32(q0.x, q0.y),
                pack_2xf32_to_f16_u32(q0.z, q0.w),
                pack_2xf32_to_f16_u32(q1.x, q1.y),
                pack_2xf32_to_f16_u32(q1.z, q1.w));
            q_reg[ds] = __builtin_bit_cast(f16x8, pk);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int32_t ds = 0; ds < 8; ++ds) {
            q_reg[ds] = __builtin_bit_cast(f16x8, z);
        }
    }
#endif

    // Lane (half, idx16) tracks online softmax (m_lane, l_lane) for qi = idx16 across wave's K slices
    float m_lane = -1e30f;
    float l_lane = 0.0f;
    float4 o_w[kTailMaskQTile];
    #pragma unroll
    for (int32_t qi = 0; qi < kTailMaskQTile; ++qi) {
        o_w[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Each wave maintains advancing pointers for 2 query blocks: q_slot0 = w_grp, q_slot1 = w_grp + 8
    const int32_t q_slot[2] = {w_grp, w_grp + 8};
    const uint16_t* my_ex[2];
    bool            wave_has_q[2];
    bool            wave_dense[2];
    int32_t         my_nex[2];
    int32_t         ex_pos[2] = {0, 0};
    #pragma unroll
    for (int32_t s = 0; s < 2; ++s) {
        const int32_t qs = q_slot[s];
        wave_has_q[s]    = (qs < q_cnt);
        const size_t hq  = static_cast<size_t>(h) * NQ + (wave_has_q[s] ? (qb_base + qs) : qb_base);
        my_ex[s]         = spark_exact_idx + hq * idx_stride;
        const int32_t rn = wave_has_q[s] ? spark_exact_cnt[hq] : 0;
        wave_dense[s]    = wave_has_q[s] && (rn < 0);
        my_nex[s]        = (wave_has_q[s] && !wave_dense[s]) ? min(rn, idx_stride) : 0;
    }

    for (int32_t kb_tile = 0; kb_tile < NK; kb_tile += kTailKTile) {
        const int32_t tile_len = min(kTailKTile, NK - kb_tile);
        const int32_t tile_end = kb_tile + tile_len;

        // Build complement bitmap for 16 query blocks (2 per wave)
        #pragma unroll
        for (int32_t s = 0; s < 2; ++s) {
            const int32_t  qs        = q_slot[s];
            const uint32_t init_bits = (wave_has_q[s] && !wave_dense[s]) ? 0u : 0xFFFFFFFFu;
            sm.work.ex_bits[qs][d4]      = init_bits;
            sm.work.ex_bits[qs][d4 + 32] = init_bits;
            wave_ds_fence();
            if (wave_has_q[s] && !wave_dense[s]) {
                while (ex_pos[s] < my_nex[s]) {
                    const int32_t pos = ex_pos[s] + d4;
                    bool in_tile = false;
                    int32_t val  = NK;
                    if (pos < my_nex[s]) {
                        val     = static_cast<int32_t>(my_ex[s][pos]);
                        in_tile = (val < tile_end);
                    }
                    if (in_tile && val >= kb_tile) {
                        const int32_t rel = val - kb_tile;
                        atomicOr(&sm.work.ex_bits[qs][rel >> 5], 1u << (rel & 31));
                    }
                    const uint32_t m = __builtin_amdgcn_ballot_w32(in_tile);
                    ex_pos[s] += __popc(m);
                    if (m != 0xFFFFFFFFu) break;
                }
            }
        }
        lds_barrier_gfx12();

        // Wave w_grp sweeps 16-K-block WMMA tiles strided by 128 across [kb_tile, tile_end)
        for (int32_t li_sub = w_grp * 16; li_sub < tile_len; li_sub += 128) {
            const int32_t kb_w   = kb_tile + li_sub;
            const int32_t k_cnt  = min(16, tile_len - li_sub);
            const uint32_t vmask = (k_cnt == 16) ? 0xFFFFu : ((1u << k_cnt) - 1u);
            const uint32_t ex16  = (sm.work.ex_bits[idx16][li_sub >> 5] >> (li_sub & 16)) & 0xFFFFu;
            const uint32_t tail16 = (idx16 < q_cnt) ? ((~ex16) & vmask) : 0u;
            if (!wave32_any(tail16 != 0u)) continue;

#if defined(__gfx1100__)
            // Native RDNA3 Wave32 FP16 WMMA: Q_blk_mean[16, 128] @ K_blk_mean[16, 128]^T
            f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const bool k_valid = (idx16 < k_cnt);
            const float* kp    = k_head + static_cast<size_t>(kb_w + (k_valid ? idx16 : 0)) * kAttnD;
            #pragma unroll
            for (int32_t ds = 0; ds < 8; ++ds) {
                r9700::arch::f16x16 a_k;
                if (k_valid) {
                    const float4 k0 = *reinterpret_cast<const float4*>(kp + ds * 16 + 0);
                    const float4 k1 = *reinterpret_cast<const float4*>(kp + ds * 16 + 4);
                    const float4 k2 = *reinterpret_cast<const float4*>(kp + ds * 16 + 8);
                    const float4 k3 = *reinterpret_cast<const float4*>(kp + ds * 16 + 12);
                    const uint32_t pk[8] = {
                        pack_2xf32_to_f16_u32(k0.x, k0.y),
                        pack_2xf32_to_f16_u32(k0.z, k0.w),
                        pack_2xf32_to_f16_u32(k1.x, k1.y),
                        pack_2xf32_to_f16_u32(k1.z, k1.w),
                        pack_2xf32_to_f16_u32(k2.x, k2.y),
                        pack_2xf32_to_f16_u32(k2.z, k2.w),
                        pack_2xf32_to_f16_u32(k3.x, k3.y),
                        pack_2xf32_to_f16_u32(k3.z, k3.w)
                    };
                    __builtin_memcpy(&a_k, pk, sizeof(a_k));
                } else {
                    const uint32_t z[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    __builtin_memcpy(&a_k, z, sizeof(a_k));
                }
                acc = r9700::arch::wmma_f32_16x16x16_f16(a_k, q_reg[ds], acc);
            }

            float sc[8];
            float m_loc = -1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t lk = 2 * r + half;
                if ((tail16 & (1u << lk)) != 0u) {
                    const float s = fminf(fmaxf(acc[r] * scale_log2e, -65504.0f), 65504.0f);
                    sc[r] = s;
                    m_loc = fmaxf(m_loc, s);
                } else {
                    sc[r] = -1e30f;
                }
            }
            const float m_blk = fmaxf(m_loc, swap_half_wave32(m_loc));
            uint32_t nz_k_local = 0u;
            if (tail16 != 0u) {
                float alpha = 1.0f;
                if (m_blk > m_lane) {
                    alpha   = (l_lane > 0.0f) ? __builtin_amdgcn_exp2f(m_lane - m_blk) : 0.0f;
                    l_lane *= alpha;
                    m_lane  = m_blk;
                }
                float l_add = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    const int32_t lk = 2 * r + half;
                    float w = 0.0f;
                    if ((tail16 & (1u << lk)) != 0u) {
                        w = __builtin_amdgcn_exp2f(sc[r] - m_lane);
                        const float len = static_cast<float>(min(64, S_kv - (kb_w + lk) * 64));
                        l_add += len * w;
                        nz_k_local |= (1u << lk);
                    }
                    sm.work.w[w_grp][lk][idx16] = w;
                }
                l_lane += l_add + swap_half_wave32(l_add);
                if (half == 0) {
                    sm.work.alpha[w_grp][idx16] = alpha;
                }
            } else {
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    sm.work.w[w_grp][2 * r + half][idx16] = 0.0f;
                }
                if (half == 0) {
                    sm.work.alpha[w_grp][idx16] = 1.0f;
                }
            }
#else
            // Native Wave32 FP16 WMMA: Q_blk_mean[16, 128] @ K_blk_mean[16, 128]^T
            f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const bool k_valid = (idx16 < k_cnt);
            const float* kp    = k_head + static_cast<size_t>(kb_w + (k_valid ? idx16 : 0)) * kAttnD + half * 8;
            #pragma unroll
            for (int32_t ds = 0; ds < 8; ++ds) {
                f16x8 a_k;
                if (k_valid) {
                    const float4 k0 = *reinterpret_cast<const float4*>(kp + ds * 16);
                    const float4 k1 = *reinterpret_cast<const float4*>(kp + ds * 16 + 4);
                    const uint4  pk = make_uint4(
                        pack_2xf32_to_f16_u32(k0.x, k0.y),
                        pack_2xf32_to_f16_u32(k0.z, k0.w),
                        pack_2xf32_to_f16_u32(k1.x, k1.y),
                        pack_2xf32_to_f16_u32(k1.z, k1.w));
                    a_k = __builtin_bit_cast(f16x8, pk);
                } else {
                    a_k = __builtin_bit_cast(f16x8, make_uint4(0u, 0u, 0u, 0u));
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, q_reg[ds], acc);
            }

            // Exact FP32 online-softmax across the 16 K blocks for query block qi = idx16
            const uint32_t tail8 = (tail16 >> (half * 8)) & 0xFFu;
            float sc[8];
            float m_loc = -1e30f;
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                if ((tail8 & (1u << r)) != 0u) {
                    const float s = fminf(fmaxf(acc[r] * scale_log2e, -65504.0f), 65504.0f);
                    sc[r] = s;
                    m_loc = fmaxf(m_loc, s);
                } else {
                    sc[r] = -1e30f;
                }
            }
            const float m_blk = fmaxf(m_loc, swap_half_wave32(m_loc));
            uint32_t nz_k_local = 0u;
            if (tail16 != 0u) {
                float alpha = 1.0f;
                if (m_blk > m_lane) {
                    alpha   = (l_lane > 0.0f) ? __builtin_amdgcn_exp2f(m_lane - m_blk) : 0.0f;
                    l_lane *= alpha;
                    m_lane  = m_blk;
                }
                float l_add = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    const int32_t lk = half * 8 + r;
                    float w = 0.0f;
                    if ((tail8 & (1u << r)) != 0u) {
                        w = __builtin_amdgcn_exp2f(sc[r] - m_lane);
                        const float len = static_cast<float>(min(64, S_kv - (kb_w + lk) * 64));
                        l_add += len * w;
                        nz_k_local |= (1u << lk);
                    }
                    sm.work.w[w_grp][lk][idx16] = w;
                }
                l_lane += l_add + swap_half_wave32(l_add);
                if (half == 0) {
                    sm.work.alpha[w_grp][idx16] = alpha;
                }
            } else {
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    sm.work.w[w_grp][half * 8 + r][idx16] = 0.0f;
                }
                if (half == 0) {
                    sm.work.alpha[w_grp][idx16] = 1.0f;
                }
            }
#endif
            wave_ds_fence();

            // Rescale o_w[0..15] once per 16-K-block tile (uniform across wave's 32 D-lanes)
            #pragma unroll
            for (int32_t qi = 0; qi < kTailMaskQTile; ++qi) {
                const float a = sm.work.alpha[w_grp][qi];
                if (a != 1.0f) {
                    o_w[qi].x *= a;
                    o_w[qi].y *= a;
                    o_w[qi].z *= a;
                    o_w[qi].w *= a;
                }
            }

            // Accumulate V_blk_sum[kb_w + lk, d4*4..+3] into FP32 o_w[0..15]
            // Compute wave-OR of nz_k_local so fully-exact K blocks skip V global loads
            uint32_t nz_k = nz_k_local;
            nz_k |= __builtin_amdgcn_mov_dpp(nz_k, 0xB1, 0xf, 0xf, true);
            nz_k |= __builtin_amdgcn_mov_dpp(nz_k, 0x4E, 0xf, 0xf, true);
            nz_k |= __builtin_amdgcn_permlane16(nz_k, nz_k, 0x32107654u, 0xba98fedcu, false, false);
            nz_k |= __builtin_amdgcn_permlane16(nz_k, nz_k, 0xfedcba98u, 0x76543210u, false, false);
            nz_k |= __builtin_amdgcn_permlanex16(nz_k, nz_k, 0x76543210u, 0xfedcba98u, false, false);
            const uint32_t nz_k_u = __builtin_amdgcn_readfirstlane(nz_k);
            for (int32_t lk = 0; lk < k_cnt; ++lk) {
                if ((nz_k_u & (1u << lk)) == 0u) continue;
                const float4 vv = v_head4[static_cast<size_t>(kb_w + lk) * 32 + d4];
                #pragma unroll
                for (int32_t qi = 0; qi < kTailMaskQTile; ++qi) {
                    const float w = sm.work.w[w_grp][lk][qi];
                    o_w[qi].x = fmaf(w, vv.x, o_w[qi].x);
                    o_w[qi].y = fmaf(w, vv.y, o_w[qi].y);
                    o_w[qi].z = fmaf(w, vv.z, o_w[qi].z);
                    o_w[qi].w = fmaf(w, vv.w, o_w[qi].w);
                }
            }
        }
        lds_barrier_gfx12();
    }

    // Publish wave-local (m_lane, l_lane) across all 8 waves
    if (half == 0) {
        sm_m[idx16][w_grp] = m_lane;
        sm_l[idx16][w_grp] = l_lane;
    }
    lds_barrier_gfx12();

    // Cross-wave online-softmax reduction in 8 batches of 2 qbs using 8 KiB union LDS
    #pragma unroll
    for (int32_t batch = 0; batch < 8; ++batch) {
        const int32_t q0 = batch * 2;
        if (q0 >= q_cnt) break;
        sm.red.o4[0][w_grp][d4] = o_w[q0 + 0];
        sm.red.o4[1][w_grp][d4] = o_w[q0 + 1];
        lds_barrier_gfx12();

        if (w_grp < 2 && (q0 + w_grp) < q_cnt) {
            const int32_t qi = q0 + w_grp;
            float m_final = -1e30f;
            #pragma unroll
            for (int32_t g = 0; g < 8; ++g) {
                if (sm_l[qi][g] > 0.0f) {
                    m_final = fmaxf(m_final, sm_m[qi][g]);
                }
            }
            float l_final = 0.0f;
            float4 o_final = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int32_t g = 0; g < 8; ++g) {
                const float lg = sm_l[qi][g];
                if (lg > 0.0f) {
                    const float a  = __builtin_amdgcn_exp2f(sm_m[qi][g] - m_final);
                    const float4 v = sm.red.o4[w_grp][g][d4];
                    l_final   += lg * a;
                    o_final.x  = fmaf(a, v.x, o_final.x);
                    o_final.y  = fmaf(a, v.y, o_final.y);
                    o_final.z  = fmaf(a, v.z, o_final.z);
                    o_final.w  = fmaf(a, v.w, o_final.w);
                }
            }
            const size_t out_hq = static_cast<size_t>(h) * NQ + (qb_base + qi);
            reinterpret_cast<float4*>(spark_tail_o + out_hq * kAttnD)[d4] = o_final;
            if (d4 == 0) {
                spark_tail_ml[out_hq * 2 + 0] = (l_final > 0.0f) ? m_final : -1e30f;
                spark_tail_ml[out_hq * 2 + 1] = l_final;
            }
        }
        if (q0 + 2 < q_cnt) {
            lds_barrier_gfx12();
        }
    }
}

// Stage 3 (R2-2 / v0.5.0 K2): Main gfx1201 Wave32 WMMA Spark/Sol Attention Kernel
// - True 8 waves/SIMD32 occupancy (amdgpu_waves_per_eu(8, 8), VGPR <= 192, exact 16,384 B LDS -> 8 CTAs/WGP)
// - K2-1: Static LPT dispatch reordering (dense/boundary qbs execute at lowest blockIdx.x)
// - K2-2: 2nd-order last-iter peeling (branchless hot loop with zero is_dense/boundary checks)
// - K2-3: Split-Barrier overlapping Pair 1 Softmax+PV & Pair 0 QK^T with LDS barrier propagation
// - K2-4: FA4 block-mean pre-anchored m_i from spark_tail_ml (eliminates online-softmax rescales)
// - Smooth-V exact row-sum epilogue compensation (+v_mean) & linear preswizzled KV LDS loads
__device__ __forceinline__ int32_t remap_lpt_qb(
    int32_t bid, int32_t qb_start, int32_t NQ,
    int32_t boundary_qb, int32_t dense_qb_start, int32_t dense_qb_end) {
    const int32_t nq_act = NQ - qb_start;
    int32_t ds = 0;
    int32_t de = 0;
    if (dense_qb_start >= 0 && dense_qb_end > dense_qb_start) {
        ds = max(0, dense_qb_start - qb_start);
        de = min(nq_act, dense_qb_end - qb_start);
        if (de <= ds) { ds = 0; de = 0; }
    }
    const int32_t d_len = de - ds;
    int32_t b_rel = (boundary_qb >= qb_start && boundary_qb < NQ) ? (boundary_qb - qb_start) : -1;
    if (b_rel >= ds && b_rel < de) b_rel = -1;
    const int32_t has_b   = (b_rel >= 0) ? 1 : 0;
    const int32_t n_dense = d_len + has_b;
    if (n_dense == 0) return qb_start + bid;
    if (bid < d_len) return qb_start + ds + bid;
    if (has_b && bid == d_len) return qb_start + b_rel;
    const int32_t s = bid - n_dense;
    if (!has_b) {
        return qb_start + ((s < ds) ? s : (s + d_len));
    }
    if (b_rel < ds) {
        if (s < b_rel) return qb_start + s;
        if (s < ds - 1) return qb_start + s + 1;
        return qb_start + s + 1 + d_len;
    }
    if (s < ds) return qb_start + s;
    if (s < b_rel - d_len) return qb_start + s + d_len;
    return qb_start + s + d_len + 1;
}

template <bool Aligned64, bool ForceDense = false>
__global__
#if defined(__gfx1100__)
__launch_bounds__(128, 2)
#else
__attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 8)))
#endif
void attn_spark_wmma_kernel(
    const int8_t*   __restrict__ q_i8,
    const float*    __restrict__ q_scale,
    const int8_t*   __restrict__ k_i8,
    const float*    __restrict__ k_scale,
    const uint8_t*  __restrict__ v_t_fp8,
    const float*    __restrict__ v_scale,
    const float*    __restrict__ v_mean,
    const uint16_t* __restrict__ spark_exact_idx,
    const int32_t*  __restrict__ spark_exact_cnt,
    const float*    __restrict__ spark_tail_ml,
    const float*    __restrict__ spark_tail_o,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S_q, int32_t S_kv, int32_t out_total_heads, int32_t NQ, int32_t NK,
    int32_t exact_idx_stride,
    float attn_scale,
    bool include_tail,
    int32_t q_row_start,
    int32_t out_head_offset,
    int32_t boundary_qb,
    int32_t dense_qb_start,
    int32_t dense_qb_end) {
    union alignas(16) SharedSpark16K {
        struct {
            uint4 smem_k[64][8];   // 8,192 B
#if defined(__gfx1100__)
            uint4 smem_vt_f16[128][4]; // 8,192 B (16 KiB total -> 4 CTAs/WGP on 64 KiB RDNA3 WGP LDS!)
#else
            uint4 smem_vt[128][4]; // 8,192 B
#endif
        } main;
        struct {
            uint4  buf[2][16][16]; // 8,192 B (2 waves * 16 rows * 16 uint4 BF16x8)
            float4 tail_o4[32];    //   512 B (128 floats, cooperatively loaded once)
            float4 v_scale4[32];   //   512 B (128 floats, cooperatively loaded once)
            float4 v_mean4[32];    //   512 B (128 floats, Smooth-V exact compensation)
        } epi;                     // 9,728 B <= 16,384 B (0 B extra LDS)
    };
    __shared__ SharedSpark16K sm;
    auto& smem_k  = sm.main.smem_k;
#if defined(__gfx1100__)
    auto& smem_vt_f16 = sm.main.smem_vt_f16;
#else
    auto& smem_vt = sm.main.smem_vt;
#endif

    const int32_t qb_start = q_row_start >> 6;
    const int32_t qb       = ForceDense
                                 ? (qb_start + static_cast<int32_t>(blockIdx.x))
                                 : remap_lpt_qb(static_cast<int32_t>(blockIdx.x), qb_start, NQ,
                                                boundary_qb, dense_qb_start, dense_qb_end);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const size_t q_s_pad = static_cast<size_t>(NQ) * 64;
    const size_t k_s_pad = static_cast<size_t>(NK) * 64;
    const size_t hq_idx  = static_cast<size_t>(h) * NQ + qb;
    const int32_t q_global  = qb * 64 + wave_id * 16 + idx16;
    const int32_t q_clamped = (q_global < S_q) ? q_global : (S_q - 1);

#if defined(__gfx1100__)
    // RDNA3 (gfx1100): 16 KiB LDS (4 CTAs/WGP on 64 KiB WGP LDS) — INT8 QK^T + half-block cooperative FP16 V^T
    r9700::arch::i32x4 q_reg[8];
    const int8_t* q_row_ptr = q_i8 + (static_cast<size_t>(h) * q_s_pad + q_clamped) * kAttnD;
    #pragma unroll
    for (int32_t ds = 0; ds < 8; ++ds) {
        q_reg[ds] = *reinterpret_cast<const r9700::arch::i32x4*>(q_row_ptr + ds * 16);
    }
    const float q_row_scale_log2e =
        q_scale[static_cast<size_t>(h) * q_s_pad + q_clamped] * attn_scale * kLog2E;

    f32x8 o_acc[8];
    #pragma unroll
    for (int32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i   = -1e30f;
    float l_i   = 0.0f;
    float neg_m = -fmaxf(m_i, -1e20f);

    const int8_t*  k_head_base  = k_i8    + static_cast<size_t>(h) * k_s_pad * kAttnD;
    const float*   ks_head_base = k_scale + static_cast<size_t>(h) * NK;
    const uint8_t* vt_head_base = v_t_fp8 + static_cast<size_t>(h) * NK * (kAttnD * kAttnBc);

    const uint16_t* exact_list = ForceDense ? nullptr : (spark_exact_idx + hq_idx * exact_idx_stride);
    const int32_t   raw_exact  = ForceDense ? -1 : __builtin_amdgcn_readfirstlane(spark_exact_cnt[hq_idx]);
    const bool      is_dense   = ForceDense || (raw_exact < 0);
    const int32_t   n_exact    = is_dense ? NK : raw_exact;
    const int32_t   full_nk    = S_kv >> 6;
    const int32_t   n_full     = (!Aligned64 && n_exact > 0 &&
                                  (is_dense || static_cast<int32_t>(exact_list[n_exact - 1]) == full_nk))
                                     ? (n_exact - 1)
                                     : n_exact;

    uint8_t* smem_k_u8      = reinterpret_cast<uint8_t*>(&smem_k[0][0]);
    uint8_t* smem_vt_f16_u8 = reinterpret_cast<uint8_t*>(&smem_vt_f16[0][0]);
    const uint32_t sw_k       = static_cast<uint32_t>(idx16 & 7);
    const uint32_t k_row_off  = static_cast<uint32_t>(idx16 * 128);
    const uint32_t sw_vt      = static_cast<uint32_t>((idx16 >> 1) & 3);
    const uint32_t vt_row_off = static_cast<uint32_t>(idx16 * 64);

    // Half-block cooperative V^T loader: 128 threads load 2 uint4s (d_row_a = tid>>1, d_row_b = d_row_a+64)
    // for sub_ks = tid&1 of pair (pair=0 -> ks={0,1}, pair=1 -> ks={2,3}) and unpack to 16-bit FP16 in 8 KiB LDS.
    const int32_t vt_dr0  = tid >> 1;      // 0..63
    const int32_t vt_sub  = tid & 1;       // 0..1
    const int32_t vt_sw0  = (vt_dr0 >> 1) & 3;
    const int32_t vt_idx0 = vt_dr0 * 4 + ((0 + vt_sub) ^ vt_sw0);
    const int32_t vt_idx1 = vt_dr0 * 4 + ((2 + vt_sub) ^ vt_sw0);
    const int32_t vt_st_lo = (vt_sub * 2 + 0) ^ vt_sw0;
    const int32_t vt_st_hi = (vt_sub * 2 + 1) ^ vt_sw0;

    const uint32_t lin_st_off0 = static_cast<uint32_t>(tid) << 4;
    auto store_k_lds4 = [&](uint4 v0, uint4 v1, uint4 v2, uint4 v3) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 0u)    = v0;
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 2048u) = v1;
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 4096u) = v2;
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 6144u) = v3;
    };
    auto unpack_store_vt_half = [&](uint4 va, uint4 vb) __attribute__((always_inline)) {
        const r9700::arch::f16x16 fa = r9700::arch::unpack_i8x16_to_f16x16(va.x, va.y, va.z, va.w);
        const r9700::arch::f16x16 fb = r9700::arch::unpack_i8x16_to_f16x16(vb.x, vb.y, vb.z, vb.w);
        uint4 a_lo, a_hi, b_lo, b_hi;
        __builtin_memcpy(&a_lo, reinterpret_cast<const uint8_t*>(&fa) + 0, 16);
        __builtin_memcpy(&a_hi, reinterpret_cast<const uint8_t*>(&fa) + 16, 16);
        __builtin_memcpy(&b_lo, reinterpret_cast<const uint8_t*>(&fb) + 0, 16);
        __builtin_memcpy(&b_hi, reinterpret_cast<const uint8_t*>(&fb) + 16, 16);
        smem_vt_f16[vt_dr0     ][vt_st_lo] = a_lo;
        smem_vt_f16[vt_dr0     ][vt_st_hi] = a_hi;
        smem_vt_f16[vt_dr0 + 64][vt_st_lo] = b_lo;
        smem_vt_f16[vt_dr0 + 64][vt_st_hi] = b_hi;
    };

    float s_scale = 0.0f;

    auto run_qk_pair = [&](int32_t ks_base, i32x8& acc0, i32x8& acc1) __attribute__((always_inline)) {
        const uint32_t k_base = k_row_off + static_cast<uint32_t>(ks_base * 2048);
        r9700::arch::i32x4 a_k0 = load_k_lds_off_gfx11(smem_k_u8, k_base + ((0u ^ sw_k) << 4));
        r9700::arch::i32x4 a_k1 = load_k_lds_off_gfx11(smem_k_u8, k_base + ((0u ^ sw_k) << 4) + 2048u);
        #pragma unroll
        for (int32_t ds = 0; ds < 7; ++ds) {
            const uint32_t nxt_off = k_base + ((static_cast<uint32_t>(ds + 1) ^ sw_k) << 4);
            const r9700::arch::i32x4 nxt_k0 = load_k_lds_off_gfx11(smem_k_u8, nxt_off);
            const r9700::arch::i32x4 nxt_k1 = load_k_lds_off_gfx11(smem_k_u8, nxt_off + 2048u);
            acc0 = r9700::arch::wmma_i32_16x16x16_iu8(a_k0, q_reg[ds], acc0);
            acc1 = r9700::arch::wmma_i32_16x16x16_iu8(a_k1, q_reg[ds], acc1);
            a_k0 = nxt_k0;
            a_k1 = nxt_k1;
        }
        acc0 = r9700::arch::wmma_i32_16x16x16_iu8(a_k0, q_reg[7], acc0);
        acc1 = r9700::arch::wmma_i32_16x16x16_iu8(a_k1, q_reg[7], acc1);
    };

    auto run_pv_sub_with_next_exp = [&](int32_t sub_ks, const r9700::arch::f16x16& p_f16,
                                        const i32x8* next_acc, float* nq,
                                        float& p_sum_local) __attribute__((always_inline)) {
        const uint32_t off_lo = vt_row_off + ((static_cast<uint32_t>(sub_ks * 2 + 0) ^ sw_vt) << 4);
        const uint32_t off_hi = vt_row_off + ((static_cast<uint32_t>(sub_ks * 2 + 1) ^ sw_vt) << 4);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            const uint32_t d_off = static_cast<uint32_t>(dt * 1024);
            const r9700::arch::f16x16 a_vt = load_vt_f16_lds_off_gfx11(smem_vt_f16_u8, off_lo + d_off, off_hi + d_off);
            o_acc[dt] = r9700::arch::wmma_f32_16x16x16_f16(a_vt, p_f16, o_acc[dt]);
        }
        if (next_acc != nullptr) {
            nq[0] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[0]), s_scale, neg_m));
            nq[1] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[1]), s_scale, neg_m));
            nq[2] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[2]), s_scale, neg_m));
            nq[3] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[3]), s_scale, neg_m));
        }
        #pragma unroll
        for (int32_t dt = 4; dt < 8; ++dt) {
            const uint32_t d_off = static_cast<uint32_t>(dt * 1024);
            const r9700::arch::f16x16 a_vt = load_vt_f16_lds_off_gfx11(smem_vt_f16_u8, off_lo + d_off, off_hi + d_off);
            o_acc[dt] = r9700::arch::wmma_f32_16x16x16_f16(a_vt, p_f16, o_acc[dt]);
        }
        if (next_acc != nullptr) {
            nq[4] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[4]), s_scale, neg_m));
            nq[5] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[5]), s_scale, neg_m));
            nq[6] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[6]), s_scale, neg_m));
            nq[7] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>((*next_acc)[7]), s_scale, neg_m));
            p_sum_local += ((nq[0] + nq[1]) + (nq[2] + nq[3])) + ((nq[4] + nq[5]) + (nq[6] + nq[7]));
        }
    };

    auto run_pair_full = [&](int32_t ks_base) __attribute__((always_inline)) {
        i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        run_qk_pair(ks_base, acc0, acc1);

        int32_t m_i32 = acc0[0];
        #pragma unroll
        for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc0[r]);
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc1[r]);
        const int32_t m_i32_wave = max(m_i32, swap_half_wave32_i32(m_i32));
        const float   m_pair     = static_cast<float>(m_i32_wave) * s_scale;
        if (!wave32_any(m_pair > m_i + kPvTauLog2)) {
            return;
        }
        if (m_pair > m_i) {
            const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                o_acc[dt] *= alpha;
            }
            m_i   = m_pair;
            neg_m = -fmaxf(m_i, -1e20f);
        }
        float p[8];
        p[0] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[0]), s_scale, neg_m));
        p[1] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[1]), s_scale, neg_m));
        p[2] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[2]), s_scale, neg_m));
        p[3] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[3]), s_scale, neg_m));
        p[4] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[4]), s_scale, neg_m));
        p[5] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[5]), s_scale, neg_m));
        p[6] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[6]), s_scale, neg_m));
        p[7] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[7]), s_scale, neg_m));
        float p_sum_local = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));

        r9700::arch::f16x16 p_f16 = pack_prob8_to_f16x16_gfx11(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], half);
        run_pv_sub_with_next_exp(0, p_f16, &acc1, p, p_sum_local);

        p_f16 = pack_prob8_to_f16x16_gfx11(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], half);
        run_pv_sub_with_next_exp(1, p_f16, nullptr, p, p_sum_local);

        l_i += p_sum_local + swap_half_wave32(p_sum_local);
    };

    if (n_full > 0) {
        int32_t kb_cur = is_dense ? 0 : __builtin_amdgcn_readfirstlane(static_cast<int32_t>(exact_list[0]));
        const uint4* cur_vt4 = reinterpret_cast<const uint4*>(
            vt_head_base + static_cast<size_t>(kb_cur) * (kAttnD * kAttnBc));
        {
            const uint4* k_src4 = reinterpret_cast<const uint4*>(
                k_head_base + static_cast<size_t>(kb_cur) * (64 * kAttnD));
            store_k_lds4(k_src4[tid], k_src4[tid + 128], k_src4[tid + 256], k_src4[tid + 384]);
            unpack_store_vt_half(cur_vt4[vt_idx0], cur_vt4[vt_idx0 + 256]);
        }
        s_scale = q_row_scale_log2e * ks_head_base[kb_cur];
        lds_barrier_gfx12();

        for (int32_t ei = 0; ei < n_full; ++ei) {
            const bool has_next_full = (ei + 1 < n_full);
            const bool has_tail      = (!Aligned64 && (ei + 1 == n_full) && (n_full < n_exact));
            const bool has_next      = has_next_full || has_tail;

            // Prefetch pair 1 of current V^T while pair 0 runs
            const uint4 pf_v1a = cur_vt4[vt_idx1];
            const uint4 pf_v1b = cur_vt4[vt_idx1 + 256];

            int32_t kb_nxt = kb_cur;
            if (has_next_full) {
                if constexpr (ForceDense) {
                    kb_nxt = ei + 1;
                } else {
                    kb_nxt = is_dense ? (ei + 1)
                                      : __builtin_amdgcn_readfirstlane(static_cast<int32_t>(exact_list[ei + 1]));
                }
            } else if (has_tail) {
                kb_nxt = full_nk;
            }

            run_pair_full(0);

            lds_barrier_gfx12();
            unpack_store_vt_half(pf_v1a, pf_v1b);
            lds_barrier_gfx12();

            // Prefetch next block's K + pair 0 of next V^T while pair 1 runs
            uint4 pf_k0, pf_k1, pf_k2, pf_k3, pf_v0a, pf_v0b;
            float next_ks = 0.0f;
            const uint4* nxt_vt4 = reinterpret_cast<const uint4*>(
                vt_head_base + static_cast<size_t>(kb_nxt) * (kAttnD * kAttnBc));
            if (has_next) {
                const uint4* nxt_k4 = reinterpret_cast<const uint4*>(
                    k_head_base + static_cast<size_t>(kb_nxt) * (64 * kAttnD));
                pf_k0 = nxt_k4[tid];
                pf_k1 = nxt_k4[tid + 128];
                pf_k2 = nxt_k4[tid + 256];
                pf_k3 = nxt_k4[tid + 384];
                pf_v0a = nxt_vt4[vt_idx0];
                pf_v0b = nxt_vt4[vt_idx0 + 256];
                next_ks = ks_head_base[kb_nxt];
            }

            run_pair_full(2);

            if (has_next) {
                lds_barrier_gfx12();
                store_k_lds4(pf_k0, pf_k1, pf_k2, pf_k3);
                unpack_store_vt_half(pf_v0a, pf_v0b);
                s_scale = q_row_scale_log2e * next_ks;
                kb_cur  = kb_nxt;
                cur_vt4 = nxt_vt4;
                lds_barrier_gfx12();
            }
        }
    }

    if constexpr (!Aligned64) {
        if (n_full < n_exact) {
            const int32_t kb_t0 = full_nk * 64;
            const uint4* tail_vt4 = reinterpret_cast<const uint4*>(
                vt_head_base + static_cast<size_t>(full_nk) * (kAttnD * kAttnBc));
            if (n_full == 0) {
                const uint4* k_src4 = reinterpret_cast<const uint4*>(
                    k_head_base + static_cast<size_t>(full_nk) * (64 * kAttnD));
                store_k_lds4(k_src4[tid], k_src4[tid + 128], k_src4[tid + 256], k_src4[tid + 384]);
                unpack_store_vt_half(tail_vt4[vt_idx0], tail_vt4[vt_idx0 + 256]);
                s_scale = q_row_scale_log2e * ks_head_base[full_nk];
                lds_barrier_gfx12();
            }
            for (int32_t pair = 0; pair < 2; ++pair) {
                const int32_t ks_base = pair * 2;
                if (pair == 1) {
                    lds_barrier_gfx12();
                    unpack_store_vt_half(tail_vt4[vt_idx1], tail_vt4[vt_idx1 + 256]);
                    lds_barrier_gfx12();
                }
                if (kb_t0 + ks_base * 16 >= S_kv) break;
                float s_f32[2][8];
                float m_local = -1e30f;
                #pragma unroll
                for (int32_t sub = 0; sub < 2; ++sub) {
                    const int32_t ks = ks_base + sub;
                    i32x8 s_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int32_t ds = 0; ds < 8; ++ds) {
                        const r9700::arch::i32x4 a_k = load_k_lds_gfx11(smem_k, ks, idx16, ds);
                        s_i32 = r9700::arch::wmma_i32_16x16x16_iu8(a_k, q_reg[ds], s_i32);
                    }
                    const int32_t k_sub_base = kb_t0 + ks * 16;
                    #pragma unroll
                    for (int32_t r = 0; r < 8; ++r) {
                        const int32_t k_global = k_sub_base + 2 * r + half;
                        const float sv = (k_global < S_kv)
                                             ? (static_cast<float>(s_i32[r]) * s_scale)
                                             : -1e30f;
                        s_f32[sub][r] = sv;
                        m_local = fmaxf(m_local, sv);
                    }
                }
                const float m_pair = fmaxf(m_local, swap_half_wave32(m_local));
                if (!wave32_any(m_pair > m_i + kPvTauLog2)) {
                    continue;
                }
                if (m_pair > m_i) {
                    const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
                    l_i *= alpha;
                    #pragma unroll
                    for (int32_t dt = 0; dt < 8; ++dt) {
                        o_acc[dt] *= alpha;
                    }
                    m_i = m_pair;
                }
                const float m_ref = fmaxf(m_i, -1e20f);
                float p_sum_local = 0.0f;
                #pragma unroll
                for (int32_t sub = 0; sub < 2; ++sub) {
                    const int32_t ks = ks_base + sub;
                    const int32_t k_sub_base = kb_t0 + ks * 16;
                    const float p0 = (k_sub_base +  0 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][0] - m_ref) : 0.0f;
                    const float p1 = (k_sub_base +  2 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][1] - m_ref) : 0.0f;
                    const float p2 = (k_sub_base +  4 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][2] - m_ref) : 0.0f;
                    const float p3 = (k_sub_base +  6 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][3] - m_ref) : 0.0f;
                    const float p4 = (k_sub_base +  8 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][4] - m_ref) : 0.0f;
                    const float p5 = (k_sub_base + 10 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][5] - m_ref) : 0.0f;
                    const float p6 = (k_sub_base + 12 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][6] - m_ref) : 0.0f;
                    const float p7 = (k_sub_base + 14 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][7] - m_ref) : 0.0f;
                    p_sum_local += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                    const r9700::arch::f16x16 p_f16 = pack_prob8_to_f16x16_gfx11(p0, p1, p2, p3, p4, p5, p6, p7, half);
                    const uint32_t off_lo = vt_row_off + ((static_cast<uint32_t>(sub * 2 + 0) ^ sw_vt) << 4);
                    const uint32_t off_hi = vt_row_off + ((static_cast<uint32_t>(sub * 2 + 1) ^ sw_vt) << 4);
                    #pragma unroll
                    for (int32_t dt = 0; dt < 8; ++dt) {
                        const uint32_t d_off = static_cast<uint32_t>(dt * 1024);
                        const r9700::arch::f16x16 a_vt = load_vt_f16_lds_off_gfx11(smem_vt_f16_u8, off_lo + d_off, off_hi + d_off);
                        o_acc[dt] = r9700::arch::wmma_f32_16x16x16_f16(a_vt, p_f16, o_acc[dt]);
                    }
                }
                l_i += p_sum_local + swap_half_wave32(p_sum_local);
            }
        }
    }

    lds_barrier_gfx12();
    if (tid < 32) {
        sm.epi.v_scale4[tid] = reinterpret_cast<const float4*>(
            v_scale + static_cast<size_t>(h) * kAttnD)[tid];
    } else if (tid < 64) {
        if (!ForceDense && include_tail) {
            const int32_t d4 = tid - 32;
            sm.epi.tail_o4[d4] = reinterpret_cast<const float4*>(
                spark_tail_o + hq_idx * kAttnD)[d4];
        }
    } else if (tid < 96) {
        const int32_t d4 = tid - 64;
        sm.epi.v_mean4[d4] = (v_mean != nullptr)
            ? reinterpret_cast<const float4*>(v_mean + static_cast<size_t>(h) * kAttnD)[d4]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    lds_barrier_gfx12();

    float m_tail = -1e30f;
    float l_tail = 0.0f;
    if (!ForceDense && include_tail) {
        m_tail = spark_tail_ml[hq_idx * 2 + 0];
        l_tail = spark_tail_ml[hq_idx * 2 + 1];
    }

    const float* epi_vs = reinterpret_cast<const float*>(sm.epi.v_scale4);
    const float* epi_ot = reinterpret_cast<const float*>(sm.epi.tail_o4);
    const float* epi_vm = reinterpret_cast<const float*>(sm.epi.v_mean4);
    uint4 pk_out[8];
    if (l_tail > 0.0f) {
        const float l_exact     = l_i;
        const float m_final     = fmaxf(m_i, m_tail);
        const float alpha_exact = __builtin_amdgcn_exp2f(m_i - m_final);
        const float alpha_tail  = __builtin_amdgcn_exp2f(m_tail - m_final);
        const float l_final     = l_exact * alpha_exact + l_tail * alpha_tail;
        const float inv_l       = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
        const float exact_mul   = alpha_exact * inv_l;
        const float tail_mul    = alpha_tail * inv_l;

        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            float vals[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t d = dt * 16 + 2 * r + half;
                vals[r] = fmaf(o_acc[dt][r], epi_vs[d] * exact_mul, fmaf(epi_ot[d], tail_mul, epi_vm[d]));
            }
            const uint32_t u0 = pack_2xf32_to_bf16_u32(vals[0], vals[1]);
            const uint32_t u1 = pack_2xf32_to_bf16_u32(vals[2], vals[3]);
            const uint32_t u2 = pack_2xf32_to_bf16_u32(vals[4], vals[5]);
            const uint32_t u3 = pack_2xf32_to_bf16_u32(vals[6], vals[7]);
            pk_out[dt] = deinterleave_8xu16_to_u4_gfx11(u0, u1, u2, u3, half);
        }
    } else {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            float vals[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t d = dt * 16 + 2 * r + half;
                vals[r] = fmaf(o_acc[dt][r] * inv_denom, epi_vs[d], epi_vm[d]);
            }
            const uint32_t u0 = pack_2xf32_to_bf16_u32(vals[0], vals[1]);
            const uint32_t u1 = pack_2xf32_to_bf16_u32(vals[2], vals[3]);
            const uint32_t u2 = pack_2xf32_to_bf16_u32(vals[4], vals[5]);
            const uint32_t u3 = pack_2xf32_to_bf16_u32(vals[6], vals[7]);
            pk_out[dt] = deinterleave_8xu16_to_u4_gfx11(u0, u1, u2, u3, half);
        }
    }

    const int32_t row_sw  = idx16 & 7;
    const int32_t st_half = lane >> 4;
    const int32_t st_col8 = lane & 15;
    const int32_t wave_q0 = qb * 64 + wave_id * 16;

    auto flush_wave = [&](int32_t slot) __attribute__((always_inline)) {
        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            sm.epi.buf[slot][idx16][(dt * 2 + half) ^ row_sw] = pk_out[dt];
        }
        wave_lds_fence_gfx12();
        #pragma unroll
        for (int32_t ri = 0; ri < 8; ++ri) {
            const int32_t r     = ri * 2 + st_half;
            const int32_t q_out = wave_q0 + r;
            if (q_out >= q_row_start && q_out < S_q) {
                const uint4 v = sm.epi.buf[slot][r][st_col8 ^ (r & 7)];
                *reinterpret_cast<uint4*>(
                    out_bf16 + (static_cast<size_t>(q_out) * out_total_heads + (out_head_offset + h)) * kAttnD + st_col8 * 8) = v;
            }
        }
    };

    if (wave_id < 2) {
        flush_wave(wave_id);
    }
    lds_barrier_gfx12();
    if (wave_id >= 2) {
        flush_wave(wave_id - 2);
    }
#else
    i32x2 q_reg[8];
    const int8_t* q_row_ptr = q_i8 + (static_cast<size_t>(h) * q_s_pad + q_clamped) * kAttnD;
    #pragma unroll
    for (int32_t ds = 0; ds < 8; ++ds) {
        q_reg[ds] = *reinterpret_cast<const i32x2*>(q_row_ptr + ds * 16 + half * 8);
    }
    const float q_row_scale_log2e =
        q_scale[static_cast<size_t>(h) * q_s_pad + q_clamped] * attn_scale * kLog2E;

    f32x8 o_acc[8];
    #pragma unroll
    for (int32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    float neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f);

    const int8_t*  k_head_base  = k_i8    + static_cast<size_t>(h) * k_s_pad * kAttnD;
    const float*   ks_head_base = k_scale + static_cast<size_t>(h) * NK;
    const uint8_t* vt_head_base = v_t_fp8 + static_cast<size_t>(h) * NK * (kAttnD * kAttnBc);

    const uint16_t* exact_list = ForceDense ? nullptr : (spark_exact_idx + hq_idx * exact_idx_stride);
    const int32_t   raw_exact  = ForceDense ? -1 : __builtin_amdgcn_readfirstlane(spark_exact_cnt[hq_idx]);
    const bool      is_dense   = ForceDense || (raw_exact < 0);
    const int32_t   n_exact    = is_dense ? NK : raw_exact;
    const int32_t   full_nk    = S_kv >> 6;
    const int32_t   n_full     = (!Aligned64 && n_exact > 0 &&
                                  (is_dense || static_cast<int32_t>(exact_list[n_exact - 1]) == full_nk))
                                     ? (n_exact - 1)
                                     : n_exact;

    uint8_t* smem_k_u8  = reinterpret_cast<uint8_t*>(&smem_k[0][0]);
    uint8_t* smem_vt_u8 = reinterpret_cast<uint8_t*>(&smem_vt[0][0]);
    const uint32_t sw_k       = static_cast<uint32_t>(idx16 & 7);
    const uint32_t ph_k       = static_cast<uint32_t>(half ^ ((idx16 >> 3) & 1));
    const uint32_t k_row_off  = static_cast<uint32_t>(idx16 * 128) + ph_k * 8u;
    const uint32_t sw_vt      = static_cast<uint32_t>((idx16 >> 1) & 3);
    const uint32_t vt_row_off = static_cast<uint32_t>(idx16 * 64) + ph_k * 8u;

    // Pure linear uint4 -> LDS writes (global k_i8 & v_t_fp8 are ALREADY preswizzled by preprocess)
    const uint32_t lin_st_off0 = static_cast<uint32_t>(tid) << 4;
    auto store_k_lds4 = [&](uint4 v0, uint4 v1, uint4 v2, uint4 v3) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 0u)    = v0;
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 2048u) = v1;
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 4096u) = v2;
        *reinterpret_cast<uint4*>(smem_k_u8 + lin_st_off0 + 6144u) = v3;
    };
    auto store_vt_lds4 = [&](uint4 v0, uint4 v1, uint4 v2, uint4 v3) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(smem_vt_u8 + lin_st_off0 + 0u)    = v0;
        *reinterpret_cast<uint4*>(smem_vt_u8 + lin_st_off0 + 2048u) = v1;
        *reinterpret_cast<uint4*>(smem_vt_u8 + lin_st_off0 + 4096u) = v2;
        *reinterpret_cast<uint4*>(smem_vt_u8 + lin_st_off0 + 6144u) = v3;
    };

    float s_scale = 0.0f;

    // Pure branchless full-block pair helper with optional Split-Barrier hooks:
    // - wait_vt_before_pv: closes Barrier 3 before Pair 0 PV reads smem_vt (unconditional across PV skip!)
    // - sig_k_after_qk: opens Barrier 1 right after Pair 1 QK^T ds_load of smem_k (overlaps ~200cy Softmax+PV!)
    auto run_pair_full = [&](int32_t ks_base, bool wait_vt_before_pv, bool sig_k_after_qk) __attribute__((always_inline)) {
        i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t k_base = k_row_off + static_cast<uint32_t>(ks_base * 2048);
        #pragma unroll
        for (int32_t ds = 0; ds < 8; ++ds) {
            const uint32_t off = k_base + ((static_cast<uint32_t>(ds) ^ sw_k) << 4);
            i32x2 a_k0 = lds_load_b64_off(smem_k_u8, off);
            i32x2 a_k1 = lds_load_b64_off(smem_k_u8, off + 2048u);
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a_k0, true, q_reg[ds], acc0, false);
            acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a_k1, true, q_reg[ds], acc1, false);
            if (ds == 3) __builtin_amdgcn_sched_barrier(0);
        }
        if (sig_k_after_qk) {
            lds_barrier_signal_gfx12();
        }

        int32_t m_i32 = acc0[0];
        #pragma unroll
        for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc0[r]);
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc1[r]);
        const int32_t m_i32_wave = max(m_i32, swap_half_wave32_i32(m_i32));
        const float   m_pair     = static_cast<float>(m_i32_wave) * s_scale;

        if (wait_vt_before_pv) {
            lds_barrier_wait_gfx12();
        }
        if (!wave32_any(m_pair > m_i + kPvTauLog2)) {
            return;
        }
        if (m_pair > m_i) {
            const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                o_acc[dt] *= alpha;
            }
            m_i = m_pair;
            neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f);
        }

        __builtin_amdgcn_sched_barrier(0);
        float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[0]), s_scale, neg_m_shifted));
        float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[1]), s_scale, neg_m_shifted));
        float p2 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[2]), s_scale, neg_m_shifted));
        float p3 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[3]), s_scale, neg_m_shifted));
        float p_sum_local = (p0 + p1) + (p2 + p3);
        i32x2 p_fp8_0;
        p_fp8_0[0] = pack_4xf32_prob_to_fp8_e4m3(p0, p1, p2, p3);

        float p4 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[4]), s_scale, neg_m_shifted));
        float p5 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[5]), s_scale, neg_m_shifted));
        float p6 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[6]), s_scale, neg_m_shifted));
        float p7 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[7]), s_scale, neg_m_shifted));
        p_sum_local += (p4 + p5) + (p6 + p7);
        p_fp8_0[1] = pack_4xf32_prob_to_fp8_e4m3(p4, p5, p6, p7);
        __builtin_amdgcn_sched_barrier(0);

        const uint32_t vt_off0 = vt_row_off + ((static_cast<uint32_t>(ks_base + 0) ^ sw_vt) << 4);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off0 + static_cast<uint32_t>(dt * 1024));
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                a_vt, p_fp8_0, o_acc[dt]);
        }

        float q0 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[0]), s_scale, neg_m_shifted));
        float q1 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[1]), s_scale, neg_m_shifted));
        float q2 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[2]), s_scale, neg_m_shifted));
        float q3 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[3]), s_scale, neg_m_shifted));
        p_sum_local += (q0 + q1) + (q2 + q3);
        i32x2 p_fp8_1;
        p_fp8_1[0] = pack_4xf32_prob_to_fp8_e4m3(q0, q1, q2, q3);

        #pragma unroll
        for (int32_t dt = 4; dt < 8; ++dt) {
            i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off0 + static_cast<uint32_t>(dt * 1024));
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                a_vt, p_fp8_0, o_acc[dt]);
        }

        float q4 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[4]), s_scale, neg_m_shifted));
        float q5 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[5]), s_scale, neg_m_shifted));
        float q6 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[6]), s_scale, neg_m_shifted));
        float q7 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[7]), s_scale, neg_m_shifted));
        p_sum_local += (q4 + q5) + (q6 + q7);
        p_fp8_1[1] = pack_4xf32_prob_to_fp8_e4m3(q4, q5, q6, q7);
        l_i += p_sum_local + swap_half_wave32(p_sum_local);

        const uint32_t vt_off1 = vt_row_off + ((static_cast<uint32_t>(ks_base + 1) ^ sw_vt) << 4);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off1 + static_cast<uint32_t>(dt * 1024));
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                a_vt, p_fp8_1, o_acc[dt]);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int32_t dt = 4; dt < 8; ++dt) {
            i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off1 + static_cast<uint32_t>(dt * 1024));
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                a_vt, p_fp8_1, o_acc[dt]);
        }
    };

    if (n_full > 0) {
        // K2-2 Second-Order Last-Iteration Peeling + K2-3 Split-Barrier Pipeline:
        // - n_pipe  = n_exact - 1 (iterations that prefetch next K & V^T)
        // - n_pipe2 = max(0, n_pipe - 1) (hot loop where ei+2 < n_exact is UNCONDITIONALLY true!)
        // - Penultimate iter (ei == n_pipe - 1): prefetches final block with ZERO exact_list[ei+2] load
        // - Final block: runs with ZERO in-flight VMEM prefetches
        const int32_t n_pipe  = (n_full < n_exact) ? n_full : (n_full - 1);
        const int32_t n_pipe2 = (n_pipe > 0) ? (n_pipe - 1) : 0;
        const int32_t kb0     = is_dense ? 0 : __builtin_amdgcn_readfirstlane(static_cast<int32_t>(exact_list[0]));
        int32_t kb_nxt        = (n_pipe > 0)
                                    ? (is_dense ? 1 : __builtin_amdgcn_readfirstlane(static_cast<int32_t>(exact_list[1])))
                                    : kb0;
        {
            const uint4* k_src4  = reinterpret_cast<const uint4*>(
                k_head_base + static_cast<size_t>(kb0) * (64 * kAttnD));
            const uint4* vt_src4 = reinterpret_cast<const uint4*>(
                vt_head_base + static_cast<size_t>(kb0) * (kAttnD * kAttnBc));
            store_k_lds4(k_src4[tid], k_src4[tid + 128], k_src4[tid + 256], k_src4[tid + 384]);
            lds_barrier_gfx12();
            store_vt_lds4(vt_src4[tid], vt_src4[tid + 128], vt_src4[tid + 256], vt_src4[tid + 384]);
        }
        s_scale = q_row_scale_log2e * ks_head_base[kb0];
        lds_barrier_signal_gfx12();

        auto step_pipe = [&](int32_t ei, bool fetch_nxt2) __attribute__((always_inline)) {
            // kb_nxt is ALREADY in uniform SGPR -> zero s_wait_loadcnt before pf_k!
            const uint4* next_k4 = reinterpret_cast<const uint4*>(
                k_head_base + static_cast<size_t>(kb_nxt) * (64 * kAttnD));
            const uint4 pf_k0 = next_k4[tid];
            const uint4 pf_k1 = next_k4[tid + 128];
            const uint4 pf_k2 = next_k4[tid + 256];
            const uint4 pf_k3 = next_k4[tid + 384];
            __builtin_amdgcn_sched_barrier(0);

            // Pair 0 (ks = 0, 1): QK^T overlaps with next_k global load AND Barrier 3; wait closes Barrier 3 before PV
            run_pair_full(0, /*wait_vt_before_pv=*/true, /*sig_k_after_qk=*/false);

            // Unconditional V^T + k_scale + (for ei < n_pipe2) branchless exact_list[ei+2] overlapped with Pair 1
            __builtin_amdgcn_sched_barrier(0);
            const uint4* next_vt4 = reinterpret_cast<const uint4*>(
                vt_head_base + static_cast<size_t>(kb_nxt) * (kAttnD * kAttnBc));
            const uint4 pf_vt0  = next_vt4[tid];
            const uint4 pf_vt1  = next_vt4[tid + 128];
            const uint4 pf_vt2  = next_vt4[tid + 256];
            const uint4 pf_vt3  = next_vt4[tid + 384];
            const float next_ks = ks_head_base[kb_nxt];
            uint32_t kb_nxt2    = 0u;
            if (fetch_nxt2) {
                if constexpr (ForceDense) {
                    kb_nxt2 = static_cast<uint32_t>(ei + 2);
                } else {
                    kb_nxt2 = is_dense ? static_cast<uint32_t>(ei + 2)
                                       : static_cast<uint32_t>(exact_list[ei + 2]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);

            // Pair 1 (ks = 2, 3): signals Barrier 1 right after smem_k ds_load; ~200cy Softmax+PV hides barrier
            run_pair_full(2, /*wait_vt_before_pv=*/false, /*sig_k_after_qk=*/true);

            __builtin_amdgcn_sched_barrier(0);
            lds_barrier_wait_gfx12();
            store_k_lds4(pf_k0, pf_k1, pf_k2, pf_k3);
            lds_barrier_gfx12();
            store_vt_lds4(pf_vt0, pf_vt1, pf_vt2, pf_vt3);
            s_scale = q_row_scale_log2e * next_ks;
            if (fetch_nxt2) {
                kb_nxt = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(kb_nxt2));
            }
            lds_barrier_signal_gfx12();
        };

        for (int32_t ei = 0; ei < n_pipe2; ++ei) {
            step_pipe(ei, true);
        }

        // Peeled penultimate iteration (ei == n_pipe - 1): prefetches final block, zero exact_list[ei+2] load
        if (n_pipe > 0) {
            step_pipe(n_pipe2, false);
        }

        // Peeled final full block (0 in-flight prefetches, 0 wasted VMEM loads)
        if (n_pipe < n_full) {
            run_pair_full(0, /*wait_vt_before_pv=*/true, /*sig_k_after_qk=*/false);
            run_pair_full(2, /*wait_vt_before_pv=*/false, /*sig_k_after_qk=*/false);
        }
    }

    // Peeled single masked tail block when !Aligned64 and exact_list[n_exact - 1] == full_nk
    if constexpr (!Aligned64) {
        if (n_full < n_exact) {
            const int32_t kb_t0 = full_nk * 64;
            // If n_full > 0, the peeled penultimate iter ALREADY loaded full_nk into smem_k/smem_vt/s_scale
            // with Barrier 3 in flight; close Barrier 3 now.
            if (n_full == 0) {
                const uint4* k_src4  = reinterpret_cast<const uint4*>(
                    k_head_base + static_cast<size_t>(full_nk) * (64 * kAttnD));
                const uint4* vt_src4 = reinterpret_cast<const uint4*>(
                    vt_head_base + static_cast<size_t>(full_nk) * (kAttnD * kAttnBc));
                store_k_lds4(k_src4[tid], k_src4[tid + 128], k_src4[tid + 256], k_src4[tid + 384]);
                store_vt_lds4(vt_src4[tid], vt_src4[tid + 128], vt_src4[tid + 256], vt_src4[tid + 384]);
                s_scale = q_row_scale_log2e * ks_head_base[full_nk];
                lds_barrier_gfx12();
            } else {
                lds_barrier_wait_gfx12();
            }
            for (int32_t pair = 0; pair < 2; ++pair) {
                const int32_t ks_base = pair * 2;
                if (kb_t0 + ks_base * 16 >= S_kv) break;
                float s_f32[2][8];
                float m_local = -1e30f;
                #pragma unroll
                for (int32_t sub = 0; sub < 2; ++sub) {
                    const int32_t ks = ks_base + sub;
                    i32x8 s_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int32_t ds = 0; ds < 8; ++ds) {
                        i32x2 a_k = load_k_lds(smem_k, ks, idx16, ds, half);
                        s_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a_k, true, q_reg[ds], s_i32, false);
                    }
                    const int32_t k_base_global = kb_t0 + ks * 16 + half * 8;
                    #pragma unroll
                    for (int32_t r = 0; r < 8; ++r) {
                        float sv = (k_base_global + r < S_kv)
                                       ? (static_cast<float>(s_i32[r]) * s_scale)
                                       : -1e30f;
                        s_f32[sub][r] = sv;
                        m_local = fmaxf(m_local, sv);
                    }
                }
                const float m_pair = fmaxf(m_local, swap_half_wave32(m_local));
                if (!wave32_any(m_pair > m_i + kPvTauLog2)) {
                    continue;
                }
                if (m_pair > m_i) {
                    const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
                    l_i *= alpha;
                    #pragma unroll
                    for (int32_t dt = 0; dt < 8; ++dt) {
                        o_acc[dt] *= alpha;
                    }
                    m_i = m_pair;
                }
                const float m_shifted = fmaxf(m_i, -1e20f) - 8.0f;
                i32x2 p_fp8[2];
                float p_sum_local = 0.0f;
                #pragma unroll
                for (int32_t sub = 0; sub < 2; ++sub) {
                    const int32_t k_base_global = kb_t0 + (ks_base + sub) * 16 + half * 8;
                    float p0 = (k_base_global + 0 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][0] - m_shifted) : 0.0f;
                    float p1 = (k_base_global + 1 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][1] - m_shifted) : 0.0f;
                    float p2 = (k_base_global + 2 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][2] - m_shifted) : 0.0f;
                    float p3 = (k_base_global + 3 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][3] - m_shifted) : 0.0f;
                    p_sum_local += (p0 + p1) + (p2 + p3);
                    p_fp8[sub][0] = pack_4xf32_prob_to_fp8_e4m3(p0, p1, p2, p3);

                    float p4 = (k_base_global + 4 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][4] - m_shifted) : 0.0f;
                    float p5 = (k_base_global + 5 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][5] - m_shifted) : 0.0f;
                    float p6 = (k_base_global + 6 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][6] - m_shifted) : 0.0f;
                    float p7 = (k_base_global + 7 < S_kv) ? __builtin_amdgcn_exp2f(s_f32[sub][7] - m_shifted) : 0.0f;
                    p_sum_local += (p4 + p5) + (p6 + p7);
                    p_fp8[sub][1] = pack_4xf32_prob_to_fp8_e4m3(p4, p5, p6, p7);
                }
                l_i += p_sum_local + swap_half_wave32(p_sum_local);
                #pragma unroll
                for (int32_t sub = 0; sub < 2; ++sub) {
                    const int32_t ks = ks_base + sub;
                    #pragma unroll
                    for (int32_t dt = 0; dt < 8; ++dt) {
                        i32x2 a_vt = load_vt_lds(smem_vt, dt, idx16, ks, half);
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                            a_vt, p_fp8[sub], o_acc[dt]);
                    }
                }
            }
        }
    }

    // LDS-Coalesced BF16x8 Epilogue (0 B extra LDS, 0 v_mov_b16_e32, cooperative v_scale/tail_o/v_mean load)
    // Step 1: Finish all main-loop LDS reads, then cooperatively load v_scale[h], spark_tail_o[hq_idx], v_mean[h] once.
    lds_barrier_gfx12();
    if (tid < 32) {
        sm.epi.v_scale4[tid] = reinterpret_cast<const float4*>(
            v_scale + static_cast<size_t>(h) * kAttnD)[tid];
    } else if (tid < 64) {
        if (!ForceDense && include_tail) {
            const int32_t d4 = tid - 32;
            sm.epi.tail_o4[d4] = reinterpret_cast<const float4*>(
                spark_tail_o + hq_idx * kAttnD)[d4];
        }
    } else if (tid < 96) {
        const int32_t d4 = tid - 64;
        sm.epi.v_mean4[d4] = (v_mean != nullptr)
            ? reinterpret_cast<const float4*>(v_mean + static_cast<size_t>(h) * kAttnD)[d4]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    lds_barrier_gfx12();

    // Step 2: Merge pooled tail (m_tail, l_tail, o_tail), add Smooth-V v_mean, and pack 8 x uint4 (BF16x8)
    float m_tail = -1e30f;
    float l_tail = 0.0f;
    if (!ForceDense && include_tail) {
        m_tail = spark_tail_ml[hq_idx * 2 + 0];
        l_tail = spark_tail_ml[hq_idx * 2 + 1];
    }

    uint4 pk_out[8];
    if (l_tail > 0.0f) {
        const float l_exact     = l_i * (1.0f / 256.0f);
        const float m_final     = fmaxf(m_i, m_tail);
        const float alpha_exact = __builtin_amdgcn_exp2f(m_i - m_final);
        const float alpha_tail  = __builtin_amdgcn_exp2f(m_tail - m_final);
        const float l_final     = l_exact * alpha_exact + l_tail * alpha_tail;
        const float inv_l       = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
        const float exact_mul   = (alpha_exact * (1.0f / 256.0f)) * inv_l;
        const float tail_mul    = alpha_tail * inv_l;

        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            const int32_t f4_idx = dt * 4 + half * 2;
            const float4 vs0 = sm.epi.v_scale4[f4_idx + 0];
            const float4 vs1 = sm.epi.v_scale4[f4_idx + 1];
            const float4 ot0 = sm.epi.tail_o4[f4_idx + 0];
            const float4 ot1 = sm.epi.tail_o4[f4_idx + 1];
            const float4 vm0 = sm.epi.v_mean4[f4_idx + 0];
            const float4 vm1 = sm.epi.v_mean4[f4_idx + 1];
            pk_out[dt] = pack_8xf32_to_bf16_u4(
                fmaf(o_acc[dt][0], vs0.x * exact_mul, fmaf(ot0.x, tail_mul, vm0.x)),
                fmaf(o_acc[dt][1], vs0.y * exact_mul, fmaf(ot0.y, tail_mul, vm0.y)),
                fmaf(o_acc[dt][2], vs0.z * exact_mul, fmaf(ot0.z, tail_mul, vm0.z)),
                fmaf(o_acc[dt][3], vs0.w * exact_mul, fmaf(ot0.w, tail_mul, vm0.w)),
                fmaf(o_acc[dt][4], vs1.x * exact_mul, fmaf(ot1.x, tail_mul, vm1.x)),
                fmaf(o_acc[dt][5], vs1.y * exact_mul, fmaf(ot1.y, tail_mul, vm1.y)),
                fmaf(o_acc[dt][6], vs1.z * exact_mul, fmaf(ot1.z, tail_mul, vm1.z)),
                fmaf(o_acc[dt][7], vs1.w * exact_mul, fmaf(ot1.w, tail_mul, vm1.w)));
        }
    } else {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            const int32_t f4_idx = dt * 4 + half * 2;
            const float4 vs0 = sm.epi.v_scale4[f4_idx + 0];
            const float4 vs1 = sm.epi.v_scale4[f4_idx + 1];
            const float4 vm0 = sm.epi.v_mean4[f4_idx + 0];
            const float4 vm1 = sm.epi.v_mean4[f4_idx + 1];
            pk_out[dt] = pack_8xf32_to_bf16_u4(
                fmaf(o_acc[dt][0], vs0.x * inv_denom, vm0.x),
                fmaf(o_acc[dt][1], vs0.y * inv_denom, vm0.y),
                fmaf(o_acc[dt][2], vs0.z * inv_denom, vm0.z),
                fmaf(o_acc[dt][3], vs0.w * inv_denom, vm0.w),
                fmaf(o_acc[dt][4], vs1.x * inv_denom, vm1.x),
                fmaf(o_acc[dt][5], vs1.y * inv_denom, vm1.y),
                fmaf(o_acc[dt][6], vs1.z * inv_denom, vm1.z),
                fmaf(o_acc[dt][7], vs1.w * inv_denom, vm1.w));
        }
    }

    // Step 3: 2-pass coalesced flush through 8 KiB sm.epi.buf[0..1] (keeps total LDS == 16,384 B)
    const int32_t row_sw  = idx16 & 7;
    const int32_t st_half = lane >> 4; // 0..1
    const int32_t st_col8 = lane & 15; // 0..15 (16 x uint4 = 256 B contiguous per row)
    const int32_t wave_q0 = qb * 64 + wave_id * 16;

    auto flush_wave = [&](int32_t slot) __attribute__((always_inline)) {
        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            sm.epi.buf[slot][idx16][(dt * 2 + half) ^ row_sw] = pk_out[dt];
        }
        wave_lds_fence_gfx12();
        #pragma unroll
        for (int32_t ri = 0; ri < 8; ++ri) {
            const int32_t r     = ri * 2 + st_half;
            const int32_t q_out = wave_q0 + r;
            if (q_out >= q_row_start && q_out < S_q) {
                const uint4 v = sm.epi.buf[slot][r][st_col8 ^ (r & 7)];
                *reinterpret_cast<uint4*>(
                    out_bf16 + (static_cast<size_t>(q_out) * out_total_heads + (out_head_offset + h)) * kAttnD + st_col8 * 8) = v;
            }
        }
    };

    if (wave_id < 2) {
        flush_wave(wave_id);
    }
    lds_barrier_gfx12();
    if (wave_id >= 2) {
        flush_wave(wave_id - 2);
    }
#endif
}

void launch_attn_spark_proxy(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    const int32_t qb_start = ((q_row_start > 0) ? q_row_start : 0) / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0 || nk <= 0) return;
    const int32_t scores_stride = (ws.spark_scores_stride >= nk) ? ws.spark_scores_stride : nk;
    const int32_t nk_pad8 = (nk + 7) & ~7;
    const bool aligned8 = (scores_stride >= nk_pad8) && ((scores_stride & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(ws.spark_scores) & 15ULL) == 0ULL);
    dim3 score_grid(
        static_cast<uint32_t>((nq_act + 63) / 64),
        static_cast<uint32_t>((nk + 63) / 64),
        static_cast<uint32_t>(H));
    if (aligned8) {
        spark_proxy_scores_u16_wmma_kernel<true><<<score_grid, 256, 0, stream>>>(
            ws.q_blk_mean, ws.k_blk_mean, ws.spark_scores,
            nq, nk, scores_stride, scale * kLog2E, qb_start);
    } else {
        spark_proxy_scores_u16_wmma_kernel<false><<<score_grid, 256, 0, stream>>>(
            ws.q_blk_mean, ws.k_blk_mean, ws.spark_scores,
            nq, nk, scores_stride, scale * kLog2E, qb_start);
    }
}

void launch_attn_spark_select(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start,
    int32_t qb_diag_offset,
    const float* d_topk_ratio,
    int32_t boundary_qb,
    int32_t dense_qb_start,
    int32_t dense_qb_end) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    if (nk <= 0 || nk > kMaxSparkBlocks) return;
    const int32_t qb_start = ((q_row_start > 0) ? q_row_start : 0) / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0) return;
    const int32_t scores_stride = (ws.spark_scores_stride >= nk) ? ws.spark_scores_stride : nk;
    const int32_t idx_stride = (ws.exact_idx_stride > 0 && ws.exact_idx_stride < nk) ? ws.exact_idx_stride : nk;
    const float safe_ratio = !(topk_ratio >= 0.0f) ? 0.0f : (topk_ratio > 1.0f ? 1.0f : topk_ratio);
    dim3 sel_grid(
        static_cast<uint32_t>((nq_act + kSparkSelectQTile - 1) / kSparkSelectQTile),
        static_cast<uint32_t>(H),
        1);
    if (nk <= 512) {
        spark_select_and_tail_kernel<2><<<sel_grid, 256, 0, stream>>>(
            ws.spark_scores, ws.v_blk_sum,
            ws.spark_exact_idx, ws.spark_exact_cnt,
            ws.spark_tail_ml, ws.spark_tail_o,
            S_kv, nq, nk, scores_stride, idx_stride, safe_ratio, d_topk_ratio,
            sink_kv0, sink_kv1, include_tail, qb_start, qb_diag_offset, boundary_qb,
            dense_qb_start, dense_qb_end);
    } else if (nk <= 1024) {
        spark_select_and_tail_kernel<4><<<sel_grid, 256, 0, stream>>>(
            ws.spark_scores, ws.v_blk_sum,
            ws.spark_exact_idx, ws.spark_exact_cnt,
            ws.spark_tail_ml, ws.spark_tail_o,
            S_kv, nq, nk, scores_stride, idx_stride, safe_ratio, d_topk_ratio,
            sink_kv0, sink_kv1, include_tail, qb_start, qb_diag_offset, boundary_qb,
            dense_qb_start, dense_qb_end);
    } else if (nk <= 2048) {
        spark_select_and_tail_kernel<8><<<sel_grid, 256, 0, stream>>>(
            ws.spark_scores, ws.v_blk_sum,
            ws.spark_exact_idx, ws.spark_exact_cnt,
            ws.spark_tail_ml, ws.spark_tail_o,
            S_kv, nq, nk, scores_stride, idx_stride, safe_ratio, d_topk_ratio,
            sink_kv0, sink_kv1, include_tail, qb_start, qb_diag_offset, boundary_qb,
            dense_qb_start, dense_qb_end);
    } else if (nk <= 4096) {
        spark_select_and_tail_kernel<16><<<sel_grid, 256, 0, stream>>>(
            ws.spark_scores, ws.v_blk_sum,
            ws.spark_exact_idx, ws.spark_exact_cnt,
            ws.spark_tail_ml, ws.spark_tail_o,
            S_kv, nq, nk, scores_stride, idx_stride, safe_ratio, d_topk_ratio,
            sink_kv0, sink_kv1, include_tail, qb_start, qb_diag_offset, boundary_qb,
            dense_qb_start, dense_qb_end);
    } else {
        spark_select_and_tail_kernel<0><<<sel_grid, 256, 0, stream>>>(
            ws.spark_scores, ws.v_blk_sum,
            ws.spark_exact_idx, ws.spark_exact_cnt,
            ws.spark_tail_ml, ws.spark_tail_o,
            S_kv, nq, nk, scores_stride, idx_stride, safe_ratio, d_topk_ratio,
            sink_kv0, sink_kv1, include_tail, qb_start, qb_diag_offset, boundary_qb,
            dense_qb_start, dense_qb_end);
    }
}

void launch_attn_spark_tail_from_mask(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start) {
    if (!include_tail || S_q <= 0 || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    if (nk <= 0 || nk > kMaxSparkBlocks) return;
    const int32_t qb_start = ((q_row_start > 0) ? q_row_start : 0) / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0) return;
    const int32_t idx_stride = (ws.exact_idx_stride > 0 && ws.exact_idx_stride < nk) ? ws.exact_idx_stride : nk;
    dim3 grid(
        static_cast<uint32_t>((nq_act + kTailMaskQTile - 1) / kTailMaskQTile),
        static_cast<uint32_t>(H),
        1);
    spark_tail_from_mask_kernel<<<grid, 256, 0, stream>>>(
        ws.q_blk_mean, ws.k_blk_mean, ws.v_blk_sum,
        ws.spark_exact_idx, ws.spark_exact_cnt,
        ws.spark_tail_ml, ws.spark_tail_o,
        S_kv, nq, nk, idx_stride, scale * kLog2E, qb_start);
}

void launch_attn_spark_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start,
    int32_t out_head_offset,
    int32_t out_total_heads,
    int32_t boundary_qb,
    int32_t dense_qb_start,
    int32_t dense_qb_end) {
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S_q || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    const int32_t qb_start = q_start / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0 || nk <= 0) return;
    const int32_t idx_stride = (ws.exact_idx_stride > 0 && ws.exact_idx_stride < nk) ? ws.exact_idx_stride : nk;
    const int32_t out_h_tot  = (out_total_heads > 0) ? out_total_heads : H;
    dim3 sel_grid(static_cast<uint32_t>(nq_act), static_cast<uint32_t>(H), 1);
    if ((S_kv & 63) == 0) {
        attn_spark_wmma_kernel<true, false><<<sel_grid, 128, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale, ws.v_mean,
            ws.spark_exact_idx, ws.spark_exact_cnt, ws.spark_tail_ml, ws.spark_tail_o,
            out_bf16, S_q, S_kv, out_h_tot, nq, nk, idx_stride, scale, include_tail, q_start, out_head_offset,
            boundary_qb, dense_qb_start, dense_qb_end);
    } else {
        attn_spark_wmma_kernel<false, false><<<sel_grid, 128, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale, ws.v_mean,
            ws.spark_exact_idx, ws.spark_exact_cnt, ws.spark_tail_ml, ws.spark_tail_o,
            out_bf16, S_q, S_kv, out_h_tot, nq, nk, idx_stride, scale, include_tail, q_start, out_head_offset,
            boundary_qb, dense_qb_start, dense_qb_end);
    }
}

void launch_attn_spark_wmma_main_dense(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start,
    int32_t out_head_offset,
    int32_t out_total_heads) {
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S_q || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    const int32_t qb_start = q_start / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0 || nk <= 0) return;
    const int32_t out_h_tot = (out_total_heads > 0) ? out_total_heads : H;
    dim3 sel_grid(static_cast<uint32_t>(nq_act), static_cast<uint32_t>(H), 1);
    if ((S_kv & 63) == 0) {
        attn_spark_wmma_kernel<true, true><<<sel_grid, 128, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale, ws.v_mean,
            nullptr, nullptr, nullptr, nullptr,
            out_bf16, S_q, S_kv, out_h_tot, nq, nk, nk, scale, false, q_start, out_head_offset,
            -1, -1, -1);
    } else {
        attn_spark_wmma_kernel<false, true><<<sel_grid, 128, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale, ws.v_mean,
            nullptr, nullptr, nullptr, nullptr,
            out_bf16, S_q, S_kv, out_h_tot, nq, nk, nk, scale, false, q_start, out_head_offset,
            -1, -1, -1);
    }
}

// ---------------------------------------------------------------------------
// Stage 0 (Wave 2-A Head-Outer): Self-Contained Single-Head Q Preprocess Kernels
//   Supports both quant-only (q_norm_w == nullptr) and fused Q-RMSNorm+RoPE+quant
//   with zero link dependency on rmsnorm_rope.hip, 0 spills, 0 ds_bpermute, 0 global_inv.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ho_fast_rcp_f32(float x) {
    float inv = __builtin_amdgcn_rcpf(x);
    inv = inv * fmaf(-x, inv, 2.0f);
    inv = inv * fmaf(-x, inv, 2.0f);
    return inv;
}

__device__ __forceinline__ float ho_bf16_round_f32(float x) {
    uint32_t u = __float_as_uint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ void ho_unpack_u4_bf16x8(uint4 raw, float (&v)[8]) {
    v[0] = __uint_as_float(raw.x << 16);
    v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    v[2] = __uint_as_float(raw.y << 16);
    v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    v[4] = __uint_as_float(raw.z << 16);
    v[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    v[6] = __uint_as_float(raw.w << 16);
    v[7] = __uint_as_float(raw.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint2 ho_pack_8xf32_to_i8_u2(const float (&v)[8], float inv_qs) {
    uint32_t lo =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[0] * inv_qs)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[1] * inv_qs))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[2] * inv_qs))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[3] * inv_qs))) << 24);
    uint32_t hi =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[4] * inv_qs)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[5] * inv_qs))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[6] * inv_qs))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v[7] * inv_qs))) << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ float ho_row16_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
    return v;
}

__device__ __forceinline__ float ho_row16_max(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true)));
    return v;
}

__device__ __forceinline__ float ho_perm_rope_partner(float val) {
    uint32_t u = __builtin_bit_cast(uint32_t, val);
    uint32_t r = __builtin_amdgcn_permlane16(u, u, 0x10ba9876u, 0xfedc5432u, false, true);
    return __builtin_bit_cast(float, r);
}

template <bool WriteQBlkMean, bool AlignedVec>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void ho_q_quant_single_head_d128_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t q_row_stride_elems,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_q_scale,
    float* __restrict__ out_q_blk_mean,
    int32_t S_q,
    int32_t h_src)
{
    constexpr int32_t D = kAttnD;
    constexpr float kInv127 = 1.0f / 127.0f;
    __shared__ float s_red[WriteQBlkMean ? 16 : 1][D];

    const int32_t qb    = static_cast<int32_t>(blockIdx.x);
    const int32_t dh    = static_cast<int32_t>(blockIdx.y);
    const int32_t nq    = static_cast<int32_t>(gridDim.x);
    const size_t  q_sp  = static_cast<size_t>(nq) * 64u;
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r = tid >> 4;
    const int32_t sub   = tid & 15;
    const int32_t col8  = sub * 8;
    const int32_t t0    = qb * 64;
    const int64_t hd_off = static_cast<int64_t>(h_src + dh) * D + col8;
    int8_t* __restrict__ q_i8_h       = out_q_i8 + static_cast<size_t>(dh) * q_sp * D;
    float*  __restrict__ q_scale_h    = out_q_scale + static_cast<size_t>(dh) * q_sp;
    float*  __restrict__ q_blk_mean_h = out_q_blk_mean ? (out_q_blk_mean + static_cast<size_t>(dh) * static_cast<size_t>(nq) * D) : nullptr;

    float q_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma nounroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t t = t0 + pass * 16 + sub_r;
        if (t < S_q) {
            const __hip_bfloat16* qp = q_bf16 + static_cast<int64_t>(t) * q_row_stride_elems + hd_off;
            float qv[8];
            if constexpr (AlignedVec) {
                ho_unpack_u4_bf16x8(*reinterpret_cast<const uint4*>(qp), qv);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]);
            }
            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (WriteQBlkMean) q_acc[i] += qv[i];
                lmax = fmaxf(lmax, fabsf(qv[i]));
            }
            const float rmax   = ho_row16_max(lmax);
            const float qs     = fmaxf(rmax * kInv127, 1e-12f);
            const float inv_qs = ho_fast_rcp_f32(qs);
            if (sub == 0) q_scale_h[t] = qs;
            reinterpret_cast<uint2*>(q_i8_h + static_cast<size_t>(t) * D)[sub] = ho_pack_8xf32_to_i8_u2(qv, inv_qs);
        } else {
            if (sub == 0) q_scale_h[t] = 1e-12f;
            reinterpret_cast<uint2*>(q_i8_h + static_cast<size_t>(t) * D)[sub] = make_uint2(0u, 0u);
        }
    }

    if constexpr (WriteQBlkMean) {
        *reinterpret_cast<float4*>(&s_red[sub_r][col8])     = make_float4(q_acc[0], q_acc[1], q_acc[2], q_acc[3]);
        *reinterpret_cast<float4*>(&s_red[sub_r][col8 + 4]) = make_float4(q_acc[4], q_acc[5], q_acc[6], q_acc[7]);
        lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total += s_red[r][tid];
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? ho_fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean_h[static_cast<size_t>(qb) * D + tid] = total * inv_len;
        }
    }
}

template <bool WriteQBlkMean, bool Aligned16>
__global__
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
void ho_q_rmsnorm_rope_quant_single_head_d128_r96_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_q_scale,
    float* __restrict__ out_q_blk_mean,
    int32_t S_q,
    int32_t h_src,
    float eps)
{
    constexpr int32_t D = kAttnD;
    constexpr int32_t HALF_ROT = 48;
    constexpr float kInv127 = 1.0f / 127.0f;
    __shared__ float s_red[WriteQBlkMean ? 16 : 1][D];

    const int32_t qb    = static_cast<int32_t>(blockIdx.x);
    const int32_t dh    = static_cast<int32_t>(blockIdx.y);
    const int32_t nq    = static_cast<int32_t>(gridDim.x);
    const size_t  q_sp  = static_cast<size_t>(nq) * 64u;
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r = tid >> 4;
    const int32_t sub   = tid & 15;
    const int32_t col8  = sub * 8;
    const int32_t t0    = qb * 64;
    const int64_t hd_off = static_cast<int64_t>(h_src + dh) * D + col8;
    int8_t* __restrict__ q_i8_h       = out_q_i8 + static_cast<size_t>(dh) * q_sp * D;
    float*  __restrict__ q_scale_h    = out_q_scale + static_cast<size_t>(dh) * q_sp;
    float*  __restrict__ q_blk_mean_h = out_q_blk_mean ? (out_q_blk_mean + static_cast<size_t>(dh) * static_cast<size_t>(nq) * D) : nullptr;

    const uint4 qw_pk = *reinterpret_cast<const uint4*>(q_norm_w + col8);
    float q_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma nounroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t t = t0 + pass * 16 + sub_r;
        if (t < S_q) {
            const uint4 q_raw = *reinterpret_cast<const uint4*>(
                q_bf16 + static_cast<int64_t>(t) * q_row_stride_elems + hd_off);
            float qv[8];
            ho_unpack_u4_bf16x8(q_raw, qv);

            float lsq = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3] +
                        qv[4]*qv[4] + qv[5]*qv[5] + qv[6]*qv[6] + qv[7]*qv[7];
            const float inv_rms = rsqrtf(ho_row16_sum(lsq) * (1.0f / 128.0f) + eps);
            qv[0] *= inv_rms * __uint_as_float(qw_pk.x << 16);
            qv[1] *= inv_rms * __uint_as_float(qw_pk.x & 0xFFFF0000u);
            qv[2] *= inv_rms * __uint_as_float(qw_pk.y << 16);
            qv[3] *= inv_rms * __uint_as_float(qw_pk.y & 0xFFFF0000u);
            qv[4] *= inv_rms * __uint_as_float(qw_pk.z << 16);
            qv[5] *= inv_rms * __uint_as_float(qw_pk.z & 0xFFFF0000u);
            qv[6] *= inv_rms * __uint_as_float(qw_pk.w << 16);
            qv[7] *= inv_rms * __uint_as_float(qw_pk.w & 0xFFFF0000u);

            if (sub < 12) {
                const float sign = (sub < 6) ? -1.0f : 1.0f;
                const int32_t rbase = ((sub < 6) ? sub : (sub - 6)) * 8;
                const float* cos_row = cos_f32 + static_cast<int64_t>(t) * HALF_ROT;
                const float* sin_row = sin_f32 + static_cast<int64_t>(t) * HALF_ROT;
                if constexpr (Aligned16) {
                    const float4 c0 = *reinterpret_cast<const float4*>(cos_row + rbase);
                    const float4 c1 = *reinterpret_cast<const float4*>(cos_row + rbase + 4);
                    const float4 s0 = *reinterpret_cast<const float4*>(sin_row + rbase);
                    const float4 s1 = *reinterpret_cast<const float4*>(sin_row + rbase + 4);
                    const float p0 = ho_perm_rope_partner(qv[0]);
                    qv[0] = qv[0] * c0.x + sign * p0 * s0.x;
                    const float p1 = ho_perm_rope_partner(qv[1]);
                    qv[1] = qv[1] * c0.y + sign * p1 * s0.y;
                    const float p2 = ho_perm_rope_partner(qv[2]);
                    qv[2] = qv[2] * c0.z + sign * p2 * s0.z;
                    const float p3 = ho_perm_rope_partner(qv[3]);
                    qv[3] = qv[3] * c0.w + sign * p3 * s0.w;
                    const float p4 = ho_perm_rope_partner(qv[4]);
                    qv[4] = qv[4] * c1.x + sign * p4 * s1.x;
                    const float p5 = ho_perm_rope_partner(qv[5]);
                    qv[5] = qv[5] * c1.y + sign * p5 * s1.y;
                    const float p6 = ho_perm_rope_partner(qv[6]);
                    qv[6] = qv[6] * c1.z + sign * p6 * s1.z;
                    const float p7 = ho_perm_rope_partner(qv[7]);
                    qv[7] = qv[7] * c1.w + sign * p7 * s1.w;
                } else {
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float2 cv = *reinterpret_cast<const float2*>(cos_row + rbase + g * 2);
                        const float2 sv = *reinterpret_cast<const float2*>(sin_row + rbase + g * 2);
                        const float p0 = ho_perm_rope_partner(qv[g * 2 + 0]);
                        qv[g * 2 + 0] = qv[g * 2 + 0] * cv.x + sign * p0 * sv.x;
                        const float p1 = ho_perm_rope_partner(qv[g * 2 + 1]);
                        qv[g * 2 + 1] = qv[g * 2 + 1] * cv.y + sign * p1 * sv.y;
                    }
                }
            }

            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[i] = ho_bf16_round_f32(qv[i]);
                if constexpr (WriteQBlkMean) q_acc[i] += qv[i];
                lmax = fmaxf(lmax, fabsf(qv[i]));
            }
            const float rmax   = ho_row16_max(lmax);
            const float qs     = fmaxf(rmax * kInv127, 1e-12f);
            const float inv_qs = ho_fast_rcp_f32(qs);
            if (sub == 0) q_scale_h[t] = qs;
            reinterpret_cast<uint2*>(q_i8_h + static_cast<size_t>(t) * D)[sub] = ho_pack_8xf32_to_i8_u2(qv, inv_qs);
        } else {
            if (sub == 0) q_scale_h[t] = 1e-12f;
            reinterpret_cast<uint2*>(q_i8_h + static_cast<size_t>(t) * D)[sub] = make_uint2(0u, 0u);
        }
    }

    if constexpr (WriteQBlkMean) {
        *reinterpret_cast<float4*>(&s_red[sub_r][col8])     = make_float4(q_acc[0], q_acc[1], q_acc[2], q_acc[3]);
        *reinterpret_cast<float4*>(&s_red[sub_r][col8 + 4]) = make_float4(q_acc[4], q_acc[5], q_acc[6], q_acc[7]);
        lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t r = 0; r < 16; ++r) total += s_red[r][tid];
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? ho_fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean_h[static_cast<size_t>(qb) * D + tid] = total * inv_len;
        }
    }
}

template <bool WriteQBlkMean>
__global__ __launch_bounds__(256)
void ho_q_rmsnorm_rope_quant_fallback_d128_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_q_scale,
    float* __restrict__ out_q_blk_mean,
    int32_t S_q,
    int32_t h_src,
    int32_t rot_dim,
    float eps)
{
    constexpr int32_t D = kAttnD;
    constexpr float kInv127 = 1.0f / 127.0f;
    __shared__ float s_qw[D];
    __shared__ float s_buf[8][D];
    __shared__ float s_sum[WriteQBlkMean ? 8 : 1][D];

    const int32_t qb       = static_cast<int32_t>(blockIdx.x);
    const int32_t dh       = static_cast<int32_t>(blockIdx.y);
    const int32_t nq       = static_cast<int32_t>(gridDim.x);
    const size_t  q_sp     = static_cast<size_t>(nq) * 64u;
    const int32_t tid      = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id  = tid >> 5;
    const int32_t lane     = tid & 31;
    const int32_t d4       = lane * 4;
    const int32_t t0       = qb * 64;
    const int32_t half_rot = rot_dim >> 1;
    int8_t* __restrict__ q_i8_h       = out_q_i8 + static_cast<size_t>(dh) * q_sp * D;
    float*  __restrict__ q_scale_h    = out_q_scale + static_cast<size_t>(dh) * q_sp;
    float*  __restrict__ q_blk_mean_h = out_q_blk_mean ? (out_q_blk_mean + static_cast<size_t>(dh) * static_cast<size_t>(nq) * D) : nullptr;

    if (tid < D) s_qw[tid] = __bfloat162float(q_norm_w[tid]);
    lds_barrier_gfx12();

    float csum0 = 0.0f, csum1 = 0.0f, csum2 = 0.0f, csum3 = 0.0f;
    for (int32_t r = wave_id; r < 64; r += 8) {
        const int32_t t = t0 + r;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < S_q) {
            const __hip_bfloat16* rp = q_bf16 + static_cast<int64_t>(t) * q_row_stride_elems + static_cast<int64_t>(h_src + dh) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                float x = __bfloat162float(rp[d]);
                s_buf[wave_id][d] = x;
                sq += x * x;
            }
            const float inv_rms = rsqrtf(wave32_sum_f32_local(sq) * (1.0f / static_cast<float>(D)) + eps);
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = lane + j * 32;
                s_buf[wave_id][d] *= inv_rms * s_qw[d];
            }
            wave_lds_fence_gfx12();
            const float* c_row = (half_rot > 0 && cos_f32) ? (cos_f32 + static_cast<int64_t>(t) * half_rot) : nullptr;
            const float* s_row = (half_rot > 0 && sin_f32) ? (sin_f32 + static_cast<int64_t>(t) * half_rot) : nullptr;
            auto eval_d = [&](int32_t d) -> float {
                float v = s_buf[wave_id][d];
                if (c_row && s_row && d < rot_dim) {
                    if (d < half_rot) {
                        v = v * c_row[d] - s_buf[wave_id][d + half_rot] * s_row[d];
                    } else {
                        const int32_t p = d - half_rot;
                        v = v * c_row[p] + s_buf[wave_id][p] * s_row[p];
                    }
                }
                return ho_bf16_round_f32(v);
            };
            q0 = eval_d(d4 + 0);
            q1 = eval_d(d4 + 1);
            q2 = eval_d(d4 + 2);
            q3 = eval_d(d4 + 3);
            if constexpr (WriteQBlkMean) {
                csum0 += q0; csum1 += q1; csum2 += q2; csum3 += q3;
            }
        }
        const float lmax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        const float rmax = wave32_max_f32(lmax);
        const float qs   = fmaxf(rmax * kInv127, 1e-12f);
        const float inv_qs = ho_fast_rcp_f32(qs);
        if (lane == 0) q_scale_h[t] = qs;
        const uint32_t packed =
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q0 * inv_qs)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q1 * inv_qs))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q2 * inv_qs))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q3 * inv_qs))) << 24);
        reinterpret_cast<uint32_t*>(q_i8_h + static_cast<size_t>(t) * D)[lane] = packed;
    }

    if constexpr (WriteQBlkMean) {
        s_sum[wave_id][d4 + 0] = csum0;
        s_sum[wave_id][d4 + 1] = csum1;
        s_sum[wave_id][d4 + 2] = csum2;
        s_sum[wave_id][d4 + 3] = csum3;
        lds_barrier_gfx12();
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) total += s_sum[w][tid];
            const int32_t valid_len = max(0, min(64, S_q - t0));
            const float inv_len = (valid_len > 0) ? ho_fast_rcp_f32(static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean_h[static_cast<size_t>(qb) * D + tid] = total * inv_len;
        }
    }
}

void launch_ho_preprocess_q_head_batch(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t rot_dim, float qk_norm_eps,
    const AttnWorkspacePtrs& ws_h,
    int32_t S_q, int32_t h_src, int32_t h_count,
    bool write_q_blk_mean,
    hipStream_t stream) {
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    if (nq <= 0 || h_count <= 0) return;
    dim3 grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(h_count), 1);
    const bool aligned_q = ((reinterpret_cast<uintptr_t>(q_bf16) & 15ULL) == 0ULL) && ((q_row_stride_elems & 7) == 0);

    if (q_norm_w == nullptr) {
        if (aligned_q) {
            if (write_q_blk_mean) {
                ho_q_quant_single_head_d128_kernel<true, true><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, ws_h.q_i8, ws_h.q_scale, ws_h.q_blk_mean, S_q, h_src);
            } else {
                ho_q_quant_single_head_d128_kernel<false, true><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, ws_h.q_i8, ws_h.q_scale, nullptr, S_q, h_src);
            }
        } else {
            if (write_q_blk_mean) {
                ho_q_quant_single_head_d128_kernel<true, false><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, ws_h.q_i8, ws_h.q_scale, ws_h.q_blk_mean, S_q, h_src);
            } else {
                ho_q_quant_single_head_d128_kernel<false, false><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, ws_h.q_i8, ws_h.q_scale, nullptr, S_q, h_src);
            }
        }
        return;
    }

    const bool fast_r96 = (rot_dim == 96) && aligned_q && cos_f32 && sin_f32 &&
                          ((reinterpret_cast<uintptr_t>(q_norm_w) & 15ULL) == 0ULL) &&
                          (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 7ULL) == 0ULL);
    if (fast_r96) {
        const bool cs_aligned16 =
            (((reinterpret_cast<uintptr_t>(cos_f32) | reinterpret_cast<uintptr_t>(sin_f32)) & 15ULL) == 0ULL);
        if (write_q_blk_mean) {
            if (cs_aligned16) {
                ho_q_rmsnorm_rope_quant_single_head_d128_r96_kernel<true, true><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32,
                    ws_h.q_i8, ws_h.q_scale, ws_h.q_blk_mean, S_q, h_src, qk_norm_eps);
            } else {
                ho_q_rmsnorm_rope_quant_single_head_d128_r96_kernel<true, false><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32,
                    ws_h.q_i8, ws_h.q_scale, ws_h.q_blk_mean, S_q, h_src, qk_norm_eps);
            }
        } else {
            if (cs_aligned16) {
                ho_q_rmsnorm_rope_quant_single_head_d128_r96_kernel<false, true><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32,
                    ws_h.q_i8, ws_h.q_scale, nullptr, S_q, h_src, qk_norm_eps);
            } else {
                ho_q_rmsnorm_rope_quant_single_head_d128_r96_kernel<false, false><<<grid, 256, 0, stream>>>(
                    q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32,
                    ws_h.q_i8, ws_h.q_scale, nullptr, S_q, h_src, qk_norm_eps);
            }
        }
        return;
    }

    if (write_q_blk_mean) {
        ho_q_rmsnorm_rope_quant_fallback_d128_kernel<true><<<grid, 256, 0, stream>>>(
            q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32,
            ws_h.q_i8, ws_h.q_scale, ws_h.q_blk_mean, S_q, h_src, rot_dim, qk_norm_eps);
    } else {
        ho_q_rmsnorm_rope_quant_fallback_d128_kernel<false><<<grid, 256, 0, stream>>>(
            q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32,
            ws_h.q_i8, ws_h.q_scale, nullptr, S_q, h_src, rot_dim, qk_norm_eps);
    }
}

} // namespace attn_detail

size_t attn_kv_stats_aux_bytes(int32_t S_kv, int32_t H, int32_t D) {
    if (S_kv <= 0 || H <= 0 || D <= 0) return 0;
    float* km = nullptr;
    float* vs = nullptr;
    size_t bytes = 0;
    attn_detail::bind_attn_kv_stats_aux(nullptr, S_kv, H, D, km, vs, &bytes);
    return bytes;
}

size_t attn_q_chunk_ho_workspace_bytes(
    int32_t max_q_rows, int32_t S_kv, int32_t D, bool sparse, int32_t exact_stride_cap) {
    if (max_q_rows <= 0 || S_kv <= 0 || D <= 0) return 0;
    attn_detail::AttnWorkspacePtrs dummy_kv{};
    return attn_detail::bind_attn_q_chunk_workspace(
        nullptr, dummy_kv, max_q_rows, S_kv, /*H=*/1, D, sparse, exact_stride_cap).total_bytes;
}

void launch_attn_spark_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16,
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start,
    const SparkExecOpts* exec_opts) {
    if (S <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    const float*  d_topk_ratio  = (exec_opts != nullptr) ? exec_opts->d_topk_ratio : nullptr;
    const int32_t stride_cap    = (exec_opts != nullptr) ? exec_opts->exact_stride_cap : 0;
    const bool    reuse_mask    = (exec_opts != nullptr) && exec_opts->reuse_exact_mask;
    const bool    skip_q        = (exec_opts != nullptr) && exec_opts->q_already_quantized;
    const bool    skip_kv_stats = (exec_opts != nullptr) && exec_opts->kv_stats_ready;
    const int32_t boundary_qb   = (exec_opts != nullptr) ? exec_opts->boundary_qb : -1;
    const int32_t dense_q_start = (exec_opts != nullptr) ? exec_opts->dense_q_row_start : -1;
    const int32_t dense_q_end   = (exec_opts != nullptr) ? exec_opts->dense_q_row_end : -1;
    void*         kv_stats_aux  = (exec_opts != nullptr) ? exec_opts->kv_stats_aux_override : nullptr;

    int32_t dense_qb_start = -1;
    int32_t dense_qb_end   = -1;
    if (dense_q_start >= 0 && dense_q_end > dense_q_start) {
        dense_qb_start = dense_q_start / attn_detail::kAttnBr;
        dense_qb_end   = (dense_q_end + attn_detail::kAttnBr - 1) / attn_detail::kAttnBr;
    }

    if (!workspace || !out_bf16 || !qkv.k || !qkv.v || (!skip_q && !qkv.q)) return;
    if (qkv.row_stride_elems < static_cast<int64_t>(H) * D || (qkv.row_stride_elems & 7) != 0) return;
    if (((reinterpret_cast<uintptr_t>(workspace) |
          reinterpret_cast<uintptr_t>(out_bf16) |
          reinterpret_cast<uintptr_t>(qkv.k) |
          reinterpret_cast<uintptr_t>(qkv.v)) & 15ULL) != 0ULL ||
        (!skip_q && (reinterpret_cast<uintptr_t>(qkv.q) & 7ULL) != 0ULL)) {
        return;
    }
    const int32_t nk = (S + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk > attn_detail::kMaxSparkBlocks) {
        launch_attn_dense_wmma(qkv, out_bf16, workspace, S, H, D, scale, stream, q_row_start, exec_opts);
        return;
    }
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S) return;
    const int32_t q_prep_start = (q_start / attn_detail::kAttnBr) * attn_detail::kAttnBr;
    auto ws = attn_detail::bind_attn_workspace(workspace, S, H, D, true, stride_cap);
    if (kv_stats_aux != nullptr) {
        attn_detail::bind_attn_kv_stats_aux(kv_stats_aux, S, H, D, ws.k_blk_mean, ws.v_blk_sum);
    }

    const bool smooth_v = (exec_opts != nullptr) ? exec_opts->smooth_v : true;
    const bool need_blk_stats = (!reuse_mask) || include_tail;
    attn_detail::launch_attn_preprocess(
        qkv, ws, S, H, D, need_blk_stats, stream, q_prep_start, skip_kv_stats, skip_q, smooth_v);
    if (!reuse_mask) {
        attn_detail::launch_attn_spark_proxy(ws, S, S, H, scale, stream, q_prep_start);
        attn_detail::launch_attn_spark_select(
            ws, S, S, H, topk_ratio, sink_kv0, sink_kv1, include_tail, stream, q_prep_start, 0,
            d_topk_ratio, boundary_qb, dense_qb_start, dense_qb_end);
    } else if (include_tail) {
        attn_detail::launch_attn_spark_tail_from_mask(ws, S, S, H, scale, include_tail, stream, q_prep_start);
    }
    attn_detail::launch_attn_spark_wmma_main(
        ws, out_bf16, S, S, H, scale, include_tail, stream, q_start, 0, 0,
        boundary_qb, dense_qb_start, dense_qb_end);
}

void launch_attn_spark_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, int32_t qb_diag_offset,
    hipStream_t stream,
    const SparkExecOpts* exec_opts) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    const float*  d_topk_ratio  = (exec_opts != nullptr) ? exec_opts->d_topk_ratio : nullptr;
    const int32_t stride_cap    = (exec_opts != nullptr) ? exec_opts->exact_stride_cap : 0;
    const bool    reuse_mask    = (exec_opts != nullptr) && exec_opts->reuse_exact_mask;
    const bool    skip_q        = (exec_opts != nullptr) && exec_opts->q_already_quantized;
    const int32_t boundary_qb   = (exec_opts != nullptr) ? exec_opts->boundary_qb : -1;
    const int32_t dense_q_start = (exec_opts != nullptr) ? exec_opts->dense_q_row_start : -1;
    const int32_t dense_q_end   = (exec_opts != nullptr) ? exec_opts->dense_q_row_end : -1;
    void*         kv_stats_aux  = (exec_opts != nullptr) ? exec_opts->kv_stats_aux_override : nullptr;

    int32_t dense_qb_start = -1;
    int32_t dense_qb_end   = -1;
    if (dense_q_start >= 0 && dense_q_end > dense_q_start) {
        dense_qb_start = dense_q_start / attn_detail::kAttnBr;
        dense_qb_end   = (dense_q_end + attn_detail::kAttnBr - 1) / attn_detail::kAttnBr;
    }

    if (!kv_workspace || !q_workspace || !out_chunk_bf16 || (!skip_q && !q_bf16)) return;
    if (!skip_q && (q_row_stride_elems < static_cast<int64_t>(H) * D || (q_row_stride_elems & 3) != 0)) return;
    if (((reinterpret_cast<uintptr_t>(kv_workspace) |
          reinterpret_cast<uintptr_t>(q_workspace) |
          reinterpret_cast<uintptr_t>(out_chunk_bf16)) & 15ULL) != 0ULL ||
        (!skip_q && (reinterpret_cast<uintptr_t>(q_bf16) & 7ULL) != 0ULL)) {
        return;
    }
    const int32_t nk = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk > attn_detail::kMaxSparkBlocks) {
        launch_attn_dense_wmma_qchunk(
            q_bf16, q_row_stride_elems, kv_workspace, q_workspace, out_chunk_bf16,
            S_q, S_kv, H, D, scale, stream, exec_opts);
        return;
    }
    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        const_cast<void*>(kv_workspace), S_kv, H, D,
        /*sparse=*/(kv_stats_aux == nullptr), kv_stats_aux);
    auto ws = attn_detail::bind_attn_q_chunk_workspace(
        q_workspace, kv_ws, S_q, S_kv, H, D, true, stride_cap);

    const bool need_blk_stats = (!reuse_mask) || include_tail;
    if (!skip_q) {
        attn_detail::launch_attn_preprocess_q_only(
            q_bf16, q_row_stride_elems, ws, S_q, H, need_blk_stats, stream);
    }
    if (!reuse_mask) {
        attn_detail::launch_attn_spark_proxy(ws, S_q, S_kv, H, scale, stream, 0);
        attn_detail::launch_attn_spark_select(
            ws, S_q, S_kv, H, topk_ratio, sink_kv0, sink_kv1, include_tail, stream, 0, qb_diag_offset,
            d_topk_ratio, boundary_qb, dense_qb_start, dense_qb_end);
    } else if (include_tail) {
        attn_detail::launch_attn_spark_tail_from_mask(ws, S_q, S_kv, H, scale, include_tail, stream, 0);
    }
    const int32_t local_boundary_qb = (boundary_qb >= 0) ? (boundary_qb - qb_diag_offset) : -1;
    attn_detail::launch_attn_spark_wmma_main(
        ws, out_chunk_bf16, S_q, S_kv, H, scale, include_tail, stream, 0, 0, 0,
        local_boundary_qb, dense_qb_start, dense_qb_end);
}

void launch_attn_dense_wmma_qchunk_head_outer(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t rot_dim, float qk_norm_eps,
    const void* kv_workspace,
    void* ho_single_head_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    const SparkExecOpts* exec_opts) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    const bool skip_q = (exec_opts != nullptr) && exec_opts->q_already_quantized && (H == 1);
    if (!kv_workspace || !ho_single_head_workspace || !out_chunk_bf16 || (!skip_q && !q_bf16)) return;
    if (!skip_q && q_row_stride_elems < static_cast<int64_t>(H) * D) return;
    if (((reinterpret_cast<uintptr_t>(kv_workspace) |
          reinterpret_cast<uintptr_t>(ho_single_head_workspace) |
          reinterpret_cast<uintptr_t>(out_chunk_bf16)) & 15ULL) != 0ULL) {
        return;
    }

    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        const_cast<void*>(kv_workspace), S_kv, H, D, /*sparse=*/false, nullptr);

    const int32_t h_batch = (exec_opts != nullptr && exec_opts->ho_head_batch > 1)
                                ? std::min<int32_t>(exec_opts->ho_head_batch, H)
                                : 1;
    for (int32_t hb = 0; hb < H; hb += h_batch) {
        const int32_t hc = std::min<int32_t>(h_batch, H - hb);
        auto kv_hb = attn_detail::slice_kv_workspace_head(kv_ws, S_kv, D, hb);
        auto ws_hb = attn_detail::bind_attn_q_chunk_workspace(
            ho_single_head_workspace, kv_hb, S_q, S_kv, hc, D, /*sparse=*/false, 0);
        if (!skip_q) {
            attn_detail::launch_ho_preprocess_q_head_batch(
                q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32, rot_dim, qk_norm_eps,
                ws_hb, S_q, hb, hc, /*write_q_blk_mean=*/false, stream);
        }
        for (int32_t dh = 0; dh < hc; ++dh) {
            auto ws_1 = attn_detail::slice_q_chunk_workspace_head(ws_hb, S_q, S_kv, D, dh);
            attn_detail::launch_attn_spark_wmma_main_dense(
                ws_1, out_chunk_bf16, S_q, S_kv, /*H=*/1, scale, stream, 0, hb + dh, H);
        }
    }
}

void launch_attn_spark_wmma_qchunk_head_outer(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const __hip_bfloat16* q_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t rot_dim, float qk_norm_eps,
    const void* kv_workspace,
    void* ho_single_head_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, int32_t qb_diag_offset,
    hipStream_t stream,
    const SparkExecOpts* exec_opts) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    const float*  d_topk_ratio  = (exec_opts != nullptr) ? exec_opts->d_topk_ratio : nullptr;
    const int32_t stride_cap    = (exec_opts != nullptr) ? exec_opts->exact_stride_cap : 0;
    const bool    reuse_mask    = (exec_opts != nullptr) && exec_opts->reuse_exact_mask && (H == 1);
    const bool    skip_q        = (exec_opts != nullptr) && exec_opts->q_already_quantized && (H == 1);
    const int32_t boundary_qb   = (exec_opts != nullptr) ? exec_opts->boundary_qb : -1;
    const int32_t dense_q_start = (exec_opts != nullptr) ? exec_opts->dense_q_row_start : -1;
    const int32_t dense_q_end   = (exec_opts != nullptr) ? exec_opts->dense_q_row_end : -1;
    void*         kv_stats_aux  = (exec_opts != nullptr) ? exec_opts->kv_stats_aux_override : nullptr;

    int32_t dense_qb_start = -1;
    int32_t dense_qb_end   = -1;
    if (dense_q_start >= 0 && dense_q_end > dense_q_start) {
        dense_qb_start = dense_q_start / attn_detail::kAttnBr;
        dense_qb_end   = (dense_q_end + attn_detail::kAttnBr - 1) / attn_detail::kAttnBr;
    }

    if (!kv_workspace || !ho_single_head_workspace || !out_chunk_bf16 || (!skip_q && !q_bf16)) return;
    if (!skip_q && q_row_stride_elems < static_cast<int64_t>(H) * D) return;
    if (((reinterpret_cast<uintptr_t>(kv_workspace) |
          reinterpret_cast<uintptr_t>(ho_single_head_workspace) |
          reinterpret_cast<uintptr_t>(out_chunk_bf16)) & 15ULL) != 0ULL) {
        return;
    }

    const int32_t nk = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk > attn_detail::kMaxSparkBlocks) {
        launch_attn_dense_wmma_qchunk_head_outer(
            q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32, rot_dim, qk_norm_eps,
            kv_workspace, ho_single_head_workspace, out_chunk_bf16,
            S_q, S_kv, H, D, scale, stream, exec_opts);
        return;
    }

    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        const_cast<void*>(kv_workspace), S_kv, H, D,
        /*sparse=*/(kv_stats_aux == nullptr), kv_stats_aux);
    const bool need_blk_stats = (!reuse_mask) || include_tail;

    const int32_t h_batch = (exec_opts != nullptr && exec_opts->ho_head_batch > 1)
                                ? std::min<int32_t>(exec_opts->ho_head_batch, H)
                                : 1;
    for (int32_t hb = 0; hb < H; hb += h_batch) {
        const int32_t hc = std::min<int32_t>(h_batch, H - hb);
        auto kv_hb = attn_detail::slice_kv_workspace_head(kv_ws, S_kv, D, hb);
        auto ws_hb = attn_detail::bind_attn_q_chunk_workspace(
            ho_single_head_workspace, kv_hb, S_q, S_kv, hc, D, /*sparse=*/true, stride_cap);
        if (!skip_q) {
            attn_detail::launch_ho_preprocess_q_head_batch(
                q_bf16, q_row_stride_elems, q_norm_w, cos_f32, sin_f32, rot_dim, qk_norm_eps,
                ws_hb, S_q, hb, hc, need_blk_stats, stream);
        }
        if (!reuse_mask) {
            attn_detail::launch_attn_spark_proxy(ws_hb, S_q, S_kv, hc, scale, stream, 0);
            attn_detail::launch_attn_spark_select(
                ws_hb, S_q, S_kv, hc, topk_ratio, sink_kv0, sink_kv1, include_tail, stream, 0, qb_diag_offset,
                d_topk_ratio, boundary_qb, dense_qb_start, dense_qb_end);
        } else if (include_tail) {
            attn_detail::launch_attn_spark_tail_from_mask(ws_hb, S_q, S_kv, hc, scale, include_tail, stream, 0);
        }
        // Keep WMMA main strictly H=1 (single-head L3-locked): only head (hb+dh) KV stays in 64 MiB L3.
        const int32_t local_boundary_qb = (boundary_qb >= 0) ? (boundary_qb - qb_diag_offset) : -1;
        for (int32_t dh = 0; dh < hc; ++dh) {
            auto ws_1 = attn_detail::slice_q_chunk_workspace_head(ws_hb, S_q, S_kv, D, dh);
            attn_detail::launch_attn_spark_wmma_main(
                ws_1, out_chunk_bf16, S_q, S_kv, /*H=*/1, scale, include_tail, stream, 0, hb + dh, H,
                local_boundary_qb, dense_qb_start, dense_qb_end);
        }
    }
}

} // namespace r9700::kernels

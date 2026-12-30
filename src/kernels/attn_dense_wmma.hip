#include "attn_common.hpp"
#include <algorithm>

namespace r9700::kernels {

namespace attn_detail {

// Pass 1a: Coalesced 128-bit vectorized partial K sum and V sum/min/max across sequence chunks.
// Grid: (stat_slots, H, 1), Block: 256 threads (16 rows x 16 uint4 = 128 bf16 cols).
__global__ __launch_bounds__(256)
void attn_kv_partial_stats_kernel(
    const __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ v_bf16,
    int64_t row_stride,
    float* __restrict__ partial_ksum,
    float* __restrict__ partial_vsum,
    float* __restrict__ partial_vmax,
    float* __restrict__ partial_vmin,
    int32_t chunk_rows, int32_t H,
    int32_t stat_slot_base, int32_t stat_slots) {
    __shared__ float smem_a[16][128];
    __shared__ float smem_b[16][128];

    const int32_t local_slot = static_cast<int32_t>(blockIdx.x);
    const int32_t out_slot   = stat_slot_base + local_slot;
    const int32_t h          = static_cast<int32_t>(blockIdx.y);
    const int32_t tid        = static_cast<int32_t>(threadIdx.x);
    const int32_t sub_r      = tid >> 4;        // 0..15
    const int32_t col8       = (tid & 15) * 8;  // 0, 8, ..., 120

    const int64_t hd_off = static_cast<int64_t>(h) * kAttnD + col8;
    float k_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float v_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float v_max[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float v_min[8] = { 1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f,  1e30f};

    const int32_t rows_per_slot = (chunk_rows + stat_slots - 1) / stat_slots;
    const int32_t t_start = local_slot * rows_per_slot;
    const int32_t t_end   = min(chunk_rows, t_start + rows_per_slot);

    for (int32_t t = t_start + sub_r; t < t_end; t += 16) {
        const int64_t idx = static_cast<int64_t>(t) * row_stride + hd_off;
        uint4 kr = *reinterpret_cast<const uint4*>(k_bf16 + idx);
        uint4 vr = *reinterpret_cast<const uint4*>(v_bf16 + idx);
        const __hip_bfloat16* kp = reinterpret_cast<const __hip_bfloat16*>(&kr);
        const __hip_bfloat16* vp = reinterpret_cast<const __hip_bfloat16*>(&vr);
        #pragma unroll
        for (int32_t c = 0; c < 8; ++c) {
            float kv = static_cast<float>(kp[c]);
            float vv = static_cast<float>(vp[c]);
            k_acc[c] += kv;
            v_acc[c] += vv;
            v_max[c]  = fmaxf(v_max[c], vv);
            v_min[c]  = fminf(v_min[c], vv);
        }
    }

    const size_t out_off = (static_cast<size_t>(out_slot) * H + h) * kAttnD + tid;

    #pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
        smem_a[sub_r][col8 + c] = k_acc[c];
        smem_b[sub_r][col8 + c] = v_acc[c];
    }
    lds_barrier_gfx12();

    if (tid < 128) {
        float ks = 0.0f;
        float vs = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) {
            ks += smem_a[r][tid];
            vs += smem_b[r][tid];
        }
        partial_ksum[out_off] = ks;
        partial_vsum[out_off] = vs;
    }
    lds_barrier_gfx12();

    #pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
        smem_a[sub_r][col8 + c] = v_max[c];
        smem_b[sub_r][col8 + c] = v_min[c];
    }
    lds_barrier_gfx12();

    if (tid < 128) {
        float vm_hi = -1e30f;
        float vm_lo =  1e30f;
        #pragma unroll
        for (int32_t r = 0; r < 16; ++r) {
            vm_hi = fmaxf(vm_hi, smem_a[r][tid]);
            vm_lo = fminf(vm_lo, smem_b[r][tid]);
        }
        partial_vmax[out_off] = vm_hi;
        partial_vmin[out_off] = vm_lo;
    }
}

// Pass 1b: Reduce total_stat_slots partial stats into k_mean [H, 128], v_mean [H, 128], and v_scale [H, 128].
// Grid: (H, 1, 1), Block: 128 threads (tid = d in [0, 127]).
__global__ __launch_bounds__(128)
void attn_kv_reduce_stats_kernel(
    const float* __restrict__ partial_ksum,
    const float* __restrict__ partial_vsum,
    const float* __restrict__ partial_vmax,
    const float* __restrict__ partial_vmin,
    float* __restrict__ k_mean,
    float* __restrict__ v_mean,
    float* __restrict__ v_scale,
    int32_t S_kv, int32_t H, int32_t total_stat_slots,
    bool smooth_v) {
    const int32_t h   = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    float ks    = 0.0f;
    float vs    = 0.0f;
    float vm_hi = -1e30f;
    float vm_lo =  1e30f;
    for (int32_t c = 0; c < total_stat_slots; ++c) {
        const size_t off = (static_cast<size_t>(c) * H + h) * kAttnD + tid;
        ks    += partial_ksum[off];
        vs    += partial_vsum[off];
        vm_hi  = fmaxf(vm_hi, partial_vmax[off]);
        vm_lo  = fminf(vm_lo, partial_vmin[off]);
    }
    if (vm_hi < vm_lo) {
        vm_hi = 0.0f;
        vm_lo = 0.0f;
    }

    const size_t hd_off = static_cast<size_t>(h) * kAttnD + tid;
    const float inv_s = (S_kv > 0) ? (1.0f / static_cast<float>(S_kv)) : 0.0f;
    k_mean[hd_off] = ks * inv_s;
    if (smooth_v) {
        const float vm  = vs * inv_s;
        const float dev = fmaxf(fabsf(vm_hi - vm), fabsf(vm_lo - vm));
        v_mean[hd_off]  = vm;
#if defined(__gfx1100__)
        v_scale[hd_off] = fmaxf(dev * (1.0f / 127.0f), 1e-6f);
#else
        v_scale[hd_off] = fmaxf(dev / kFp8Max, 1e-6f);
#endif
    } else {
        const float amax = fmaxf(fabsf(vm_hi), fabsf(vm_lo));
        v_mean[hd_off]  = 0.0f;
#if defined(__gfx1100__)
        v_scale[hd_off] = fmaxf(amax * (1.0f / 127.0f), 1e-6f);
#else
        v_scale[hd_off] = fmaxf(amax / kFp8Max, 1e-6f);
#endif
    }
}

// Pass 2a: Quantize Q per-token to INT8 + optional Q_blk_mean [H, NQ, 128].
// Grid: (nq_act, H, 1), Block: 256 threads (8 Wave32s, 8 rows in parallel, zero per-row barriers).
template <bool WriteBlockStats>
__global__ __launch_bounds__(256)
void attn_preprocess_q_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    int64_t row_stride,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    float* __restrict__ q_blk_mean,
    int32_t S_q, int32_t NQ, int32_t qb_start) {
    __shared__ float smem_sum[8][128];

    const int32_t qb      = qb_start + static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5; // 0..7
    const int32_t lane    = tid & 31;
    const int32_t d4      = lane * 4;
    const int32_t t0      = qb * 64;
    const int32_t valid_len = max(0, min(64, S_q - t0));
    const size_t  s_pad   = static_cast<size_t>(NQ) * 64;
    const int64_t hd_base = static_cast<int64_t>(h) * kAttnD + d4;

    float csum0 = 0.0f, csum1 = 0.0f, csum2 = 0.0f, csum3 = 0.0f;

    for (int32_t r = wave_id; r < 64; r += 8) {
        const int32_t t = t0 + r;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (t < S_q) {
            const __hip_bfloat16* row_ptr = q_bf16 + static_cast<int64_t>(t) * row_stride + hd_base;
            uint2 raw = *reinterpret_cast<const uint2*>(row_ptr);
            const __hip_bfloat16* bf = reinterpret_cast<const __hip_bfloat16*>(&raw);
            q0 = static_cast<float>(bf[0]);
            q1 = static_cast<float>(bf[1]);
            q2 = static_cast<float>(bf[2]);
            q3 = static_cast<float>(bf[3]);
            if constexpr (WriteBlockStats) {
                csum0 += q0;
                csum1 += q1;
                csum2 += q2;
                csum3 += q3;
            }
        }
        float lmax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        float rmax = wave32_max_f32(lmax);
        float qs   = fmaxf(rmax / 127.0f, 1e-12f);
        float inv_qs = 1.0f / qs;

        const size_t row_idx = static_cast<size_t>(h) * s_pad + static_cast<size_t>(t0 + r);
        if (lane == 0) {
            q_scale[row_idx] = qs;
        }
        uint32_t packed =
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q0 * inv_qs)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q1 * inv_qs))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q2 * inv_qs))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(q3 * inv_qs))) << 24);
        reinterpret_cast<uint32_t*>(q_i8 + row_idx * kAttnD)[lane] = packed;
    }

    if constexpr (WriteBlockStats) {
        smem_sum[wave_id][d4 + 0] = csum0;
        smem_sum[wave_id][d4 + 1] = csum1;
        smem_sum[wave_id][d4 + 2] = csum2;
        smem_sum[wave_id][d4 + 3] = csum3;
        lds_barrier_gfx12();
        if (tid < 128) {
            float total = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) total += smem_sum[w][tid];
            const float inv_len = (valid_len > 0) ? (1.0f / static_cast<float>(valid_len)) : 0.0f;
            q_blk_mean[(static_cast<size_t>(h) * NQ + qb) * kAttnD + tid] = total * inv_len;
        }
    }
}

// Pass 2b: Center K (K_c = K - k_mean), quantize per-64-block to preswizzled INT8,
// center V (V_c = V - v_mean), transpose+quantize V to preswizzled V_T_fp8 [H, NK, 128, 64],
// plus optional K_blk_mean / centered V_blk_sum.
// Supports both full-sequence (kb_base=0, chunk_rows=S_kv) and chunked KV (kb_base=kv_row_start/64).
// Grid: (nk_chunk, H, 1), Block: 256 threads (2 row-groups x 128 cols, full 32-bit pack_4xf32_to_fp8_e4m3).
template <bool WriteBlockStats>
__global__ __launch_bounds__(256)
void attn_preprocess_kv_kernel(
    const __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ v_bf16,
    int64_t row_stride,
    const float* __restrict__ k_mean,
    const float* __restrict__ v_mean,
    const float* __restrict__ v_scale,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_t_fp8,
    float* __restrict__ k_blk_mean,
    float* __restrict__ v_blk_sum,
    int32_t chunk_rows, int32_t S_kv, int32_t NK, int32_t kb_base) {
    __shared__ float    smem_wmax[8];
    __shared__ uint32_t smem_vt[128][17]; // 8704 B ([d=128][k4=16] +1 bank pad)

    const int32_t local_kb    = static_cast<int32_t>(blockIdx.x);
    const int32_t kb          = kb_base + local_kb;
    const int32_t h           = static_cast<int32_t>(blockIdx.y);
    const int32_t tid         = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id     = tid >> 5;  // 0..7
    const int32_t lane        = tid & 31;  // 0..31
    const int32_t d4          = lane * 4;  // 0, 4, ..., 124
    const int32_t t0_local    = local_kb * 64;
    const int32_t t0_global   = kb * 64;
    const int32_t valid_local = min(chunk_rows - t0_local, S_kv - t0_global);
    const int32_t valid_len   = max(0, min(64, valid_local));

    const int64_t hd_base = static_cast<int64_t>(h) * kAttnD + d4;
    const float4  km4     = *reinterpret_cast<const float4*>(k_mean + hd_base);
    const float4  vm4     = (v_mean != nullptr)
                                ? *reinterpret_cast<const float4*>(v_mean + hd_base)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4  vs4     = *reinterpret_cast<const float4*>(v_scale + hd_base);
    const float   inv_vs0 = 1.0f / vs4.x;
    const float   inv_vs1 = 1.0f / vs4.y;
    const float   inv_vs2 = 1.0f / vs4.z;
    const float   inv_vs3 = 1.0f / vs4.w;

    float kv_reg[2][4][4];
    float kc_sum0 = 0.0f, kc_sum1 = 0.0f, kc_sum2 = 0.0f, kc_sum3 = 0.0f;
    float v_sum0  = 0.0f, v_sum1  = 0.0f, v_sum2  = 0.0f, v_sum3  = 0.0f;
    float cmax    = 0.0f;

    #pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t k4 = pass * 8 + wave_id;
        float vf[4][4];
        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t r = k4 * 4 + j;
            if (r < valid_len) {
                const int32_t t_local = t0_local + r;
                const int64_t idx = static_cast<int64_t>(t_local) * row_stride + hd_base;
                const uint2 raw_k = *reinterpret_cast<const uint2*>(k_bf16 + idx);
                const uint2 raw_v = *reinterpret_cast<const uint2*>(v_bf16 + idx);
                const __hip_bfloat16* kp = reinterpret_cast<const __hip_bfloat16*>(&raw_k);
                const __hip_bfloat16* vp = reinterpret_cast<const __hip_bfloat16*>(&raw_v);
                const float k0 = static_cast<float>(kp[0]) - km4.x;
                const float k1 = static_cast<float>(kp[1]) - km4.y;
                const float k2 = static_cast<float>(kp[2]) - km4.z;
                const float k3 = static_cast<float>(kp[3]) - km4.w;
                const float v0 = static_cast<float>(vp[0]) - vm4.x;
                const float v1 = static_cast<float>(vp[1]) - vm4.y;
                const float v2 = static_cast<float>(vp[2]) - vm4.z;
                const float v3 = static_cast<float>(vp[3]) - vm4.w;
                kv_reg[pass][j][0] = k0;
                kv_reg[pass][j][1] = k1;
                kv_reg[pass][j][2] = k2;
                kv_reg[pass][j][3] = k3;
                cmax = fmaxf(cmax, fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
                if constexpr (WriteBlockStats) {
                    kc_sum0 += k0; kc_sum1 += k1; kc_sum2 += k2; kc_sum3 += k3;
                    v_sum0  += v0; v_sum1  += v1; v_sum2  += v2; v_sum3  += v3;
                }
                vf[j][0] = v0 * inv_vs0;
                vf[j][1] = v1 * inv_vs1;
                vf[j][2] = v2 * inv_vs2;
                vf[j][3] = v3 * inv_vs3;
            } else {
                kv_reg[pass][j][0] = 0.0f;
                kv_reg[pass][j][1] = 0.0f;
                kv_reg[pass][j][2] = 0.0f;
                kv_reg[pass][j][3] = 0.0f;
                vf[j][0] = 0.0f;
                vf[j][1] = 0.0f;
                vf[j][2] = 0.0f;
                vf[j][3] = 0.0f;
            }
        }
        #pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
            smem_vt[d4 + c][k4] = static_cast<uint32_t>(
                pack_4xf32_to_fp8_e4m3(vf[0][c], vf[1][c], vf[2][c], vf[3][c]));
        }
    }

    const float wmax = wave32_max_f32(cmax);
    if (lane == 0) {
        smem_wmax[wave_id] = wmax;
    }
    lds_barrier_gfx12();

    float bmax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
    bmax = fmaxf(bmax, fmaxf(fmaxf(smem_wmax[4], smem_wmax[5]), fmaxf(smem_wmax[6], smem_wmax[7])));
    const float ks = fmaxf(bmax / 127.0f, 1e-12f);
    const float inv_ks = 1.0f / ks;
    if (tid == 0) {
        k_scale[static_cast<size_t>(h) * NK + kb] = ks;
    }

    // Coalesced preswizzled uint32 write of K_i8 [H, NK*64, 128] directly from registers
    // Bit-identical to preswizzle_k_u4(r, c16, v_u4, out_pc) for each 16B chunk.
    const size_t k_base = (static_cast<size_t>(h) * NK + kb) * 64 * kAttnD;
    #pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t k4 = pass * 8 + wave_id;
        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t r = k4 * 4 + j;
            uint32_t packed = 0;
            if (r < valid_len) {
                packed =
                    (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(kv_reg[pass][j][0] * inv_ks)))      ) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(kv_reg[pass][j][1] * inv_ks))) <<  8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(kv_reg[pass][j][2] * inv_ks))) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(kv_reg[pass][j][3] * inv_ks))) << 24);
            }
#if defined(__gfx1100__)
            const int32_t out_lane = kAttnKvPreswizzled
                ? ((((lane >> 2) ^ (r & 7)) << 2) | (lane & 3))
                : lane;
#else
            const int32_t out_lane = kAttnKvPreswizzled
                ? ((((lane >> 2) ^ (r & 7)) << 2) | ((((lane >> 1) & 1) ^ ((r >> 3) & 1)) << 1) | (lane & 1))
                : lane;
#endif
            reinterpret_cast<uint32_t*>(k_i8 + k_base + static_cast<size_t>(r) * kAttnD)[out_lane] = packed;
        }
    }

    // Coalesced preswizzled 128-bit (uint4) write of V_T_fp8 [H, NK, 128, 64] (512 uint4 = 2 per thread)
    uint4* vt_dst_u4 = reinterpret_cast<uint4*>(
        v_t_fp8 + (static_cast<size_t>(h) * NK + kb) * (kAttnD * kAttnBc));
    #pragma unroll
    for (int32_t step = 0; step < 2; ++step) {
        const int32_t linear4 = step * 256 + tid;
        const int32_t d_out   = linear4 >> 2;
        const int32_t c16     = linear4 & 3;
        const int32_t k4_base = c16 * 4;
        const uint4 raw_u4 = make_uint4(
            smem_vt[d_out][k4_base + 0],
            smem_vt[d_out][k4_base + 1],
            smem_vt[d_out][k4_base + 2],
            smem_vt[d_out][k4_base + 3]);
        int32_t out_pc = c16;
        const uint4 sw_u4 = kAttnKvPreswizzled
            ? preswizzle_vt_u4(d_out, c16, raw_u4, out_pc)
            : raw_u4;
        vt_dst_u4[d_out * 4 + out_pc] = sw_u4;
    }

    if constexpr (WriteBlockStats) {
        lds_barrier_gfx12();
        float (*smem_stat)[128] = reinterpret_cast<float (*)[128]>(&smem_vt[0][0]);
        smem_stat[wave_id][d4 + 0] = kc_sum0;
        smem_stat[wave_id][d4 + 1] = kc_sum1;
        smem_stat[wave_id][d4 + 2] = kc_sum2;
        smem_stat[wave_id][d4 + 3] = kc_sum3;
        lds_barrier_gfx12();
        const size_t blk_off = (static_cast<size_t>(h) * NK + kb) * kAttnD + tid;
        if (tid < 128) {
            float total_k = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) total_k += smem_stat[w][tid];
            const float inv_len = (valid_len > 0) ? (1.0f / static_cast<float>(valid_len)) : 0.0f;
            k_blk_mean[blk_off] = total_k * inv_len;
        }
        lds_barrier_gfx12();
        smem_stat[wave_id][d4 + 0] = v_sum0;
        smem_stat[wave_id][d4 + 1] = v_sum1;
        smem_stat[wave_id][d4 + 2] = v_sum2;
        smem_stat[wave_id][d4 + 3] = v_sum3;
        lds_barrier_gfx12();
        if (tid < 128) {
            float total_v = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) total_v += smem_stat[w][tid];
            v_blk_sum[blk_off] = total_v;
        }
    }
}

void launch_attn_preprocess(
    const AttnQKVDesc& qkv,
    const AttnWorkspacePtrs& ws,
    int32_t S, int32_t H, int32_t D,
    bool write_block_stats,
    hipStream_t stream,
    int32_t q_row_start,
    bool skip_kv_stats,
    bool skip_q,
    bool smooth_v) {
    if (S <= 0 || H <= 0 || D <= 0) return;
    const int32_t nq = (S + kAttnBr - 1) / kAttnBr;
    const int32_t qb_start = q_row_start / kAttnBr;
    const int32_t nq_act = nq - qb_start;

    if (!skip_kv_stats) {
        dim3 pstats_grid(static_cast<uint32_t>(kStatChunks), static_cast<uint32_t>(H), 1);
        attn_kv_partial_stats_kernel<<<pstats_grid, 256, 0, stream>>>(
            qkv.k, qkv.v, qkv.row_stride_elems,
            ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
            S, H, 0, kStatChunks);
    }

    dim3 rstats_grid(static_cast<uint32_t>(H), 1, 1);
    attn_kv_reduce_stats_kernel<<<rstats_grid, 128, 0, stream>>>(
        ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
        ws.k_mean, ws.v_mean, ws.v_scale, S, H, kStatChunks, smooth_v);

    dim3 q_grid(static_cast<uint32_t>(std::max(0, nq_act)), static_cast<uint32_t>(H), 1);
    dim3 kv_grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(H), 1);
    const float* v_mean_ptr = smooth_v ? ws.v_mean : nullptr;
    if (write_block_stats) {
        if (!skip_q && nq_act > 0) {
            attn_preprocess_q_kernel<true><<<q_grid, 256, 0, stream>>>(
                qkv.q, qkv.row_stride_elems, ws.q_i8, ws.q_scale, ws.q_blk_mean, S, nq, qb_start);
        }
        attn_preprocess_kv_kernel<true><<<kv_grid, 256, 0, stream>>>(
            qkv.k, qkv.v, qkv.row_stride_elems, ws.k_mean, v_mean_ptr, ws.v_scale,
            ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.k_blk_mean, ws.v_blk_sum, S, S, nq, 0);
    } else {
        if (!skip_q && nq_act > 0) {
            attn_preprocess_q_kernel<false><<<q_grid, 256, 0, stream>>>(
                qkv.q, qkv.row_stride_elems, ws.q_i8, ws.q_scale, nullptr, S, nq, qb_start);
        }
        attn_preprocess_kv_kernel<false><<<kv_grid, 256, 0, stream>>>(
            qkv.k, qkv.v, qkv.row_stride_elems, ws.k_mean, v_mean_ptr, ws.v_scale,
            ws.k_i8, ws.k_scale, ws.v_t_fp8, nullptr, nullptr, S, S, nq, 0);
    }
}

void launch_attn_preprocess_q_only(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t H,
    bool write_block_stats,
    hipStream_t stream) {
    if (S_q <= 0 || H <= 0 || !q_bf16) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    dim3 q_grid(static_cast<uint32_t>(nq), static_cast<uint32_t>(H), 1);
    if (write_block_stats) {
        attn_preprocess_q_kernel<true><<<q_grid, 256, 0, stream>>>(
            q_bf16, q_row_stride_elems, ws.q_i8, ws.q_scale, ws.q_blk_mean, S_q, nq, 0);
    } else {
        attn_preprocess_q_kernel<false><<<q_grid, 256, 0, stream>>>(
            q_bf16, q_row_stride_elems, ws.q_i8, ws.q_scale, nullptr, S_q, nq, 0);
    }
}

// Main gfx1201 Wave32 WMMA Dense Attention Kernel (v0.5.0 K1 v2: 100% lossless, VGPR <= 192)
// D=128, Br=128, Bc=64, 8 Wave32s/CTA (256 threads), 32 KiB double-buffered preswizzled LDS
// unioned with 32 KiB coalesced BF16x8 epilogue (4 CTAs/WGP = 8 waves/SIMD32 on 128 KiB WGP LDS).
// 16-CTA clustered lockstep diagonal ring sweep + exact -24.0f (log2) 0-ULP early-out + Smooth-V epilogue.
template <bool Aligned64>
__global__
#if defined(__gfx1100__)
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#endif
void attn_dense_wmma_kernel(
    const int8_t*  __restrict__ q_i8,
    const float*   __restrict__ q_scale,
    const int8_t*  __restrict__ k_i8,
    const float*   __restrict__ k_scale,
    const uint8_t* __restrict__ v_t_fp8,
    const float*   __restrict__ v_scale,
    const float*   __restrict__ v_mean,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t NQ, int32_t NK,
    float attn_scale, int32_t q_row_start) {
    union alignas(16) SharedDense32K {
        struct {
            uint4 smem_k[2][64][8];   // 16,384 B
#if defined(__gfx1100__)
            uint4 smem_vt_f16[128][8]; // 16,384 B (cooperative int8->FP16 unpacked V^T, 0-perm PV)
#else
            uint4 smem_vt[2][128][4]; // 16,384 B
#endif
        } main;
        uint4 epilogue[8][16][16];    // 8 waves * 16 rows * 16 uint4 (128 bf16) = 32,768 B
    };
    __shared__ SharedDense32K sm;
    auto& smem_k  = sm.main.smem_k;
#if defined(__gfx1100__)
    auto& smem_vt_f16 = sm.main.smem_vt_f16;
#else
    auto& smem_vt = sm.main.smem_vt;
#endif

    const int32_t qb128   = (q_row_start >> 7) + static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;   // 0..7
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;  // 0..1
    const int32_t idx16   = lane & 15;  // 0..15

    const size_t q_s_pad = static_cast<size_t>(NQ) * 64;
    const size_t k_s_pad = static_cast<size_t>(NK) * 64;
    const int32_t q_global  = qb128 * 128 + wave_id * 16 + idx16;
    const int32_t q_clamped = (q_global < S_q) ? q_global : (S_q - 1);

#if defined(__gfx1100__)
    // RDNA3 (gfx1100): INT8 QK^T + cooperative-unpack FP16 smem_vt_f16 -> zero-perm FP16 PV WMMA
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
    float neg_m = 1e20f;
    float l_i   = 0.0f;

    const int8_t*  k_head_base  = k_i8    + static_cast<size_t>(h) * k_s_pad * kAttnD;
    const float*   ks_head_base = k_scale + static_cast<size_t>(h) * NK;
    const uint8_t* vt_head_base = v_t_fp8 + static_cast<size_t>(h) * NK * (kAttnD * kAttnBc);

    // Prologue: load kb = 0 into smem_k[0] and cooperatively unpack V^T into smem_vt_f16
    {
        const uint4* k_src4  = reinterpret_cast<const uint4*>(k_head_base);
        const uint4* vt_src4 = reinterpret_cast<const uint4*>(vt_head_base);
        store_k_lds(smem_k[0],  tid >> 3,        tid & 7, k_src4[tid]);
        store_k_lds(smem_k[0], (tid + 256) >> 3, tid & 7, k_src4[tid + 256]);
        store_vt_f16_lds_gfx11(smem_vt_f16,  tid >> 2,        tid & 3, vt_src4[tid]);
        store_vt_f16_lds_gfx11(smem_vt_f16, (tid + 256) >> 2, tid & 3, vt_src4[tid + 256]);
    }
    float s_scale = q_row_scale_log2e * ks_head_base[0];
    lds_barrier_gfx12();

    const uint8_t* smem_k_u8      = reinterpret_cast<const uint8_t*>(&smem_k[0][0][0]);
    const uint8_t* smem_vt_f16_u8 = reinterpret_cast<const uint8_t*>(&smem_vt_f16[0][0]);
    const uint32_t sw_k           = static_cast<uint32_t>(idx16 & 7);
    const uint32_t k_row_off      = static_cast<uint32_t>(idx16 * 128);
    const uint32_t vt_row_off     = static_cast<uint32_t>(idx16 * 128);

    auto run_qk_pair = [&](const uint8_t* k_stage_ptr, int32_t ks_base, i32x8& acc0, i32x8& acc1) __attribute__((always_inline)) {
        const uint8_t* kp = k_stage_ptr + static_cast<uint32_t>(ks_base * 2048);
        r9700::arch::i32x4 a_k0 = load_k_lds_off_gfx11(kp, k_row_off + ((0u ^ sw_k) << 4));
        r9700::arch::i32x4 a_k1 = load_k_lds_off_gfx11(kp, k_row_off + ((0u ^ sw_k) << 4) + 2048u);
        #pragma unroll
        for (int32_t ds = 0; ds < 7; ++ds) {
            const uint32_t nxt_off = k_row_off + ((static_cast<uint32_t>(ds + 1) ^ sw_k) << 4);
            const r9700::arch::i32x4 nxt_k0 = load_k_lds_off_gfx11(kp, nxt_off);
            const r9700::arch::i32x4 nxt_k1 = load_k_lds_off_gfx11(kp, nxt_off + 2048u);
            acc0 = r9700::arch::wmma_i32_16x16x16_iu8(a_k0, q_reg[ds], acc0);
            acc1 = r9700::arch::wmma_i32_16x16x16_iu8(a_k1, q_reg[ds], acc1);
            a_k0 = nxt_k0;
            a_k1 = nxt_k1;
        }
        acc0 = r9700::arch::wmma_i32_16x16x16_iu8(a_k0, q_reg[7], acc0);
        acc1 = r9700::arch::wmma_i32_16x16x16_iu8(a_k1, q_reg[7], acc1);
    };

    auto run_pv_ks_with_next_exp = [&](int32_t ks, const r9700::arch::f16x16& p_f16,
                                       const i32x8* next_acc, float* nq,
                                       float& p_sum_local) __attribute__((always_inline)) {
        const uint32_t off_lo = vt_row_off + ((static_cast<uint32_t>(ks * 2 + 0) ^ sw_k) << 4);
        const uint32_t off_hi = vt_row_off + ((static_cast<uint32_t>(ks * 2 + 1) ^ sw_k) << 4);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            const uint32_t d_off = static_cast<uint32_t>(dt * 2048);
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
            const uint32_t d_off = static_cast<uint32_t>(dt * 2048);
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

    auto run_pair_full = [&](const uint8_t* k_stage_ptr, int32_t ks_base) __attribute__((always_inline)) {
        i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        run_qk_pair(k_stage_ptr, ks_base, acc0, acc1);

        int32_t m_i32 = acc0[0];
        #pragma unroll
        for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc0[r]);
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc1[r]);
        const int32_t m_i32_wave = max(m_i32, swap_half_wave32_i32(m_i32));
        const float   m_pair     = static_cast<float>(m_i32_wave) * s_scale;
        if (!wave32_any((l_i <= 0.0f) || ((m_pair - m_i) >= kPvTauLog2))) {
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
        run_pv_ks_with_next_exp(ks_base + 0, p_f16, &acc1, p, p_sum_local);

        p_f16 = pack_prob8_to_f16x16_gfx11(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], half);
        run_pv_ks_with_next_exp(ks_base + 1, p_f16, nullptr, p, p_sum_local);

        l_i += p_sum_local + swap_half_wave32(p_sum_local);
    };

    const int32_t full_nk = S_kv >> 6;

    for (int32_t kb = 0; kb < full_nk; ++kb) {
        const int32_t  cur         = kb & 1;
        const int32_t  nxt         = cur ^ 1;
        const uint32_t stage_bytes = static_cast<uint32_t>(cur) << 13;
        const bool     has_next    = (kb + 1 < NK);
        const int32_t  pf_kb       = has_next ? (kb + 1) : kb;

        const uint4* next_k4 = reinterpret_cast<const uint4*>(
            k_head_base + static_cast<size_t>(pf_kb) * (64 * kAttnD));
        const uint4 pf_k0 = next_k4[tid];
        const uint4 pf_k1 = next_k4[tid + 256];

        const uint8_t* k_stage_ptr = smem_k_u8 + stage_bytes;
        run_pair_full(k_stage_ptr, 0);

        if (has_next) {
            store_k_lds(smem_k[nxt],  tid >> 3,        tid & 7, pf_k0);
            store_k_lds(smem_k[nxt], (tid + 256) >> 3, tid & 7, pf_k1);
        }
        const uint4* next_vt4 = reinterpret_cast<const uint4*>(
            vt_head_base + static_cast<size_t>(pf_kb) * (kAttnD * kAttnBc));
        const uint4 pf_vt0  = next_vt4[tid];
        const uint4 pf_vt1  = next_vt4[tid + 256];
        const float next_ks = ks_head_base[pf_kb];

        run_pair_full(k_stage_ptr, 2);

        if (has_next) {
            lds_barrier_gfx12();
            store_vt_f16_lds_gfx11(smem_vt_f16,  tid >> 2,        tid & 3, pf_vt0);
            store_vt_f16_lds_gfx11(smem_vt_f16, (tid + 256) >> 2, tid & 3, pf_vt1);
            s_scale = q_row_scale_log2e * next_ks;
            lds_barrier_gfx12();
        }
    }

    if constexpr (!Aligned64) {
      if (full_nk < NK) {
        const int32_t kb    = full_nk;
        const int32_t cur   = kb & 1;
        const int32_t kb_t0 = kb * 64;
        float s_f32[4][8];
        float m_local = -1e30f;
        #pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
            i32x8 s_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int32_t ds = 0; ds < 8; ++ds) {
                const r9700::arch::i32x4 a_k = load_k_lds_gfx11(smem_k[cur], ks, idx16, ds);
                s_i32 = r9700::arch::wmma_i32_16x16x16_iu8(a_k, q_reg[ds], s_i32);
            }
            const int32_t k_sub_base = kb_t0 + ks * 16;
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t k_global = k_sub_base + 2 * r + half;
                const float sv = (k_global < S_kv)
                                     ? (static_cast<float>(s_i32[r]) * s_scale)
                                     : -1e30f;
                s_f32[ks][r] = sv;
                m_local = fmaxf(m_local, sv);
            }
        }
        const float m_blk = fmaxf(m_local, swap_half_wave32(m_local));
        if (m_blk > m_i) {
            const float alpha = __builtin_amdgcn_exp2f(m_i - m_blk);
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                o_acc[dt] *= alpha;
            }
            m_i = m_blk;
        }
        const float m_ref = fmaxf(m_i, -1e20f);
        float p_sum_local = 0.0f;
        #pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
            const int32_t k_sub_base = kb_t0 + ks * 16;
            const float p0 = (k_sub_base +  0 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][0] - m_ref) : 0.0f;
            const float p1 = (k_sub_base +  2 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][1] - m_ref) : 0.0f;
            const float p2 = (k_sub_base +  4 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][2] - m_ref) : 0.0f;
            const float p3 = (k_sub_base +  6 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][3] - m_ref) : 0.0f;
            const float p4 = (k_sub_base +  8 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][4] - m_ref) : 0.0f;
            const float p5 = (k_sub_base + 10 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][5] - m_ref) : 0.0f;
            const float p6 = (k_sub_base + 12 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][6] - m_ref) : 0.0f;
            const float p7 = (k_sub_base + 14 + half < S_kv) ? __builtin_amdgcn_exp2f(s_f32[ks][7] - m_ref) : 0.0f;
            p_sum_local += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
            const r9700::arch::f16x16 p_f16 = pack_prob8_to_f16x16_gfx11(p0, p1, p2, p3, p4, p5, p6, p7, half);
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                const r9700::arch::f16x16 a_vt = load_vt_f16_lds_gfx11(smem_vt_f16, dt, idx16, ks);
                o_acc[dt] = r9700::arch::wmma_f32_16x16x16_f16(a_vt, p_f16, o_acc[dt]);
            }
        }
        l_i += p_sum_local + swap_half_wave32(p_sum_local);
      }
    }

    lds_barrier_gfx12();
    {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const float* vs_ptr = v_scale + static_cast<size_t>(h) * kAttnD;
        const float* vm_ptr = (v_mean != nullptr) ? (v_mean + static_cast<size_t>(h) * kAttnD) : nullptr;
        const int32_t row_sw = idx16 & 7;

        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            float vals[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                const int32_t d = dt * 16 + 2 * r + half;
                const float vm  = vm_ptr ? vm_ptr[d] : 0.0f;
                vals[r] = __builtin_fmaf(o_acc[dt][r] * inv_denom, vs_ptr[d], vm);
            }
            const uint32_t u0 = pack_2xf32_to_bf16_u32(vals[0], vals[1]);
            const uint32_t u1 = pack_2xf32_to_bf16_u32(vals[2], vals[3]);
            const uint32_t u2 = pack_2xf32_to_bf16_u32(vals[4], vals[5]);
            const uint32_t u3 = pack_2xf32_to_bf16_u32(vals[6], vals[7]);
            const uint4 pk = deinterleave_8xu16_to_u4_gfx11(u0, u1, u2, u3, half);
            sm.epilogue[wave_id][idx16][(dt * 2 + half) ^ row_sw] = pk;
        }
        wave_lds_fence_gfx12();

        const int32_t st_half = lane >> 4;
        const int32_t st_col8 = lane & 15;
        const int32_t wave_q0 = qb128 * 128 + wave_id * 16;
        #pragma unroll
        for (int32_t ri = 0; ri < 8; ++ri) {
            const int32_t r     = ri * 2 + st_half;
            const int32_t q_out = wave_q0 + r;
            if (q_out >= q_row_start && q_out < S_q) {
                const uint4 v = sm.epilogue[wave_id][r][st_col8 ^ (r & 7)];
                *reinterpret_cast<uint4*>(
                    out_bf16 + (static_cast<size_t>(q_out) * H + h) * kAttnD + st_col8 * 8) = v;
            }
        }
    }
#else
    // Preload Q_wave [16, 128] into persistent registers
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
    float neg_m_shifted = 8.0f - (-1e20f);
    float l_i = 0.0f;

    const int8_t*  k_head_base  = k_i8    + static_cast<size_t>(h) * k_s_pad * kAttnD;
    const float*   ks_head_base = k_scale + static_cast<size_t>(h) * NK;
    const uint8_t* vt_head_base = v_t_fp8 + static_cast<size_t>(h) * NK * (kAttnD * kAttnBc);

    // Prologue: load kb = 0 into stage 0
    {
        const uint4* k_src4  = reinterpret_cast<const uint4*>(k_head_base);
        const uint4* vt_src4 = reinterpret_cast<const uint4*>(vt_head_base);
        store_k_lds(smem_k[0],  tid >> 3,        tid & 7, k_src4[tid]);
        store_k_lds(smem_k[0], (tid + 256) >> 3, tid & 7, k_src4[tid + 256]);
        store_vt_lds(smem_vt[0],  tid >> 2,        tid & 3, vt_src4[tid]);
        store_vt_lds(smem_vt[0], (tid + 256) >> 2, tid & 3, vt_src4[tid + 256]);
    }
    float s_scale = q_row_scale_log2e * ks_head_base[0];
    lds_barrier_gfx12();

    const uint8_t* smem_k_u8  = reinterpret_cast<const uint8_t*>(&smem_k[0][0][0]);
    const uint8_t* smem_vt_u8 = reinterpret_cast<const uint8_t*>(&smem_vt[0][0][0]);
    const uint32_t sw_k       = static_cast<uint32_t>(idx16 & 7);
    const uint32_t ph_k       = static_cast<uint32_t>(half ^ ((idx16 >> 3) & 1));
    const uint32_t k_row_off  = static_cast<uint32_t>(idx16 * 128) + ph_k * 8u;
    const uint32_t sw_vt      = static_cast<uint32_t>((idx16 >> 1) & 3);
    const uint32_t vt_row_off = static_cast<uint32_t>(idx16 * 64) + ph_k * 8u;

    auto run_pair_full = [&](uint32_t stage_bytes, int32_t ks_base) __attribute__((always_inline)) {
        i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t* k_stage_ptr  = smem_k_u8  + stage_bytes + static_cast<uint32_t>(ks_base * 2048);
        const uint8_t* vt_stage_ptr = smem_vt_u8 + stage_bytes;
        #pragma unroll
        for (int32_t ds = 0; ds < 8; ++ds) {
            const uint32_t off = k_row_off + ((static_cast<uint32_t>(ds) ^ sw_k) << 4);
            i32x2 a_k0 = lds_load_b64_off(k_stage_ptr, off);
            i32x2 a_k1 = lds_load_b64_off(k_stage_ptr, off + 2048u);
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a_k0, true, q_reg[ds], acc0, false);
            acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a_k1, true, q_reg[ds], acc1, false);
        }
        int32_t m_i32 = acc0[0];
        #pragma unroll
        for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc0[r]);
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc1[r]);
        const int32_t m_i32_wave = max(m_i32, swap_half_wave32_i32(m_i32));
        const float   m_pair     = static_cast<float>(m_i32_wave) * s_scale;
        if (!wave32_any((l_i <= 0.0f) || ((m_pair - m_i) >= kPvTauLog2))) {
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

        // Interleave sub=0 P*V WMMAs (Matrix pipe) with sub=1 exp2f (SFU pipe)
        const uint32_t vt_off0 = vt_row_off + ((static_cast<uint32_t>(ks_base + 0) ^ sw_vt) << 4);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            i32x2 a_vt = lds_load_b64_off(vt_stage_ptr, vt_off0 + static_cast<uint32_t>(dt * 1024));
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
            i32x2 a_vt = lds_load_b64_off(vt_stage_ptr, vt_off0 + static_cast<uint32_t>(dt * 1024));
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
            i32x2 a_vt = lds_load_b64_off(vt_stage_ptr, vt_off1 + static_cast<uint32_t>(dt * 1024));
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                a_vt, p_fp8_1, o_acc[dt]);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int32_t dt = 4; dt < 8; ++dt) {
            i32x2 a_vt = lds_load_b64_off(vt_stage_ptr, vt_off1 + static_cast<uint32_t>(dt * 1024));
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                a_vt, p_fp8_1, o_acc[dt]);
        }
    };

    const int32_t full_nk = S_kv >> 6;

    // Fast main loop over full 64-token KV blocks (branchless clamped VMEM prefetch overlapped with WMMA)
    for (int32_t kb = 0; kb < full_nk; ++kb) {
        const int32_t  cur         = kb & 1;
        const int32_t  nxt         = cur ^ 1;
        const uint32_t stage_bytes = static_cast<uint32_t>(cur) << 13;
        const bool     has_next    = (kb + 1 < NK);
        const int32_t  pf_kb       = has_next ? (kb + 1) : kb;

        const uint4* next_k4 = reinterpret_cast<const uint4*>(
            k_head_base + static_cast<size_t>(pf_kb) * (64 * kAttnD));
        const uint4 pf_k0 = next_k4[tid];
        const uint4 pf_k1 = next_k4[tid + 256];
        __builtin_amdgcn_sched_barrier(0);

        // Pair 0 (ks = 0, 1): 32 WMMAs overlap with next_k global load
        run_pair_full(stage_bytes, 0);

        __builtin_amdgcn_sched_barrier(0);
        if (has_next) {
            store_k_lds(smem_k[nxt],  tid >> 3,        tid & 7, pf_k0);
            store_k_lds(smem_k[nxt], (tid + 256) >> 3, tid & 7, pf_k1);
        }
        const uint4* next_vt4 = reinterpret_cast<const uint4*>(
            vt_head_base + static_cast<size_t>(pf_kb) * (kAttnD * kAttnBc));
        const uint4 pf_vt0  = next_vt4[tid];
        const uint4 pf_vt1  = next_vt4[tid + 256];
        const float next_ks = ks_head_base[pf_kb];
        __builtin_amdgcn_sched_barrier(0);

        // Pair 1 (ks = 2, 3): 32 WMMAs overlap with next_vt global load
        run_pair_full(stage_bytes, 2);

        __builtin_amdgcn_sched_barrier(0);
        if (has_next) {
            store_vt_lds(smem_vt[nxt],  tid >> 2,        tid & 3, pf_vt0);
            store_vt_lds(smem_vt[nxt], (tid + 256) >> 2, tid & 3, pf_vt1);
            s_scale = q_row_scale_log2e * next_ks;
            lds_barrier_gfx12();
        }
    }

    // Optional masked tail KV block when S_kv is not a multiple of 64
    if constexpr (!Aligned64) {
      if (full_nk < NK) {
        const int32_t kb    = full_nk;
        const int32_t cur   = kb & 1;
        const int32_t kb_t0 = kb * 64;
        for (int32_t pair = 0; pair < 2; ++pair) {
            float s_f32[2][8];
            float m_local = -1e30f;
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                const int32_t ks = pair * 2 + sub;
                i32x8 s_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int32_t ds = 0; ds < 8; ++ds) {
                    i32x2 a_k = load_k_lds(smem_k[cur], ks, idx16, ds, half);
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
                float p0 = __builtin_amdgcn_exp2f(s_f32[sub][0] - m_shifted);
                float p1 = __builtin_amdgcn_exp2f(s_f32[sub][1] - m_shifted);
                float p2 = __builtin_amdgcn_exp2f(s_f32[sub][2] - m_shifted);
                float p3 = __builtin_amdgcn_exp2f(s_f32[sub][3] - m_shifted);
                p_sum_local += (p0 + p1) + (p2 + p3);
                p_fp8[sub][0] = pack_4xf32_prob_to_fp8_e4m3(p0, p1, p2, p3);

                float p4 = __builtin_amdgcn_exp2f(s_f32[sub][4] - m_shifted);
                float p5 = __builtin_amdgcn_exp2f(s_f32[sub][5] - m_shifted);
                float p6 = __builtin_amdgcn_exp2f(s_f32[sub][6] - m_shifted);
                float p7 = __builtin_amdgcn_exp2f(s_f32[sub][7] - m_shifted);
                p_sum_local += (p4 + p5) + (p6 + p7);
                p_fp8[sub][1] = pack_4xf32_prob_to_fp8_e4m3(p4, p5, p6, p7);
            }
            l_i += p_sum_local + swap_half_wave32(p_sum_local);
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                const int32_t ks = pair * 2 + sub;
                #pragma unroll
                for (int32_t dt = 0; dt < 8; ++dt) {
                    i32x2 a_vt = load_vt_lds(smem_vt[cur], dt, idx16, ks, half);
                    o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        a_vt, p_fp8[sub], o_acc[dt]);
                }
            }
        }
      }
    }

    // LDS-Coalesced BF16x8 Epilogue (0 B extra LDS, 0 v_mov_b16_e32, 100% L2 sector coalescing)
    // Ensure all 8 waves finished reading smem_k/smem_vt before reusing the 32 KiB union as epilogue.
    lds_barrier_gfx12();
    {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const float* vs_ptr = v_scale + static_cast<size_t>(h) * kAttnD;
        const float* vm_ptr = (v_mean != nullptr) ? (v_mean + static_cast<size_t>(h) * kAttnD) : nullptr;
        const int32_t row_sw = idx16 & 7;

        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            const float4 vs0 = *reinterpret_cast<const float4*>(vs_ptr + d_base);
            const float4 vs1 = *reinterpret_cast<const float4*>(vs_ptr + d_base + 4);
            const float4 vm0 = vm_ptr ? *reinterpret_cast<const float4*>(vm_ptr + d_base)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 vm1 = vm_ptr ? *reinterpret_cast<const float4*>(vm_ptr + d_base + 4)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint4 pk = pack_8xf32_to_bf16_u4(
                __builtin_fmaf(o_acc[dt][0], vs0.x * inv_denom, vm0.x),
                __builtin_fmaf(o_acc[dt][1], vs0.y * inv_denom, vm0.y),
                __builtin_fmaf(o_acc[dt][2], vs0.z * inv_denom, vm0.z),
                __builtin_fmaf(o_acc[dt][3], vs0.w * inv_denom, vm0.w),
                __builtin_fmaf(o_acc[dt][4], vs1.x * inv_denom, vm1.x),
                __builtin_fmaf(o_acc[dt][5], vs1.y * inv_denom, vm1.y),
                __builtin_fmaf(o_acc[dt][6], vs1.z * inv_denom, vm1.z),
                __builtin_fmaf(o_acc[dt][7], vs1.w * inv_denom, vm1.w));
            sm.epilogue[wave_id][idx16][(dt * 2 + half) ^ row_sw] = pk;
        }
        wave_lds_fence_gfx12();

        const int32_t st_half = lane >> 4; // 0..1 (2 rows per iter)
        const int32_t st_col8 = lane & 15; // 0..15 (16 x uint4 = 256 B contiguous per row)
        const int32_t wave_q0 = qb128 * 128 + wave_id * 16;
        #pragma unroll
        for (int32_t ri = 0; ri < 8; ++ri) {
            const int32_t r     = ri * 2 + st_half;
            const int32_t q_out = wave_q0 + r;
            if (q_out >= q_row_start && q_out < S_q) {
                const uint4 v = sm.epilogue[wave_id][r][st_col8 ^ (r & 7)];
                *reinterpret_cast<uint4*>(
                    out_bf16 + (static_cast<size_t>(q_out) * H + h) * kAttnD + st_col8 * 8) = v;
            }
        }
    }
#endif
}

void launch_attn_dense_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start,
    int32_t S_kv_override) {
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S) return;
    const int32_t S_kv = (S_kv_override > 0) ? S_kv_override : S;
    if (S_kv <= 0) return;
    const int32_t nq          = (S + kAttnBr - 1) / kAttnBr;
    const int32_t nk          = (S_kv + kAttnBc - 1) / kAttnBc;
    const int32_t qb128_start = q_start / 128;
    const int32_t nq128_act   = ((S + 127) / 128) - qb128_start;
    if (nq128_act <= 0) return;
    dim3 grid(static_cast<uint32_t>(nq128_act), static_cast<uint32_t>(H), 1);
    if ((S_kv & 63) == 0) {
        attn_dense_wmma_kernel<true><<<grid, 256, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale, ws.v_mean,
            out_bf16, S, S_kv, H, nq, nk, scale, q_start);
    } else {
        attn_dense_wmma_kernel<false><<<grid, 256, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale, ws.v_mean,
            out_bf16, S, S_kv, H, nq, nk, scale, q_start);
    }
}

} // namespace attn_detail

size_t attn_workspace_bytes(int32_t S, int32_t H, int32_t D, bool sparse, int32_t exact_stride_cap) {
    if (S <= 0 || H <= 0 || D <= 0) return 0;
    return attn_detail::bind_attn_workspace(nullptr, S, H, D, sparse, exact_stride_cap).total_bytes;
}

size_t attn_kv_workspace_bytes(int32_t S_kv, int32_t H, int32_t D, bool sparse) {
    if (S_kv <= 0 || H <= 0 || D <= 0) return 0;
    return attn_detail::bind_attn_kv_workspace(nullptr, S_kv, H, D, sparse).total_bytes;
}

size_t attn_q_chunk_workspace_bytes(
    int32_t max_q_rows, int32_t S_kv, int32_t H, int32_t D, bool sparse, int32_t exact_stride_cap) {
    if (max_q_rows <= 0 || S_kv <= 0 || H <= 0 || D <= 0) return 0;
    attn_detail::AttnWorkspacePtrs dummy_kv{};
    return attn_detail::bind_attn_q_chunk_workspace(
        nullptr, dummy_kv, max_q_rows, S_kv, H, D, sparse, exact_stride_cap).total_bytes;
}

void launch_attn_dense_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16,
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    int32_t q_row_start,
    const SparkExecOpts* exec_opts) {
    if (S <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    const bool skip_q        = (exec_opts != nullptr) && exec_opts->q_already_quantized;
    const bool skip_kv_stats = (exec_opts != nullptr) && exec_opts->kv_stats_ready;
    const bool smooth_v      = (exec_opts != nullptr) ? exec_opts->smooth_v : true;
    if (!workspace || !out_bf16 || !qkv.k || !qkv.v || (!skip_q && !qkv.q)) return;
    if (qkv.row_stride_elems < static_cast<int64_t>(H) * D || (qkv.row_stride_elems & 7) != 0) return;
    if (((reinterpret_cast<uintptr_t>(workspace) |
          reinterpret_cast<uintptr_t>(out_bf16) |
          reinterpret_cast<uintptr_t>(qkv.k) |
          reinterpret_cast<uintptr_t>(qkv.v)) & 15ULL) != 0ULL ||
        (!skip_q && (reinterpret_cast<uintptr_t>(qkv.q) & 7ULL) != 0ULL)) {
        return;
    }
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S) return;
    const int32_t q_prep_start = (q_start / 128) * 128;
    auto ws = attn_detail::bind_attn_workspace(workspace, S, H, D, false);
    attn_detail::launch_attn_preprocess(
        qkv, ws, S, H, D, false, stream, q_prep_start, skip_kv_stats, skip_q, smooth_v);
    if (!smooth_v) ws.v_mean = nullptr;
    attn_detail::launch_attn_dense_wmma_main(ws, out_bf16, S, H, scale, stream, q_start, S);
}

void launch_attn_kv_stats_chunk(
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    int64_t row_stride_elems,
    void* kv_workspace,
    int32_t chunk_rows, int32_t H, int32_t D,
    int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream) {
    if (chunk_rows < 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!kv_workspace) return;
    if (stat_slot_base < 0 || stat_slots_per_chunk <= 0 ||
        stat_slot_base + stat_slots_per_chunk > attn_detail::kStatChunks) {
        return;
    }
    if (chunk_rows > 0) {
        if (!k_bf16 || !v_bf16) return;
        if (row_stride_elems < static_cast<int64_t>(H) * D || (row_stride_elems & 7) != 0) return;
        if (((reinterpret_cast<uintptr_t>(kv_workspace) |
              reinterpret_cast<uintptr_t>(k_bf16) |
              reinterpret_cast<uintptr_t>(v_bf16)) & 15ULL) != 0ULL) {
            return;
        }
    } else if ((reinterpret_cast<uintptr_t>(kv_workspace) & 15ULL) != 0ULL) {
        return;
    }
    auto ws = attn_detail::bind_attn_kv_workspace(kv_workspace, attn_detail::kAttnBc, H, D, false);
    dim3 grid(static_cast<uint32_t>(stat_slots_per_chunk), static_cast<uint32_t>(H), 1);
    attn_detail::attn_kv_partial_stats_kernel<<<grid, 256, 0, stream>>>(
        k_bf16, v_bf16, row_stride_elems,
        ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
        chunk_rows, H, stat_slot_base, stat_slots_per_chunk);
}

void launch_attn_kv_reduce_stats(
    void* kv_workspace,
    int32_t S_kv, int32_t H, int32_t D,
    int32_t total_stat_slots,
    hipStream_t stream,
    bool smooth_v) {
    if (S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!kv_workspace || (reinterpret_cast<uintptr_t>(kv_workspace) & 15ULL) != 0ULL) return;
    if (total_stat_slots <= 0 || total_stat_slots > attn_detail::kStatChunks) return;
    auto ws = attn_detail::bind_attn_kv_workspace(kv_workspace, S_kv, H, D, false);
    dim3 grid(static_cast<uint32_t>(H), 1, 1);
    attn_detail::attn_kv_reduce_stats_kernel<<<grid, 128, 0, stream>>>(
        ws.partial_ksum, ws.partial_vsum, ws.partial_vmax, ws.partial_vmin,
        ws.k_mean, ws.v_mean, ws.v_scale,
        S_kv, H, total_stat_slots, smooth_v);
}

void launch_attn_preprocess_kv_chunk(
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    int64_t row_stride_elems,
    void* kv_workspace,
    int32_t chunk_rows, int32_t S_kv, int32_t H, int32_t D,
    int32_t kv_row_start, bool write_block_stats,
    hipStream_t stream) {
    if (chunk_rows <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (kv_row_start < 0 || (kv_row_start & 63) != 0 || kv_row_start >= S_kv) return;
    if (!kv_workspace || !k_bf16 || !v_bf16) return;
    if (row_stride_elems < static_cast<int64_t>(H) * D || (row_stride_elems & 3) != 0) return;
    if ((reinterpret_cast<uintptr_t>(kv_workspace) & 15ULL) != 0ULL ||
        ((reinterpret_cast<uintptr_t>(k_bf16) | reinterpret_cast<uintptr_t>(v_bf16)) & 7ULL) != 0ULL) {
        return;
    }
    const int32_t nk_total = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    const int32_t kb_base  = kv_row_start / attn_detail::kAttnBc;
    const int32_t eff_rows = std::min(chunk_rows, S_kv - kv_row_start);
    const int32_t nk_chunk = (eff_rows + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk_chunk <= 0 || kb_base + nk_chunk > nk_total) return;

    auto ws = attn_detail::bind_attn_kv_workspace(kv_workspace, S_kv, H, D, write_block_stats);
    dim3 kv_grid(static_cast<uint32_t>(nk_chunk), static_cast<uint32_t>(H), 1);
    if (write_block_stats) {
        attn_detail::attn_preprocess_kv_kernel<true><<<kv_grid, 256, 0, stream>>>(
            k_bf16, v_bf16, row_stride_elems, ws.k_mean, ws.v_mean, ws.v_scale,
            ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.k_blk_mean, ws.v_blk_sum,
            eff_rows, S_kv, nk_total, kb_base);
    } else {
        attn_detail::attn_preprocess_kv_kernel<false><<<kv_grid, 256, 0, stream>>>(
            k_bf16, v_bf16, row_stride_elems, ws.k_mean, ws.v_mean, ws.v_scale,
            ws.k_i8, ws.k_scale, ws.v_t_fp8, nullptr, nullptr,
            eff_rows, S_kv, nk_total, kb_base);
    }
}

void launch_attn_dense_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    const SparkExecOpts* exec_opts) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    const bool skip_q   = (exec_opts != nullptr) && exec_opts->q_already_quantized;
    const bool smooth_v = (exec_opts != nullptr) ? exec_opts->smooth_v : true;
    if (!kv_workspace || !q_workspace || !out_chunk_bf16 || (!skip_q && !q_bf16)) return;
    if (!skip_q && (q_row_stride_elems < static_cast<int64_t>(H) * D || (q_row_stride_elems & 3) != 0)) return;
    if (((reinterpret_cast<uintptr_t>(kv_workspace) |
          reinterpret_cast<uintptr_t>(q_workspace) |
          reinterpret_cast<uintptr_t>(out_chunk_bf16)) & 15ULL) != 0ULL ||
        (!skip_q && (reinterpret_cast<uintptr_t>(q_bf16) & 7ULL) != 0ULL)) {
        return;
    }
    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        const_cast<void*>(kv_workspace), S_kv, H, D, false);
    auto ws = attn_detail::bind_attn_q_chunk_workspace(
        q_workspace, kv_ws, S_q, S_kv, H, D, false);
    if (!smooth_v) ws.v_mean = nullptr;
    if (!skip_q) {
        attn_detail::launch_attn_preprocess_q_only(
            q_bf16, q_row_stride_elems, ws, S_q, H, false, stream);
    }
    attn_detail::launch_attn_dense_wmma_main(
        ws, out_chunk_bf16, S_q, H, scale, stream, 0, S_kv);
}

} // namespace r9700::kernels

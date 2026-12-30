#include "models/h3/h3_controlnet_gpu.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>

namespace r9700::models::h3 {

namespace {

struct alignas(16) BF16x8Pack {
    __hip_bfloat16 v[8];
};

// RDNA4 (gfx1201) lightweight LDS barrier: waits only on pending DS ops without global_inv.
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

// Pure Wave32 DPP + permlane16/permlanex16 butterfly reduction (ZERO ds_bpermute).
__device__ __forceinline__ float lane_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
}

__device__ __forceinline__ float lane_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
}

__device__ __forceinline__ float lane_xor4(float v) {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
}

__device__ __forceinline__ float lane_xor8(float v) {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}

__device__ __forceinline__ float lane_xor16(float v) {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += lane_xor1(v);
    v += lane_xor2(v);
    v += lane_xor4(v);
    v += lane_xor8(v);
    v += lane_xor16(v);
    return v;
}

__device__ __forceinline__ float block256_sum(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_sum(v);
    if (lane == 0) {
        s_red[wave_id] = v;
    }
    lds_barrier_gfx12();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv += lane_xor1(wv);
    wv += lane_xor2(wv);
    wv += lane_xor4(wv);
    return readfirstlane_f32(wv);
}

// Fast RNE FP32x2 -> BF16x2 pack via v_perm_b32 on gfx1201.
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

__device__ __forceinline__ uint4 pack_8xf32_to_bf16_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    return make_uint4(
        pack_2xf32_to_bf16_u32(v0, v1),
        pack_2xf32_to_bf16_u32(v2, v3),
        pack_2xf32_to_bf16_u32(v4, v5),
        pack_2xf32_to_bf16_u32(v6, v7));
}

__device__ __forceinline__ int32_t find_mod_row(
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
    int32_t lo = 0;
    int32_t hi = n_segments - 1;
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

// -----------------------------------------------------------------------------
// 1. Gather selected BF16 rows (used for active-step t_emb gathering)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void ctrl_gather_rows_bf16_kernel(
    const __hip_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __hip_bfloat16* __restrict__ dst,
    int32_t M_sel,
    int32_t K,
    bool vec8_path)
{
    const int32_t m = static_cast<int32_t>(blockIdx.y);
    if (m >= M_sel) return;
    const int32_t src_row = indices[m];
    const __hip_bfloat16* s_ptr = src + static_cast<int64_t>(src_row) * K;
    __hip_bfloat16* d_ptr       = dst + static_cast<int64_t>(m) * K;

    if (vec8_path) {
        const int32_t vcol = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
        const int32_t k_vec8 = K >> 3;
        if (vcol < k_vec8) {
            reinterpret_cast<uint4*>(d_ptr)[vcol] = reinterpret_cast<const uint4*>(s_ptr)[vcol];
        }
    } else {
        const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
        if (col < K) {
            d_ptr[col] = s_ptr[col];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Circular (pt,ph,pw) pad + nctrhpwq->nthwcrpq patchify + [raw->196] zero-pad
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void patchify_control_latent_f32_kernel(
    const float* __restrict__ control_ncthw,
    float* __restrict__ out_patches_f32,
    int32_t C_ctrl,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t out_patch_dim)
{
    const int32_t raw_patch_dim = C_ctrl * pt * ph * pw;
    const int64_t total_tokens = static_cast<int64_t>(t_tok) * h_tok * w_tok;
    const int64_t total_elems  = total_tokens * out_patch_dim;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
         idx < total_elems;
         idx += stride)
    {
        const int64_t tok0 = idx / out_patch_dim;
        const int32_t d_in = static_cast<int32_t>(idx - tok0 * out_patch_dim);

        if (d_in >= raw_patch_dim) {
            out_patches_f32[idx] = 0.0f;
            continue;
        }

        int64_t tok = tok0;
        const int32_t wt = static_cast<int32_t>(tok % w_tok);
        tok /= w_tok;
        const int32_t ht = static_cast<int32_t>(tok % h_tok);
        tok /= h_tok;
        const int32_t tt = static_cast<int32_t>(tok);

        int32_t c, r, p, q;
        if (pt == 1 && ph == 2 && pw == 2) {
            q = d_in & 1;
            p = (d_in >> 1) & 1;
            r = 0;
            c = d_in >> 2;
        } else {
            int32_t rem = d_in;
            q = rem % pw; rem /= pw;
            p = rem % ph; rem /= ph;
            r = rem % pt; rem /= pt;
            c = rem;
        }

        const int32_t t_src = (tt * pt + r) % T;
        const int32_t h_src = (ht * ph + p) % H;
        const int32_t w_src = (wt * pw + q) % W;
        const int64_t src_idx = (((static_cast<int64_t>(c) * T + t_src) * H + h_src) * W) + w_src;
        out_patches_f32[idx] = control_ncthw[src_idx];
    }
}

// -----------------------------------------------------------------------------
// 3. Stream-init scatter kernel (text/audio -> h_work, cond_img -> zero_bias, video -> ctrl_embed)
// -----------------------------------------------------------------------------
template <int THREADS, int ROWS_PER_CTA>
__global__ __launch_bounds__(THREADS, 4)
void ctrl_scatter_init_stream_vec8_kernel(
    const __hip_bfloat16* __restrict__ d_h_work,
    const __hip_bfloat16* __restrict__ d_ctrl_embed,
    const __hip_bfloat16* __restrict__ d_ctrl_zero_bias,
    const uint8_t* __restrict__ d_row_kind,
    __hip_bfloat16* __restrict__ out_c_init,
    int32_t c_len,
    int32_t hidden,
    int32_t row_offset,
    int32_t video_start,
    const int32_t* __restrict__ d_perm_idx,
    int32_t embed_base_vid_row)
{
    const int32_t vcol = static_cast<int32_t>(blockIdx.x) * THREADS + static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden >> 3;
    if (vcol >= hidden_vec8) return;

    const int32_t row_base = static_cast<int32_t>(blockIdx.y) * ROWS_PER_CTA;
    const uint4* h_work_v4 = reinterpret_cast<const uint4*>(d_h_work);
    const uint4* embed_v4  = reinterpret_cast<const uint4*>(d_ctrl_embed);
    const uint4* zbias_v4  = reinterpret_cast<const uint4*>(d_ctrl_zero_bias);
    uint4* out_v4          = reinterpret_cast<uint4*>(out_c_init);

    #pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
        const int32_t local_row = row_base + r;
        if (local_row >= c_len) return;
        const int32_t global_row = row_offset + local_row;
        const uint8_t kind = d_row_kind[global_row];

        uint4 val;
        if (kind == 2u) {
            const int32_t lin_row = d_perm_idx ? d_perm_idx[global_row] : global_row;
            const int32_t vid_row = (lin_row - video_start) - embed_base_vid_row;
            val = embed_v4[static_cast<int64_t>(vid_row) * hidden_vec8 + vcol];
        } else if (kind == 1u) {
            val = zbias_v4[vcol];
        } else {
            val = h_work_v4[static_cast<int64_t>(global_row) * hidden_vec8 + vcol];
        }
        out_v4[static_cast<int64_t>(local_row) * hidden_vec8 + vcol] = val;
    }
}

__global__ __launch_bounds__(256, 4)
void ctrl_scatter_init_stream_scalar_kernel(
    const __hip_bfloat16* __restrict__ d_h_work,
    const __hip_bfloat16* __restrict__ d_ctrl_embed,
    const __hip_bfloat16* __restrict__ d_ctrl_zero_bias,
    const uint8_t* __restrict__ d_row_kind,
    __hip_bfloat16* __restrict__ out_c_init,
    int32_t c_len,
    int32_t hidden,
    int32_t row_offset,
    int32_t video_start,
    const int32_t* __restrict__ d_perm_idx,
    int32_t embed_base_vid_row)
{
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (col >= hidden) return;
    const int32_t row_base = static_cast<int32_t>(blockIdx.y) * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int32_t local_row = row_base + r;
        if (local_row >= c_len) return;
        const int32_t global_row = row_offset + local_row;
        const uint8_t kind = d_row_kind[global_row];
        __hip_bfloat16 val;
        if (kind == 2u) {
            const int32_t lin_row = d_perm_idx ? d_perm_idx[global_row] : global_row;
            const int32_t vid_row = (lin_row - video_start) - embed_base_vid_row;
            val = d_ctrl_embed[static_cast<int64_t>(vid_row) * hidden + col];
        } else if (kind == 1u) {
            val = d_ctrl_zero_bias[col];
        } else {
            val = d_h_work[static_cast<int64_t>(global_row) * hidden + col];
        }
        out_c_init[static_cast<int64_t>(local_row) * hidden + col] = val;
    }
}

// -----------------------------------------------------------------------------
// 4. Wave32 Segmented RMSNorm + AdaLN Modulation (BF16x8, 1-pass cached for K <= 6144)
// -----------------------------------------------------------------------------
template <int MAX_ITERS>
__global__ __launch_bounds__(256, 4)
void rmsnorm_mod_bf16_vec8_fast_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    __hip_bfloat16* __restrict__ out,
    int32_t S,
    int32_t K,
    float inv_K,
    float eps,
    int32_t row_offset)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t mod_row = find_mod_row(segments_dev, n_segments, row + row_offset);
    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    __hip_bfloat16* out_row     = out + static_cast<int64_t>(row) * K;

    float xv[MAX_ITERS][8];
    float sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t col = it * 2048 + tid * 8;
        if (col < K) {
            const BF16x8Pack px = *reinterpret_cast<const BF16x8Pack*>(x_row + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = __bfloat162float(px.v[i]);
                xv[it][i] = v;
                sq = fmaf(v, v, sq);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[it][i] = 0.0f;
            }
        }
    }

    const float total_sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = readfirstlane_f32(rsqrtf(fmaf(total_sq, inv_K, eps)));
    const bool has_mod = (mod_row >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
    const int64_t mod_base = has_mod ? (static_cast<int64_t>(mod_row) * K) : 0;

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t col = it * 2048 + tid * 8;
        if (col < K) {
            const BF16x8Pack pw = *reinterpret_cast<const BF16x8Pack*>(norm_w + col);
            float ov[8];
            if (has_mod) {
                const BF16x8Pack psc = *reinterpret_cast<const BF16x8Pack*>(scale_table + mod_base + col);
                const BF16x8Pack psh = *reinterpret_cast<const BF16x8Pack*>(shift_table + mod_base + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float nw  = __bfloat162float(pw.v[i]);
                    const float sc  = __bfloat162float(psc.v[i]);
                    const float shv = __bfloat162float(psh.v[i]);
                    const float h   = (xv[it][i] * rstd) * nw;
                    ov[i] = fmaf(h, 1.0f + sc, shv);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float nw = __bfloat162float(pw.v[i]);
                    ov[i] = (xv[it][i] * rstd) * nw;
                }
            }
            *reinterpret_cast<uint4*>(out_row + col) = pack_8xf32_to_bf16_u4(
                ov[0], ov[1], ov[2], ov[3], ov[4], ov[5], ov[6], ov[7]);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void rmsnorm_mod_bf16_generic_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    __hip_bfloat16* __restrict__ out,
    int32_t S,
    int32_t K,
    float inv_K,
    float eps,
    int32_t row_offset)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t mod_row = find_mod_row(segments_dev, n_segments, row + row_offset);
    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    __hip_bfloat16* out_row     = out + static_cast<int64_t>(row) * K;

    float sq = 0.0f;
    for (int32_t c = tid; c < K; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = readfirstlane_f32(rsqrtf(fmaf(total_sq, inv_K, eps)));
    const bool has_mod = (mod_row >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
    const int64_t mod_base = has_mod ? (static_cast<int64_t>(mod_row) * K) : 0;

    for (int32_t c = tid; c < K; c += 256) {
        const float v  = __bfloat162float(x_row[c]);
        const float nw = __bfloat162float(norm_w[c]);
        float h = (v * rstd) * nw;
        if (has_mod) {
            const float sc  = __bfloat162float(scale_table[mod_base + c]);
            const float shv = __bfloat162float(shift_table[mod_base + c]);
            h = fmaf(h, 1.0f + sc, shv);
        }
        out_row[c] = __float2bfloat16(h);
    }
}

// -----------------------------------------------------------------------------
// 5. Audio-masked scaled BF16 residual injection (dst += strength * mask * skip)
// -----------------------------------------------------------------------------
template <int THREADS, int ROWS_PER_CTA>
__global__ __launch_bounds__(THREADS, 4)
void masked_scale_add_bf16_vec8_kernel(
    __hip_bfloat16* __restrict__ dst,
    const __hip_bfloat16* __restrict__ skip,
    const uint8_t* __restrict__ non_audio_mask,
    float strength,
    int32_t S,
    int32_t K)
{
    const int32_t col = (static_cast<int32_t>(blockIdx.x) * THREADS + static_cast<int32_t>(threadIdx.x)) * 8;
    if (col >= K) return;

    const int32_t row_base = static_cast<int32_t>(blockIdx.y) * ROWS_PER_CTA;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
        const int32_t row = row_base + r;
        if (row >= S) return;
        if (non_audio_mask != nullptr && non_audio_mask[row] == 0u) {
            continue;
        }
        const int64_t off = static_cast<int64_t>(row) * K + col;
        const BF16x8Pack pd = *reinterpret_cast<const BF16x8Pack*>(dst + off);
        const BF16x8Pack ps = *reinterpret_cast<const BF16x8Pack*>(skip + off);
        float ov[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = fmaf(strength, __bfloat162float(ps.v[i]), __bfloat162float(pd.v[i]));
        }
        *reinterpret_cast<uint4*>(dst + off) = pack_8xf32_to_bf16_u4(
            ov[0], ov[1], ov[2], ov[3], ov[4], ov[5], ov[6], ov[7]);
    }
}

__global__ __launch_bounds__(256, 4)
void masked_scale_add_bf16_scalar_kernel(
    __hip_bfloat16* __restrict__ dst,
    const __hip_bfloat16* __restrict__ skip,
    const uint8_t* __restrict__ non_audio_mask,
    float strength,
    int32_t S,
    int32_t K)
{
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (col >= K) return;
    const int32_t row_base = static_cast<int32_t>(blockIdx.y) * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int32_t row = row_base + r;
        if (row >= S) return;
        if (non_audio_mask != nullptr && non_audio_mask[row] == 0u) {
            continue;
        }
        const int64_t off = static_cast<int64_t>(row) * K + col;
        dst[off] = __float2bfloat16(fmaf(strength, __bfloat162float(skip[off]), __bfloat162float(dst[off])));
    }
}

} // namespace

void launch_ctrl_gather_rows_bf16(
    const __hip_bfloat16* src_bf16,
    const int32_t* indices_dev,
    __hip_bfloat16* dst_bf16,
    int32_t M_sel,
    int32_t K,
    hipStream_t stream)
{
    if (M_sel <= 0 || K <= 0 || !src_bf16 || !indices_dev || !dst_bf16) return;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(src_bf16) | reinterpret_cast<uintptr_t>(dst_bf16);
    const bool vec8_path = ((K & 7) == 0) && ((align_mask & 15u) == 0u);
    const uint32_t work = vec8_path ? static_cast<uint32_t>(K >> 3) : static_cast<uint32_t>(K);
    const uint32_t blocks_x = (work + 255u) / 256u;
    hipLaunchKernelGGL(
        ctrl_gather_rows_bf16_kernel,
        dim3(blocks_x, static_cast<uint32_t>(M_sel), 1u), dim3(256u), 0, stream,
        src_bf16, indices_dev, dst_bf16, M_sel, K, vec8_path);
}

void launch_patchify_control_latent_f32(
    const float* control_ncthw_f32,
    float* out_patches_f32,
    int32_t C_ctrl,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t H_pad,
    int32_t W_pad,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t out_patch_dim,
    hipStream_t stream)
{
    if (C_ctrl <= 0 || T <= 0 || H <= 0 || W <= 0 || pt <= 0 || ph <= 0 || pw <= 0 || out_patch_dim <= 0) {
        return;
    }
    const int32_t t_tok = (T + pt - 1) / pt;
    const int32_t h_tok = H_pad / ph;
    const int32_t w_tok = W_pad / pw;
    const int64_t total_elems = static_cast<int64_t>(t_tok) * h_tok * w_tok * out_patch_dim;
    if (total_elems <= 0) return;
    const int64_t needed_blocks = (total_elems + 255) / 256;
    const uint32_t blocks = static_cast<uint32_t>(needed_blocks > 65535 ? 65535 : needed_blocks);
    hipLaunchKernelGGL(
        patchify_control_latent_f32_kernel,
        dim3(blocks), dim3(256u), 0, stream,
        control_ncthw_f32, out_patches_f32,
        C_ctrl, T, H, W, t_tok, h_tok, w_tok, pt, ph, pw, out_patch_dim);
}

void launch_ctrl_scatter_init_stream_bf16(
    const __hip_bfloat16* d_h_work,
    const __hip_bfloat16* d_ctrl_embed,
    const __hip_bfloat16* d_ctrl_zero_bias,
    const uint8_t* d_row_kind,
    __hip_bfloat16* out_c_init,
    int32_t c_len,
    int32_t hidden,
    int32_t row_offset,
    int32_t video_start,
    hipStream_t stream,
    const int32_t* d_perm_idx,
    int32_t embed_base_vid_row)
{
    if (c_len <= 0 || hidden <= 0) return;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(d_h_work) |
        reinterpret_cast<uintptr_t>(d_ctrl_embed) |
        reinterpret_cast<uintptr_t>(d_ctrl_zero_bias) |
        reinterpret_cast<uintptr_t>(out_c_init);
    const uint32_t blocks_y = static_cast<uint32_t>((c_len + 3) / 4);
    if (((hidden & 7) == 0) && ((align_mask & 15u) == 0u)) {
        const int32_t vec_cols = hidden >> 3;
        if ((vec_cols % 224) == 0) {
            hipLaunchKernelGGL(
                (ctrl_scatter_init_stream_vec8_kernel<224, 4>),
                dim3(static_cast<uint32_t>(vec_cols / 224), blocks_y, 1u), dim3(224u), 0, stream,
                d_h_work, d_ctrl_embed, d_ctrl_zero_bias, d_row_kind, out_c_init,
                c_len, hidden, row_offset, video_start, d_perm_idx, embed_base_vid_row);
        } else {
            hipLaunchKernelGGL(
                (ctrl_scatter_init_stream_vec8_kernel<256, 4>),
                dim3(static_cast<uint32_t>((vec_cols + 255) / 256), blocks_y, 1u), dim3(256u), 0, stream,
                d_h_work, d_ctrl_embed, d_ctrl_zero_bias, d_row_kind, out_c_init,
                c_len, hidden, row_offset, video_start, d_perm_idx, embed_base_vid_row);
        }
    } else {
        hipLaunchKernelGGL(
            ctrl_scatter_init_stream_scalar_kernel,
            dim3(static_cast<uint32_t>((hidden + 255) / 256), blocks_y, 1u), dim3(256u), 0, stream,
            d_h_work, d_ctrl_embed, d_ctrl_zero_bias, d_row_kind, out_c_init,
            c_len, hidden, row_offset, video_start, d_perm_idx, embed_base_vid_row);
    }
}

void launch_ctrl_rmsnorm_mod_bf16(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* shift_table_bf16,
    const __hip_bfloat16* scale_table_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t K,
    float eps,
    int32_t row_offset,
    hipStream_t stream)
{
    if (S <= 0 || K <= 0 || !x_bf16 || !norm_w_bf16 || !out_bf16) return;
    const float inv_K = 1.0f / static_cast<float>(K);
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(x_bf16) |
        reinterpret_cast<uintptr_t>(norm_w_bf16) |
        reinterpret_cast<uintptr_t>(out_bf16) |
        reinterpret_cast<uintptr_t>(shift_table_bf16) |
        reinterpret_cast<uintptr_t>(scale_table_bf16);
    const bool vec8_ok = ((K & 7) == 0) && ((align_mask & 15u) == 0u);
    if (vec8_ok && K <= 2048) {
        hipLaunchKernelGGL(
            (rmsnorm_mod_bf16_vec8_fast_kernel<1>),
            dim3(static_cast<uint32_t>(S)), dim3(256u), 0, stream,
            x_bf16, norm_w_bf16, shift_table_bf16, scale_table_bf16,
            segments_dev, n_segments, out_bf16, S, K, inv_K, eps, row_offset);
    } else if (vec8_ok && K <= 4096) {
        hipLaunchKernelGGL(
            (rmsnorm_mod_bf16_vec8_fast_kernel<2>),
            dim3(static_cast<uint32_t>(S)), dim3(256u), 0, stream,
            x_bf16, norm_w_bf16, shift_table_bf16, scale_table_bf16,
            segments_dev, n_segments, out_bf16, S, K, inv_K, eps, row_offset);
    } else if (vec8_ok && K <= 6144) {
        hipLaunchKernelGGL(
            (rmsnorm_mod_bf16_vec8_fast_kernel<3>),
            dim3(static_cast<uint32_t>(S)), dim3(256u), 0, stream,
            x_bf16, norm_w_bf16, shift_table_bf16, scale_table_bf16,
            segments_dev, n_segments, out_bf16, S, K, inv_K, eps, row_offset);
    } else {
        hipLaunchKernelGGL(
            rmsnorm_mod_bf16_generic_kernel,
            dim3(static_cast<uint32_t>(S)), dim3(256u), 0, stream,
            x_bf16, norm_w_bf16, shift_table_bf16, scale_table_bf16,
            segments_dev, n_segments, out_bf16, S, K, inv_K, eps, row_offset);
    }
}

void launch_ctrl_masked_scale_add_bf16(
    __hip_bfloat16* dst_bf16,
    const __hip_bfloat16* skip_bf16,
    const uint8_t* non_audio_mask,
    float strength,
    int32_t S,
    int32_t K,
    hipStream_t stream)
{
    if (S <= 0 || K <= 0 || !dst_bf16 || !skip_bf16 || strength == 0.0f) return;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(dst_bf16) | reinterpret_cast<uintptr_t>(skip_bf16);
    const uint32_t blocks_y = static_cast<uint32_t>((S + 3) / 4);
    if (((K & 7) == 0) && ((align_mask & 15u) == 0u)) {
        const int32_t vec_cols = K >> 3;
        if ((vec_cols % 224) == 0) {
            hipLaunchKernelGGL(
                (masked_scale_add_bf16_vec8_kernel<224, 4>),
                dim3(static_cast<uint32_t>(vec_cols / 224), blocks_y, 1u), dim3(224u), 0, stream,
                dst_bf16, skip_bf16, non_audio_mask, strength, S, K);
        } else {
            hipLaunchKernelGGL(
                (masked_scale_add_bf16_vec8_kernel<256, 4>),
                dim3(static_cast<uint32_t>((vec_cols + 255) / 256), blocks_y, 1u), dim3(256u), 0, stream,
                dst_bf16, skip_bf16, non_audio_mask, strength, S, K);
        }
    } else {
        hipLaunchKernelGGL(
            masked_scale_add_bf16_scalar_kernel,
            dim3(static_cast<uint32_t>((K + 255) / 256), blocks_y, 1u), dim3(256u), 0, stream,
            dst_bf16, skip_bf16, non_audio_mask, strength, S, K);
    }
}

namespace {

__global__ __launch_bounds__(256, 4)
void ctrl_fill_bf16_kernel(
    __hip_bfloat16* __restrict__ dst,
    __hip_bfloat16 val,
    int32_t N)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (idx < N) {
        dst[idx] = val;
    }
}

__global__ __launch_bounds__(256, 4)
void ctrl_gather_perm_patches_f32_kernel(
    const float* __restrict__ d_ctrl_patches,
    const uint8_t* __restrict__ d_row_kind,
    const int32_t* __restrict__ d_perm_idx,
    float* __restrict__ out_patches_f32,
    int32_t c_len,
    int32_t in_dim,
    int32_t row_offset,
    int32_t video_start,
    int32_t n_vid_tokens)
{
    const int64_t total = static_cast<int64_t>(c_len) * static_cast<int64_t>(in_dim);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < total; idx += stride) {
        const int32_t local_row = static_cast<int32_t>(idx / in_dim);
        const int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(local_row) * in_dim);
        const int32_t global_row = row_offset + local_row;
        float v = 0.0f;
        if (d_row_kind[global_row] == 2u) {
            const int32_t lin_row = d_perm_idx[global_row];
            const int32_t vid_row = lin_row - video_start;
            if (vid_row >= 0 && vid_row < n_vid_tokens) {
                v = d_ctrl_patches[static_cast<int64_t>(vid_row) * in_dim + col];
            }
        }
        out_patches_f32[idx] = v;
    }
}

__global__ __launch_bounds__(256, 4)
void ctrl_interleave_scale_64_f32_kernel(
    const float* __restrict__ src_scale,
    float* __restrict__ dst_scale,
    int32_t N)
{
    const int32_t dst_i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (dst_i >= N) return;
    const int32_t F = N >> 1;
    const int32_t tile = dst_i >> 7;
    const int32_t in_tile = dst_i & 127;
    const int32_t src_i = (in_tile < 64) ? (tile * 64 + in_tile) : (F + tile * 64 + (in_tile - 64));
    dst_scale[dst_i] = src_scale[src_i];
}

} // namespace

void launch_ctrl_fill_bf16(
    __hip_bfloat16* dst_bf16,
    float value,
    int32_t N,
    hipStream_t stream)
{
    if (!dst_bf16 || N <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((N + 255) / 256);
    const __hip_bfloat16 v = __float2bfloat16(value);
    hipLaunchKernelGGL(
        ctrl_fill_bf16_kernel,
        dim3(blocks), dim3(256u), 0, stream,
        dst_bf16, v, N);
}

void launch_ctrl_gather_perm_patches_f32(
    const float* d_ctrl_patches,
    const uint8_t* d_row_kind,
    const int32_t* d_perm_idx,
    float* out_patches_f32,
    int32_t c_len,
    int32_t in_dim,
    int32_t row_offset,
    int32_t video_start,
    int32_t n_vid_tokens,
    hipStream_t stream)
{
    if (!d_ctrl_patches || !d_row_kind || !d_perm_idx || !out_patches_f32 || c_len <= 0 || in_dim <= 0) {
        return;
    }
    const int64_t total = static_cast<int64_t>(c_len) * static_cast<int64_t>(in_dim);
    const int64_t needed = (total + 255LL) / 256LL;
    const uint32_t blocks = static_cast<uint32_t>(needed > 65535LL ? 65535LL : needed);
    hipLaunchKernelGGL(
        ctrl_gather_perm_patches_f32_kernel,
        dim3(blocks), dim3(256u), 0, stream,
        d_ctrl_patches, d_row_kind, d_perm_idx, out_patches_f32,
        c_len, in_dim, row_offset, video_start, n_vid_tokens);
}

void launch_ctrl_interleave_scale_64_f32(
    const float* src_scale,
    float* dst_scale,
    int32_t N,
    hipStream_t stream)
{
    if (!src_scale || !dst_scale || N <= 0 || (N & 127) != 0) return;
    const uint32_t blocks = static_cast<uint32_t>((N + 255) / 256);
    hipLaunchKernelGGL(
        ctrl_interleave_scale_64_f32_kernel,
        dim3(blocks), dim3(256u), 0, stream,
        src_scale, dst_scale, N);
}

} // namespace r9700::models::h3

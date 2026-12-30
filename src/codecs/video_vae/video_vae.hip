#include "codecs/video_vae/video_vae.hpp"
#include "kernels/attn_common.hpp"
#include <cmath>

namespace r9700::video_vae::kernels {

namespace {

using s16x8 = short __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
struct alignas(16) BF16x8 { __hip_bfloat16 v[8]; };

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// Pure gfx1201 Wave32 butterfly sum using DPP + permlane16 + permlanex16 (zero ds_bpermute!).
__device__ __forceinline__ float wave32_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return v;
}

// Cross-half Wave32 lane^16 swap (v_permlanex16_b32, zero ds_bpermute!).
__device__ __forceinline__ float swap_half_wave32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__global__ __launch_bounds__(256)
void k_denorm_post_quant_to_tokens_bf16(
    const float* __restrict__ z_norm_ncthw,
    const float* __restrict__ latents_mean,
    const float* __restrict__ latents_std,
    const float* __restrict__ post_quant_w_f32,
    const float* __restrict__ post_quant_b_f32,
    __hip_bfloat16* __restrict__ out_tokens_bf16,
    int32_t batch, int32_t c_in, int32_t c_out,
    int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * c_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t co = static_cast<int32_t>(idx % c_out);
    int64_t b_sp = idx / c_out;
    int32_t b = static_cast<int32_t>(b_sp / thw);
    int64_t sp = b_sp % thw;

    float acc = post_quant_b_f32 ? post_quant_b_f32[co] : 0.0f;
    const float* w_row = post_quant_w_f32 + static_cast<int64_t>(co) * c_in;
    const float* b_z = z_norm_ncthw + static_cast<int64_t>(b) * c_in * thw + sp;
    for (int32_t ci = 0; ci < c_in; ++ci) {
        float z_raw = fmaf(b_z[static_cast<int64_t>(ci) * thw], latents_std[ci], latents_mean[ci]);
        acc = fmaf(z_raw, w_row[ci], acc);
    }
    out_tokens_bf16[idx] = __float2bfloat16(acc);
}

__global__ __launch_bounds__(256)
void k_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* __restrict__ patch_embeds,
    const __hip_bfloat16* __restrict__ register_tokens,
    __hip_bfloat16* __restrict__ out_seq,
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim)
{
    int32_t seq_len = num_patches + num_reg + 1;
    int64_t total = static_cast<int64_t>(batch) * seq_len * dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t d = static_cast<int32_t>(idx % dim);
    int64_t b_s = idx / dim;
    int32_t s = static_cast<int32_t>(b_s % seq_len);
    int32_t b = static_cast<int32_t>(b_s / seq_len);

    __hip_bfloat16 val = __float2bfloat16(0.0f);
    if (s < num_patches) {
        val = patch_embeds[(static_cast<int64_t>(b) * num_patches + s) * dim + d];
    } else if (s < num_patches + num_reg && register_tokens != nullptr) {
        val = register_tokens[static_cast<int64_t>(s - num_patches) * dim + d];
    }
    out_seq[idx] = val;
}

__global__ __launch_bounds__(256)
void k_build_3d_rope_cos_sin(
    float* __restrict__ out_cos,
    float* __restrict__ out_sin,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base)
{
    int32_t half_rot = rot_dim >> 1;
    int32_t freqs_per_axis = rot_dim / 6; // n_dim == 3
    int32_t num_patches = latent_t * latent_h * latent_w;
    int32_t seq_len = num_patches + num_suffix;
    int64_t total = static_cast<int64_t>(seq_len) * half_rot;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t pair_idx = static_cast<int32_t>(idx % half_rot);
    int32_t s = static_cast<int32_t>(idx / half_rot);

    if (s >= num_patches || freqs_per_axis <= 0) {
        out_cos[idx] = 1.0f;
        out_sin[idx] = 0.0f;
        return;
    }

    int32_t lw = s % latent_w;
    int32_t th = s / latent_w;
    int32_t lh = th % latent_h;
    int32_t lt = th / latent_h;

    int32_t ax = pair_idx / freqs_per_axis;
    int32_t f = pair_idx % freqs_per_axis;

    float coord = 0.0f;
    if (ax == 0) {
        coord = 2.0f * ((static_cast<float>(lt) + 0.5f) / static_cast<float>(latent_t)) - 1.0f;
    } else if (ax == 1) {
        coord = 2.0f * ((static_cast<float>(lh) + 0.5f) / static_cast<float>(latent_h)) - 1.0f;
    } else {
        coord = 2.0f * ((static_cast<float>(lw) + 0.5f) / static_cast<float>(latent_w)) - 1.0f;
    }

    float exponent = static_cast<float>(6 * f) / static_cast<float>(rot_dim);
    float inv_freq = 1.0f / powf(rotary_base, exponent);
    float angle = kTwoPi * coord * inv_freq;
    out_cos[idx] = cosf(angle);
    out_sin[idx] = sinf(angle);
}

// Vectorized BF16x8 RMSNorm (when (D & 7) == 0, 1 CTA per row, 0 global_inv).
__global__ __launch_bounds__(256)
void k_rmsnorm_bf16_vec8(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int32_t M, int32_t d_vec8, float inv_D, float eps)
{
    __shared__ float lds_sq[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid  = tid >> 5;

    const BF16x8* x_row = reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * (d_vec8 << 3));
    BF16x8* y_row       = reinterpret_cast<BF16x8*>(y + static_cast<int64_t>(row) * (d_vec8 << 3));
    const BF16x8* w_row = reinterpret_cast<const BF16x8*>(weight);

    float sq = 0.0f;
    if (d_vec8 <= 256) {
        float vx[8];
        if (tid < d_vec8) {
            const BF16x8 px = x_row[tid];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vx[i] = __bfloat162float(px.v[i]);
                sq = fmaf(vx[i], vx[i], sq);
            }
        }
        sq = wave32_sum(sq);
        if (lane == 0) lds_sq[wid] = sq;
        lds_barrier_gfx12();
        if (wid == 0) {
            float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
            wsq = wave32_sum(wsq);
            if (lane == 0) lds_sq[0] = rsqrtf(wsq * inv_D + eps);
        }
        lds_barrier_gfx12();
        if (tid < d_vec8) {
            const float rstd = lds_sq[0];
            if (w_row != nullptr) {
                const BF16x8 pw = w_row[tid];
                #pragma unroll
                for (int i = 0; i < 8; ++i) vx[i] = (vx[i] * rstd) * __bfloat162float(pw.v[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) vx[i] *= rstd;
            }
            *reinterpret_cast<uint4*>(y_row + tid) = r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
                vx[0], vx[1], vx[2], vx[3], vx[4], vx[5], vx[6], vx[7]);
        }
        return;
    }

    for (int32_t d8 = tid; d8 < d_vec8; d8 += 256) {
        const BF16x8 px = x_row[d8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __bfloat162float(px.v[i]);
            sq = fmaf(v, v, sq);
        }
    }
    sq = wave32_sum(sq);
    if (lane == 0) lds_sq[wid] = sq;
    lds_barrier_gfx12();
    if (wid == 0) {
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        wsq = wave32_sum(wsq);
        if (lane == 0) lds_sq[0] = rsqrtf(wsq * inv_D + eps);
    }
    lds_barrier_gfx12();
    const float rstd = lds_sq[0];
    for (int32_t d8 = tid; d8 < d_vec8; d8 += 256) {
        const BF16x8 px = x_row[d8];
        float vx[8];
        if (w_row != nullptr) {
            const BF16x8 pw = w_row[d8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) vx[i] = (__bfloat162float(px.v[i]) * rstd) * __bfloat162float(pw.v[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) vx[i] = __bfloat162float(px.v[i]) * rstd;
        }
        *reinterpret_cast<uint4*>(y_row + d8) = r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
            vx[0], vx[1], vx[2], vx[3], vx[4], vx[5], vx[6], vx[7]);
    }
}

// 1 CTA (256 threads = 8 Wave32s) per row M (general fallback for unaligned/odd D, 0 global_inv).
__global__ __launch_bounds__(256)
void k_rmsnorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int32_t M, int32_t D, float eps)
{
    __shared__ float lds_sq[8];
    int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
    __hip_bfloat16* y_row = y + static_cast<int64_t>(row) * D;

    float sq = 0.0f;
    for (int32_t d = tid; d < D; d += 256) {
        float v = __bfloat162float(x_row[d]);
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0) {
        lds_sq[wid] = sq;
    }
    lds_barrier_gfx12();

    if (wid == 0) {
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            lds_sq[0] = rsqrtf(wsq / static_cast<float>(D) + eps);
        }
    }
    lds_barrier_gfx12();

    float rstd = lds_sq[0];
    for (int32_t d = tid; d < D; d += 256) {
        float v = __bfloat162float(x_row[d]) * rstd;
        if (weight != nullptr) {
            v *= __bfloat162float(weight[d]);
        }
        y_row[d] = __float2bfloat16(v);
    }
}

// Vectorized BF16x8 LayerNorm (when (D & 7) == 0, 1 CTA per row, 0 global_inv).
__global__ __launch_bounds__(256)
void k_layernorm_bf16_vec8(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ y,
    int32_t M, int32_t d_vec8, float inv_D, float eps)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid  = tid >> 5;

    const BF16x8* x_row = reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * (d_vec8 << 3));
    BF16x8* y_row       = reinterpret_cast<BF16x8*>(y + static_cast<int64_t>(row) * (d_vec8 << 3));
    const BF16x8* w_row = reinterpret_cast<const BF16x8*>(weight);
    const BF16x8* b_row = reinterpret_cast<const BF16x8*>(bias);

    float sum = 0.0f;
    float sq  = 0.0f;
    if (d_vec8 <= 256) {
        float vx[8];
        if (tid < d_vec8) {
            const BF16x8 px = x_row[tid];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vx[i] = __bfloat162float(px.v[i]);
                sum += vx[i];
                sq = fmaf(vx[i], vx[i], sq);
            }
        }
        sum = wave32_sum(sum);
        sq  = wave32_sum(sq);
        if (lane == 0) {
            lds_sum[wid] = sum;
            lds_sq[wid]  = sq;
        }
        lds_barrier_gfx12();
        if (wid == 0) {
            float ws  = (lane < 8) ? lds_sum[lane] : 0.0f;
            float wsq = (lane < 8) ? lds_sq[lane]  : 0.0f;
            ws  = wave32_sum(ws);
            wsq = wave32_sum(wsq);
            if (lane == 0) {
                const float mean = ws * inv_D;
                const float var  = fmaxf(0.0f, wsq * inv_D - mean * mean);
                lds_sum[0] = mean;
                lds_sq[0]  = rsqrtf(var + eps);
            }
        }
        lds_barrier_gfx12();
        if (tid < d_vec8) {
            const float mean = lds_sum[0];
            const float rstd = lds_sq[0];
            const BF16x8 pw = w_row ? w_row[tid] : BF16x8{};
            const BF16x8 pb = b_row ? b_row[tid] : BF16x8{};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gn = (vx[i] - mean) * rstd;
                const float w  = w_row ? __bfloat162float(pw.v[i]) : 1.0f;
                const float b  = b_row ? __bfloat162float(pb.v[i]) : 0.0f;
                vx[i] = fmaf(gn, w, b);
            }
            *reinterpret_cast<uint4*>(y_row + tid) = r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
                vx[0], vx[1], vx[2], vx[3], vx[4], vx[5], vx[6], vx[7]);
        }
        return;
    }

    for (int32_t d8 = tid; d8 < d_vec8; d8 += 256) {
        const BF16x8 px = x_row[d8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __bfloat162float(px.v[i]);
            sum += v;
            sq = fmaf(v, v, sq);
        }
    }
    sum = wave32_sum(sum);
    sq  = wave32_sum(sq);
    if (lane == 0) {
        lds_sum[wid] = sum;
        lds_sq[wid]  = sq;
    }
    lds_barrier_gfx12();
    if (wid == 0) {
        float ws  = (lane < 8) ? lds_sum[lane] : 0.0f;
        float wsq = (lane < 8) ? lds_sq[lane]  : 0.0f;
        ws  = wave32_sum(ws);
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            const float mean = ws * inv_D;
            const float var  = fmaxf(0.0f, wsq * inv_D - mean * mean);
            lds_sum[0] = mean;
            lds_sq[0]  = rsqrtf(var + eps);
        }
    }
    lds_barrier_gfx12();
    const float mean = lds_sum[0];
    const float rstd = lds_sq[0];
    for (int32_t d8 = tid; d8 < d_vec8; d8 += 256) {
        const BF16x8 px = x_row[d8];
        const BF16x8 pw = w_row ? w_row[d8] : BF16x8{};
        const BF16x8 pb = b_row ? b_row[d8] : BF16x8{};
        float vx[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gn = (__bfloat162float(px.v[i]) - mean) * rstd;
            const float w  = w_row ? __bfloat162float(pw.v[i]) : 1.0f;
            const float b  = b_row ? __bfloat162float(pb.v[i]) : 0.0f;
            vx[i] = fmaf(gn, w, b);
        }
        *reinterpret_cast<uint4*>(y_row + d8) = r9700::kernels::attn_detail::pack_8xf32_to_bf16_u4(
            vx[0], vx[1], vx[2], vx[3], vx[4], vx[5], vx[6], vx[7]);
    }
}

// 1 CTA (256 threads = 8 Wave32s) per row M for decoder.norm_out LayerNorm (general fallback, 0 global_inv).
__global__ __launch_bounds__(256)
void k_layernorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ y,
    int32_t M, int32_t D, float eps)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];
    int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
    __hip_bfloat16* y_row = y + static_cast<int64_t>(row) * D;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int32_t d = tid; d < D; d += 256) {
        float v = __bfloat162float(x_row[d]);
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = wave32_sum(sum);
    sq = wave32_sum(sq);
    if (lane == 0) {
        lds_sum[wid] = sum;
        lds_sq[wid] = sq;
    }
    lds_barrier_gfx12();

    if (wid == 0) {
        float ws = (lane < 8) ? lds_sum[lane] : 0.0f;
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        ws = wave32_sum(ws);
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            float inv_d = 1.0f / static_cast<float>(D);
            float mean = ws * inv_d;
            float var = fmaxf(0.0f, wsq * inv_d - mean * mean);
            lds_sum[0] = mean;
            lds_sq[0] = rsqrtf(var + eps);
        }
    }
    lds_barrier_gfx12();

    float mean = lds_sum[0];
    float rstd = lds_sq[0];
    for (int32_t d = tid; d < D; d += 256) {
        float gn = (__bfloat162float(x_row[d]) - mean) * rstd;
        float w = weight ? __bfloat162float(weight[d]) : 1.0f;
        float b = bias ? __bfloat162float(bias[d]) : 0.0f;
        y_row[d] = __float2bfloat16(fmaf(gn, w, b));
    }
}

// Per-head unit-scale QK RMSNorm + 3D Split-Half RoPE inplace on Q and K in qkv_bf16 [B*S, 3*H*D_head].
// 8 Wave32s per CTA -> 8 Q/K heads per CTA. Uses static LDS (4 KiB) for zero spills & zero scratch.
__global__ __launch_bounds__(256)
void k_qk_unit_rmsnorm_3d_rope_bf16(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim,
    float eps)
{
    __shared__ float s_rot[8][128];

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t wid = tid >> 5;
    int32_t lane = tid & 31;

    int64_t qk_heads_per_row = static_cast<int64_t>(2) * H;
    int64_t total_heads = static_cast<int64_t>(batch) * S * qk_heads_per_row;
    int64_t global_head = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    bool active = (global_head < total_heads);

    __hip_bfloat16* head_ptr = nullptr;
    const float* cos_row = nullptr;
    const float* sin_row = nullptr;
    int32_t half_rot = rot_dim >> 1;
    float rstd = 1.0f;

    if (active) {
        int64_t bs = global_head / qk_heads_per_row;
        int32_t qk_h = static_cast<int32_t>(global_head % qk_heads_per_row);
        int32_t h_idx = qk_h >> 1;
        int32_t is_k = qk_h & 1;
        int32_t s_idx = static_cast<int32_t>(bs % S);
        int64_t row_stride = static_cast<int64_t>(3) * H * D_head;
        head_ptr = qkv_bf16 + bs * row_stride + static_cast<int64_t>(3 * h_idx + is_k) * D_head;
        cos_row = cos_f32 + static_cast<int64_t>(s_idx) * half_rot;
        sin_row = sin_f32 + static_cast<int64_t>(s_idx) * half_rot;

        float sq = 0.0f;
        for (int32_t d = lane; d < D_head; d += 32) {
            float v = __bfloat162float(head_ptr[d]);
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        rstd = rsqrtf(sq / static_cast<float>(D_head) + eps);

        for (int32_t d = lane; d < D_head; d += 32) {
            float vn = __bfloat162float(head_ptr[d]) * rstd;
            if (d < rot_dim && d < 128) {
                s_rot[wid][d] = vn;
            } else {
                head_ptr[d] = __float2bfloat16(vn);
            }
        }
    }
    lds_barrier_gfx12();

    if (active && rot_dim <= 128) {
        for (int32_t p = lane; p < half_rot; p += 32) {
            float x0 = s_rot[wid][p];
            float x1 = s_rot[wid][p + half_rot];
            float c = cos_row[p];
            float sn = sin_row[p];
            head_ptr[p] = __float2bfloat16(x0 * c - x1 * sn);
            head_ptr[p + half_rot] = __float2bfloat16(x0 * sn + x1 * c);
        }
    }
}

__global__ __launch_bounds__(256)
void k_swiglu_bf16(
    const __hip_bfloat16* __restrict__ gate_up,
    __hip_bfloat16* __restrict__ out,
    int32_t M, int32_t inner_dim)
{
    int64_t total = static_cast<int64_t>(M) * inner_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t col = static_cast<int32_t>(idx % inner_dim);
    int32_t row = static_cast<int32_t>(idx / inner_dim);
    const __hip_bfloat16* r_ptr = gate_up + static_cast<int64_t>(row) * (2 * inner_dim);
    float gate = __bfloat162float(r_ptr[col]);
    float up = __bfloat162float(r_ptr[inner_dim + col]);
    out[idx] = __float2bfloat16(fast_silu(gate) * up);
}

__global__ __launch_bounds__(256)
void k_gelu_bf16(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ y,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    y[idx] = __float2bfloat16(fast_gelu(__bfloat162float(x[idx])));
}

__global__ __launch_bounds__(256)
void k_scaled_residual_add_bf16(
    __hip_bfloat16* __restrict__ residual_inout,
    const __hip_bfloat16* __restrict__ delta,
    const __hip_bfloat16* __restrict__ scale_vec,
    int32_t M, int32_t D)
{
    int64_t total = static_cast<int64_t>(M) * D;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t col = static_cast<int32_t>(idx % D);
    float r = __bfloat162float(residual_inout[idx]);
    float d = __bfloat162float(delta[idx]);
    float s = scale_vec ? __bfloat162float(scale_vec[col]) : 1.0f;
    residual_inout[idx] = __float2bfloat16(fmaf(d, s, r));
}

// Bitwise-shift zero-division fast path for patch_size==16, patch_size_t==4, out_channels==3.
// Grid: (latent_w, latent_h, batch * latent_t), Block: 256 (16x16 spatial pixels per patch).
__global__ __launch_bounds__(256)
void k_unpatchify_finalize_rgb_thwc_p16t4(
    const __hip_bfloat16* __restrict__ proj_tokens,
    float* __restrict__ out_rgb_bthwc,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    r9700::kernels::FastDivmod fd_lt,
    bool finalize_imagenet_rgb)
{
    const int32_t lw = static_cast<int32_t>(blockIdx.x);
    const int32_t lh = static_cast<int32_t>(blockIdx.y);
    uint32_t b_u = 0u, lt_u = 0u;
    fd_lt.divmod(static_cast<uint32_t>(blockIdx.z), b_u, lt_u);
    const int32_t b  = static_cast<int32_t>(b_u);
    const int32_t lt = static_cast<int32_t>(lt_u);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t dh  = tid >> 4;
    const int32_t dw  = tid & 15;

    const int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
    const __hip_bfloat16* tok = proj_tokens + (static_cast<int64_t>(b) * seq_stride + pidx) * 3072;

    const int32_t out_t = latent_t << 2;
    const int32_t out_h = latent_h << 4;
    const int32_t out_w = latent_w << 4;
    const int32_t fh = (lh << 4) + dh;
    const int32_t fw = (lw << 4) + dw;
    const int64_t frame_stride3 = static_cast<int64_t>(out_h) * out_w * 3;
    float* out_base = out_rgb_bthwc + ((((static_cast<int64_t>(b) * out_t + (lt << 2)) * out_h + fh) * out_w + fw) * 3);

    #pragma unroll
    for (int32_t dt = 0; dt < 4; ++dt) {
        const int32_t sub0 = (dt << 8) + tid;
        float vr = __bfloat162float(tok[sub0]);
        float vg = __bfloat162float(tok[sub0 + 1024]);
        float vb = __bfloat162float(tok[sub0 + 2048]);
        if (finalize_imagenet_rgb) {
            vr = fminf(fmaxf(fmaf(vr, 0.229f, 0.485f), 0.0f), 1.0f);
            vg = fminf(fmaxf(fmaf(vg, 0.224f, 0.456f), 0.0f), 1.0f);
            vb = fminf(fmaxf(fmaf(vb, 0.225f, 0.406f), 0.0f), 1.0f);
        }
        float* dst = out_base + static_cast<int64_t>(dt) * frame_stride3;
        dst[0] = vr;
        dst[1] = vg;
        dst[2] = vb;
    }
}

__global__ __launch_bounds__(256)
void k_unpatchify_finalize_rgb_thwc(
    const __hip_bfloat16* __restrict__ proj_tokens,
    float* __restrict__ out_rgb_bthwc,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb)
{
    int32_t out_t = latent_t * patch_size_t;
    int32_t out_h = latent_h * patch_size;
    int32_t out_w = latent_w * patch_size;
    int64_t total_pixels = static_cast<int64_t>(batch) * out_t * out_h * out_w * out_channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int32_t c = static_cast<int32_t>(idx % out_channels);
    int64_t rem = idx / out_channels;
    int32_t fw = static_cast<int32_t>(rem % out_w);
    rem /= out_w;
    int32_t fh = static_cast<int32_t>(rem % out_h);
    rem /= out_h;
    int32_t ft = static_cast<int32_t>(rem % out_t);
    int32_t b = static_cast<int32_t>(rem / out_t);

    int32_t lt = ft / patch_size_t;
    int32_t dt = ft % patch_size_t;
    int32_t lh = fh / patch_size;
    int32_t dh = fh % patch_size;
    int32_t lw = fw / patch_size;
    int32_t dw = fw % patch_size;

    int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
    int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    int32_t sub = (((c * patch_size_t + dt) * patch_size + dh) * patch_size) + dw;

    const __hip_bfloat16* tok = proj_tokens +
        (static_cast<int64_t>(b) * seq_stride + pidx) * patch_dim;
    float v = __bfloat162float(tok[sub]);
    if (finalize_imagenet_rgb) {
        float std_c = (c == 0) ? 0.229f : ((c == 1) ? 0.224f : 0.225f);
        float mean_c = (c == 0) ? 0.485f : ((c == 1) ? 0.456f : 0.406f);
        v = fminf(fmaxf(fmaf(v, std_c, mean_c), 0.0f), 1.0f);
    }
    out_rgb_bthwc[idx] = v;
}

struct alignas(16) Half8 { __half v[8]; };

// v0.5.0 Stage D: Vectorized uint4/BF16x8 unpatchify to FP16 (__half, NEVER BF16!),
// emitting only active frames [frame_start, frame_start + frame_count) and skipping discarded edge frames.
// Grid: (latent_w, latent_h, batch * n_lt), Block: 128 (4 waves = 4 dt frames x 16 dh rows x 2 halves of 8 pixels).
__global__ __launch_bounds__(128)
void k_unpatchify_finalize_rgb_thwc_p16t4_f16(
    const __hip_bfloat16* __restrict__ proj_tokens,
    __half* __restrict__ out_rgb_bthwc_f16,
    int32_t seq_stride,
    int32_t latent_h, int32_t latent_w,
    int32_t lt_start,
    r9700::kernels::FastDivmod fd_n_lt,
    int32_t frame_start,
    int32_t frame_count,
    bool finalize_imagenet_rgb)
{
    const int32_t lw = static_cast<int32_t>(blockIdx.x);
    const int32_t lh = static_cast<int32_t>(blockIdx.y);
    uint32_t b_u = 0u, lt_rel_u = 0u;
    fd_n_lt.divmod(static_cast<uint32_t>(blockIdx.z), b_u, lt_rel_u);
    const int32_t b  = static_cast<int32_t>(b_u);
    const int32_t lt = lt_start + static_cast<int32_t>(lt_rel_u);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t dt  = tid >> 5;
    const int32_t ft  = (lt << 2) + dt;
    if (ft < frame_start || ft >= frame_start + frame_count) return;

    const int32_t dh      = (tid >> 1) & 15;
    const int32_t dw_half = tid & 1;
    const int32_t sub0    = (dt << 8) + (dh << 4) + (dw_half << 3);

    const int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
    const __hip_bfloat16* tok = proj_tokens + (static_cast<int64_t>(b) * seq_stride + pidx) * 3072;

    const BF16x8 pr = *reinterpret_cast<const BF16x8*>(tok + sub0);
    const BF16x8 pg = *reinterpret_cast<const BF16x8*>(tok + sub0 + 1024);
    const BF16x8 pb = *reinterpret_cast<const BF16x8*>(tok + sub0 + 2048);

    __half hr[8], hg[8], hb[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float vr = __bfloat162float(pr.v[i]);
        float vg = __bfloat162float(pg.v[i]);
        float vb = __bfloat162float(pb.v[i]);
        if (finalize_imagenet_rgb) {
            vr = fminf(fmaxf(fmaf(vr, 0.229f, 0.485f), 0.0f), 1.0f);
            vg = fminf(fmaxf(fmaf(vg, 0.224f, 0.456f), 0.0f), 1.0f);
            vb = fminf(fmaxf(fmaf(vb, 0.225f, 0.406f), 0.0f), 1.0f);
        }
        hr[i] = __float2half(vr);
        hg[i] = __float2half(vg);
        hb[i] = __float2half(vb);
    }

    Half8 s0{{hr[0], hg[0], hb[0], hr[1], hg[1], hb[1], hr[2], hg[2]}};
    Half8 s1{{hb[2], hr[3], hg[3], hb[3], hr[4], hg[4], hb[4], hr[5]}};
    Half8 s2{{hg[5], hb[5], hr[6], hg[6], hb[6], hr[7], hg[7], hb[7]}};

    const int32_t out_ft = ft - frame_start;
    const int32_t out_h  = latent_h << 4;
    const int32_t out_w  = latent_w << 4;
    const int32_t fh     = (lh << 4) + dh;
    const int32_t fw0    = (lw << 4) + (dw_half << 3);
    __half* dst = out_rgb_bthwc_f16 + ((((static_cast<int64_t>(b) * frame_count + out_ft) * out_h + fh) * out_w + fw0) * 3);
    Half8* dst_h8 = reinterpret_cast<Half8*>(dst);
    dst_h8[0] = s0;
    dst_h8[1] = s1;
    dst_h8[2] = s2;
}

__global__ __launch_bounds__(256)
void k_unpatchify_finalize_rgb_thwc_f16(
    const __hip_bfloat16* __restrict__ proj_tokens,
    __half* __restrict__ out_rgb_bthwc_f16,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb,
    int32_t frame_start,
    int32_t frame_count)
{
    int32_t out_h = latent_h * patch_size;
    int32_t out_w = latent_w * patch_size;
    int64_t total_pixels = static_cast<int64_t>(batch) * frame_count * out_h * out_w * out_channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int32_t c = static_cast<int32_t>(idx % out_channels);
    int64_t rem = idx / out_channels;
    int32_t fw = static_cast<int32_t>(rem % out_w);
    rem /= out_w;
    int32_t fh = static_cast<int32_t>(rem % out_h);
    rem /= out_h;
    int32_t out_ft = static_cast<int32_t>(rem % frame_count);
    int32_t b = static_cast<int32_t>(rem / frame_count);
    int32_t ft = frame_start + out_ft;

    int32_t lt = ft / patch_size_t;
    int32_t dt = ft % patch_size_t;
    int32_t lh = fh / patch_size;
    int32_t dh = fh % patch_size;
    int32_t lw = fw / patch_size;
    int32_t dw = fw % patch_size;

    int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
    int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    int32_t sub = (((c * patch_size_t + dt) * patch_size + dh) * patch_size) + dw;

    const __hip_bfloat16* tok = proj_tokens +
        (static_cast<int64_t>(b) * seq_stride + pidx) * patch_dim;
    float v = __bfloat162float(tok[sub]);
    if (finalize_imagenet_rgb) {
        float std_c = (c == 0) ? 0.229f : ((c == 1) ? 0.224f : 0.225f);
        float mean_c = (c == 0) ? 0.485f : ((c == 1) ? 0.456f : 0.406f);
        v = fminf(fmaxf(fmaf(v, std_c, mean_c), 0.0f), 1.0f);
    }
    out_rgb_bthwc_f16[idx] = __float2half(v);
}

__global__ __launch_bounds__(256)
void k_patchify_rgb_thwc_to_bf16(
    const float* __restrict__ in_rgb_bthwc,
    __hip_bfloat16* __restrict__ out_patch_tokens,
    int32_t batch,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t channels, int32_t patch_size_t, int32_t patch_size)
{
    int32_t patch_dim = channels * patch_size_t * patch_size * patch_size;
    int64_t num_patches = static_cast<int64_t>(latent_t) * latent_h * latent_w;
    int64_t total = static_cast<int64_t>(batch) * num_patches * patch_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t sub = static_cast<int32_t>(idx % patch_dim);
    int64_t bp = idx / patch_dim;
    int64_t pidx = bp % num_patches;
    int32_t b = static_cast<int32_t>(bp / num_patches);

    int32_t lw = static_cast<int32_t>(pidx % latent_w);
    int64_t th = pidx / latent_w;
    int32_t lh = static_cast<int32_t>(th % latent_h);
    int32_t lt = static_cast<int32_t>(th / latent_h);

    int32_t dw = sub % patch_size;
    int32_t t1 = sub / patch_size;
    int32_t dh = t1 % patch_size;
    int32_t t2 = t1 / patch_size;
    int32_t dt = t2 % patch_size_t;
    int32_t c = t2 / patch_size_t;

    int32_t in_t = latent_t * patch_size_t;
    int32_t in_h = latent_h * patch_size;
    int32_t in_w = latent_w * patch_size;
    int32_t ft = lt * patch_size_t + dt;
    int32_t fh = lh * patch_size + dh;
    int32_t fw = lw * patch_size + dw;

    int64_t in_idx = ((((static_cast<int64_t>(b) * in_t + ft) * in_h + fh) * in_w + fw) * channels) + c;
    out_patch_tokens[idx] = __float2bfloat16(in_rgb_bthwc[in_idx]);
}

__global__ __launch_bounds__(256)
void k_convert_f16_to_bf16(
    const __half* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(__half2float(src[idx]));
}

__global__ __launch_bounds__(256)
void k_convert_f32_to_bf16(
    const float* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(src[idx]);
}

// Native gfx1201 Wave32 BF16 16x16x16 WMMA Online-Softmax FlashAttention for ViT3D D_head == 64.
// Grid: (ceil(S / 64), H, 1), Block: 128 threads (4 Wave32s, 16 query rows per wave).
// Streams KV in tiles of Bc = 32 using LDS smem_k[32][72] and transposed smem_vt[64][40].
__global__ __launch_bounds__(128)
void k_vit3d_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S,
    int32_t H,
    float scale)
{
    constexpr int32_t kD = 64;
    constexpr int32_t kBc = 32;
    __shared__ alignas(16) short smem_k[kBc][72];
    __shared__ alignas(16) short smem_vt[kD][40];

    const int32_t qb64 = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;     // 0..1
    const int32_t idx16 = lane & 15;    // 0..15

    const int64_t qkv_stride = static_cast<int64_t>(3) * H * kD;
    const int64_t q_off_h = static_cast<int64_t>(3 * h + 0) * kD;
    const int64_t k_off_h = static_cast<int64_t>(3 * h + 1) * kD;
    const int64_t v_off_h = static_cast<int64_t>(3 * h + 2) * kD;

    const int32_t q_row = qb64 * 64 + wave_id * 16 + idx16;
    const int32_t q_clamped = (q_row < S) ? q_row : (S - 1);

#if defined(__gfx1100__)
    using s16x16 = short __attribute__((ext_vector_type(16)));
    auto load_s16x16_a16 = [](const short* p) __attribute__((always_inline)) -> s16x16 {
        const s16x8 lo = *reinterpret_cast<const s16x8*>(p);
        const s16x8 hi = *reinterpret_cast<const s16x8*>(p + 8);
        return s16x16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                      hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
    };
    auto swap_half_u32 = [](uint32_t u) __attribute__((always_inline)) -> uint32_t {
        return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
    };
    auto pack_bf16_pair = [](float a, float b) __attribute__((always_inline)) -> uint32_t {
        const uint32_t ua = __float_as_uint(a);
        const uint32_t ub = __float_as_uint(b);
        const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
        const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
        return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
    };

    s16x16 q_reg[4];
    const short* q_ptr = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(q_clamped) * qkv_stride + q_off_h);
    #pragma unroll
    for (int32_t ds = 0; ds < 4; ++ds) {
        q_reg[ds] = load_s16x16_a16(q_ptr + ds * 16);
    }

    f32x8 o_acc[4];
    #pragma unroll
    for (int32_t dt = 0; dt < 4; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    for (int32_t kb = 0; kb < S; kb += kBc) {
        #pragma unroll
        for (int32_t p = 0; p < 16; ++p) {
            int32_t lin = tid + p * 128;
            int32_t r = lin >> 6;
            int32_t d = lin & 63;
            int32_t gk = kb + r;
            short kv = 0;
            short vv = 0;
            if (gk < S) {
                const short* row_base = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(gk) * qkv_stride);
                kv = row_base[k_off_h + d];
                vv = row_base[v_off_h + d];
            }
            smem_k[r][d] = kv;
            smem_vt[d][r] = vv;
        }
        lds_barrier_gfx12();

        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_sub_base = kb + ks * 16;
            if (k_sub_base < S) {
                f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int32_t ds = 0; ds < 4; ++ds) {
                    s16x16 a_k = load_s16x16_a16(&smem_k[ks * 16 + idx16][ds * 16]);
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_k, q_reg[ds], s_acc);
                }

                float m_local = -1e30f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    const int32_t k_pos = k_sub_base + 2 * r + half;
                    float sv = (k_pos < S) ? (s_acc[r] * scale_log2e) : -1e30f;
                    s_acc[r] = sv;
                    m_local = fmaxf(m_local, sv);
                }
                float m_sub = fmaxf(m_local, swap_half_wave32(m_local));
                if (m_sub > m_i) {
                    float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                    l_i *= alpha;
                    #pragma unroll
                    for (int32_t dt = 0; dt < 4; ++dt) {
                        o_acc[dt] *= alpha;
                    }
                    m_i = m_sub;
                }

                float pv[8];
                float p_sum = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    const int32_t k_pos = k_sub_base + 2 * r + half;
                    pv[r] = (k_pos < S) ? __builtin_amdgcn_exp2f(s_acc[r] - m_i) : 0.0f;
                    p_sum += pv[r];
                }
                l_i += p_sum + swap_half_wave32(p_sum);

                uint32_t my_u[4];
                my_u[0] = pack_bf16_pair(pv[0], pv[1]);
                my_u[1] = pack_bf16_pair(pv[2], pv[3]);
                my_u[2] = pack_bf16_pair(pv[4], pv[5]);
                my_u[3] = pack_bf16_pair(pv[6], pv[7]);
                uint32_t p_w[8];
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const uint32_t oth = swap_half_u32(my_u[i]);
                    const uint32_t ev = (half == 0) ? my_u[i] : oth;
                    const uint32_t od = (half == 0) ? oth : my_u[i];
                    p_w[2 * i + 0] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
                    p_w[2 * i + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
                }
                s16x16 p_bf16 = __builtin_bit_cast(s16x16, p_w);

                #pragma unroll
                for (int32_t dt = 0; dt < 4; ++dt) {
                    s16x16 a_vt = load_s16x16_a16(&smem_vt[dt * 16 + idx16][ks * 16]);
                    o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vt, p_bf16, o_acc[dt]);
                }
            }
        }
        lds_barrier_gfx12();
    }

    if (q_row < S) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        short* out_row = reinterpret_cast<short*>(out_bf16 + (static_cast<int64_t>(q_row) * H + h) * kD);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            const uint32_t m0 = pack_bf16_pair(o_acc[dt][0] * inv_l, o_acc[dt][1] * inv_l);
            const uint32_t m1 = pack_bf16_pair(o_acc[dt][2] * inv_l, o_acc[dt][3] * inv_l);
            const uint32_t m2 = pack_bf16_pair(o_acc[dt][4] * inv_l, o_acc[dt][5] * inv_l);
            const uint32_t m3 = pack_bf16_pair(o_acc[dt][6] * inv_l, o_acc[dt][7] * inv_l);
            const uint32_t r0 = swap_half_u32((half == 0) ? m2 : m0);
            const uint32_t r1 = swap_half_u32((half == 0) ? m3 : m1);
            const uint32_t ev0 = (half == 0) ? m0 : r0;
            const uint32_t od0 = (half == 0) ? r0 : m2;
            const uint32_t ev1 = (half == 0) ? m1 : r1;
            const uint32_t od1 = (half == 0) ? r1 : m3;
            const uint4 out_u4 = make_uint4(
                __builtin_amdgcn_perm(od0, ev0, 0x05040100u),
                __builtin_amdgcn_perm(od0, ev0, 0x07060302u),
                __builtin_amdgcn_perm(od1, ev1, 0x05040100u),
                __builtin_amdgcn_perm(od1, ev1, 0x07060302u));
            *reinterpret_cast<uint4*>(out_row + dt * 16 + half * 8) = out_u4;
        }
    }
#else
    // Load Q[q_row, 0..63] into persistent registers (4 slices of 16 -> 8 bf16 per half-wave)
    s16x8 q_reg[4];
    const short* q_ptr = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(q_clamped) * qkv_stride + q_off_h);
    #pragma unroll
    for (int32_t ds = 0; ds < 4; ++ds) {
        q_reg[ds] = *reinterpret_cast<const s16x8*>(q_ptr + ds * 16 + half * 8);
    }

    f32x8 o_acc[4];
    #pragma unroll
    for (int32_t dt = 0; dt < 4; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    for (int32_t kb = 0; kb < S; kb += kBc) {
        // Cooperative load of K[32, 64] and V[32, 64] -> smem_vt[64, 32] across 128 threads (16 elems/thread)
        #pragma unroll
        for (int32_t p = 0; p < 16; ++p) {
            int32_t lin = tid + p * 128; // 0..2047
            int32_t r = lin >> 6;        // 0..31
            int32_t d = lin & 63;        // 0..63
            int32_t gk = kb + r;
            short kv = 0;
            short vv = 0;
            if (gk < S) {
                const short* row_base = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(gk) * qkv_stride);
                kv = row_base[k_off_h + d];
                vv = row_base[v_off_h + d];
            }
            smem_k[r][d] = kv;
            smem_vt[d][r] = vv;
        }
        lds_barrier_gfx12();

        // Process the two 16-key sub-tiles (ks = 0, 1)
        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_sub_base = kb + ks * 16;
            if (k_sub_base < S) {
                f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int32_t ds = 0; ds < 4; ++ds) {
                    s16x8 a_k = *reinterpret_cast<const s16x8*>(&smem_k[ks * 16 + idx16][ds * 16 + half * 8]);
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_k, q_reg[ds], s_acc);
                }

                const int32_t k_lane_base = k_sub_base + half * 8;
                float m_local = -1e30f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    float sv = (k_lane_base + r < S) ? (s_acc[r] * scale_log2e) : -1e30f;
                    s_acc[r] = sv;
                    m_local = fmaxf(m_local, sv);
                }
                float m_sub = fmaxf(m_local, swap_half_wave32(m_local));
                if (m_sub > m_i) {
                    float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                    l_i *= alpha;
                    #pragma unroll
                    for (int32_t dt = 0; dt < 4; ++dt) {
                        o_acc[dt] *= alpha;
                    }
                    m_i = m_sub;
                }

                s16x8 p_bf16;
                float p_sum = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    float p_val = (k_lane_base + r < S) ? __builtin_amdgcn_exp2f(s_acc[r] - m_i) : 0.0f;
                    p_sum += p_val;
                    __hip_bfloat16 pb = __float2bfloat16(p_val);
                    p_bf16[r] = __builtin_bit_cast(short, pb);
                }
                l_i += p_sum + swap_half_wave32(p_sum);

                #pragma unroll
                for (int32_t dt = 0; dt < 4; ++dt) {
                    s16x8 a_vt = *reinterpret_cast<const s16x8*>(&smem_vt[dt * 16 + idx16][ks * 16 + half * 8]);
                    o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_vt, p_bf16, o_acc[dt]);
                }
            }
        }
        lds_barrier_gfx12();
    }

    if (q_row < S) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        short* out_row = reinterpret_cast<short*>(out_bf16 + (static_cast<int64_t>(q_row) * H + h) * kD);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            s16x8 out_vec;
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                __hip_bfloat16 ob = __float2bfloat16(o_acc[dt][r] * inv_l);
                out_vec[r] = __builtin_bit_cast(short, ob);
            }
            *reinterpret_cast<s16x8*>(out_row + dt * 16 + half * 8) = out_vec;
        }
    }
#endif
}

} // namespace

void launch_denorm_post_quant_to_tokens_bf16(
    const float* z_norm_ncthw,
    const float* latents_mean,
    const float* latents_std,
    const float* post_quant_w_f32,
    const float* post_quant_b_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t batch, int32_t c_in, int32_t c_out,
    int32_t t, int32_t h, int32_t w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * h * w * c_out;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_denorm_post_quant_to_tokens_bf16, grid, block, 0, stream,
                       z_norm_ncthw, latents_mean, latents_std,
                       post_quant_w_f32, post_quant_b_f32, out_tokens_bf16,
                       batch, c_in, c_out, t, h, w);
}

void launch_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* patch_embeds,
    const __hip_bfloat16* register_tokens,
    __hip_bfloat16* out_seq,
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * (num_patches + num_reg + 1) * dim;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_append_register_and_zero_tokens_bf16, grid, block, 0, stream,
                       patch_embeds, register_tokens, out_seq, batch, num_patches, num_reg, dim);
}

void launch_build_3d_rope_cos_sin(
    float* out_cos,
    float* out_sin,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(latent_t * latent_h * latent_w + num_suffix) * (rot_dim / 2);
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_build_3d_rope_cos_sin, grid, block, 0, stream,
                       out_cos, out_sin, latent_t, latent_h, latent_w, num_suffix, rot_dim, rotary_base);
}

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* y,
    int32_t M, int32_t D, float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(M));
    if (((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) &&
        (weight == nullptr || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u))) {
        hipLaunchKernelGGL(k_rmsnorm_bf16_vec8, grid, block, 0, stream,
                           x, weight, y, M, D >> 3, 1.0f / static_cast<float>(D), eps);
        return;
    }
    hipLaunchKernelGGL(k_rmsnorm_bf16, grid, block, 0, stream, x, weight, y, M, D, eps);
}

void launch_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    const __hip_bfloat16* bias,
    __hip_bfloat16* y,
    int32_t M, int32_t D, float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(M));
    if (((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) &&
        (weight == nullptr || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)) &&
        (bias == nullptr || ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u))) {
        hipLaunchKernelGGL(k_layernorm_bf16_vec8, grid, block, 0, stream,
                           x, weight, bias, y, M, D >> 3, 1.0f / static_cast<float>(D), eps);
        return;
    }
    hipLaunchKernelGGL(k_layernorm_bf16, grid, block, 0, stream, x, weight, bias, y, M, D, eps);
}

void launch_qk_unit_rmsnorm_3d_rope_bf16(
    __hip_bfloat16* qkv_bf16,
    const float* cos_f32,
    const float* sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim,
    float eps,
    hipStream_t stream)
{
    int64_t total_heads = static_cast<int64_t>(batch) * S * 2 * H;
    if (total_heads <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total_heads + 7) / 8));
    hipLaunchKernelGGL(k_qk_unit_rmsnorm_3d_rope_bf16, grid, block, 0, stream,
                       qkv_bf16, cos_f32, sin_f32, batch, S, H, D_head, rot_dim, eps);
}

void launch_swiglu_bf16(
    const __hip_bfloat16* gate_up,
    __hip_bfloat16* out,
    int32_t M, int32_t inner_dim,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * inner_dim;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_swiglu_bf16, grid, block, 0, stream, gate_up, out, M, inner_dim);
}

void launch_gelu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_gelu_bf16, grid, block, 0, stream, x, y, numel);
}

void launch_scaled_residual_add_bf16(
    __hip_bfloat16* residual_inout,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* scale_vec,
    int32_t M, int32_t D,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * D;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_scaled_residual_add_bf16, grid, block, 0, stream,
                       residual_inout, delta, scale_vec, M, D);
}

void launch_unpatchify_finalize_rgb_thwc(
    const __hip_bfloat16* proj_tokens,
    float* out_rgb_bthwc,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb,
    hipStream_t stream)
{
    if (batch <= 0 || latent_t <= 0 || latent_h <= 0 || latent_w <= 0 ||
        out_channels <= 0 || patch_size_t <= 0 || patch_size <= 0) return;
    const int64_t b_lt = static_cast<int64_t>(batch) * latent_t;
    if (patch_size == 16 && patch_size_t == 4 && out_channels == 3 && b_lt <= 65535) {
        const auto fd_lt = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(latent_t));
        dim3 grid(static_cast<uint32_t>(latent_w), static_cast<uint32_t>(latent_h), static_cast<uint32_t>(b_lt));
        hipLaunchKernelGGL(k_unpatchify_finalize_rgb_thwc_p16t4, grid, dim3(256), 0, stream,
                           proj_tokens, out_rgb_bthwc, seq_stride, latent_t, latent_h, latent_w,
                           fd_lt, finalize_imagenet_rgb);
        return;
    }
    int64_t total = static_cast<int64_t>(batch) * (latent_t * patch_size_t) *
                    (latent_h * patch_size) * (latent_w * patch_size) * out_channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_unpatchify_finalize_rgb_thwc, grid, block, 0, stream,
                       proj_tokens, out_rgb_bthwc, batch, seq_stride,
                       latent_t, latent_h, latent_w, out_channels, patch_size_t, patch_size,
                       finalize_imagenet_rgb);
}

void launch_unpatchify_finalize_rgb_thwc_f16(
    const __hip_bfloat16* proj_tokens,
    __half* out_rgb_bthwc_f16,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb,
    int32_t frame_start,
    int32_t frame_count,
    hipStream_t stream)
{
    if (batch <= 0 || latent_t <= 0 || latent_h <= 0 || latent_w <= 0 ||
        out_channels <= 0 || patch_size_t <= 0 || patch_size <= 0) return;
    const int32_t total_t = latent_t * patch_size_t;
    if (frame_start < 0) frame_start = 0;
    if (frame_start >= total_t) return;
    const int32_t n_frames = (frame_count < 0)
                                 ? (total_t - frame_start)
                                 : std::min(frame_count, total_t - frame_start);
    if (n_frames <= 0) return;

    if (patch_size == 16 && patch_size_t == 4 && out_channels == 3 &&
        ((reinterpret_cast<uintptr_t>(proj_tokens) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_rgb_bthwc_f16) & 15u) == 0u)) {
        const int32_t lt_start = frame_start >> 2;
        const int32_t lt_end   = (frame_start + n_frames - 1) >> 2;
        const int32_t n_lt     = lt_end - lt_start + 1;
        const int64_t b_nlt    = static_cast<int64_t>(batch) * n_lt;
        if (b_nlt <= 65535) {
            const auto fd_n_lt = r9700::kernels::FastDivmod::make(static_cast<uint32_t>(n_lt));
            dim3 grid(static_cast<uint32_t>(latent_w), static_cast<uint32_t>(latent_h), static_cast<uint32_t>(b_nlt));
            hipLaunchKernelGGL(k_unpatchify_finalize_rgb_thwc_p16t4_f16, grid, dim3(128), 0, stream,
                               proj_tokens, out_rgb_bthwc_f16, seq_stride, latent_h, latent_w,
                               lt_start, fd_n_lt, frame_start, n_frames, finalize_imagenet_rgb);
            return;
        }
    }
    int64_t total = static_cast<int64_t>(batch) * n_frames *
                    (latent_h * patch_size) * (latent_w * patch_size) * out_channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_unpatchify_finalize_rgb_thwc_f16, grid, block, 0, stream,
                       proj_tokens, out_rgb_bthwc_f16, batch, seq_stride,
                       latent_t, latent_h, latent_w, out_channels, patch_size_t, patch_size,
                       finalize_imagenet_rgb, frame_start, n_frames);
}

void launch_patchify_rgb_thwc_to_bf16(
    const float* in_rgb_bthwc,
    __hip_bfloat16* out_patch_tokens,
    int32_t batch,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t channels, int32_t patch_size_t, int32_t patch_size,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * latent_t * latent_h * latent_w *
                    (channels * patch_size_t * patch_size * patch_size);
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_patchify_rgb_thwc_to_bf16, grid, block, 0, stream,
                       in_rgb_bthwc, out_patch_tokens, batch,
                       latent_t, latent_h, latent_w, channels, patch_size_t, patch_size);
}

void launch_convert_f16_to_bf16(
    const __half* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_convert_f16_to_bf16, grid, block, 0, stream, src, dst, numel);
}

void launch_convert_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_convert_f32_to_bf16, grid, block, 0, stream, src, dst, numel);
}

void launch_vit3d_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream)
{
    if (S <= 0 || H <= 0) return;
    dim3 block(128);
    dim3 grid(static_cast<uint32_t>((S + 63) / 64), static_cast<uint32_t>(H), 1);
    hipLaunchKernelGGL(k_vit3d_flash_attn_d64_wmma_bf16, grid, block, 0, stream,
                       qkv_bf16, out_bf16, S, H, scale);
}

} // namespace r9700::video_vae::kernels

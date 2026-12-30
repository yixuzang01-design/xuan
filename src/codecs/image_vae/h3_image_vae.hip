#include "codecs/image_vae/h3_image_vae.hpp"
#include <cmath>

namespace r9700::image_vae::kernels {

namespace {

using s16x8 = short __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kLog2E = 1.44269504088896340736f;

// Pure gfx1201 Wave32 butterfly sum using DPP + permlane16 + permlanex16 (zero ds_bpermute).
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

// Cross-half Wave32 lane^16 swap via v_permlanex16_b32 (zero ds_bpermute).
__device__ __forceinline__ float swap_half_wave32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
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

__global__ __launch_bounds__(256)
void k_extract_denorm_post_quant_2d_bf16(
    const float* __restrict__ z_norm_nchw,
    const float* __restrict__ latents_mean,
    const float* __restrict__ latents_std,
    const float* __restrict__ post_quant_w_f32,
    const float* __restrict__ post_quant_b_f32,
    __hip_bfloat16* __restrict__ out_tokens_bf16,
    int32_t batch,
    int32_t c_in,
    int32_t c_out,
    int32_t full_lh,
    int32_t full_lw,
    int32_t y0_lh,
    int32_t x0_lw,
    int32_t tile_lh,
    int32_t tile_lw)
{
    int64_t tile_hw = static_cast<int64_t>(tile_lh) * tile_lw;
    int64_t full_hw = static_cast<int64_t>(full_lh) * full_lw;
    int64_t total = static_cast<int64_t>(batch) * tile_hw * c_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t co = static_cast<int32_t>(idx % c_out);
    int64_t b_sp = idx / c_out;
    int32_t b = static_cast<int32_t>(b_sp / tile_hw);
    int64_t sp = b_sp % tile_hw;
    int32_t ty = static_cast<int32_t>(sp / tile_lw);
    int32_t tx = static_cast<int32_t>(sp % tile_lw);

    int64_t full_sp = static_cast<int64_t>(y0_lh + ty) * full_lw + (x0_lw + tx);
    const float* b_z = z_norm_nchw + static_cast<int64_t>(b) * c_in * full_hw + full_sp;
    const float* w_row = post_quant_w_f32 + static_cast<int64_t>(co) * c_in;

    float acc = post_quant_b_f32 ? post_quant_b_f32[co] : 0.0f;
    for (int32_t ci = 0; ci < c_in; ++ci) {
        float z_raw = fmaf(b_z[static_cast<int64_t>(ci) * full_hw], latents_std[ci], latents_mean[ci]);
        acc = fmaf(z_raw, w_row[ci], acc);
    }
    out_tokens_bf16[idx] = __float2bfloat16(acc);
}

__global__ __launch_bounds__(256)
void k_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* __restrict__ patch_embeds,
    const __hip_bfloat16* __restrict__ register_tokens,
    __hip_bfloat16* __restrict__ out_seq,
    int32_t batch,
    int32_t num_patches,
    int32_t num_reg,
    int32_t dim)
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
void k_build_2d_rope_cos_sin(
    float* __restrict__ out_cos,
    float* __restrict__ out_sin,
    int32_t latent_h,
    int32_t latent_w,
    int32_t num_suffix,
    int32_t rot_dim,
    float rotary_base)
{
    int32_t half_rot = rot_dim >> 1;
    int32_t freqs_per_axis = rot_dim >> 2; // n_dim == 2 -> 2 * n_dim = 4
    int32_t num_patches = latent_h * latent_w;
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

    int32_t lh = s / latent_w;
    int32_t lw = s % latent_w;
    int32_t ax = pair_idx / freqs_per_axis;
    int32_t f = pair_idx % freqs_per_axis;

    float coord = (ax == 0)
        ? (2.0f * ((static_cast<float>(lh) + 0.5f) / static_cast<float>(latent_h)) - 1.0f)
        : (2.0f * ((static_cast<float>(lw) + 0.5f) / static_cast<float>(latent_w)) - 1.0f);

    float exponent = static_cast<float>(4 * f) / static_cast<float>(rot_dim);
    float inv_freq = 1.0f / powf(rotary_base, exponent);
    float angle = kTwoPi * coord * inv_freq;
    out_cos[idx] = cosf(angle);
    out_sin[idx] = sinf(angle);
}

__global__ __launch_bounds__(256)
void k_rmsnorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int32_t M,
    int32_t D,
    float eps)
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

__global__ __launch_bounds__(256)
void k_layernorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ y,
    int32_t M,
    int32_t D,
    float eps)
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

// Per-head unit-scale QK RMSNorm + 2D Split-Half RoPE inplace on Q and K in qkv_bf16 [B*S, 3*H*D_head].
__global__ __launch_bounds__(256)
void k_qk_unit_rmsnorm_2d_rope_bf16(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t batch,
    int32_t S,
    int32_t H,
    int32_t D_head,
    int32_t rot_dim,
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
        float rstd = rsqrtf(sq / static_cast<float>(D_head) + eps);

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

    if (active && rot_dim > 0 && rot_dim <= 128) {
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

// Pure native gfx1201 Wave32 BF16->FP32 16x16x16 WMMA Online-Softmax FlashAttention for D_head == 64.
// Grid: (ceil(S / 64), H, B_tiles), Block: 128 threads (4 Wave32s, 16 query rows per wave).
__global__ __launch_bounds__(128)
void k_image_vit_flash_attn_d64_wmma_bf16(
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
    const int32_t b_tile = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5; // 0..3
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;   // 0..1
    const int32_t idx16 = lane & 15;  // 0..15

    const int64_t qkv_stride = static_cast<int64_t>(3) * H * kD;
    const int64_t out_stride = static_cast<int64_t>(H) * kD;
    const __hip_bfloat16* qkv_tile = qkv_bf16 + static_cast<int64_t>(b_tile) * S * qkv_stride;
    __hip_bfloat16* out_tile = out_bf16 + static_cast<int64_t>(b_tile) * S * out_stride;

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
    const short* q_ptr = reinterpret_cast<const short*>(qkv_tile + static_cast<int64_t>(q_clamped) * qkv_stride + q_off_h);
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
                const short* row_base = reinterpret_cast<const short*>(qkv_tile + static_cast<int64_t>(gk) * qkv_stride);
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
        short* out_row = reinterpret_cast<short*>(out_tile + static_cast<int64_t>(q_row) * out_stride + static_cast<int64_t>(h) * kD);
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
    s16x8 q_reg[4];
    const short* q_ptr = reinterpret_cast<const short*>(qkv_tile + static_cast<int64_t>(q_clamped) * qkv_stride + q_off_h);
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
        #pragma unroll
        for (int32_t p = 0; p < 16; ++p) {
            int32_t lin = tid + p * 128;
            int32_t r = lin >> 6;
            int32_t d = lin & 63;
            int32_t gk = kb + r;
            short kv = 0;
            short vv = 0;
            if (gk < S) {
                const short* row_base = reinterpret_cast<const short*>(qkv_tile + static_cast<int64_t>(gk) * qkv_stride);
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
        short* out_row = reinterpret_cast<short*>(out_tile + static_cast<int64_t>(q_row) * out_stride + static_cast<int64_t>(h) * kD);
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

__global__ __launch_bounds__(256)
void k_swiglu_bf16(
    const __hip_bfloat16* __restrict__ gate_up,
    __hip_bfloat16* __restrict__ out,
    int32_t M,
    int32_t inner_dim)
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
void k_scaled_residual_add_bf16(
    __hip_bfloat16* __restrict__ residual_inout,
    const __hip_bfloat16* __restrict__ delta,
    const __hip_bfloat16* __restrict__ scale_vec,
    int32_t M,
    int32_t D)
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

__global__ __launch_bounds__(256)
void k_unpatchify_2d_chw_f32(
    const __hip_bfloat16* __restrict__ proj_tokens,
    float* __restrict__ out_chw_f32,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_h,
    int32_t latent_w,
    int32_t out_channels,
    int32_t patch_size)
{
    int32_t out_h = latent_h * patch_size;
    int32_t out_w = latent_w * patch_size;
    int32_t patch_dim = out_channels * patch_size * patch_size;
    int64_t total = static_cast<int64_t>(batch) * out_channels * out_h * out_w;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t fw = static_cast<int32_t>(idx % out_w);
    int64_t rem = idx / out_w;
    int32_t fh = static_cast<int32_t>(rem % out_h);
    rem /= out_h;
    int32_t c = static_cast<int32_t>(rem % out_channels);
    int32_t b = static_cast<int32_t>(rem / out_channels);

    int32_t lh = fh / patch_size;
    int32_t dh = fh % patch_size;
    int32_t lw = fw / patch_size;
    int32_t dw = fw % patch_size;

    int64_t token_row = static_cast<int64_t>(b) * seq_stride + (static_cast<int64_t>(lh) * latent_w + lw);
    int32_t elem = (c * patch_size + dh) * patch_size + dw;
    out_chw_f32[idx] = __bfloat162float(proj_tokens[token_row * patch_dim + elem]);
}

__global__ __launch_bounds__(256)
void k_feather_blend_2d_chw_f32(
    const float* __restrict__ src_a,
    const float* __restrict__ src_b,
    float* __restrict__ dst,
    int32_t channels,
    int32_t a_h,
    int32_t a_w,
    int32_t b_h,
    int32_t b_w,
    int32_t out_h,
    int32_t out_w,
    int32_t blend_extent,
    int32_t axis)
{
    int64_t total = static_cast<int64_t>(channels) * out_h * out_w;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t x = static_cast<int32_t>(idx % out_w);
    int64_t rem = idx / out_w;
    int32_t y = static_cast<int32_t>(rem % out_h);
    int32_t c = static_cast<int32_t>(rem / out_h);

    float val = 0.0f;
    if (axis == 0) {
        // Concatenate and feather-blend along Y (height): a[0 : a_h - ov], blend(a[-ov:], b[:ov]), b[ov:]
        const int32_t split = a_h - blend_extent;
        if (y < split) {
            val = src_a[(static_cast<int64_t>(c) * a_h + y) * a_w + x];
        } else if (y < a_h && blend_extent > 0) {
            const int32_t by = y - split;
            const float wb = static_cast<float>(by) / static_cast<float>(blend_extent);
            const float wa = 1.0f - wb;
            const float va = src_a[(static_cast<int64_t>(c) * a_h + y) * a_w + x];
            const float vb = src_b[(static_cast<int64_t>(c) * b_h + by) * b_w + x];
            val = fmaf(va, wa, vb * wb);
        } else {
            const int32_t by = y - split;
            val = src_b[(static_cast<int64_t>(c) * b_h + by) * b_w + x];
        }
    } else {
        // Concatenate and feather-blend along X (width): a[:, 0 : a_w - ov], blend(a[:, -ov:], b[:, :ov]), b[:, ov:]
        const int32_t split = a_w - blend_extent;
        if (x < split) {
            val = src_a[(static_cast<int64_t>(c) * a_h + y) * a_w + x];
        } else if (x < a_w && blend_extent > 0) {
            const int32_t bx = x - split;
            const float wb = static_cast<float>(bx) / static_cast<float>(blend_extent);
            const float wa = 1.0f - wb;
            const float va = src_a[(static_cast<int64_t>(c) * a_h + y) * a_w + x];
            const float vb = src_b[(static_cast<int64_t>(c) * b_h + y) * b_w + bx];
            val = fmaf(va, wa, vb * wb);
        } else {
            const int32_t bx = x - split;
            val = src_b[(static_cast<int64_t>(c) * b_h + y) * b_w + bx];
        }
    }
    dst[idx] = val;
}

__global__ __launch_bounds__(256)
void k_copy_subrect_chw_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t channels,
    int32_t src_h,
    int32_t src_w,
    int32_t src_y0,
    int32_t src_x0,
    int32_t dst_h,
    int32_t dst_w,
    int32_t dst_y0,
    int32_t dst_x0,
    int32_t copy_h,
    int32_t copy_w)
{
    int64_t total = static_cast<int64_t>(channels) * copy_h * copy_w;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t dx = static_cast<int32_t>(idx % copy_w);
    int64_t rem = idx / copy_w;
    int32_t dy = static_cast<int32_t>(rem % copy_h);
    int32_t c = static_cast<int32_t>(rem / copy_h);

    int64_t s_idx = (static_cast<int64_t>(c) * src_h + (src_y0 + dy)) * src_w + (src_x0 + dx);
    int64_t d_idx = (static_cast<int64_t>(c) * dst_h + (dst_y0 + dy)) * dst_w + (dst_x0 + dx);
    dst[d_idx] = src[s_idx];
}

__global__ __launch_bounds__(256)
void k_finalize_imagenet_to_rgb24(
    const float* __restrict__ raw_chw,
    float* __restrict__ out_chw_01,
    uint8_t* __restrict__ out_rgb24,
    int32_t batch,
    int32_t height,
    int32_t width)
{
    int64_t hw = static_cast<int64_t>(height) * width;
    int64_t total_px = static_cast<int64_t>(batch) * hw;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_px) return;

    int32_t b = static_cast<int32_t>(idx / hw);
    int64_t sp = idx % hw;
    const float* base = raw_chw + static_cast<int64_t>(b) * 3 * hw + sp;

    float r = fminf(1.0f, fmaxf(0.0f, fmaf(base[0 * hw], 0.229f, 0.485f)));
    float g = fminf(1.0f, fmaxf(0.0f, fmaf(base[1 * hw], 0.224f, 0.456f)));
    float bl = fminf(1.0f, fmaxf(0.0f, fmaf(base[2 * hw], 0.225f, 0.406f)));

    if (out_chw_01 != nullptr) {
        float* dst_f = out_chw_01 + static_cast<int64_t>(b) * 3 * hw + sp;
        dst_f[0 * hw] = r;
        dst_f[1 * hw] = g;
        dst_f[2 * hw] = bl;
    }
    if (out_rgb24 != nullptr) {
        uint8_t* dst_u8 = out_rgb24 + idx * 3;
        dst_u8[0] = static_cast<uint8_t>(r * 255.0f + 0.5f);
        dst_u8[1] = static_cast<uint8_t>(g * 255.0f + 0.5f);
        dst_u8[2] = static_cast<uint8_t>(bl * 255.0f + 0.5f);
    }
}

__device__ __forceinline__ int32_t reflect_coord_dev(int32_t idx, int32_t len) {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
    }
    return idx;
}

__global__ __launch_bounds__(256)
void k_composite_masked_rgb24_exact(
    const uint8_t* __restrict__ decoded_rgb24,
    const uint8_t* __restrict__ canvas_rgb24,
    const float* __restrict__ mask_px_hw,
    uint8_t* __restrict__ out_rgb24,
    int32_t height,
    int32_t width)
{
    const int64_t total_px = static_cast<int64_t>(height) * width;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_px) return;

    const float m = mask_px_hw[idx];
    const int64_t off = idx * 3;
    if (!(m > 0.0f)) {
        // Strictly bit-exact copy of unmasked canvas pixels (protected_mae == 0.0, max_diff == 0)
        out_rgb24[off + 0] = canvas_rgb24[off + 0];
        out_rgb24[off + 1] = canvas_rgb24[off + 1];
        out_rgb24[off + 2] = canvas_rgb24[off + 2];
    } else if (m >= 1.0f) {
        out_rgb24[off + 0] = decoded_rgb24[off + 0];
        out_rgb24[off + 1] = decoded_rgb24[off + 1];
        out_rgb24[off + 2] = decoded_rgb24[off + 2];
    } else {
        const float inv_m = 1.0f - m;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float dec_v = static_cast<float>(decoded_rgb24[off + c]);
            const float can_v = static_cast<float>(canvas_rgb24[off + c]);
            const float blended = fmaf(m, dec_v, inv_m * can_v);
            int32_t q = static_cast<int32_t>(floorf(blended + 0.5f));
            q = q < 0 ? 0 : (q > 255 ? 255 : q);
            out_rgb24[off + c] = static_cast<uint8_t>(q);
        }
    }
}

__global__ __launch_bounds__(256)
void k_groupnorm_silu_chw_f32(
    const float* __restrict__ x_chw,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t num_groups,
    float eps)
{
    const int32_t g = static_cast<int32_t>(blockIdx.x);
    if (g >= num_groups) return;

    const int32_t cpg = C / num_groups;
    const int64_t hw = static_cast<int64_t>(H) * W;
    const int64_t gsz = static_cast<int64_t>(cpg) * hw;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wave = tid >> 5;

    __shared__ float s_wave[8];
    __shared__ float s_mean;
    __shared__ float s_inv;

    float local_sum = 0.0f;
    for (int32_t c_loc = 0; c_loc < cpg; ++c_loc) {
        const float* x_c = x_chw + static_cast<int64_t>(g * cpg + c_loc) * hw;
        for (int64_t p = tid; p < hw; p += 256) {
            local_sum += x_c[p];
        }
    }
    float w_sum = wave32_sum(local_sum);
    if (lane == 0) s_wave[wave] = w_sum;
    lds_barrier_gfx12();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_wave[i];
        s_mean = tot / static_cast<float>(gsz);
    }
    lds_barrier_gfx12();
    const float mean = s_mean;

    float local_var = 0.0f;
    for (int32_t c_loc = 0; c_loc < cpg; ++c_loc) {
        const float* x_c = x_chw + static_cast<int64_t>(g * cpg + c_loc) * hw;
        for (int64_t p = tid; p < hw; p += 256) {
            const float df = x_c[p] - mean;
            local_var = fmaf(df, df, local_var);
        }
    }
    float w_var = wave32_sum(local_var);
    if (lane == 0) s_wave[wave] = w_var;
    lds_barrier_gfx12();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_wave[i];
        s_inv = rsqrtf(tot / static_cast<float>(gsz) + eps);
    }
    lds_barrier_gfx12();
    const float inv = s_inv;

    for (int32_t c_loc = 0; c_loc < cpg; ++c_loc) {
        const int32_t ch = g * cpg + c_loc;
        const float wc = (weight != nullptr) ? weight[ch] : 1.0f;
        const float bc = (bias != nullptr) ? bias[ch] : 0.0f;
        const float* x_c = x_chw + static_cast<int64_t>(ch) * hw;
        float* y_c = y_chw + static_cast<int64_t>(ch) * hw;
        for (int64_t p = tid; p < hw; p += 256) {
            const float v = fmaf((x_c[p] - mean) * inv, wc, bc);
            y_c[p] = fast_silu(v);
        }
    }
}

__global__ __launch_bounds__(256)
void k_im2col_reflect_chw_f32_to_bf16(
    const float* __restrict__ x_chw,
    __hip_bfloat16* __restrict__ col_km_bf16,
    int32_t Ci,
    int32_t H,
    int32_t W,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t pad_top,
    int32_t pad_left,
    int32_t Oh,
    int32_t Ow)
{
    const int32_t ci = static_cast<int32_t>(blockIdx.y);
    const int64_t M = static_cast<int64_t>(Oh) * Ow;
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ci >= Ci || m >= M) return;

    const float* x_ci = x_chw + static_cast<int64_t>(ci) * H * W;
    if (k_h == 1 && k_w == 1 && stride_h == 1 && stride_w == 1 && pad_top == 0 && pad_left == 0) {
        col_km_bf16[static_cast<int64_t>(ci) * M + m] = __float2bfloat16(x_ci[m]);
        return;
    }

    const int32_t oy = static_cast<int32_t>(m / Ow);
    const int32_t ox = static_cast<int32_t>(m - static_cast<int64_t>(oy) * Ow);
    const int32_t base_y = oy * stride_h - pad_top;
    const int32_t base_x = ox * stride_w - pad_left;
    const int64_t k_base = static_cast<int64_t>(ci) * k_h * k_w;

    for (int32_t ky = 0; ky < k_h; ++ky) {
        const int32_t iy = reflect_coord_dev(base_y + ky, H);
        const float* x_row = x_ci + static_cast<int64_t>(iy) * W;
        for (int32_t kx = 0; kx < k_w; ++kx) {
            const int32_t ix = reflect_coord_dev(base_x + kx, W);
            const int64_t k = k_base + static_cast<int64_t>(ky) * k_w + kx;
            col_km_bf16[k * M + m] = __float2bfloat16(x_row[ix]);
        }
    }
}

__global__ __launch_bounds__(256)
void k_add_bias_residual_chw_f32(
    float* __restrict__ y_chw,
    const float* __restrict__ bias_f32,
    const float* __restrict__ residual_chw,
    int32_t C,
    int32_t HW)
{
    const int32_t c = static_cast<int32_t>(blockIdx.y);
    const int32_t p = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
    if (c >= C || p >= HW) return;

    const int64_t idx = static_cast<int64_t>(c) * HW + p;
    float v = y_chw[idx];
    if (bias_f32 != nullptr) v += bias_f32[c];
    if (residual_chw != nullptr) v += residual_chw[idx];
    y_chw[idx] = v;
}

} // namespace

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

void launch_extract_denorm_post_quant_2d_bf16(
    const float* z_norm_nchw,
    const float* latents_mean,
    const float* latents_std,
    const float* post_quant_w_f32,
    const float* post_quant_b_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t batch,
    int32_t c_in,
    int32_t c_out,
    int32_t full_lh,
    int32_t full_lw,
    int32_t y0_lh,
    int32_t x0_lw,
    int32_t tile_lh,
    int32_t tile_lw,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * tile_lh * tile_lw * c_out;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_extract_denorm_post_quant_2d_bf16, grid, block, 0, stream,
                       z_norm_nchw, latents_mean, latents_std,
                       post_quant_w_f32, post_quant_b_f32, out_tokens_bf16,
                       batch, c_in, c_out, full_lh, full_lw, y0_lh, x0_lw, tile_lh, tile_lw);
}

void launch_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* patch_embeds,
    const __hip_bfloat16* register_tokens,
    __hip_bfloat16* out_seq,
    int32_t batch,
    int32_t num_patches,
    int32_t num_reg,
    int32_t dim,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * (num_patches + num_reg + 1) * dim;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_append_register_and_zero_tokens_bf16, grid, block, 0, stream,
                       patch_embeds, register_tokens, out_seq, batch, num_patches, num_reg, dim);
}

void launch_build_2d_rope_cos_sin(
    float* out_cos,
    float* out_sin,
    int32_t latent_h,
    int32_t latent_w,
    int32_t num_suffix,
    int32_t rot_dim,
    float rotary_base,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(latent_h * latent_w + num_suffix) * (rot_dim / 2);
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_build_2d_rope_cos_sin, grid, block, 0, stream,
                       out_cos, out_sin, latent_h, latent_w, num_suffix, rot_dim, rotary_base);
}

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* y,
    int32_t M,
    int32_t D,
    float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(M));
    hipLaunchKernelGGL(k_rmsnorm_bf16, grid, block, 0, stream, x, weight, y, M, D, eps);
}

void launch_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    const __hip_bfloat16* bias,
    __hip_bfloat16* y,
    int32_t M,
    int32_t D,
    float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(M));
    hipLaunchKernelGGL(k_layernorm_bf16, grid, block, 0, stream, x, weight, bias, y, M, D, eps);
}

void launch_qk_unit_rmsnorm_2d_rope_bf16(
    __hip_bfloat16* qkv_bf16,
    const float* cos_f32,
    const float* sin_f32,
    int32_t batch,
    int32_t S,
    int32_t H,
    int32_t D_head,
    int32_t rot_dim,
    float eps,
    hipStream_t stream)
{
    int64_t total_heads = static_cast<int64_t>(batch) * S * 2 * H;
    if (total_heads <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total_heads + 7) / 8));
    hipLaunchKernelGGL(k_qk_unit_rmsnorm_2d_rope_bf16, grid, block, 0, stream,
                       qkv_bf16, cos_f32, sin_f32, batch, S, H, D_head, rot_dim, eps);
}

void launch_image_vit_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t B_tiles,
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream)
{
    if (B_tiles <= 0 || S <= 0 || H <= 0) return;
    dim3 block(128);
    dim3 grid(static_cast<uint32_t>((S + 63) / 64), static_cast<uint32_t>(H), static_cast<uint32_t>(B_tiles));
    hipLaunchKernelGGL(k_image_vit_flash_attn_d64_wmma_bf16, grid, block, 0, stream,
                       qkv_bf16, out_bf16, S, H, scale);
}

void launch_swiglu_bf16(
    const __hip_bfloat16* gate_up,
    __hip_bfloat16* out,
    int32_t M,
    int32_t inner_dim,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * inner_dim;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_swiglu_bf16, grid, block, 0, stream, gate_up, out, M, inner_dim);
}

void launch_scaled_residual_add_bf16(
    __hip_bfloat16* residual_inout,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* scale_vec,
    int32_t M,
    int32_t D,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * D;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_scaled_residual_add_bf16, grid, block, 0, stream,
                       residual_inout, delta, scale_vec, M, D);
}

void launch_unpatchify_2d_chw_f32(
    const __hip_bfloat16* proj_tokens,
    float* out_chw_f32,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_h,
    int32_t latent_w,
    int32_t out_channels,
    int32_t patch_size,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * out_channels * (latent_h * patch_size) * (latent_w * patch_size);
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_unpatchify_2d_chw_f32, grid, block, 0, stream,
                       proj_tokens, out_chw_f32, batch, seq_stride,
                       latent_h, latent_w, out_channels, patch_size);
}

void launch_feather_blend_2d_chw_f32(
    const float* src_a,
    const float* src_b,
    float* dst,
    int32_t channels,
    int32_t a_h,
    int32_t a_w,
    int32_t b_h,
    int32_t b_w,
    int32_t out_h,
    int32_t out_w,
    int32_t blend_extent,
    int32_t axis,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(channels) * out_h * out_w;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_feather_blend_2d_chw_f32, grid, block, 0, stream,
                       src_a, src_b, dst, channels, a_h, a_w, b_h, b_w, out_h, out_w, blend_extent, axis);
}

void launch_copy_subrect_chw_f32(
    const float* src,
    float* dst,
    int32_t channels,
    int32_t src_h,
    int32_t src_w,
    int32_t src_y0,
    int32_t src_x0,
    int32_t dst_h,
    int32_t dst_w,
    int32_t dst_y0,
    int32_t dst_x0,
    int32_t copy_h,
    int32_t copy_w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(channels) * copy_h * copy_w;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_copy_subrect_chw_f32, grid, block, 0, stream,
                       src, dst, channels, src_h, src_w, src_y0, src_x0,
                       dst_h, dst_w, dst_y0, dst_x0, copy_h, copy_w);
}

void launch_finalize_imagenet_to_rgb24(
    const float* raw_chw,
    float* out_chw_01,
    uint8_t* out_rgb24,
    int32_t batch,
    int32_t height,
    int32_t width,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * height * width;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_finalize_imagenet_to_rgb24, grid, block, 0, stream,
                       raw_chw, out_chw_01, out_rgb24, batch, height, width);
}

void launch_composite_masked_rgb24_exact(
    const uint8_t* decoded_rgb24,
    const uint8_t* canvas_rgb24,
    const float* mask_px_hw,
    uint8_t* out_rgb24,
    int32_t height,
    int32_t width,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(height) * width;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_composite_masked_rgb24_exact, grid, block, 0, stream,
                       decoded_rgb24, canvas_rgb24, mask_px_hw, out_rgb24, height, width);
}

void launch_groupnorm_silu_chw_f32(
    const float* x_chw,
    const float* weight,
    const float* bias,
    float* y_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t num_groups,
    float eps,
    hipStream_t stream)
{
    if (C <= 0 || H <= 0 || W <= 0 || num_groups <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(num_groups));
    hipLaunchKernelGGL(k_groupnorm_silu_chw_f32, grid, block, 0, stream,
                       x_chw, weight, bias, y_chw, C, H, W, num_groups, eps);
}

void launch_im2col_reflect_chw_f32_to_bf16(
    const float* x_chw,
    __hip_bfloat16* col_km_bf16,
    int32_t Ci,
    int32_t H,
    int32_t W,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t pad_top,
    int32_t pad_left,
    int32_t Oh,
    int32_t Ow,
    hipStream_t stream)
{
    const int64_t M = static_cast<int64_t>(Oh) * Ow;
    if (Ci <= 0 || M <= 0 || k_h <= 0 || k_w <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((M + 255) / 256), static_cast<uint32_t>(Ci));
    hipLaunchKernelGGL(k_im2col_reflect_chw_f32_to_bf16, grid, block, 0, stream,
                       x_chw, col_km_bf16, Ci, H, W, k_h, k_w, stride_h, stride_w, pad_top, pad_left, Oh, Ow);
}

void launch_add_bias_residual_chw_f32(
    float* y_chw,
    const float* bias_f32,
    const float* residual_chw,
    int32_t C,
    int32_t HW,
    hipStream_t stream)
{
    if (C <= 0 || HW <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((HW + 255) / 256), static_cast<uint32_t>(C));
    hipLaunchKernelGGL(k_add_bias_residual_chw_f32, grid, block, 0, stream,
                       y_chw, bias_f32, residual_chw, C, HW);
}

} // namespace r9700::image_vae::kernels

#include "models/h3/h3_modules.hpp"

namespace r9700::models::h3 {

namespace {

__device__ __forceinline__ float lane_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor4(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
}
__device__ __forceinline__ float lane_xor8(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}
__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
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

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float block256_sum(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_sum(v);
    if (lane == 0) s_red[wave_id] = v;
    lds_barrier_gfx12();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv += lane_xor1(wv);
    wv += lane_xor2(wv);
    wv += lane_xor4(wv);
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

using h3_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using h3_f32x8  = float  __attribute__((ext_vector_type(8)));

#if defined(__gfx1201__) || defined(__gfx1200__)
__device__ __forceinline__ __bf16 hip_bf16_to_raw(__hip_bfloat16 v) {
    return __builtin_bit_cast(__bf16, v);
}
#endif

__global__ __launch_bounds__(256)
void time_sinusoid_f32_kernel(
    const float* __restrict__ t_f32,
    float* __restrict__ out_emb_f32,
    int32_t M,
    int32_t freq_dim)
{
    const int32_t half = freq_dim >> 1;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t total = M * half;
    if (idx >= total) return;

    const int32_t m = idx / half;
    const int32_t i = idx - m * half;
    // -ln(10000.0) = -9.210340371976184f
    const float freq = expf(-9.210340371976184f * static_cast<float>(i) / static_cast<float>(half));
    const float arg = t_f32[m] * freq;
    float* row_out = out_emb_f32 + static_cast<int64_t>(m) * freq_dim;
    row_out[i] = cosf(arg);
    row_out[half + i] = sinf(arg);
}

__global__ __launch_bounds__(256)
void silu_inplace_f32_kernel(float* __restrict__ x, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        x[idx] = silu_f32(x[idx]);
    }
}

__global__ __launch_bounds__(256)
void silu_bf16_kernel(const __hip_bfloat16* __restrict__ x, __hip_bfloat16* __restrict__ y, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        y[idx] = __float2bfloat16(silu_f32(__bfloat162float(x[idx])));
    }
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ y,
    int32_t rows,
    int32_t cols,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * cols;
    __hip_bfloat16* y_row = y + static_cast<int64_t>(row) * cols;

    float sq = 0.0f;
    for (int32_t c = tid; c < cols; c += 256) {
        float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(cols) + eps);

    for (int32_t c = tid; c < cols; c += 256) {
        float v = __bfloat162float(x_row[c]);
        float wf = __bfloat162float(w[c]);
        y_row[c] = __float2bfloat16((v * rstd) * wf);
    }
}

__global__ __launch_bounds__(256)
void qk_rmsnorm_no_rope_inplace_bf16_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    int32_t S,
    int32_t H,
    int32_t D,
    float eps)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t total_qk_heads = 2 * H;
    const int64_t global_head = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (global_head >= static_cast<int64_t>(S) * total_qk_heads) return;

    const int32_t s = static_cast<int32_t>(global_head / total_qk_heads);
    const int32_t qk_h = static_cast<int32_t>(global_head - static_cast<int64_t>(s) * total_qk_heads);
    const __hip_bfloat16* nw = (qk_h >= H) ? k_norm_w : q_norm_w;
    const int64_t row_stride = static_cast<int64_t>(3) * H * D;
    __hip_bfloat16* head_ptr = qkv_bf16 + static_cast<int64_t>(s) * row_stride + static_cast<int64_t>(qk_h) * D;

    float sq = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float v = __bfloat162float(head_ptr[d]);
        sq += v * v;
    }
    sq = wave32_sum(sq);
    const float rstd = rsqrtf(sq / static_cast<float>(D) + eps);

    for (int32_t d = lane; d < D; d += 32) {
        float v = __bfloat162float(head_ptr[d]);
        float wf = __bfloat162float(nw[d]);
        head_ptr[d] = __float2bfloat16((v * rstd) * wf);
    }
}

struct alignas(8) BF16x4 {
    __hip_bfloat16 v[4];
};

// Ultra-clean 0-spill 32-key-tile online-softmax Attention for TokenRefiner (D=128 fast path).
// Matches RDNA4 FlashAttention block-32 exp2 + BF16 P*V rounding while keeping 0 spill / 0 ds_bpermute.
__global__ __launch_bounds__(256)
void refiner_dense_attn_d128_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t L,
    int32_t H,
    float scale)
{
    __shared__ float s_scores[8][32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t qh_idx = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (qh_idx >= L * H) return;

    const int32_t q_row = qh_idx / H;
    const int32_t head = qh_idx - q_row * H;
    const int32_t inner = H * 128;
    const int64_t qkv_stride = static_cast<int64_t>(3) * inner;
    const int32_t d_base = lane * 4;

    const float scale_log2 = scale * 1.4426950408889634f;
    const BF16x4 q_vec = *reinterpret_cast<const BF16x4*>(
        qkv_bf16 + static_cast<int64_t>(q_row) * qkv_stride + head * 128 + d_base);
    const float q0 = __bfloat162float(q_vec.v[0]) * scale_log2;
    const float q1 = __bfloat162float(q_vec.v[1]) * scale_log2;
    const float q2 = __bfloat162float(q_vec.v[2]) * scale_log2;
    const float q3 = __bfloat162float(q_vec.v[3]) * scale_log2;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __hip_bfloat16* k_col_base = qkv_bf16 + inner + head * 128 + d_base;
    const __hip_bfloat16* v_col_base = qkv_bf16 + 2 * inner + head * 128 + d_base;

    for (int32_t kv_base = 0; kv_base < L; kv_base += 32) {
        const int32_t tile_len = (kv_base + 32 <= L) ? 32 : (L - kv_base);
        float tile_max = -1.0e30f;
        for (int32_t t = 0; t < tile_len; ++t) {
            const int32_t kv = kv_base + t;
            const BF16x4 k_vec = *reinterpret_cast<const BF16x4*>(k_col_base + static_cast<int64_t>(kv) * qkv_stride);
            float dot = q0 * __bfloat162float(k_vec.v[0]) +
                        q1 * __bfloat162float(k_vec.v[1]) +
                        q2 * __bfloat162float(k_vec.v[2]) +
                        q3 * __bfloat162float(k_vec.v[3]);
            float sc = wave32_sum(dot);
            if (lane == 0) {
                s_scores[wave_id][t] = sc;
            }
            tile_max = fmaxf(tile_max, sc);
        }
        asm volatile("s_wait_dscnt 0x0" ::: "memory");

        const float new_max = fmaxf(m_max, tile_max);
        const float alpha = exp2f(m_max - new_max);
        m_max = new_max;

        const float p_lane = (lane < tile_len) ? exp2f(s_scores[wave_id][lane] - m_max) : 0.0f;
        l_sum = l_sum * alpha + wave32_sum(p_lane);
        o0 *= alpha;
        o1 *= alpha;
        o2 *= alpha;
        o3 *= alpha;

        for (int32_t t = 0; t < tile_len; ++t) {
            const float p_bf16 = __bfloat162float(__float2bfloat16(exp2f(s_scores[wave_id][t] - m_max)));
            const int32_t kv = kv_base + t;
            const BF16x4 v_vec = *reinterpret_cast<const BF16x4*>(v_col_base + static_cast<int64_t>(kv) * qkv_stride);
            o0 += p_bf16 * __bfloat162float(v_vec.v[0]);
            o1 += p_bf16 * __bfloat162float(v_vec.v[1]);
            o2 += p_bf16 * __bfloat162float(v_vec.v[2]);
            o3 += p_bf16 * __bfloat162float(v_vec.v[3]);
        }
    }

    const float inv_l = 1.0f / l_sum;
    BF16x4 out_vec;
    out_vec.v[0] = __float2bfloat16(o0 * inv_l);
    out_vec.v[1] = __float2bfloat16(o1 * inv_l);
    out_vec.v[2] = __float2bfloat16(o2 * inv_l);
    out_vec.v[3] = __float2bfloat16(o3 * inv_l);
    *reinterpret_cast<BF16x4*>(out_bf16 + (static_cast<int64_t>(q_row) * H + head) * 128 + d_base) = out_vec;
}

// General head_dim fallback using dynamic LDS (zero local arrays -> zero scratch/spill)
__global__ __launch_bounds__(256)
void refiner_dense_attn_general_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t L,
    int32_t H,
    int32_t D,
    float scale)
{
    extern __shared__ float smem[];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t qh_idx = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (qh_idx >= L * H) return;

    float* s_q = smem + wave_id * (2 * D);
    float* s_o = s_q + D;

    const int32_t q_row = qh_idx / H;
    const int32_t head = qh_idx - q_row * H;
    const int32_t inner = H * D;
    const int64_t qkv_stride = static_cast<int64_t>(3) * inner;

    for (int32_t d = lane; d < D; d += 32) {
        s_q[d] = __bfloat162float(qkv_bf16[static_cast<int64_t>(q_row) * qkv_stride + head * D + d]) * scale;
        s_o[d] = 0.0f;
    }

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    for (int32_t kv = 0; kv < L; ++kv) {
        const __hip_bfloat16* k_ptr = qkv_bf16 + static_cast<int64_t>(kv) * qkv_stride + inner + head * D;
        const __hip_bfloat16* v_ptr = k_ptr + inner;
        float dot = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            dot += s_q[d] * __bfloat162float(k_ptr[d]);
        }
        float score = wave32_sum(dot);
        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
        for (int32_t d = lane; d < D; d += 32) {
            s_o[d] = s_o[d] * alpha + p * __bfloat162float(v_ptr[d]);
        }
    }

    const float inv_l = 1.0f / l_sum;
    __hip_bfloat16* out_ptr = out_bf16 + (static_cast<int64_t>(q_row) * H + head) * D;
    for (int32_t d = lane; d < D; d += 32) {
        out_ptr[d] = __float2bfloat16(s_o[d] * inv_l);
    }
}

__global__ __launch_bounds__(256)
void swiglu_bf16_kernel(
    const __hip_bfloat16* __restrict__ fc1_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t ffn)
{
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / ffn);
    const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * ffn);
    const __hip_bfloat16* row_in = fc1_bf16 + static_cast<int64_t>(r) * (2 * ffn);
    const float gate = __bfloat162float(row_in[c]);
    const float up   = __bfloat162float(row_in[c + ffn]);
    // Match ComfyUI _swiglu_eager: F.silu(gate).mul_(up) where F.silu(bf16) rounds to BF16 before mul_(up)
    const float silu_bf16 = __bfloat162float(__float2bfloat16(silu_f32(gate)));
    out_bf16[idx] = __float2bfloat16(silu_bf16 * up);
}

__global__ __launch_bounds__(256)
void add_inplace_bf16_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ delta,
    int64_t n)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(delta[idx]));
    }
}

// Matches comfy.ldm.common_dit.pad_to_patch_size (circular padding) + einsum("nctrhpwq->nthwcrpq")
__global__ __launch_bounds__(256)
void patchify_video_f32_kernel(
    const float* __restrict__ video_ncthw,
    float* __restrict__ out_patches_f32,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw)
{
    const int32_t patch_dim = C * pt * ph * pw;
    const int64_t total = static_cast<int64_t>(t_tok) * h_tok * w_tok * patch_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t d_in = static_cast<int32_t>(idx % patch_dim);
    int64_t tok = idx / patch_dim;
    const int32_t wt = static_cast<int32_t>(tok % w_tok); tok /= w_tok;
    const int32_t ht = static_cast<int32_t>(tok % h_tok); tok /= h_tok;
    const int32_t tt = static_cast<int32_t>(tok);

    // d_in layout: c * (pt * ph * pw) + r * (ph * pw) + p * pw + q
    int32_t rem = d_in;
    const int32_t q = rem % pw; rem /= pw;
    const int32_t p = rem % ph; rem /= ph;
    const int32_t r = rem % pt; rem /= pt;
    const int32_t c = rem;

    const int32_t t_src = (tt * pt + r) % T;
    const int32_t h_src = (ht * ph + p) % H;
    const int32_t w_src = (wt * pw + q) % W;

    const int64_t src_idx = (((static_cast<int64_t>(c) * T + t_src) * H + h_src) * W) + w_src;
    out_patches_f32[idx] = video_ncthw[src_idx];
}

// Matches unpatchify_video + crop [:T_orig, :H_orig, :W_orig] + optional velocity negation (-out)
__global__ __launch_bounds__(256)
void unpatchify_video_f32_kernel(
    const float* __restrict__ rows_f32,
    float* __restrict__ out_video_ncthw,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output)
{
    const int64_t total = static_cast<int64_t>(C) * T_orig * H_orig * W_orig;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    int64_t tmp = idx;
    const int32_t w_full = static_cast<int32_t>(tmp % W_orig); tmp /= W_orig;
    const int32_t h_full = static_cast<int32_t>(tmp % H_orig); tmp /= H_orig;
    const int32_t t_full = static_cast<int32_t>(tmp % T_orig); tmp /= T_orig;
    const int32_t c      = static_cast<int32_t>(tmp);

    const int32_t tt = t_full / pt;
    const int32_t r  = t_full % pt;
    const int32_t ht = h_full / ph;
    const int32_t p  = h_full % ph;
    const int32_t wt = w_full / pw;
    const int32_t q  = w_full % pw;

    const int32_t patch_dim = C * pt * ph * pw;
    const int64_t row_idx = (static_cast<int64_t>(tt) * h_tok + ht) * w_tok + wt;
    const int32_t col_idx = ((c * pt + r) * ph + p) * pw + q;
    float val = rows_f32[row_idx * patch_dim + col_idx];
    out_video_ncthw[idx] = negate_output ? -val : val;
}

// pack_audio: [1, C=32, ch=2, Ta] -> [ch * Ta, C] channel-major
__global__ __launch_bounds__(256)
void pack_audio_f32_kernel(
    const float* __restrict__ audio_f32,
    float* __restrict__ out_rows_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta)
{
    const int64_t total = static_cast<int64_t>(ch) * Ta * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % C);
    const int64_t row = idx / C;
    const int32_t s_ch = static_cast<int32_t>(row / Ta);
    const int32_t t = static_cast<int32_t>(row - static_cast<int64_t>(s_ch) * Ta);

    const int64_t src_idx = (static_cast<int64_t>(c) * ch + s_ch) * Ta + t;
    out_rows_f32[idx] = audio_f32[src_idx];
}

// unpack_audio: [ch * Ta, C] -> [1, C, ch, Ta]
__global__ __launch_bounds__(256)
void unpack_audio_f32_kernel(
    const float* __restrict__ rows_f32,
    float* __restrict__ out_audio_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output)
{
    const int64_t total = static_cast<int64_t>(C) * ch * Ta;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    int64_t tmp = idx;
    const int32_t t    = static_cast<int32_t>(tmp % Ta); tmp /= Ta;
    const int32_t s_ch = static_cast<int32_t>(tmp % ch); tmp /= ch;
    const int32_t c    = static_cast<int32_t>(tmp);

    const int64_t row = static_cast<int64_t>(s_ch) * Ta + t;
    float val = rows_f32[row * C + c];
    out_audio_f32[idx] = negate_output ? -val : val;
}

__global__ __launch_bounds__(256)
void rope_3axis_cos_sin_f64_kernel(
    const double* __restrict__ pos_f64,
    const float* __restrict__ inv_freq_f32,
    float* __restrict__ cos_f32,
    float* __restrict__ sin_f32,
    int32_t S,
    int32_t inv_freq_len)
{
    const int32_t half_rot = 3 * inv_freq_len;
    const int64_t total = static_cast<int64_t>(S) * half_rot;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t s = static_cast<int32_t>(idx / half_rot);
    const int32_t j = static_cast<int32_t>(idx - static_cast<int64_t>(s) * half_rot);
    const int32_t axis = j / inv_freq_len;
    const int32_t fi   = j - axis * inv_freq_len;

    // Matches model.py: pos = position_ids.to(torch.float32); per_axis = pos.unsqueeze(-1) * inv_freq
    const float p = static_cast<float>(pos_f64[static_cast<int64_t>(s) * 3 + axis]);
    const float ang = p * inv_freq_f32[fi];
    cos_f32[idx] = cosf(ang);
    sin_f32[idx] = sinf(ang);
}

__global__ __launch_bounds__(256)
void rope_3axis_cos_sin_f32_kernel(
    const float* __restrict__ pos_f32,
    const float* __restrict__ inv_freq_f32,
    float* __restrict__ cos_f32,
    float* __restrict__ sin_f32,
    int32_t S,
    int32_t inv_freq_len)
{
    const int32_t half_rot = 3 * inv_freq_len;
    const int64_t total = static_cast<int64_t>(S) * half_rot;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t s = static_cast<int32_t>(idx / half_rot);
    const int32_t j = static_cast<int32_t>(idx - static_cast<int64_t>(s) * half_rot);
    const int32_t axis = j / inv_freq_len;
    const int32_t fi   = j - axis * inv_freq_len;

    const float p = pos_f32[static_cast<int64_t>(s) * 3 + axis];
    const float ang = p * inv_freq_f32[fi];
    cos_f32[idx] = cosf(ang);
    sin_f32[idx] = sinf(ang);
}

__global__ __launch_bounds__(256)
void final_modulate_to_f32_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    float* __restrict__ out_mod_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    int32_t hidden,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r) * hidden;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mod_row) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;
    float* out_row = out_mod_f32 + static_cast<int64_t>(r) * hidden;

    float sq = 0.0f;
    for (int32_t c = tid; c < hidden; c += 256) {
        float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(hidden) + eps);

    for (int32_t c = tid; c < hidden; c += 256) {
        float v = __bfloat162float(x_row[c]);
        float wf = __bfloat162float(norm_w_bf16[c]);
        // Match FinalLayer._modulate exact BF16 intermediate ops before .to(torch.float32)
        float norm_bf16 = __bfloat162float(__float2bfloat16((v * rstd) * wf));
        float sc_bf16 = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[c])));
        float prod_bf16 = __bfloat162float(__float2bfloat16(norm_bf16 * sc_bf16));
        float res_bf16 = __bfloat162float(__float2bfloat16(prod_bf16 + __bfloat162float(shift_row[c])));
        out_row[c] = res_bf16;
    }
}

// R3-5a: Wave32 0-spill fused Video PatchEmbed (circular-pad + FP32 linear + BF16 RNE)
__global__ __launch_bounds__(256)
void video_patch_embed_fused_bf16_kernel(
    const float* __restrict__ video_ncthw_f32,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    __hip_bfloat16* __restrict__ out_tokens_bf16,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t hidden)
{
    constexpr int32_t kTileK = 256;
    __shared__ float s_patch[4][kTileK];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t tok_base = static_cast<int32_t>(blockIdx.x) * 4;
    const int32_t col = static_cast<int32_t>(blockIdx.y) * 8 + wave_id;
    const int32_t n_tok = t_tok * h_tok * w_tok;
    const int32_t ph_pw = ph * pw;
    const int32_t pt_ph_pw = pt * ph_pw;
    const int32_t patch_dim = C * pt_ph_pw;
    const int32_t hw_tok = h_tok * w_tok;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const float* w_row = (col < hidden) ? (weight_f32 + static_cast<int64_t>(col) * patch_dim) : nullptr;

    for (int32_t k0 = 0; k0 < patch_dim; k0 += kTileK) {
        const int32_t k_len = (patch_dim - k0 < kTileK) ? (patch_dim - k0) : kTileK;
        const int32_t total_load = 4 * k_len;
        for (int32_t idx = tid; idx < total_load; idx += 256) {
            const int32_t lt = idx / k_len;
            const int32_t lk = idx - lt * k_len;
            const int32_t d_in = k0 + lk;
            const int32_t tok = tok_base + lt;
            float val = 0.0f;
            if (tok < n_tok) {
                const int32_t tt = tok / hw_tok;
                const int32_t rem_hw = tok - tt * hw_tok;
                const int32_t ht = rem_hw / w_tok;
                const int32_t wt = rem_hw - ht * w_tok;

                const int32_t c = d_in / pt_ph_pw;
                int32_t rem = d_in - c * pt_ph_pw;
                const int32_t rr = rem / ph_pw;
                rem -= rr * ph_pw;
                const int32_t p = rem / pw;
                const int32_t q = rem - p * pw;

                const int32_t t_src = (tt * pt + rr) % T;
                const int32_t h_src = (ht * ph + p) % H;
                const int32_t w_src = (wt * pw + q) % W;
                const int64_t src_idx = (((static_cast<int64_t>(c) * T + t_src) * H + h_src) * W) + w_src;
                val = video_ncthw_f32[src_idx];
            }
            s_patch[lt][lk] = val;
        }
        lds_barrier_gfx12();

        if (w_row != nullptr) {
            for (int32_t lk = lane; lk < k_len; lk += 32) {
                const float w = w_row[k0 + lk];
                acc0 += s_patch[0][lk] * w;
                acc1 += s_patch[1][lk] * w;
                acc2 += s_patch[2][lk] * w;
                acc3 += s_patch[3][lk] * w;
            }
        }
        if (k0 + kTileK < patch_dim) {
            lds_barrier_gfx12();
        }
    }

    if (col < hidden) {
        acc0 = wave32_sum(acc0);
        acc1 = wave32_sum(acc1);
        acc2 = wave32_sum(acc2);
        acc3 = wave32_sum(acc3);
        if (lane == 0) {
            const float b = bias_f32 ? bias_f32[col] : 0.0f;
            if (tok_base + 0 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 0) * hidden + col] = __float2bfloat16(acc0 + b);
            if (tok_base + 1 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 1) * hidden + col] = __float2bfloat16(acc1 + b);
            if (tok_base + 2 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 2) * hidden + col] = __float2bfloat16(acc2 + b);
            if (tok_base + 3 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 3) * hidden + col] = __float2bfloat16(acc3 + b);
        }
    }
}

// R3-5a: Wave32 0-spill fused Audio PatchEmbed ([1, C, ch, Ta] -> [ch*Ta, hidden] BF16)
__global__ __launch_bounds__(256)
void audio_patch_embed_fused_bf16_kernel(
    const float* __restrict__ audio_f32,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    __hip_bfloat16* __restrict__ out_tokens_bf16,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    int32_t hidden)
{
    constexpr int32_t kTileK = 256;
    __shared__ float s_patch[4][kTileK];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t tok_base = static_cast<int32_t>(blockIdx.x) * 4;
    const int32_t col = static_cast<int32_t>(blockIdx.y) * 8 + wave_id;
    const int32_t n_tok = ch * Ta;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const float* w_row = (col < hidden) ? (weight_f32 + static_cast<int64_t>(col) * C) : nullptr;

    for (int32_t k0 = 0; k0 < C; k0 += kTileK) {
        const int32_t k_len = (C - k0 < kTileK) ? (C - k0) : kTileK;
        const int32_t total_load = 4 * k_len;
        for (int32_t idx = tid; idx < total_load; idx += 256) {
            const int32_t lt = idx / k_len;
            const int32_t lk = idx - lt * k_len;
            const int32_t c = k0 + lk;
            const int32_t tok = tok_base + lt;
            float val = 0.0f;
            if (tok < n_tok) {
                const int32_t s_ch = tok / Ta;
                const int32_t t = tok - s_ch * Ta;
                val = audio_f32[(static_cast<int64_t>(c) * ch + s_ch) * Ta + t];
            }
            s_patch[lt][lk] = val;
        }
        lds_barrier_gfx12();

        if (w_row != nullptr) {
            for (int32_t lk = lane; lk < k_len; lk += 32) {
                const float w = w_row[k0 + lk];
                acc0 += s_patch[0][lk] * w;
                acc1 += s_patch[1][lk] * w;
                acc2 += s_patch[2][lk] * w;
                acc3 += s_patch[3][lk] * w;
            }
        }
        if (k0 + kTileK < C) {
            lds_barrier_gfx12();
        }
    }

    if (col < hidden) {
        acc0 = wave32_sum(acc0);
        acc1 = wave32_sum(acc1);
        acc2 = wave32_sum(acc2);
        acc3 = wave32_sum(acc3);
        if (lane == 0) {
            const float b = bias_f32 ? bias_f32[col] : 0.0f;
            if (tok_base + 0 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 0) * hidden + col] = __float2bfloat16(acc0 + b);
            if (tok_base + 1 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 1) * hidden + col] = __float2bfloat16(acc1 + b);
            if (tok_base + 2 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 2) * hidden + col] = __float2bfloat16(acc2 + b);
            if (tok_base + 3 < n_tok) out_tokens_bf16[static_cast<int64_t>(tok_base + 3) * hidden + col] = __float2bfloat16(acc3 + b);
        }
    }
}

// W4-MODULES: BM=128 BN=96 BK=32 2-Term BF16 Ozaki native Wave32 WMMA fused FinalLayer Video.
// Exact BF16 modulate + 2-term Ozaki FP32 weight (w_hi + w_lo, PSNR > 100 dB) + unpatchify/crop.
// Reduces weight read traffic by 128x vs 1 token/CTA; zero VGPR spill, zero ds_bpermute.
__global__ __launch_bounds__(256)
void final_modulate_linear_unpatchify_video_wmma_ozaki_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_video_ncthw_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* __restrict__ d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    // LDS: 10 KiB (s_a) + 7.5 KiB (s_w_hi) + 7.5 KiB (s_w_lo) + 0.5 KiB (s_rstd) = 25.5 KiB.
    // Inner stride 40 __bf16 (80 B = 20 banks, 16-byte aligned) eliminates 128-bit LDS bank conflicts.
    __shared__ alignas(16) __bf16 s_a[128][40];
    __shared__ alignas(16) __bf16 s_w_hi[96][40];
    __shared__ alignas(16) __bf16 s_w_lo[96][40];
    __shared__ float s_rstd[128];

    const int32_t r_base = static_cast<int32_t>(blockIdx.x) * 128;
    const int32_t n_base = static_cast<int32_t>(blockIdx.y) * 96;
    if (r_base >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    const int32_t ph_pw = ph * pw;
    const int32_t pt_ph_pw = pt * ph_pw;
    const int32_t patch_dim = C * pt_ph_pw;
    if (n_base >= patch_dim) return;

    const int32_t mr = d_mod_row_opt ? *d_mod_row_opt : mod_row;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mr) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;

    const bool x_vec_ok =
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) && ((hidden & 7) == 0);
    const bool mod_vec_ok =
        ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(adaln_bf16) & 15u) == 0u) && ((hidden & 7) == 0);
    const bool w_vec_ok =
        ((reinterpret_cast<uintptr_t>(weight_f32) & 15u) == 0u) && ((hidden & 3) == 0);

    // Pass 1: compute rstd for all 128 tokens (8 waves x 16 tokens/wave).
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t r_local = wave_id * 16 + i;
        const int32_t r_glob = r_base + r_local;
        float sq = 0.0f;
        if (r_glob < seg_len) {
            const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r_glob) * hidden;
            if (x_vec_ok) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_row);
                const int32_t n_vec = hidden >> 3;
                for (int32_t v = lane; v < n_vec; v += 32) {
                    const uint4 pack = xv[v];
                    const __hip_bfloat16* bp = reinterpret_cast<const __hip_bfloat16*>(&pack);
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const float fv = __bfloat162float(bp[j]);
                        sq += fv * fv;
                    }
                }
            } else {
                for (int32_t c = lane; c < hidden; c += 32) {
                    const float fv = __bfloat162float(x_row[c]);
                    sq += fv * fv;
                }
            }
            sq = wave32_sum(sq);
        }
        if (lane == 0) {
            s_rstd[r_local] = (r_glob < seg_len) ? rsqrtf(sq / static_cast<float>(hidden) + eps) : 0.0f;
        }
    }
    lds_barrier_gfx12();

    // Register-cache rstd for the 2 rows this thread loads into s_a.
    const int32_t load_r0 = tid >> 2;        // 0..63
    const int32_t load_r1 = load_r0 + 64;    // 64..127
    const int32_t load_c = (tid & 3) << 3;   // 0, 8, 16, 24
    const float rstd0 = s_rstd[load_r0];
    const float rstd1 = s_rstd[load_r1];
    const int32_t r_glob0 = r_base + load_r0;
    const int32_t r_glob1 = r_base + load_r1;
    const __hip_bfloat16* x_row0 = (r_glob0 < seg_len)
        ? (x_bf16 + static_cast<int64_t>(seg_start + r_glob0) * hidden) : nullptr;
    const __hip_bfloat16* x_row1 = (r_glob1 < seg_len)
        ? (x_bf16 + static_cast<int64_t>(seg_start + r_glob1) * hidden) : nullptr;

    // Weight load mapping: 8 threads/row (float4 = 4 floats each -> 32 cols), 3 passes x 32 rows = 96 rows.
    const int32_t w_rbase = tid >> 3;        // 0..31
    const int32_t w_c = (tid & 7) << 2;      // 0, 4, ..., 28

    // Wave tile mapping: 4 M-waves (32 rows = 2x16) x 2 N-waves (48 cols = 3x16).
    const int32_t wm_off = (wave_id >> 1) * 32;
    const int32_t wn_off = (wave_id & 1) * 48;

    h3_f32x8 acc_hi[2][3];
    h3_f32x8 acc_lo[2][3];
    #pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int32_t nt = 0; nt < 3; ++nt) {
            acc_hi[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            acc_lo[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const __bf16 zero_bf16 = static_cast<__bf16>(0.0f);

    for (int32_t kb = 0; kb < hidden; kb += 32) {
        const bool full_k = (kb + 31 < hidden);

        // 1. Load norm_w, scale, shift for [kb + load_c .. +7] once and reuse across r0 and r1.
        float wf[8];
        float sc[8];
        float sh[8];
        if (mod_vec_ok && full_k) {
            const uint4 nw_u = *reinterpret_cast<const uint4*>(norm_w_bf16 + kb + load_c);
            const uint4 sc_u = *reinterpret_cast<const uint4*>(scale_row + kb + load_c);
            const uint4 sh_u = *reinterpret_cast<const uint4*>(shift_row + kb + load_c);
            const __hip_bfloat16* nw_p = reinterpret_cast<const __hip_bfloat16*>(&nw_u);
            const __hip_bfloat16* sc_p = reinterpret_cast<const __hip_bfloat16*>(&sc_u);
            const __hip_bfloat16* sh_p = reinterpret_cast<const __hip_bfloat16*>(&sh_u);
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                wf[j] = __bfloat162float(nw_p[j]);
                sc[j] = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(sc_p[j])));
                sh[j] = __bfloat162float(sh_p[j]);
            }
        } else {
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                const int32_t gk = kb + load_c + j;
                if (gk < hidden) {
                    wf[j] = __bfloat162float(norm_w_bf16[gk]);
                    sc[j] = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[gk])));
                    sh[j] = __bfloat162float(shift_row[gk]);
                } else {
                    wf[j] = 0.0f;
                    sc[j] = 0.0f;
                    sh[j] = 0.0f;
                }
            }
        }

        auto load_mod_row = [&](int32_t r_local, const __hip_bfloat16* xr, float rstd) __attribute__((always_inline)) {
            if (xr != nullptr) {
                if (x_vec_ok && full_k) {
                    const uint4 x_u = *reinterpret_cast<const uint4*>(xr + kb + load_c);
                    const __hip_bfloat16* xp = reinterpret_cast<const __hip_bfloat16*>(&x_u);
                    h3_bf16x8 out_v;
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const float v = __bfloat162float(xp[j]);
                        const float norm_b = __bfloat162float(__float2bfloat16((v * rstd) * wf[j]));
                        const float prod_b = __bfloat162float(__float2bfloat16(norm_b * sc[j]));
                        out_v[j] = hip_bf16_to_raw(__float2bfloat16(prod_b + sh[j]));
                    }
                    *reinterpret_cast<h3_bf16x8*>(&s_a[r_local][load_c]) = out_v;
                } else {
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const int32_t gk = kb + load_c + j;
                        if (gk < hidden) {
                            const float v = __bfloat162float(xr[gk]);
                            const float norm_b = __bfloat162float(__float2bfloat16((v * rstd) * wf[j]));
                            const float prod_b = __bfloat162float(__float2bfloat16(norm_b * sc[j]));
                            s_a[r_local][load_c + j] = hip_bf16_to_raw(__float2bfloat16(prod_b + sh[j]));
                        } else {
                            s_a[r_local][load_c + j] = zero_bf16;
                        }
                    }
                }
            } else {
                const h3_bf16x8 z = {zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16};
                *reinterpret_cast<h3_bf16x8*>(&s_a[r_local][load_c]) = z;
            }
        };
        load_mod_row(load_r0, x_row0, rstd0);
        load_mod_row(load_r1, x_row1, rstd1);

        // 2. Load FP32 weights [96 x 32] and perform 2-Term BF16 Ozaki decomposition (w_hi, w_lo).
        #pragma unroll
        for (int32_t pass = 0; pass < 3; ++pass) {
            const int32_t wn_local = w_rbase + pass * 32;
            const int32_t gn = n_base + wn_local;
            if (gn < patch_dim) {
                const float* w_row = weight_f32 + static_cast<int64_t>(gn) * hidden;
                if (w_vec_ok && full_k) {
                    const float4 wf4 = *reinterpret_cast<const float4*>(w_row + kb + w_c);
                    const float wv[4] = {wf4.x, wf4.y, wf4.z, wf4.w};
                    #pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const __hip_bfloat16 wh = __float2bfloat16(wv[j]);
                        const __hip_bfloat16 wl = __float2bfloat16(wv[j] - __bfloat162float(wh));
                        s_w_hi[wn_local][w_c + j] = hip_bf16_to_raw(wh);
                        s_w_lo[wn_local][w_c + j] = hip_bf16_to_raw(wl);
                    }
                } else {
                    #pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const int32_t gk = kb + w_c + j;
                        if (gk < hidden) {
                            const float wv = w_row[gk];
                            const __hip_bfloat16 wh = __float2bfloat16(wv);
                            const __hip_bfloat16 wl = __float2bfloat16(wv - __bfloat162float(wh));
                            s_w_hi[wn_local][w_c + j] = hip_bf16_to_raw(wh);
                            s_w_lo[wn_local][w_c + j] = hip_bf16_to_raw(wl);
                        } else {
                            s_w_hi[wn_local][w_c + j] = zero_bf16;
                            s_w_lo[wn_local][w_c + j] = zero_bf16;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    s_w_hi[wn_local][w_c + j] = zero_bf16;
                    s_w_lo[wn_local][w_c + j] = zero_bf16;
                }
            }
        }
        lds_barrier_gfx12();

        // 3. Native gfx1201 Wave32 BF16 WMMA accumulate (2 K-subtiles of 16).
        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_sub = ks * 16;
            const h3_bf16x8 a0 = *reinterpret_cast<const h3_bf16x8*>(&s_a[wm_off + idx16][k_sub + half * 8]);
            const h3_bf16x8 a1 = *reinterpret_cast<const h3_bf16x8*>(&s_a[wm_off + 16 + idx16][k_sub + half * 8]);
            #pragma unroll
            for (int32_t nt = 0; nt < 3; ++nt) {
                const h3_bf16x8 wh = *reinterpret_cast<const h3_bf16x8*>(&s_w_hi[wn_off + nt * 16 + idx16][k_sub + half * 8]);
                acc_hi[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wh, a0, acc_hi[0][nt]);
                acc_hi[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wh, a1, acc_hi[1][nt]);
                const h3_bf16x8 wl = *reinterpret_cast<const h3_bf16x8*>(&s_w_lo[wn_off + nt * 16 + idx16][k_sub + half * 8]);
                acc_lo[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wl, a0, acc_lo[0][nt]);
                acc_lo[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wl, a1, acc_lo[1][nt]);
            }
        }
        lds_barrier_gfx12();
    }

    // Epilogue: combine Ozaki hi+lo, add bias, optional negate, unpatchify + crop to NCTHW.
    const int32_t hw_tok = h_tok * w_tok;
    const int32_t r0_out = r_base + wm_off + idx16;
    const int32_t r1_out = r0_out + 16;

    int32_t tt0 = 0, ht0 = 0, wt0 = 0;
    if (r0_out < seg_len) {
        tt0 = r0_out / hw_tok;
        const int32_t rem0 = r0_out - tt0 * hw_tok;
        ht0 = rem0 / w_tok;
        wt0 = rem0 - ht0 * w_tok;
    }
    int32_t tt1 = 0, ht1 = 0, wt1 = 0;
    if (r1_out < seg_len) {
        tt1 = r1_out / hw_tok;
        const int32_t rem1 = r1_out - tt1 * hw_tok;
        ht1 = rem1 / w_tok;
        wt1 = rem1 - ht1 * w_tok;
    }

    #pragma unroll
    for (int32_t nt = 0; nt < 3; ++nt) {
        const int32_t d_base = n_base + wn_off + nt * 16 + half * 8;
        if (d_base >= patch_dim) continue;
        int32_t c_ch = d_base / pt_ph_pw;
        int32_t rem = d_base - c_ch * pt_ph_pw;
        int32_t rr = rem / ph_pw;
        rem -= rr * ph_pw;
        int32_t p = rem / pw;
        int32_t q = rem - p * pw;

        #pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const int32_t d_out = d_base + j;
            if (d_out < patch_dim) {
                const float b_val = bias_f32 ? bias_f32[d_out] : 0.0f;
                if (r0_out < seg_len) {
                    const int32_t t_full = tt0 * pt + rr;
                    const int32_t h_full = ht0 * ph + p;
                    const int32_t w_full = wt0 * pw + q;
                    if (t_full < T_orig && h_full < H_orig && w_full < W_orig) {
                        float val = (acc_hi[0][nt][j] + acc_lo[0][nt][j]) + b_val;
                        if (negate_output) val = -val;
                        const int64_t dst_idx =
                            (((static_cast<int64_t>(c_ch) * T_orig + t_full) * H_orig + h_full) * W_orig) + w_full;
                        out_video_ncthw_f32[dst_idx] = val;
                    }
                }
                if (r1_out < seg_len) {
                    const int32_t t_full = tt1 * pt + rr;
                    const int32_t h_full = ht1 * ph + p;
                    const int32_t w_full = wt1 * pw + q;
                    if (t_full < T_orig && h_full < H_orig && w_full < W_orig) {
                        float val = (acc_hi[1][nt][j] + acc_lo[1][nt][j]) + b_val;
                        if (negate_output) val = -val;
                        const int64_t dst_idx =
                            (((static_cast<int64_t>(c_ch) * T_orig + t_full) * H_orig + h_full) * W_orig) + w_full;
                        out_video_ncthw_f32[dst_idx] = val;
                    }
                }
            }
            if (++q == pw) {
                q = 0;
                if (++p == ph) {
                    p = 0;
                    if (++rr == pt) {
                        rr = 0;
                        ++c_ch;
                    }
                }
            }
        }
    }
#endif
}

// W4-MODULES: BM=128 BN=32 BK=32 2-Term BF16 Ozaki native Wave32 WMMA fused FinalLayer Audio.
__global__ __launch_bounds__(256)
void final_modulate_linear_unpack_audio_wmma_ozaki_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_audio_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* __restrict__ d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    // LDS: 10 KiB (s_a) + 2.5 KiB (s_w_hi) + 2.5 KiB (s_w_lo) + 0.5 KiB (s_rstd) = 15.5 KiB.
    __shared__ alignas(16) __bf16 s_a[128][40];
    __shared__ alignas(16) __bf16 s_w_hi[32][40];
    __shared__ alignas(16) __bf16 s_w_lo[32][40];
    __shared__ float s_rstd[128];

    const int32_t r_base = static_cast<int32_t>(blockIdx.x) * 128;
    const int32_t n_base = static_cast<int32_t>(blockIdx.y) * 32;
    if (r_base >= seg_len || n_base >= C) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    const int32_t mr = d_mod_row_opt ? *d_mod_row_opt : mod_row;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mr) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;

    const bool x_vec_ok =
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) && ((hidden & 7) == 0);
    const bool mod_vec_ok =
        ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(adaln_bf16) & 15u) == 0u) && ((hidden & 7) == 0);
    const bool w_vec_ok =
        ((reinterpret_cast<uintptr_t>(weight_f32) & 15u) == 0u) && ((hidden & 3) == 0);

    for (int32_t i = 0; i < 16; ++i) {
        const int32_t r_local = wave_id * 16 + i;
        const int32_t r_glob = r_base + r_local;
        float sq = 0.0f;
        if (r_glob < seg_len) {
            const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r_glob) * hidden;
            if (x_vec_ok) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_row);
                const int32_t n_vec = hidden >> 3;
                for (int32_t v = lane; v < n_vec; v += 32) {
                    const uint4 pack = xv[v];
                    const __hip_bfloat16* bp = reinterpret_cast<const __hip_bfloat16*>(&pack);
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const float fv = __bfloat162float(bp[j]);
                        sq += fv * fv;
                    }
                }
            } else {
                for (int32_t c = lane; c < hidden; c += 32) {
                    const float fv = __bfloat162float(x_row[c]);
                    sq += fv * fv;
                }
            }
            sq = wave32_sum(sq);
        }
        if (lane == 0) {
            s_rstd[r_local] = (r_glob < seg_len) ? rsqrtf(sq / static_cast<float>(hidden) + eps) : 0.0f;
        }
    }
    lds_barrier_gfx12();

    const int32_t load_r0 = tid >> 2;
    const int32_t load_r1 = load_r0 + 64;
    const int32_t load_c = (tid & 3) << 3;
    const float rstd0 = s_rstd[load_r0];
    const float rstd1 = s_rstd[load_r1];
    const int32_t r_glob0 = r_base + load_r0;
    const int32_t r_glob1 = r_base + load_r1;
    const __hip_bfloat16* x_row0 = (r_glob0 < seg_len)
        ? (x_bf16 + static_cast<int64_t>(seg_start + r_glob0) * hidden) : nullptr;
    const __hip_bfloat16* x_row1 = (r_glob1 < seg_len)
        ? (x_bf16 + static_cast<int64_t>(seg_start + r_glob1) * hidden) : nullptr;

    const int32_t w_r = tid >> 3;        // 0..31
    const int32_t w_c = (tid & 7) << 2;  // 0, 4, ..., 28
    const int32_t wm_off = wave_id * 16; // 8 waves x 16 rows = 128 rows

    h3_f32x8 acc_hi[2] = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
    };
    h3_f32x8 acc_lo[2] = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
    };
    const __bf16 zero_bf16 = static_cast<__bf16>(0.0f);

    for (int32_t kb = 0; kb < hidden; kb += 32) {
        const bool full_k = (kb + 31 < hidden);

        float wf[8], sc[8], sh[8];
        if (mod_vec_ok && full_k) {
            const uint4 nw_u = *reinterpret_cast<const uint4*>(norm_w_bf16 + kb + load_c);
            const uint4 sc_u = *reinterpret_cast<const uint4*>(scale_row + kb + load_c);
            const uint4 sh_u = *reinterpret_cast<const uint4*>(shift_row + kb + load_c);
            const __hip_bfloat16* nw_p = reinterpret_cast<const __hip_bfloat16*>(&nw_u);
            const __hip_bfloat16* sc_p = reinterpret_cast<const __hip_bfloat16*>(&sc_u);
            const __hip_bfloat16* sh_p = reinterpret_cast<const __hip_bfloat16*>(&sh_u);
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                wf[j] = __bfloat162float(nw_p[j]);
                sc[j] = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(sc_p[j])));
                sh[j] = __bfloat162float(sh_p[j]);
            }
        } else {
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                const int32_t gk = kb + load_c + j;
                if (gk < hidden) {
                    wf[j] = __bfloat162float(norm_w_bf16[gk]);
                    sc[j] = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[gk])));
                    sh[j] = __bfloat162float(shift_row[gk]);
                } else {
                    wf[j] = 0.0f; sc[j] = 0.0f; sh[j] = 0.0f;
                }
            }
        }

        auto load_mod_row = [&](int32_t r_local, const __hip_bfloat16* xr, float rstd) __attribute__((always_inline)) {
            if (xr != nullptr) {
                if (x_vec_ok && full_k) {
                    const uint4 x_u = *reinterpret_cast<const uint4*>(xr + kb + load_c);
                    const __hip_bfloat16* xp = reinterpret_cast<const __hip_bfloat16*>(&x_u);
                    h3_bf16x8 out_v;
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const float v = __bfloat162float(xp[j]);
                        const float norm_b = __bfloat162float(__float2bfloat16((v * rstd) * wf[j]));
                        const float prod_b = __bfloat162float(__float2bfloat16(norm_b * sc[j]));
                        out_v[j] = hip_bf16_to_raw(__float2bfloat16(prod_b + sh[j]));
                    }
                    *reinterpret_cast<h3_bf16x8*>(&s_a[r_local][load_c]) = out_v;
                } else {
                    #pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const int32_t gk = kb + load_c + j;
                        if (gk < hidden) {
                            const float v = __bfloat162float(xr[gk]);
                            const float norm_b = __bfloat162float(__float2bfloat16((v * rstd) * wf[j]));
                            const float prod_b = __bfloat162float(__float2bfloat16(norm_b * sc[j]));
                            s_a[r_local][load_c + j] = hip_bf16_to_raw(__float2bfloat16(prod_b + sh[j]));
                        } else {
                            s_a[r_local][load_c + j] = zero_bf16;
                        }
                    }
                }
            } else {
                const h3_bf16x8 z = {zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16, zero_bf16};
                *reinterpret_cast<h3_bf16x8*>(&s_a[r_local][load_c]) = z;
            }
        };
        load_mod_row(load_r0, x_row0, rstd0);
        load_mod_row(load_r1, x_row1, rstd1);

        const int32_t gn = n_base + w_r;
        if (gn < C) {
            const float* w_row = weight_f32 + static_cast<int64_t>(gn) * hidden;
            if (w_vec_ok && full_k) {
                const float4 wf4 = *reinterpret_cast<const float4*>(w_row + kb + w_c);
                const float wv[4] = {wf4.x, wf4.y, wf4.z, wf4.w};
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const __hip_bfloat16 wh = __float2bfloat16(wv[j]);
                    const __hip_bfloat16 wl = __float2bfloat16(wv[j] - __bfloat162float(wh));
                    s_w_hi[w_r][w_c + j] = hip_bf16_to_raw(wh);
                    s_w_lo[w_r][w_c + j] = hip_bf16_to_raw(wl);
                }
            } else {
                #pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t gk = kb + w_c + j;
                    if (gk < hidden) {
                        const float wv = w_row[gk];
                        const __hip_bfloat16 wh = __float2bfloat16(wv);
                        const __hip_bfloat16 wl = __float2bfloat16(wv - __bfloat162float(wh));
                        s_w_hi[w_r][w_c + j] = hip_bf16_to_raw(wh);
                        s_w_lo[w_r][w_c + j] = hip_bf16_to_raw(wl);
                    } else {
                        s_w_hi[w_r][w_c + j] = zero_bf16;
                        s_w_lo[w_r][w_c + j] = zero_bf16;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                s_w_hi[w_r][w_c + j] = zero_bf16;
                s_w_lo[w_r][w_c + j] = zero_bf16;
            }
        }
        lds_barrier_gfx12();

        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_sub = ks * 16;
            const h3_bf16x8 a0 = *reinterpret_cast<const h3_bf16x8*>(&s_a[wm_off + idx16][k_sub + half * 8]);
            #pragma unroll
            for (int32_t nt = 0; nt < 2; ++nt) {
                const h3_bf16x8 wh = *reinterpret_cast<const h3_bf16x8*>(&s_w_hi[nt * 16 + idx16][k_sub + half * 8]);
                acc_hi[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wh, a0, acc_hi[nt]);
                const h3_bf16x8 wl = *reinterpret_cast<const h3_bf16x8*>(&s_w_lo[nt * 16 + idx16][k_sub + half * 8]);
                acc_lo[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wl, a0, acc_lo[nt]);
            }
        }
        lds_barrier_gfx12();
    }

    const int32_t r_out = r_base + wm_off + idx16;
    if (r_out < seg_len) {
        const int32_t s_ch = r_out / Ta;
        const int32_t t = r_out - s_ch * Ta;
        #pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t d_base = n_base + nt * 16 + half * 8;
            #pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                const int32_t d_out = d_base + j;
                if (d_out < C) {
                    float val = (acc_hi[nt][j] + acc_lo[nt][j]) + (bias_f32 ? bias_f32[d_out] : 0.0f);
                    if (negate_output) val = -val;
                    out_audio_f32[(static_cast<int64_t>(d_out) * ch + s_ch) * Ta + t] = val;
                }
            }
        }
    }
#endif
}

// R3-5a: Wave32 0-spill fused FinalLayer Video (exact BF16 modulate + FP32 linear + unpatchify/crop)
// Fast LDS path for hidden <= 16384 (10.5 KiB LDS at hidden=5376).
__global__ __launch_bounds__(256)
void final_modulate_linear_unpatchify_video_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_video_ncthw_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* __restrict__ d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output)
{
    extern __shared__ __hip_bfloat16 s_mod[];
    __shared__ float s_red[8];

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t mr = d_mod_row_opt ? *d_mod_row_opt : mod_row;

    const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r) * hidden;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mr) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;

    float sq = 0.0f;
    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(hidden) + eps);

    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        const float wf = __bfloat162float(norm_w_bf16[c]);
        const float norm_bf16 = __bfloat162float(__float2bfloat16((v * rstd) * wf));
        const float sc_bf16 = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[c])));
        const float prod_bf16 = __bfloat162float(__float2bfloat16(norm_bf16 * sc_bf16));
        s_mod[c] = __float2bfloat16(prod_bf16 + __bfloat162float(shift_row[c]));
    }
    lds_barrier_gfx12();

    const int32_t hw_tok = h_tok * w_tok;
    const int32_t tt = r / hw_tok;
    const int32_t rem_hw = r - tt * hw_tok;
    const int32_t ht = rem_hw / w_tok;
    const int32_t wt = rem_hw - ht * w_tok;

    const int32_t ph_pw = ph * pw;
    const int32_t pt_ph_pw = pt * ph_pw;
    const int32_t patch_dim = C * pt_ph_pw;

    for (int32_t d_out = wave_id; d_out < patch_dim; d_out += 8) {
        const float* w_row = weight_f32 + static_cast<int64_t>(d_out) * hidden;
        float acc = 0.0f;
        for (int32_t c = lane; c < hidden; c += 32) {
            acc += __bfloat162float(s_mod[c]) * w_row[c];
        }
        acc = wave32_sum(acc);
        if (lane == 0) {
            float val = acc + (bias_f32 ? bias_f32[d_out] : 0.0f);
            if (negate_output) val = -val;

            const int32_t c_ch = d_out / pt_ph_pw;
            int32_t rem = d_out - c_ch * pt_ph_pw;
            const int32_t rr = rem / ph_pw;
            rem -= rr * ph_pw;
            const int32_t p = rem / pw;
            const int32_t q = rem - p * pw;

            const int32_t t_full = tt * pt + rr;
            const int32_t h_full = ht * ph + p;
            const int32_t w_full = wt * pw + q;
            if (t_full < T_orig && h_full < H_orig && w_full < W_orig) {
                const int64_t dst_idx =
                    (((static_cast<int64_t>(c_ch) * T_orig + t_full) * H_orig + h_full) * W_orig) + w_full;
                out_video_ncthw_f32[dst_idx] = val;
            }
        }
    }
}

// General fallback for arbitrary hidden > 16384 (preserves dynamic model decoupling)
__global__ __launch_bounds__(256)
void final_modulate_linear_unpatchify_video_large_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_video_ncthw_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* __restrict__ d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output)
{
    __shared__ float s_red[8];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t mr = d_mod_row_opt ? *d_mod_row_opt : mod_row;

    const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r) * hidden;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mr) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;

    float sq = 0.0f;
    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(hidden) + eps);

    const int32_t hw_tok = h_tok * w_tok;
    const int32_t tt = r / hw_tok;
    const int32_t rem_hw = r - tt * hw_tok;
    const int32_t ht = rem_hw / w_tok;
    const int32_t wt = rem_hw - ht * w_tok;
    const int32_t ph_pw = ph * pw;
    const int32_t pt_ph_pw = pt * ph_pw;
    const int32_t patch_dim = C * pt_ph_pw;

    for (int32_t d_out = wave_id; d_out < patch_dim; d_out += 8) {
        const float* w_row = weight_f32 + static_cast<int64_t>(d_out) * hidden;
        float acc = 0.0f;
        for (int32_t c = lane; c < hidden; c += 32) {
            const float v = __bfloat162float(x_row[c]);
            const float wf = __bfloat162float(norm_w_bf16[c]);
            const float norm_bf16 = __bfloat162float(__float2bfloat16((v * rstd) * wf));
            const float sc_bf16 = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[c])));
            const float prod_bf16 = __bfloat162float(__float2bfloat16(norm_bf16 * sc_bf16));
            const float res_bf16 = __bfloat162float(__float2bfloat16(prod_bf16 + __bfloat162float(shift_row[c])));
            acc += res_bf16 * w_row[c];
        }
        acc = wave32_sum(acc);
        if (lane == 0) {
            float val = acc + (bias_f32 ? bias_f32[d_out] : 0.0f);
            if (negate_output) val = -val;

            const int32_t c_ch = d_out / pt_ph_pw;
            int32_t rem = d_out - c_ch * pt_ph_pw;
            const int32_t rr = rem / ph_pw;
            rem -= rr * ph_pw;
            const int32_t p = rem / pw;
            const int32_t q = rem - p * pw;
            const int32_t t_full = tt * pt + rr;
            const int32_t h_full = ht * ph + p;
            const int32_t w_full = wt * pw + q;
            if (t_full < T_orig && h_full < H_orig && w_full < W_orig) {
                const int64_t dst_idx =
                    (((static_cast<int64_t>(c_ch) * T_orig + t_full) * H_orig + h_full) * W_orig) + w_full;
                out_video_ncthw_f32[dst_idx] = val;
            }
        }
    }
}

// R3-5a: Wave32 0-spill fused FinalLayer Audio (exact BF16 modulate + FP32 linear + unpack)
__global__ __launch_bounds__(256)
void final_modulate_linear_unpack_audio_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_audio_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* __restrict__ d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output)
{
    extern __shared__ __hip_bfloat16 s_mod[];
    __shared__ float s_red[8];

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t mr = d_mod_row_opt ? *d_mod_row_opt : mod_row;

    const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r) * hidden;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mr) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;

    float sq = 0.0f;
    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(hidden) + eps);

    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        const float wf = __bfloat162float(norm_w_bf16[c]);
        const float norm_bf16 = __bfloat162float(__float2bfloat16((v * rstd) * wf));
        const float sc_bf16 = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[c])));
        const float prod_bf16 = __bfloat162float(__float2bfloat16(norm_bf16 * sc_bf16));
        s_mod[c] = __float2bfloat16(prod_bf16 + __bfloat162float(shift_row[c]));
    }
    lds_barrier_gfx12();

    const int32_t s_ch = r / Ta;
    const int32_t t = r - s_ch * Ta;
    if (s_ch >= ch) return;

    for (int32_t d_out = wave_id; d_out < C; d_out += 8) {
        const float* w_row = weight_f32 + static_cast<int64_t>(d_out) * hidden;
        float acc = 0.0f;
        for (int32_t c = lane; c < hidden; c += 32) {
            acc += __bfloat162float(s_mod[c]) * w_row[c];
        }
        acc = wave32_sum(acc);
        if (lane == 0) {
            float val = acc + (bias_f32 ? bias_f32[d_out] : 0.0f);
            if (negate_output) val = -val;
            out_audio_f32[(static_cast<int64_t>(d_out) * ch + s_ch) * Ta + t] = val;
        }
    }
}

__global__ __launch_bounds__(256)
void final_modulate_linear_unpack_audio_large_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    const float* __restrict__ weight_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_audio_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* __restrict__ d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output)
{
    __shared__ float s_red[8];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t mr = d_mod_row_opt ? *d_mod_row_opt : mod_row;

    const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r) * hidden;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mr) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;

    float sq = 0.0f;
    for (int32_t c = tid; c < hidden; c += 256) {
        const float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(hidden) + eps);

    const int32_t s_ch = r / Ta;
    const int32_t t = r - s_ch * Ta;
    if (s_ch >= ch) return;

    for (int32_t d_out = wave_id; d_out < C; d_out += 8) {
        const float* w_row = weight_f32 + static_cast<int64_t>(d_out) * hidden;
        float acc = 0.0f;
        for (int32_t c = lane; c < hidden; c += 32) {
            const float v = __bfloat162float(x_row[c]);
            const float wf = __bfloat162float(norm_w_bf16[c]);
            const float norm_bf16 = __bfloat162float(__float2bfloat16((v * rstd) * wf));
            const float sc_bf16 = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[c])));
            const float prod_bf16 = __bfloat162float(__float2bfloat16(norm_bf16 * sc_bf16));
            const float res_bf16 = __bfloat162float(__float2bfloat16(prod_bf16 + __bfloat162float(shift_row[c])));
            acc += res_bf16 * w_row[c];
        }
        acc = wave32_sum(acc);
        if (lane == 0) {
            float val = acc + (bias_f32 ? bias_f32[d_out] : 0.0f);
            if (negate_output) val = -val;
            out_audio_f32[(static_cast<int64_t>(d_out) * ch + s_ch) * Ta + t] = val;
        }
    }
}

// Device-resident FP64-accumulating Euler / CFG / Keyframe Reinject kernels (compiled with -ffp-contract=off)
__global__ __launch_bounds__(256)
void init_euler_state_f64acc_kernel(
    const float* __restrict__ d_noise,
    const float* __restrict__ d_init,
    float* __restrict__ d_x_out,
    size_t n,
    float sigma0,
    bool partial_denoise)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= n) return;
    if (partial_denoise && d_init != nullptr) {
        if (d_noise == nullptr) {
            d_x_out[idx] = d_init[idx];
        } else {
            const double s0 = static_cast<double>(sigma0);
            const double val = (1.0 - s0) * static_cast<double>(d_init[idx]) +
                               s0 * static_cast<double>(d_noise[idx]);
            d_x_out[idx] = static_cast<float>(val);
        }
    } else {
        d_x_out[idx] = d_noise ? d_noise[idx] : 0.0f;
    }
}

__global__ __launch_bounds__(256)
void cfg_euler_step_f64acc_kernel(
    float* __restrict__ d_x_inout,
    const float* __restrict__ d_x_model_in,
    const float* __restrict__ d_v_cond,
    const float* __restrict__ d_v_uncond,
    size_t n,
    float cfg_scale,
    float sigma_cur,
    float sigma_next,
    uint32_t* __restrict__ d_nan_flag)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= n) return;

    const float* x_src = d_x_model_in ? d_x_model_in : d_x_inout;
    const float vc_f = d_v_cond[idx];
    bool bad = (!isfinite(vc_f)) || (!isfinite(cfg_scale)) || (cfg_scale < 0.0f);
    float guided_f = vc_f;
    if (cfg_scale > 1.0f && d_v_uncond != nullptr) {
        const float vu_f = d_v_uncond[idx];
        bad = bad || !isfinite(vu_f);
        const double vc = static_cast<double>(vc_f);
        const double vu = static_cast<double>(vu_f);
        guided_f = static_cast<float>(vu + static_cast<double>(cfg_scale) * (vc - vu));
        bad = bad || !isfinite(guided_f);
    }
    const double dt = static_cast<double>(sigma_next) - static_cast<double>(sigma_cur);
    const float out_f = static_cast<float>(static_cast<double>(x_src[idx]) + dt * static_cast<double>(guided_f));
    bad = bad || !isfinite(out_f);
    d_x_inout[idx] = out_f;
    if (bad && d_nan_flag != nullptr) {
        atomicOr(d_nan_flag, 1u);
    }
}

__global__ __launch_bounds__(256)
void reinject_video_forward_f64acc_kernel(
    const float* __restrict__ d_x_t,
    const float* __restrict__ d_video_clean,
    const float* __restrict__ d_noise,
    const float* __restrict__ d_mask_t,
    float* __restrict__ d_x_in_out,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    float sigma)
{
    const size_t frame_hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T) * frame_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int32_t t = static_cast<int32_t>((idx / frame_hw) % static_cast<size_t>(T));
    const double m = static_cast<double>(d_mask_t[t]);
    if (m <= 0.0) {
        if (d_x_in_out != d_x_t) {
            d_x_in_out[idx] = d_x_t[idx];
        }
        return;
    }
    const double sig = static_cast<double>(sigma);
    const double x_ref_noised =
        (1.0 - sig) * static_cast<double>(d_video_clean[idx]) +
        sig * static_cast<double>(d_noise[idx]);
    d_x_in_out[idx] = static_cast<float>((1.0 - m) * static_cast<double>(d_x_t[idx]) + m * x_ref_noised);
}

__global__ __launch_bounds__(256)
void writeback_video_post_step_f64acc_kernel(
    float* __restrict__ d_x_next_inplace,
    const float* __restrict__ d_video_clean,
    const float* __restrict__ d_mask_t,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W)
{
    const size_t frame_hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T) * frame_hw;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int32_t t = static_cast<int32_t>((idx / frame_hw) % static_cast<size_t>(T));
    const double m = static_cast<double>(d_mask_t[t]);
    if (m <= 0.0) return;
    d_x_next_inplace[idx] = static_cast<float>(
        (1.0 - m) * static_cast<double>(d_x_next_inplace[idx]) +
        m * static_cast<double>(d_video_clean[idx]));
}

__global__ __launch_bounds__(256)
void reinject_audio_forward_f64acc_kernel(
    const float* __restrict__ d_x_t,
    const float* __restrict__ d_audio_clean,
    const float* __restrict__ d_noise,
    const float* __restrict__ d_mask_l,
    float* __restrict__ d_x_in_out,
    int32_t planes,
    int32_t L,
    float sigma,
    bool lock_audio)
{
    const size_t total = static_cast<size_t>(planes) * static_cast<size_t>(L);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    if (lock_audio) {
        d_x_in_out[idx] = d_audio_clean[idx];
        return;
    }
    const int32_t l = static_cast<int32_t>(idx % static_cast<size_t>(L));
    const double m = static_cast<double>(d_mask_l[l]);
    if (m <= 0.0) {
        if (d_x_in_out != d_x_t) {
            d_x_in_out[idx] = d_x_t[idx];
        }
        return;
    }
    const double sig = static_cast<double>(sigma);
    const double x_ref_noised =
        (1.0 - sig) * static_cast<double>(d_audio_clean[idx]) +
        sig * static_cast<double>(d_noise[idx]);
    d_x_in_out[idx] = static_cast<float>((1.0 - m) * static_cast<double>(d_x_t[idx]) + m * x_ref_noised);
}

__global__ __launch_bounds__(256)
void writeback_audio_post_step_f64acc_kernel(
    float* __restrict__ d_x_next_inplace,
    const float* __restrict__ d_audio_clean,
    const float* __restrict__ d_mask_l,
    int32_t planes,
    int32_t L,
    bool lock_audio)
{
    const size_t total = static_cast<size_t>(planes) * static_cast<size_t>(L);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    if (lock_audio) {
        d_x_next_inplace[idx] = d_audio_clean[idx];
        return;
    }
    const int32_t l = static_cast<int32_t>(idx % static_cast<size_t>(L));
    const double m = static_cast<double>(d_mask_l[l]);
    if (m <= 0.0) return;
    d_x_next_inplace[idx] = static_cast<float>(
        (1.0 - m) * static_cast<double>(d_x_next_inplace[idx]) +
        m * static_cast<double>(d_audio_clean[idx]));
}

// W4-MODULES: Dual-Clock b-Exact ABM32-PEC fused single-step kernel (FP64 accumulation).
// Red-team guardrail #2: d_mask_t != nullptr && mask > 0.0f strictly forces 1st-order Euler
// (c0 = dt_euler, c1 = 0, c2 = 0) with zero x_prev drift.
__global__ __launch_bounds__(256)
void cfg_abm32_pec_step_f64acc_kernel(
    float* __restrict__ d_x_inout,
    const float* __restrict__ d_x_model_in,
    const float* __restrict__ d_v_cond,
    const float* __restrict__ d_v_uncond,
    float* __restrict__ d_v_hist1,
    float* __restrict__ d_v_hist2,
    size_t n,
    float cfg_scale,
    double c0,
    double c1,
    double c2,
    double dt_euler,
    bool update_history,
    const float* __restrict__ d_mask_t,
    size_t mask_inner_stride,
    size_t mask_len,
    uint32_t* __restrict__ d_nan_flag)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= n) return;

    const float* x_src = d_x_model_in ? d_x_model_in : d_x_inout;
    const float x_cur_f = x_src[idx];
    const float vc_f = d_v_cond[idx];
    bool bad = (!isfinite(x_cur_f)) || (!isfinite(vc_f)) || (!isfinite(cfg_scale)) || (cfg_scale < 0.0f);
    float v0_f = vc_f;
    if (cfg_scale > 1.0f && d_v_uncond != nullptr) {
        const float vu_f = d_v_uncond[idx];
        bad = bad || !isfinite(vu_f);
        const double vc = static_cast<double>(vc_f);
        const double vu = static_cast<double>(vu_f);
        v0_f = static_cast<float>(vu + static_cast<double>(cfg_scale) * (vc - vu));
        bad = bad || !isfinite(v0_f);
    }

    const bool need_v1 = (d_v_hist1 != nullptr) && ((c1 != 0.0) || (update_history && d_v_hist2 != nullptr));
    const bool need_v2 = (d_v_hist2 != nullptr) && (c2 != 0.0);
    const float v1_f = need_v1 ? d_v_hist1[idx] : 0.0f;
    const float v2_f = need_v2 ? d_v_hist2[idx] : 0.0f;

    bool force_euler = false;
    if (d_mask_t != nullptr) {
        size_t m_idx = idx;
        if (mask_len > 0u) {
            m_idx = (mask_inner_stride <= 1u)
                ? (idx % mask_len)
                : ((idx / mask_inner_stride) % mask_len);
        }
        const float m_val = d_mask_t[m_idx];
        bad = bad || !isfinite(m_val);
        force_euler = (m_val > 0.0f);
    }

    double step_delta = 0.0;
    if (force_euler) {
        step_delta = dt_euler * static_cast<double>(v0_f);
    } else {
        const double d0 = c0 * static_cast<double>(v0_f);
        const double d1 = (c1 != 0.0 && d_v_hist1 != nullptr) ? (c1 * static_cast<double>(v1_f)) : 0.0;
        const double d2 = (c2 != 0.0 && d_v_hist2 != nullptr) ? (c2 * static_cast<double>(v2_f)) : 0.0;
        step_delta = (d0 + d1) + d2;
    }

    const float out_f = static_cast<float>(static_cast<double>(x_cur_f) + step_delta);
    bad = bad || !isfinite(out_f);
    d_x_inout[idx] = out_f;

    if (update_history) {
        if (d_v_hist2 != nullptr) {
            d_v_hist2[idx] = v1_f;
        }
        if (d_v_hist1 != nullptr) {
            d_v_hist1[idx] = v0_f;
        }
    }

    if (bad && d_nan_flag != nullptr) {
        atomicOr(d_nan_flag, 1u);
    }
}

__device__ __forceinline__ uint32_t add_scaled_bf16x2_u32(uint32_t x_u32, uint32_t c_u32, float scale) {
    const float x_lo = __builtin_bit_cast(float, (x_u32 & 0xFFFFu) << 16);
    const float x_hi = __builtin_bit_cast(float, x_u32 & 0xFFFF0000u);
    const float c_lo = __builtin_bit_cast(float, (c_u32 & 0xFFFFu) << 16);
    const float c_hi = __builtin_bit_cast(float, c_u32 & 0xFFFF0000u);
    const __hip_bfloat16 o_lo = __float2bfloat16(x_lo + scale * c_lo);
    const __hip_bfloat16 o_hi = __float2bfloat16(x_hi + scale * c_hi);
    uint16_t lo_u = 0, hi_u = 0;
    __builtin_memcpy(&lo_u, &o_lo, sizeof(uint16_t));
    __builtin_memcpy(&hi_u, &o_hi, sizeof(uint16_t));
    return static_cast<uint32_t>(lo_u) | (static_cast<uint32_t>(hi_u) << 16);
}

// W4-MODULES: 128-bit vectorized forward/inverse token permutation (with optional indirect linear ctrl residual).
template <bool InverseScatter>
__global__ __launch_bounds__(256)
void permute_tokens_bf16_kernel(
    const __hip_bfloat16* __restrict__ in_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ perm_idx,
    int32_t num_tokens,
    int32_t other_tokens,
    int32_t hidden,
    const __hip_bfloat16* __restrict__ d_ctrl_embed_linear_bf16,
    int32_t ctrl_tokens,
    float ctrl_scale,
    int32_t index_bias)
{
    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= num_tokens) return;

    const int32_t lin = perm_idx[p] - index_bias;
    if (lin < 0 || lin >= other_tokens) return;

    const int32_t src_tok = InverseScatter ? p : lin;
    const int32_t dst_tok = InverseScatter ? lin : p;
    const __hip_bfloat16* src_row = in_bf16 + static_cast<int64_t>(src_tok) * hidden;
    __hip_bfloat16* dst_row = out_bf16 + static_cast<int64_t>(dst_tok) * hidden;
    const __hip_bfloat16* ctrl_row =
        (d_ctrl_embed_linear_bf16 != nullptr && lin < ctrl_tokens && ctrl_scale != 0.0f)
            ? (d_ctrl_embed_linear_bf16 + static_cast<int64_t>(lin) * hidden)
            : nullptr;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const bool vec_ok =
        ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u) &&
        (ctrl_row == nullptr || ((reinterpret_cast<uintptr_t>(ctrl_row) & 15u) == 0u));

    if (vec_ok) {
        const int32_t n_vec = hidden >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src_row);
        uint4* dv = reinterpret_cast<uint4*>(dst_row);
        if (ctrl_row == nullptr) {
            for (int32_t v = tid; v < n_vec; v += 256) {
                dv[v] = sv[v];
            }
        } else {
            const uint4* cv = reinterpret_cast<const uint4*>(ctrl_row);
            for (int32_t v = tid; v < n_vec; v += 256) {
                const uint4 s_u = sv[v];
                const uint4 c_u = cv[v];
                uint4 o_u;
                o_u.x = add_scaled_bf16x2_u32(s_u.x, c_u.x, ctrl_scale);
                o_u.y = add_scaled_bf16x2_u32(s_u.y, c_u.y, ctrl_scale);
                o_u.z = add_scaled_bf16x2_u32(s_u.z, c_u.z, ctrl_scale);
                o_u.w = add_scaled_bf16x2_u32(s_u.w, c_u.w, ctrl_scale);
                dv[v] = o_u;
            }
        }
    } else {
        if (ctrl_row == nullptr) {
            for (int32_t c = tid; c < hidden; c += 256) {
                dst_row[c] = src_row[c];
            }
        } else {
            for (int32_t c = tid; c < hidden; c += 256) {
                dst_row[c] = __float2bfloat16(
                    __bfloat162float(src_row[c]) + ctrl_scale * __bfloat162float(ctrl_row[c]));
            }
        }
    }
}

// W4-MODULES: 128-bit vectorized in-place indirect linear residual add on permuted tokens.
__global__ __launch_bounds__(256)
void add_indexed_residual_bf16_kernel(
    __hip_bfloat16* __restrict__ x_perm_bf16,
    const __hip_bfloat16* __restrict__ d_ctrl_embed_linear_bf16,
    const int32_t* __restrict__ perm_idx,
    int32_t num_tokens,
    int32_t ctrl_tokens,
    int32_t hidden,
    float ctrl_scale,
    int32_t index_bias)
{
    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= num_tokens) return;

    const int32_t lin = perm_idx[p] - index_bias;
    if (lin < 0 || lin >= ctrl_tokens) return;

    __hip_bfloat16* x_row = x_perm_bf16 + static_cast<int64_t>(p) * hidden;
    const __hip_bfloat16* ctrl_row = d_ctrl_embed_linear_bf16 + static_cast<int64_t>(lin) * hidden;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const bool vec_ok =
        ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ctrl_row) & 15u) == 0u);
    if (vec_ok) {
        const int32_t n_vec = hidden >> 3;
        uint4* xv = reinterpret_cast<uint4*>(x_row);
        const uint4* cv = reinterpret_cast<const uint4*>(ctrl_row);
        for (int32_t v = tid; v < n_vec; v += 256) {
            const uint4 x_u = xv[v];
            const uint4 c_u = cv[v];
            uint4 o_u;
            o_u.x = add_scaled_bf16x2_u32(x_u.x, c_u.x, ctrl_scale);
            o_u.y = add_scaled_bf16x2_u32(x_u.y, c_u.y, ctrl_scale);
            o_u.z = add_scaled_bf16x2_u32(x_u.z, c_u.z, ctrl_scale);
            o_u.w = add_scaled_bf16x2_u32(x_u.w, c_u.w, ctrl_scale);
            xv[v] = o_u;
        }
    } else {
        for (int32_t c = tid; c < hidden; c += 256) {
            x_row[c] = __float2bfloat16(
                __bfloat162float(x_row[c]) + ctrl_scale * __bfloat162float(ctrl_row[c]));
        }
    }
}

// W4-MODULES: 128-bit vectorized forward row permutation for F32 buffers (e.g. RoPE cos/sin [S, 48]).
// Uses 8 Wave32 waves per 256-thread block (1 wave per token) for high occupancy on small row_dim.
__global__ __launch_bounds__(256)
void permute_rows_f32_kernel(
    const float* __restrict__ in_linear_f32,
    float* __restrict__ out_perm_f32,
    const int32_t* __restrict__ perm_idx,
    int32_t num_tokens,
    int32_t src_tokens,
    int32_t row_dim,
    int32_t index_bias)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t p = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (p >= num_tokens) return;

    const int32_t lin = perm_idx[p] - index_bias;
    if (lin < 0 || lin >= src_tokens) return;

    const float* src_row = in_linear_f32 + static_cast<int64_t>(lin) * row_dim;
    float* dst_row = out_perm_f32 + static_cast<int64_t>(p) * row_dim;

    const bool vec_ok =
        ((row_dim & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
    if (vec_ok) {
        const int32_t n_vec = row_dim >> 2;
        const float4* sv = reinterpret_cast<const float4*>(src_row);
        float4* dv = reinterpret_cast<float4*>(dst_row);
        for (int32_t v = lane; v < n_vec; v += 32) {
            dv[v] = sv[v];
        }
    } else {
        for (int32_t c = lane; c < row_dim; c += 32) {
            dst_row[c] = src_row[c];
        }
    }
}

// W4-MODULES: 128-bit vectorized BF16 token-segment copy.
__global__ __launch_bounds__(256)
void copy_segment_bf16_kernel(
    const __hip_bfloat16* __restrict__ src_bf16,
    __hip_bfloat16* __restrict__ dst_bf16,
    int32_t src_row_offset,
    int32_t dst_row_offset,
    int32_t num_rows,
    int32_t hidden)
{
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) return;

    const __hip_bfloat16* src_row = src_bf16 + static_cast<int64_t>(src_row_offset + r) * hidden;
    __hip_bfloat16* dst_row = dst_bf16 + static_cast<int64_t>(dst_row_offset + r) * hidden;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const bool vec_ok =
        ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
    if (vec_ok) {
        const int32_t n_vec = hidden >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src_row);
        uint4* dv = reinterpret_cast<uint4*>(dst_row);
        for (int32_t v = tid; v < n_vec; v += 256) {
            dv[v] = sv[v];
        }
    } else {
        for (int32_t c = tid; c < hidden; c += 256) {
            dst_row[c] = src_row[c];
        }
    }
}

// W4-MODULES: Single-launch two-segment static BF16 restore for decoupled layout.
__global__ __launch_bounds__(256)
void restore_static_segments_bf16_kernel(
    const __hip_bfloat16* __restrict__ src_static_bf16,
    __hip_bfloat16* __restrict__ dst_work_bf16,
    int32_t span1_rows,
    int32_t span2_src_offset,
    int32_t span2_dst_offset,
    int32_t span2_rows,
    int32_t hidden)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x);
    int32_t src_r = 0;
    int32_t dst_r = 0;
    if (idx < span1_rows) {
        src_r = idx;
        dst_r = idx;
    } else {
        const int32_t j = idx - span1_rows;
        if (j >= span2_rows) return;
        src_r = span2_src_offset + j;
        dst_r = span2_dst_offset + j;
    }

    const __hip_bfloat16* src_row = src_static_bf16 + static_cast<int64_t>(src_r) * hidden;
    __hip_bfloat16* dst_row = dst_work_bf16 + static_cast<int64_t>(dst_r) * hidden;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const bool vec_ok =
        ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
    if (vec_ok) {
        const int32_t n_vec = hidden >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src_row);
        uint4* dv = reinterpret_cast<uint4*>(dst_row);
        for (int32_t v = tid; v < n_vec; v += 256) {
            dv[v] = sv[v];
        }
    } else {
        for (int32_t c = tid; c < hidden; c += 256) {
            dst_row[c] = src_row[c];
        }
    }
}

} // namespace

void launch_time_sinusoid_f32(
    const float* t_f32,
    float* out_emb_f32,
    int32_t M,
    int32_t freq_dim,
    hipStream_t stream)
{
    if (M <= 0 || freq_dim <= 0) return;
    const int32_t half = freq_dim >> 1;
    const uint32_t blocks = static_cast<uint32_t>((M * half + 255) / 256);
    time_sinusoid_f32_kernel<<<blocks, 256, 0, stream>>>(t_f32, out_emb_f32, M, freq_dim);
}

void launch_silu_inplace_f32(float* x, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    silu_inplace_f32_kernel<<<blocks, 256, 0, stream>>>(x, n);
}

void launch_silu_bf16(const __hip_bfloat16* x, __hip_bfloat16* y, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    silu_bf16_kernel<<<blocks, 256, 0, stream>>>(x, y, n);
}

void launch_f32_to_bf16(const float* src, __hip_bfloat16* dst, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
}

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* y,
    int32_t rows,
    int32_t cols,
    float eps,
    hipStream_t stream)
{
    if (rows <= 0 || cols <= 0) return;
    rmsnorm_bf16_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(x, w, y, rows, cols, eps);
}

void launch_qk_rmsnorm_no_rope_inplace_bf16(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    int32_t S,
    int32_t H,
    int32_t D,
    float eps,
    hipStream_t stream)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    const int64_t total_heads = static_cast<int64_t>(S) * 2 * H;
    const uint32_t blocks = static_cast<uint32_t>((total_heads + 7) / 8);
    qk_rmsnorm_no_rope_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(
        qkv_bf16, q_norm_w, k_norm_w, S, H, D, eps);
}

void launch_refiner_dense_attn_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t L,
    int32_t H,
    int32_t D,
    float scale,
    hipStream_t stream)
{
    if (L <= 0 || H <= 0 || D <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((L * H + 7) / 8);
    if (D == 128) {
        refiner_dense_attn_d128_kernel<<<blocks, 256, 0, stream>>>(
            qkv_bf16, out_bf16, L, H, scale);
    } else {
        const size_t smem = static_cast<size_t>(8) * 2 * D * sizeof(float);
        refiner_dense_attn_general_kernel<<<blocks, 256, smem, stream>>>(
            qkv_bf16, out_bf16, L, H, D, scale);
    }
}

void launch_swiglu_bf16(
    const __hip_bfloat16* fc1_bf16,
    __hip_bfloat16* out_bf16,
    int32_t rows,
    int32_t ffn,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    swiglu_bf16_kernel<<<blocks, 256, 0, stream>>>(fc1_bf16, out_bf16, rows, ffn);
}

void launch_add_inplace_bf16(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    int64_t n,
    hipStream_t stream)
{
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    add_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(x, delta, n);
}

void launch_patchify_video_f32(
    const float* video_ncthw,
    float* out_patches_f32,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t H_pad,
    int32_t W_pad,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    hipStream_t stream)
{
    const int32_t T_pad = ((T + pt - 1) / pt) * pt;
    const int32_t t_tok = T_pad / pt;
    const int32_t h_tok = H_pad / ph;
    const int32_t w_tok = W_pad / pw;
    const int64_t total = static_cast<int64_t>(t_tok) * h_tok * w_tok * (C * pt * ph * pw);
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    patchify_video_f32_kernel<<<blocks, 256, 0, stream>>>(
        video_ncthw, out_patches_f32, C, T, H, W, t_tok, h_tok, w_tok, pt, ph, pw);
}

void launch_unpatchify_video_f32(
    const float* rows_f32,
    float* out_video_ncthw,
    int32_t C,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output,
    hipStream_t stream)
{
    (void)t_tok;
    const int64_t total = static_cast<int64_t>(C) * T_orig * H_orig * W_orig;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    unpatchify_video_f32_kernel<<<blocks, 256, 0, stream>>>(
        rows_f32, out_video_ncthw, C, h_tok, w_tok, pt, ph, pw, T_orig, H_orig, W_orig, negate_output);
}

void launch_pack_audio_f32(
    const float* audio_f32,
    float* out_rows_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(ch) * Ta * C;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    pack_audio_f32_kernel<<<blocks, 256, 0, stream>>>(audio_f32, out_rows_f32, C, ch, Ta);
}

void launch_unpack_audio_f32(
    const float* rows_f32,
    float* out_audio_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(C) * ch * Ta;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    unpack_audio_f32_kernel<<<blocks, 256, 0, stream>>>(rows_f32, out_audio_f32, C, ch, Ta, negate_output);
}

void launch_rope_3axis_cos_sin_from_f64(
    const double* pos_f64,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * 3 * inv_freq_len;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    rope_3axis_cos_sin_f64_kernel<<<blocks, 256, 0, stream>>>(
        pos_f64, inv_freq_f32, cos_f32, sin_f32, S, inv_freq_len);
}

void launch_rope_3axis_cos_sin_from_f32(
    const float* pos_f32,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * 3 * inv_freq_len;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    rope_3axis_cos_sin_f32_kernel<<<blocks, 256, 0, stream>>>(
        pos_f32, inv_freq_f32, cos_f32, sin_f32, S, inv_freq_len);
}

void launch_final_modulate_to_f32(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16,
    float* out_mod_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    int32_t hidden,
    float eps,
    hipStream_t stream)
{
    if (seg_len <= 0 || hidden <= 0) return;
    final_modulate_to_f32_kernel<<<static_cast<uint32_t>(seg_len), 256, 0, stream>>>(
        x_bf16, norm_w_bf16, adaln_bf16, out_mod_f32, seg_start, seg_len, mod_row, hidden, eps);
}

void launch_video_patch_embed_fused_bf16(
    const float* video_ncthw_f32,
    const float* weight_f32,
    const float* bias_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t hidden,
    hipStream_t stream)
{
    const int32_t n_tok = t_tok * h_tok * w_tok;
    if (n_tok <= 0 || hidden <= 0 || C <= 0 || T <= 0 || H <= 0 || W <= 0) return;
    dim3 grid(static_cast<uint32_t>((n_tok + 3) / 4), static_cast<uint32_t>((hidden + 7) / 8), 1u);
    video_patch_embed_fused_bf16_kernel<<<grid, 256, 0, stream>>>(
        video_ncthw_f32, weight_f32, bias_f32, out_tokens_bf16,
        C, T, H, W, t_tok, h_tok, w_tok, pt, ph, pw, hidden);
}

void launch_audio_patch_embed_fused_bf16(
    const float* audio_f32,
    const float* weight_f32,
    const float* bias_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    int32_t hidden,
    hipStream_t stream)
{
    const int32_t n_tok = ch * Ta;
    if (n_tok <= 0 || hidden <= 0 || C <= 0) return;
    dim3 grid(static_cast<uint32_t>((n_tok + 3) / 4), static_cast<uint32_t>((hidden + 7) / 8), 1u);
    audio_patch_embed_fused_bf16_kernel<<<grid, 256, 0, stream>>>(
        audio_f32, weight_f32, bias_f32, out_tokens_bf16, C, ch, Ta, hidden);
}

void launch_final_modulate_linear_unpatchify_video(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16,
    const float* weight_f32,
    const float* bias_f32,
    float* out_video_ncthw_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output,
    hipStream_t stream)
{
    if (seg_len <= 0 || hidden <= 0 || C <= 0 || T_orig <= 0 || H_orig <= 0 || W_orig <= 0) return;
    const int32_t patch_dim = C * pt * ph * pw;
    if (patch_dim <= 0) return;
    if (seg_len >= 16) {
        dim3 grid(
            static_cast<uint32_t>((seg_len + 127) / 128),
            static_cast<uint32_t>((patch_dim + 95) / 96),
            1u);
        final_modulate_linear_unpatchify_video_wmma_ozaki_kernel<<<grid, 256, 0, stream>>>(
            x_bf16, norm_w_bf16, adaln_bf16, weight_f32, bias_f32, out_video_ncthw_f32,
            seg_start, seg_len, mod_row, d_mod_row_opt, hidden, eps,
            C, h_tok, w_tok, pt, ph, pw, T_orig, H_orig, W_orig, negate_output);
    } else if (hidden <= 16384) {
        const size_t smem = static_cast<size_t>(hidden) * sizeof(__hip_bfloat16);
        final_modulate_linear_unpatchify_video_kernel<<<static_cast<uint32_t>(seg_len), 256, smem, stream>>>(
            x_bf16, norm_w_bf16, adaln_bf16, weight_f32, bias_f32, out_video_ncthw_f32,
            seg_start, seg_len, mod_row, d_mod_row_opt, hidden, eps,
            C, h_tok, w_tok, pt, ph, pw, T_orig, H_orig, W_orig, negate_output);
    } else {
        final_modulate_linear_unpatchify_video_large_kernel<<<static_cast<uint32_t>(seg_len), 256, 0, stream>>>(
            x_bf16, norm_w_bf16, adaln_bf16, weight_f32, bias_f32, out_video_ncthw_f32,
            seg_start, seg_len, mod_row, d_mod_row_opt, hidden, eps,
            C, h_tok, w_tok, pt, ph, pw, T_orig, H_orig, W_orig, negate_output);
    }
}

void launch_final_modulate_linear_unpack_audio(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16,
    const float* weight_f32,
    const float* bias_f32,
    float* out_audio_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output,
    hipStream_t stream)
{
    if (seg_len <= 0 || hidden <= 0 || C <= 0 || ch <= 0 || Ta <= 0) return;
    if (seg_len >= 16) {
        dim3 grid(
            static_cast<uint32_t>((seg_len + 127) / 128),
            static_cast<uint32_t>((C + 31) / 32),
            1u);
        final_modulate_linear_unpack_audio_wmma_ozaki_kernel<<<grid, 256, 0, stream>>>(
            x_bf16, norm_w_bf16, adaln_bf16, weight_f32, bias_f32, out_audio_f32,
            seg_start, seg_len, mod_row, d_mod_row_opt, hidden, eps, C, ch, Ta, negate_output);
    } else if (hidden <= 16384) {
        const size_t smem = static_cast<size_t>(hidden) * sizeof(__hip_bfloat16);
        final_modulate_linear_unpack_audio_kernel<<<static_cast<uint32_t>(seg_len), 256, smem, stream>>>(
            x_bf16, norm_w_bf16, adaln_bf16, weight_f32, bias_f32, out_audio_f32,
            seg_start, seg_len, mod_row, d_mod_row_opt, hidden, eps, C, ch, Ta, negate_output);
    } else {
        final_modulate_linear_unpack_audio_large_kernel<<<static_cast<uint32_t>(seg_len), 256, 0, stream>>>(
            x_bf16, norm_w_bf16, adaln_bf16, weight_f32, bias_f32, out_audio_f32,
            seg_start, seg_len, mod_row, d_mod_row_opt, hidden, eps, C, ch, Ta, negate_output);
    }
}

void launch_init_euler_state_f64acc(
    const float* d_noise,
    const float* d_init,
    float* d_x_out,
    size_t n,
    float sigma0,
    bool partial_denoise,
    hipStream_t stream)
{
    if (n == 0 || !d_x_out) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255u) / 256u);
    init_euler_state_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_noise, d_init, d_x_out, n, sigma0, partial_denoise);
}

void launch_cfg_euler_step_f64acc(
    float* d_x_inout,
    const float* d_x_model_in,
    const float* d_v_cond,
    const float* d_v_uncond,
    size_t n,
    float cfg_scale,
    float sigma_cur,
    float sigma_next,
    uint32_t* d_nan_flag,
    hipStream_t stream)
{
    if (n == 0 || !d_x_inout || !d_v_cond) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255u) / 256u);
    cfg_euler_step_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_x_inout, d_x_model_in, d_v_cond, d_v_uncond, n, cfg_scale, sigma_cur, sigma_next, d_nan_flag);
}

void launch_reinject_video_forward_f64acc(
    const float* d_x_t,
    const float* d_video_clean,
    const float* d_noise,
    const float* d_mask_t,
    float* d_x_in_out,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    float sigma,
    hipStream_t stream)
{
    if (C <= 0 || T <= 0 || H <= 0 || W <= 0 || !d_x_t || !d_video_clean || !d_noise || !d_mask_t || !d_x_in_out) return;
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T) * static_cast<size_t>(H) * static_cast<size_t>(W);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    reinject_video_forward_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_x_t, d_video_clean, d_noise, d_mask_t, d_x_in_out, C, T, H, W, sigma);
}

void launch_writeback_video_post_step_f64acc(
    float* d_x_next_inplace,
    const float* d_video_clean,
    const float* d_mask_t,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    hipStream_t stream)
{
    if (C <= 0 || T <= 0 || H <= 0 || W <= 0 || !d_x_next_inplace || !d_video_clean || !d_mask_t) return;
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T) * static_cast<size_t>(H) * static_cast<size_t>(W);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    writeback_video_post_step_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_x_next_inplace, d_video_clean, d_mask_t, C, T, H, W);
}

void launch_reinject_audio_forward_f64acc(
    const float* d_x_t,
    const float* d_audio_clean,
    const float* d_noise,
    const float* d_mask_l,
    float* d_x_in_out,
    int32_t planes,
    int32_t L,
    float sigma,
    bool lock_audio,
    hipStream_t stream)
{
    if (planes <= 0 || L <= 0 || !d_audio_clean || !d_x_in_out) return;
    if (!lock_audio && (!d_x_t || !d_noise || !d_mask_l)) return;
    const size_t total = static_cast<size_t>(planes) * static_cast<size_t>(L);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    reinject_audio_forward_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_x_t, d_audio_clean, d_noise, d_mask_l, d_x_in_out, planes, L, sigma, lock_audio);
}

void launch_writeback_audio_post_step_f64acc(
    float* d_x_next_inplace,
    const float* d_audio_clean,
    const float* d_mask_l,
    int32_t planes,
    int32_t L,
    bool lock_audio,
    hipStream_t stream)
{
    if (planes <= 0 || L <= 0 || !d_x_next_inplace || !d_audio_clean) return;
    if (!lock_audio && !d_mask_l) return;
    const size_t total = static_cast<size_t>(planes) * static_cast<size_t>(L);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    writeback_audio_post_step_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_x_next_inplace, d_audio_clean, d_mask_l, planes, L, lock_audio);
}

void launch_cfg_abm32_pec_step_f64acc(
    float* d_x_inout,
    const float* d_x_model_in,
    const float* d_v_cond,
    const float* d_v_uncond,
    float* d_v_hist1,
    float* d_v_hist2,
    size_t n,
    float cfg_scale,
    double c0,
    double c1,
    double c2,
    double dt_euler,
    bool update_history,
    const float* d_mask_t,
    size_t mask_inner_stride,
    size_t mask_len,
    uint32_t* d_nan_flag,
    hipStream_t stream)
{
    if (n == 0 || !d_x_inout || !d_v_cond) return;
    const size_t safe_stride = (mask_inner_stride == 0u) ? 1u : mask_inner_stride;
    const uint32_t blocks = static_cast<uint32_t>((n + 255u) / 256u);
    cfg_abm32_pec_step_f64acc_kernel<<<blocks, 256, 0, stream>>>(
        d_x_inout, d_x_model_in, d_v_cond, d_v_uncond, d_v_hist1, d_v_hist2,
        n, cfg_scale, c0, c1, c2, dt_euler, update_history,
        d_mask_t, safe_stride, mask_len, d_nan_flag);
}

void build_phase_aligned_4x4x4_cube_permutation(
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t seg_offset,
    int32_t base_linear_index,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx)
{
    out_perm_idx.clear();
    if (out_inv_perm_idx) out_inv_perm_idx->clear();
    if (t_tok <= 0 || h_tok <= 0 || w_tok <= 0) return;

    const int32_t total = t_tok * h_tok * w_tok;
    out_perm_idx.reserve(static_cast<size_t>(total));

    const int32_t t_full = (t_tok / 4) * 4;
    const int32_t h_full = (h_tok / 4) * 4;
    const int32_t w_full = (w_tok / 4) * 4;

    auto lin_idx = [&](int32_t t, int32_t h, int32_t w) -> int32_t {
        return base_linear_index + (t * h_tok + h) * w_tok + w;
    };

    const int32_t interior_total = t_full * h_full * w_full;
    std::vector<int32_t> shell_tokens;
    shell_tokens.reserve(static_cast<size_t>(total - interior_total));

    auto emit_brick = [&](int32_t t0, int32_t t1, int32_t h0, int32_t h1, int32_t w0, int32_t w1) {
        for (int32_t t = t0; t < t1; ++t) {
            for (int32_t h = h0; h < h1; ++h) {
                for (int32_t w = w0; w < w1; ++w) {
                    shell_tokens.push_back(lin_idx(t, h, w));
                }
            }
        }
    };

    // Partition boundary shell along the 3 orthogonal boundary faces/slabs into compact local
    // bricks (never flattened into screen-spanning strips), with serpentine scan to preserve
    // spatial locality across adjacent bricks:
    //   Face 1 (W-slab): t in [0, t_full), h in [0, h_full), w in [w_full, w_tok)
    //   Face 2 (H-slab): t in [0, t_full), h in [h_full, h_tok), w in [0, w_tok)
    //   Face 3 (T-slab): t in [t_full, t_tok), h in [0, h_tok), w in [0, w_tok)
    const int32_t rem_w = w_tok - w_full;
    if (rem_w > 0 && t_full > 0 && h_full > 0) {
        const int32_t bt = 4;
        const int32_t bh = (rem_w == 1) ? 16 : ((rem_w == 2) ? 8 : 4);
        const int32_t h_aligned = (h_full / bh) * bh;
        int32_t band = 0;
        for (int32_t ct = 0; ct < t_full; ct += bt, ++band) {
            const int32_t n_hb = h_aligned / bh;
            for (int32_t bi = 0; bi < n_hb; ++bi) {
                const int32_t ch = ((band & 1) == 0 ? bi : (n_hb - 1 - bi)) * bh;
                emit_brick(ct, ct + bt, ch, ch + bh, w_full, w_tok);
            }
        }
        if (h_aligned < h_full) {
            for (int32_t ct = 0; ct < t_full; ct += bt) {
                emit_brick(ct, ct + bt, h_aligned, h_full, w_full, w_tok);
            }
        }
    }

    const int32_t rem_h = h_tok - h_full;
    if (rem_h > 0 && t_full > 0) {
        const int32_t bt = 4;
        const int32_t bw = (rem_h == 1) ? 16 : ((rem_h == 2) ? 8 : 4);
        const int32_t w_aligned = (w_tok / bw) * bw;
        int32_t band = 0;
        for (int32_t ct = 0; ct < t_full; ct += bt, ++band) {
            const int32_t n_wb = w_aligned / bw;
            for (int32_t bi = 0; bi < n_wb; ++bi) {
                const int32_t cw = ((band & 1) == 0 ? bi : (n_wb - 1 - bi)) * bw;
                emit_brick(ct, ct + bt, h_full, h_tok, cw, cw + bw);
            }
        }
        if (w_aligned < w_tok) {
            for (int32_t ct = 0; ct < t_full; ct += bt) {
                emit_brick(ct, ct + bt, h_full, h_tok, w_aligned, w_tok);
            }
        }
    }

    const int32_t rem_t = t_tok - t_full;
    if (rem_t > 0) {
        const int32_t bh = (rem_t == 1) ? 8 : 4;
        const int32_t bw = (rem_t == 3) ? 4 : 8;
        const int32_t h_aligned = (h_tok / bh) * bh;
        const int32_t w_aligned = (w_tok / bw) * bw;
        int32_t band = 0;
        for (int32_t ch = 0; ch < h_aligned; ch += bh, ++band) {
            const int32_t n_wb = w_aligned / bw;
            for (int32_t bi = 0; bi < n_wb; ++bi) {
                const int32_t cw = ((band & 1) == 0 ? bi : (n_wb - 1 - bi)) * bw;
                emit_brick(t_full, t_tok, ch, ch + bh, cw, cw + bw);
            }
        }
        if (w_aligned < w_tok && h_aligned > 0) {
            for (int32_t ch = 0; ch < h_aligned; ch += bh) {
                emit_brick(t_full, t_tok, ch, ch + bh, w_aligned, w_tok);
            }
        }
        if (h_aligned < h_tok) {
            for (int32_t cw = 0; cw < w_tok; cw += bw) {
                const int32_t cw_end = std::min(cw + bw, w_tok);
                emit_brick(t_full, t_tok, h_aligned, h_tok, cw, cw_end);
            }
        }
    }

    std::vector<int32_t> cube_tokens;
    cube_tokens.reserve(static_cast<size_t>(interior_total));
    for (int32_t ct = 0; ct < t_full; ct += 4) {
        for (int32_t ch = 0; ch < h_full; ch += 4) {
            for (int32_t cw = 0; cw < w_full; cw += 4) {
                for (int32_t dt = 0; dt < 4; ++dt) {
                    for (int32_t dh = 0; dh < 4; ++dh) {
                        for (int32_t dw = 0; dw < 4; ++dw) {
                            cube_tokens.push_back(lin_idx(ct + dt, ch + dh, cw + dw));
                        }
                    }
                }
            }
        }
    }

    const int32_t rem64 = ((seg_offset % 64) + 64) % 64;
    const int32_t phase = (64 - rem64) % 64;

    const int32_t shell_n = static_cast<int32_t>(shell_tokens.size());
    const int32_t cube_n = static_cast<int32_t>(cube_tokens.size());

    if (shell_n >= phase) {
        // Place the trailing `phase` shell tokens first so both the interior 4x4x4 cubes AND
        // the leading 64-token local shell bricks align to 64-token Spark Attention boundaries.
        const int32_t split = shell_n - phase;
        for (int32_t i = split; i < shell_n; ++i) {
            out_perm_idx.push_back(shell_tokens[static_cast<size_t>(i)]);
        }
        for (int32_t i = 0; i < cube_n; ++i) {
            out_perm_idx.push_back(cube_tokens[static_cast<size_t>(i)]);
        }
        for (int32_t i = 0; i < split; ++i) {
            out_perm_idx.push_back(shell_tokens[static_cast<size_t>(i)]);
        }
    } else {
        // Keep every 4x4x4 interior cube intact and contiguous when shell_n < phase.
        for (int32_t i = 0; i < shell_n; ++i) {
            out_perm_idx.push_back(shell_tokens[static_cast<size_t>(i)]);
        }
        for (int32_t i = 0; i < cube_n; ++i) {
            out_perm_idx.push_back(cube_tokens[static_cast<size_t>(i)]);
        }
    }

    if (out_inv_perm_idx) {
        out_inv_perm_idx->assign(static_cast<size_t>(total), -1);
        for (int32_t p = 0; p < total; ++p) {
            const int32_t local_lin = out_perm_idx[static_cast<size_t>(p)] - base_linear_index;
            if (local_lin >= 0 && local_lin < total) {
                (*out_inv_perm_idx)[static_cast<size_t>(local_lin)] = p;
            }
        }
    }
}

void build_cube4x4x4_perm_table_host(
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t seg_offset,
    int32_t base_linear_index,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx)
{
    build_phase_aligned_4x4x4_cube_permutation(
        t_tok, h_tok, w_tok, seg_offset, base_linear_index, out_perm_idx, out_inv_perm_idx);
}

void build_full_sequence_cube_permutation(
    int32_t seq_len,
    const std::vector<H3CubePermSegment>& segments,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx)
{
    out_perm_idx.clear();
    if (out_inv_perm_idx) out_inv_perm_idx->clear();
    if (seq_len <= 0) return;

    out_perm_idx.resize(static_cast<size_t>(seq_len));
    for (int32_t i = 0; i < seq_len; ++i) {
        out_perm_idx[static_cast<size_t>(i)] = i;
    }

    std::vector<int32_t> seg_perm;
    for (const auto& seg : segments) {
        if (!seg.is_visual) continue;
        if (seg.start < 0 || seg.stop <= seg.start || seg.stop > seq_len) continue;
        const int32_t seg_len = seg.stop - seg.start;
        if (seg.t_tok <= 0 || seg.h_tok <= 0 || seg.w_tok <= 0) continue;
        if (static_cast<int64_t>(seg.t_tok) * seg.h_tok * seg.w_tok != seg_len) continue;
        if (!seg.is_target_video && seg_len < 64) continue;

        build_phase_aligned_4x4x4_cube_permutation(
            seg.t_tok,
            seg.h_tok,
            seg.w_tok,
            /*seg_offset=*/seg.start,
            /*base_linear_index=*/seg.start,
            seg_perm,
            nullptr);
        if (static_cast<int32_t>(seg_perm.size()) == seg_len) {
            for (int32_t k = 0; k < seg_len; ++k) {
                out_perm_idx[static_cast<size_t>(seg.start + k)] = seg_perm[static_cast<size_t>(k)];
            }
        }
    }

    if (out_inv_perm_idx) {
        out_inv_perm_idx->assign(static_cast<size_t>(seq_len), -1);
        for (int32_t p = 0; p < seq_len; ++p) {
            const int32_t lin = out_perm_idx[static_cast<size_t>(p)];
            if (lin >= 0 && lin < seq_len) {
                (*out_inv_perm_idx)[static_cast<size_t>(lin)] = p;
            }
        }
    }
}

void launch_permute_tokens_bf16(
    const __hip_bfloat16* in_linear_bf16,
    __hip_bfloat16* out_perm_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t src_tokens,
    int32_t hidden,
    const __hip_bfloat16* d_ctrl_embed_linear_bf16,
    int32_t ctrl_tokens,
    float ctrl_scale,
    hipStream_t stream,
    int32_t index_bias)
{
    if (num_tokens <= 0 || src_tokens <= 0 || hidden <= 0) return;
    if (!in_linear_bf16 || !out_perm_bf16 || !perm_idx) return;
    permute_tokens_bf16_kernel<false><<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
        in_linear_bf16, out_perm_bf16, perm_idx, num_tokens, src_tokens, hidden,
        d_ctrl_embed_linear_bf16, ctrl_tokens, ctrl_scale, index_bias);
}

void launch_unpermute_tokens_bf16(
    const __hip_bfloat16* in_perm_bf16,
    __hip_bfloat16* out_linear_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t dst_tokens,
    int32_t hidden,
    const __hip_bfloat16* d_ctrl_embed_linear_bf16,
    int32_t ctrl_tokens,
    float ctrl_scale,
    hipStream_t stream,
    int32_t index_bias)
{
    if (num_tokens <= 0 || dst_tokens <= 0 || hidden <= 0) return;
    if (!in_perm_bf16 || !out_linear_bf16 || !perm_idx) return;
    permute_tokens_bf16_kernel<true><<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
        in_perm_bf16, out_linear_bf16, perm_idx, num_tokens, dst_tokens, hidden,
        d_ctrl_embed_linear_bf16, ctrl_tokens, ctrl_scale, index_bias);
}

void launch_add_ctrl_embed_permuted_bf16(
    __hip_bfloat16* x_perm_bf16,
    const __hip_bfloat16* d_ctrl_embed_linear_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t ctrl_tokens,
    int32_t hidden,
    float ctrl_scale,
    hipStream_t stream,
    int32_t index_bias)
{
    if (num_tokens <= 0 || ctrl_tokens <= 0 || hidden <= 0 || ctrl_scale == 0.0f) return;
    if (!x_perm_bf16 || !d_ctrl_embed_linear_bf16 || !perm_idx) return;
    add_indexed_residual_bf16_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
        x_perm_bf16, d_ctrl_embed_linear_bf16, perm_idx, num_tokens, ctrl_tokens, hidden,
        ctrl_scale, index_bias);
}

void launch_add_indexed_residual_bf16(
    __hip_bfloat16* x_perm_bf16,
    const __hip_bfloat16* d_ctrl_embed_linear_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t ctrl_tokens,
    int32_t hidden,
    float ctrl_scale,
    hipStream_t stream,
    int32_t index_bias)
{
    launch_add_ctrl_embed_permuted_bf16(
        x_perm_bf16, d_ctrl_embed_linear_bf16, perm_idx, num_tokens, ctrl_tokens, hidden,
        ctrl_scale, stream, index_bias);
}

void launch_permute_rows_f32(
    const float* in_linear_f32,
    float* out_perm_f32,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t src_tokens,
    int32_t row_dim,
    hipStream_t stream,
    int32_t index_bias)
{
    if (num_tokens <= 0 || src_tokens <= 0 || row_dim <= 0) return;
    if (!in_linear_f32 || !out_perm_f32 || !perm_idx) return;
    const uint32_t blocks = static_cast<uint32_t>((num_tokens + 7) / 8);
    permute_rows_f32_kernel<<<blocks, 256, 0, stream>>>(
        in_linear_f32, out_perm_f32, perm_idx, num_tokens, src_tokens, row_dim, index_bias);
}

void launch_copy_segment_bf16(
    const __hip_bfloat16* src_bf16,
    __hip_bfloat16* dst_bf16,
    int32_t src_row_offset,
    int32_t dst_row_offset,
    int32_t num_rows,
    int32_t hidden,
    hipStream_t stream)
{
    if (num_rows <= 0 || hidden <= 0 || src_row_offset < 0 || dst_row_offset < 0) return;
    if (!src_bf16 || !dst_bf16) return;
    copy_segment_bf16_kernel<<<static_cast<uint32_t>(num_rows), 256, 0, stream>>>(
        src_bf16, dst_bf16, src_row_offset, dst_row_offset, num_rows, hidden);
}

void launch_restore_static_segments_bf16(
    const __hip_bfloat16* src_static_bf16,
    __hip_bfloat16* dst_work_bf16,
    int32_t span1_rows,
    int32_t span2_src_offset,
    int32_t span2_dst_offset,
    int32_t span2_rows,
    int32_t hidden,
    hipStream_t stream)
{
    const int32_t s1 = std::max(0, span1_rows);
    const int32_t s2 = std::max(0, span2_rows);
    const int32_t total = s1 + s2;
    if (total <= 0 || hidden <= 0 || !src_static_bf16 || !dst_work_bf16) return;
    if (s2 > 0 && (span2_src_offset < 0 || span2_dst_offset < 0)) return;
    restore_static_segments_bf16_kernel<<<static_cast<uint32_t>(total), 256, 0, stream>>>(
        src_static_bf16, dst_work_bf16, s1, span2_src_offset, span2_dst_offset, s2, hidden);
}

} // namespace r9700::models::h3

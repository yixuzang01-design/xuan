#pragma once

#include "codecs/qwen3vl/qwen3vl_asset_cache.hpp"
#include "codecs/qwen3vl/qwen3vl_config.hpp"
#include "codecs/qwen3vl/qwen3vl_weight_map.hpp"
#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::codecs::qwen3vl {

// Stage A VRAM ceiling mandated by PHASE2_CONTRACT.md: < 29.0 GiB.
inline constexpr size_t kStageAVramBudgetBytes = 29ULL * 1024ULL * 1024ULL * 1024ULL;
// ComfyUI Qwen3VL_8BConfig / Qwen3VL_32BConfig rope_theta = 5,000,000.0.
inline constexpr float kQwen3VLMropeTheta = 5000000.0f;
// v0.6.0 Wave 2 Decision #1: Wave-Local G=256 grouped activation quantization cache tag.
inline constexpr const char* kQwen3VLPromptCacheQuantTagV2 = "q3vl_g256_v2";

struct Qwen3VLEncoderLimits {
    int32_t max_seq_len = 6144;
    int32_t max_vision_patches = 16384; // Up to e.g. 4x 1024x1024 images before 2x2 merge (4096 merged tokens)
    size_t blas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;
    bool tile_int8_weights = true;
};

struct Qwen3VLStageALedger {
    size_t safetensors_raw_bytes = 0;
    size_t embed_tokens_bytes = 0;
    size_t lm_int8_weight_bytes = 0;
    size_t lm_scale_and_norm_bytes = 0;
    size_t vision_weight_bytes = 0;
    size_t total_weight_bytes = 0;

    size_t lm_activation_bytes = 0;
    size_t lm_attn_workspace_bytes = 0;
    size_t vision_activation_bytes = 0;
    size_t blas_workspace_bytes = 0;
    size_t repack_staging_bytes = 0; // Aliased inside activation region during weight upload

    size_t total_requested_bytes = 0;
    size_t total_mapped_bytes = 0;
    size_t budget_limit_bytes = kStageAVramBudgetBytes;
    bool within_budget = false;
    int32_t bound_tensor_count = 0;
    std::vector<VmmSubRange> sub_ranges;

    double total_weight_gib() const {
        return static_cast<double>(total_weight_bytes) / (1024.0 * 1024.0 * 1024.0);
    }
    double total_mapped_gib() const {
        return static_cast<double>(total_mapped_bytes) / (1024.0 * 1024.0 * 1024.0);
    }
};

struct Qwen3VLLayerDeviceViews {
    const __hip_bfloat16* input_layernorm_w = nullptr;
    const __hip_bfloat16* post_attention_layernorm_w = nullptr;
    const __hip_bfloat16* q_norm_w = nullptr;
    const __hip_bfloat16* k_norm_w = nullptr;

    QuantWeightView q_proj{};
    QuantWeightView k_proj{};
    QuantWeightView v_proj{};
    QuantWeightView qkv_proj{};     // Fused [q_dim + 2*kv_dim, hidden] single-launch view
    QuantWeightView o_proj{};
    QuantWeightView gate_proj{};
    QuantWeightView up_proj{};
    QuantWeightView gate_up_proj{}; // Paired [2*intermediate, hidden] view for launch_gemm_i8_paired_swiglu_bf16
    QuantWeightView down_proj{};
};

struct Qwen3VLVisionBlockDeviceViews {
    const __hip_bfloat16* norm1_w = nullptr;
    const __hip_bfloat16* norm1_b = nullptr;
    const __hip_bfloat16* norm2_w = nullptr;
    const __hip_bfloat16* norm2_b = nullptr;
    const __hip_bfloat16* attn_qkv_w = nullptr;  // [3*vis_hidden, vis_hidden]
    const __hip_bfloat16* attn_qkv_b = nullptr;  // [3*vis_hidden]
    const __hip_bfloat16* attn_proj_w = nullptr; // [vis_hidden, vis_hidden]
    const __hip_bfloat16* attn_proj_b = nullptr; // [vis_hidden]
    const __hip_bfloat16* mlp_fc1_w = nullptr;   // [vis_inter, vis_hidden]
    const __hip_bfloat16* mlp_fc1_b = nullptr;   // [vis_inter]
    const __hip_bfloat16* mlp_fc2_w = nullptr;   // [vis_hidden, vis_inter]
    const __hip_bfloat16* mlp_fc2_b = nullptr;   // [vis_hidden]
};

struct Qwen3VLMergerDeviceViews {
    const __hip_bfloat16* norm_w = nullptr; // [vis_hidden] for main merger, [merge_dim] for deepstack
    const __hip_bfloat16* norm_b = nullptr;
    const __hip_bfloat16* fc1_w = nullptr;  // [merge_dim, merge_dim]
    const __hip_bfloat16* fc1_b = nullptr;  // [merge_dim]
    const __hip_bfloat16* fc2_w = nullptr;  // [out_hidden, merge_dim]
    const __hip_bfloat16* fc2_b = nullptr;  // [out_hidden]
};

struct Qwen3VLEncoderOutput {
    // Unnormalized hidden states after layer 50: [seq_len, hidden_size] BF16 on host
    std::vector<__hip_bfloat16> hidden_bf16;
    // Convenience FP32 view [seq_len, hidden_size] on host
    std::vector<float> hidden_f32;
    // Modality tags [seq_len]: 0 for vision blocks (incl. VISION_START/END), 1 for text
    std::vector<int32_t> token_tags;
    int32_t seq_len = 0;
    int32_t hidden_size = 0;
};

// ============================================================================
// gfx1201 Native Wave32 Device Kernel Launchers (implemented in qwen3vl_encoder.hip)
// ============================================================================
namespace kernels_qwen3vl {

void launch_embed_lookup_bf16(
    const __hip_bfloat16* embed_weight, // [vocab_size, hidden_size]
    const int32_t* token_ids,           // [S]
    __hip_bfloat16* out_hidden,         // [S, hidden_size]
    int32_t S,
    int32_t vocab_size,
    int32_t hidden_size,
    hipStream_t stream);

void launch_embed_lookup_bf16_to_f32(
    const __hip_bfloat16* embed_weight, // [vocab_size, hidden_size]
    const int32_t* token_ids,           // [S]
    float* out_hidden_f32,              // [S, hidden_size]
    int32_t S,
    int32_t vocab_size,
    int32_t hidden_size,
    hipStream_t stream);

// Scatter merged vision embeddings [num_vis_tokens, hidden_size] into sequence rows
// marked by vis_token_indices[0..num_vis_tokens-1] (or add in-place when accumulate=true for DeepStack).
void launch_vision_scatter_or_inject_bf16(
    __hip_bfloat16* seq_hidden,         // [S, hidden_size]
    const __hip_bfloat16* vis_embeds,   // [num_vis_tokens, hidden_size]
    const int32_t* seq_positions,       // [num_vis_tokens] target row in [0, S)
    int32_t num_vis_tokens,
    int32_t S,
    int32_t hidden_size,
    bool accumulate,
    hipStream_t stream);

void launch_vision_scatter_or_inject_f32(
    float* seq_hidden_f32,              // [S, hidden_size]
    const float* vis_embeds_f32,        // [num_vis_tokens, hidden_size]
    const int32_t* seq_positions,       // [num_vis_tokens] target row in [0, S)
    int32_t num_vis_tokens,
    int32_t S,
    int32_t hidden_size,
    bool accumulate,
    hipStream_t stream);

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,            // [S, K]
    const __hip_bfloat16* weight,       // [K]
    __hip_bfloat16* out,                // [S, K]
    int32_t S,
    int32_t K,
    float eps,
    hipStream_t stream);

void launch_rmsnorm_f32_to_bf16(
    const float* x_f32,                 // [S, K]
    const __hip_bfloat16* weight,       // [K]
    __hip_bfloat16* out,                // [S, K]
    int32_t S,
    int32_t K,
    float eps,
    hipStream_t stream);

void launch_residual_add_bf16(
    __hip_bfloat16* x,                  // [S, K] in-place x += delta
    const __hip_bfloat16* delta,        // [S, K]
    int32_t S,
    int32_t K,
    hipStream_t stream);

void launch_residual_add_bf16_to_f32(
    float* x_f32,                       // [S, K] in-place x_f32 += float(delta)
    const __hip_bfloat16* delta,        // [S, K]
    int32_t S,
    int32_t K,
    hipStream_t stream);

// Fused per-head QK RMSNorm + 3D M-RoPE (split-half, interleaved or contiguous section)
// q_bf16: [S, num_heads * head_dim], k_bf16: [S, num_kv_heads * head_dim] (head_dim == 128)
// cos_f32 / sin_f32: [S, head_dim / 2]
void launch_qk_rmsnorm_mrope_bf16(
    __hip_bfloat16* q_bf16,
    __hip_bfloat16* k_bf16,
    const __hip_bfloat16* q_norm_w,     // [head_dim]
    const __hip_bfloat16* k_norm_w,     // [head_dim]
    const float* cos_f32,               // [S, head_dim / 2]
    const float* sin_f32,               // [S, head_dim / 2]
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float eps,
    hipStream_t stream);

// Compute 3D M-RoPE cos/sin tables [S, head_dim / 2] on GPU from position_ids [3, S]
void launch_build_mrope_cos_sin_f32(
    const int64_t* position_ids_3xs,    // [3, S] row-major, or nullptr for 1D [0..S-1]
    float* cos_out,                     // [S, head_dim / 2]
    float* sin_out,                     // [S, head_dim / 2]
    int32_t S,
    int32_t head_dim,
    float rope_theta,
    int32_t sec0,
    int32_t sec1,
    int32_t sec2,
    bool interleaved,
    hipStream_t stream);

// Native gfx1201 Wave32 WMMA GQA Causal FlashAttention (D=128, v_wmma_f32_16x16x16_f16_w32)
// Supports arbitrary GQA ratio (num_heads % num_kv_heads == 0), causal LPT scheduling,
// transposed smem_vt, and optional transient PrefixKvCache (prefix_len > 0).
void launch_gqa_causal_attn_wmma_bf16(
    const __hip_bfloat16* q_bf16,       // [q_len, num_heads * 128]
    const __hip_bfloat16* k_bf16,       // [q_len, num_kv_heads * 128]
    const __hip_bfloat16* v_bf16,       // [q_len, num_kv_heads * 128]
    __hip_bfloat16* out_bf16,           // [q_len, num_heads * 128]
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    float scale,
    bool causal,
    hipStream_t stream,
    const __hip_bfloat16* k_prefix_bf16 = nullptr, // [prefix_len, num_kv_heads * 128] or nullptr
    const __hip_bfloat16* v_prefix_bf16 = nullptr, // [prefix_len, num_kv_heads * 128] or nullptr
    int32_t prefix_len = 0);

// SwiGLU activation: out[s, i] = silu(gate[s, i]) * up[s, i]
void launch_swiglu_bf16(
    const __hip_bfloat16* gate_bf16,    // [S, I]
    const __hip_bfloat16* up_bf16,      // [S, I]
    __hip_bfloat16* out_bf16,           // [S, I]
    int32_t S,
    int32_t I,
    hipStream_t stream);

// SwiGLU activation from concatenated [S, 2*I] buffer (row s: gate[0..I), up[I..2*I))
void launch_swiglu_concat_bf16(
    const __hip_bfloat16* gate_up_bf16, // [S, 2*I]
    __hip_bfloat16* out_bf16,           // [S, I]
    int32_t S,
    int32_t I,
    hipStream_t stream);

// Fused FP32 RMSNorm + Hadamard ConvRot + Row-wise INT8 Dynamic Quantization
void launch_rmsnorm_f32_convrot_quant_i8(
    const float* x_f32,                 // [S, K]
    const __hip_bfloat16* norm_w,       // [K]
    int8_t* out_q_i8,                   // [align_up(S,128), K] if tiled_a else [S, K]
    float* out_scale_f32,               // [S]
    int32_t S,
    int32_t K,
    int32_t group_size,
    float eps,
    bool tiled_a,
    hipStream_t stream,
    bool preswizzle_a = false);

// Fused SwiGLU (in FP32) + Hadamard ConvRot + Row-wise INT8 Dynamic Quantization
void launch_swiglu_convrot_quant_i8(
    const __hip_bfloat16* gate_bf16,    // [S, K]
    const __hip_bfloat16* up_bf16,      // [S, K]
    int8_t* out_q_i8,                   // [align_up(S,128), K] if tiled_a else [S, K]
    float* out_scale_f32,               // [S]
    int32_t S,
    int32_t K,
    int32_t group_size,
    bool tiled_a,
    hipStream_t stream,
    bool preswizzle_a = false);

// Fused SwiGLU (in FP32) from single concatenated [S, 2*K] GEMM output + ConvRot + INT8 quant
// (0-ULP equivalent to separated gate/up GEMMs, saves 50x d_quant_a_ rereads).
void launch_swiglu_concat_convrot_quant_i8(
    const __hip_bfloat16* gate_up_bf16, // [S, 2*K]
    int8_t* out_q_i8,                   // [align_up(S,128), K] if tiled_a else [S, K]
    float* out_scale_f32,               // [S]
    int32_t S,
    int32_t K,
    int32_t group_size,
    bool tiled_a,
    hipStream_t stream,
    bool preswizzle_a = false);

// Native gfx1201 Wave32 BF16 WMMA -> FP32 accumulate Vision Linear:
// out_f32[M, N] = bf16(x_f32[M, K]) @ w_bf16[N, K]^T + bias_bf16[N]
// Preserves native BF16 weights (NEVER FP16, avoiding tiny weight underflow).
void launch_vis_linear_bf16_wmma_f32(
    const float* x_f32,                 // [M, K]
    const __hip_bfloat16* w_bf16,       // [N, K] original BF16 weights
    const __hip_bfloat16* b_bf16,       // [N] optional BF16 bias (may be nullptr)
    float* out_f32,                     // [M, N] FP32 output
    int32_t M,
    int32_t N,
    int32_t K,
    hipStream_t stream);

// --- Vision Tower Kernels ---
void launch_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t n_elems,
    hipStream_t stream);

void launch_bf16_to_f32(
    const __hip_bfloat16* src,
    float* dst,
    int64_t n_elems,
    hipStream_t stream);

void launch_layernorm_bf16(
    const __hip_bfloat16* x,            // [N, D]
    const __hip_bfloat16* weight,       // [D]
    const __hip_bfloat16* bias,         // [D]
    __hip_bfloat16* out,                // [N, D]
    int32_t N,
    int32_t D,
    float eps,
    hipStream_t stream);

void launch_layernorm_f32(
    const float* x,                     // [N, D]
    const __hip_bfloat16* weight_bf16,  // [D]
    const __hip_bfloat16* bias_bf16,    // [D]
    float* out,                         // [N, D]
    int32_t N,
    int32_t D,
    float eps,
    hipStream_t stream);

void launch_gelu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* out,
    int64_t n_elems,
    bool approximate_tanh,
    hipStream_t stream);

void launch_gelu_f32(
    const float* x,
    float* out,
    int64_t n_elems,
    bool approximate_tanh,
    hipStream_t stream);

void launch_residual_add_f32(
    float* dst,
    const float* src,
    int32_t rows,
    int32_t cols,
    hipStream_t stream);

// Apply 2D Vision Split-Half RoPE to packed QKV [N, 3 * num_heads * head_dim] in-place on Q and K
void launch_vis_qkv_rope_bf16(
    __hip_bfloat16* qkv_bf16,           // [N, 3 * H * D]
    const float* cos_f32,               // [N, D / 2]
    const float* sin_f32,               // [N, D / 2]
    int32_t N,
    int32_t num_heads,
    int32_t head_dim,
    hipStream_t stream);

// Apply 2D Vision Split-Half RoPE on Q/K in FP32 and convert Q/K/V [N, 3, H, D] to BF16
void launch_vis_qkv_rope_f32_to_bf16(
    const float* qkv_f32,               // [N, 3 * H * D]
    const float* cos_f32,               // [N, D / 2]
    const float* sin_f32,               // [N, D / 2]
    __hip_bfloat16* qkv_bf16,           // [N, 3 * H * D]
    int32_t N,
    int32_t num_heads,
    int32_t head_dim,
    hipStream_t stream);

// Native gfx1201 Wave32 WMMA Bidirectional Varlen Vision Attention (head_dim <= 128, e.g. 72)
// cu_seqlens_host_or_dev: [num_seqs + 1] cumulative token offsets.
void launch_vis_varlen_attn_wmma_bf16(
    const __hip_bfloat16* qkv_bf16,     // [total_tokens, 3 * num_heads * head_dim]
    __hip_bfloat16* out_bf16,           // [total_tokens, num_heads * head_dim]
    const int32_t* cu_seqlens_dev,      // [num_seqs + 1]
    int32_t num_seqs,
    int32_t max_seq_len,
    int32_t num_heads,
    int32_t head_dim,
    float scale,
    hipStream_t stream);

// Apply 2D Vision Split-Half RoPE on Q/K in FP32 and convert Q/K/V [N, 3, H, D] to FP16
void launch_vis_qkv_rope_f32_to_f16(
    const float* qkv_f32,               // [N, 3 * H * D]
    const float* cos_f32,               // [N, D / 2]
    const float* sin_f32,               // [N, D / 2]
    void* qkv_f16,                      // [N, 3 * H * D] (_Float16)
    int32_t N,
    int32_t num_heads,
    int32_t head_dim,
    hipStream_t stream);

// Native gfx1201 Wave32 FP16 WMMA Bidirectional Varlen Vision Attention -> FP32 output
void launch_vis_varlen_attn_wmma_f16_to_f32(
    const void* qkv_f16,                // [total_tokens, 3 * num_heads * head_dim] (_Float16)
    float* out_f32,                     // [total_tokens, num_heads * head_dim] (FP32)
    const int32_t* cu_seqlens_dev,      // [num_seqs + 1]
    int32_t num_seqs,
    int32_t max_seq_len,
    int32_t num_heads,
    int32_t head_dim,
    float scale,
    hipStream_t stream);

// v0.6.0 Wave 2: Wave-Local G=256 grouped activation quantization & WMMA GEMM (eliminates Sink compression).
void launch_rmsnorm_f32_convrot_quant_g256_i8(
    const float* x_f32,                 // [S, K]
    const __hip_bfloat16* norm_w,       // [K]
    int8_t* out_q_i8,                   // [M_pad, K]
    float* out_group_scale_f32,         // [S, K / 256]
    int32_t S,
    int32_t K,
    float eps,
    bool tiled_a,
    hipStream_t stream,
    bool preswizzle_a = false);

void launch_swiglu_convrot_quant_g256_i8(
    const __hip_bfloat16* gate_bf16,
    const __hip_bfloat16* up_bf16,
    int8_t* out_q_i8,
    float* out_group_scale_f32,         // [S, K / 256]
    int32_t S,
    int32_t K,
    bool tiled_a,
    hipStream_t stream,
    bool preswizzle_a = false);

void launch_convrot_quant_bf16_g256_i8(
    const __hip_bfloat16* x_bf16,
    int8_t* out_q_i8,
    float* out_group_scale_f32,         // [S, K / 256]
    int32_t S,
    int32_t K,
    bool tiled_a,
    hipStream_t stream,
    bool preswizzle_a = false);

void launch_gemm_i8_g256_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_group_scale_f32,     // [M, K / 256]
    __hip_bfloat16* out_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream,
    bool a_preswizzled = false);

// Direct FP16 QK-RMSNorm + M-RoPE output + <=144 VGPR (10w/SIMD32) GQA Causal Attention.
void launch_qk_rmsnorm_mrope_to_f16(
    const __hip_bfloat16* qkv_in,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    void* q_f16_out,
    void* k_f16_out,
    __hip_bfloat16* v_bf16_out,
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float eps,
    hipStream_t stream);

void launch_gqa_causal_attn_wmma_f16(
    const void* q_f16,
    const void* k_f16,
    const __hip_bfloat16* v_bf16,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    float scale,
    bool causal,
    hipStream_t stream,
    const __hip_bfloat16* k_prefix_bf16 = nullptr,
    const __hip_bfloat16* v_prefix_bf16 = nullptr,
    int32_t prefix_len = 0);

// 27L ViT 3-Term Ozaki BF16 WMMA Linear (FP32 input/output precision parity with native WMMA throughput).
void launch_vis_linear_ozaki3_wmma_f32(
    const float* x_f32,
    const __hip_bfloat16* w_bf16,
    const __hip_bfloat16* b_bf16,
    float* out_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    hipStream_t stream);

} // namespace kernels_qwen3vl

// ============================================================================
// Pure CPU Reference & Verification Suite (Zero GPU touch, bit-accurate BF16/FP32)
// ============================================================================
namespace cpu_ref {

float bf16_bits_to_f32(uint16_t bits);
uint16_t f32_to_bf16_bits(float v);
float round_bf16(float v);

// Exact Hadamard ConvRot transform matching convrot_quant.hip & comfy-kitchen (gs = 64 or 256).
// Orthogonal & involutory: H(H(x)) == x.
void hadamard_convrot_inplace(float* data, int32_t len, int32_t group_size);

// Dequantize one output row [K] (or [out_rows, K] slice) of an int8_tensorwise ConvRot weight:
// Note: in ConvRot W*x, (H W_orig) @ (H x) = W_orig @ x because H^T H = I.
// Weight stored in safetensors is already rotated: W_rot_q [N, K], scale [N].
// Dequantized rotated weight row: w_rot[k] = float(q[k]) * scale[n].
// Unrotated original-domain weight row: w_orig = H(w_rot).
void dequant_convrot_weight_rows(
    const int8_t* qweight_nk,
    const float* scale_n,
    int32_t K,
    int32_t group_size,
    int32_t row_start,
    int32_t row_count,
    bool unrotate_to_orig_domain,
    std::vector<float>& out_f32);

// Simulated dynamic rowwise activation INT8 ConvRot Linear:
// x_in [M, K] -> H(x) -> rowwise int8 quant -> int32 dot with qweight [N, K] -> * a_scale * w_scale
void quant_linear_convrot_i8_cpu(
    const float* x_mk,
    int32_t M,
    int32_t K,
    const int8_t* qweight_nk,
    const float* w_scale_n,
    int32_t N,
    int32_t group_size,
    std::vector<float>& out_mn);

void rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps);

void layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps);

// Build 3D M-RoPE cos/sin tables [S, head_dim / 2] aligned with ComfyUI llama.py precompute_freqs_cis
void compute_mrope_cos_sin_f32(
    const int64_t* position_ids_3xs, // [3, S] or nullptr for 1D [0..S-1]
    int32_t S,
    int32_t head_dim,
    float rope_theta,
    const std::vector<int32_t>& mrope_section,
    bool interleaved_mrope,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out);

// Apply per-head QK RMSNorm + Split-Half RoPE in FP32
void qk_rmsnorm_mrope_f32(
    float* q,               // [S, num_heads * head_dim]
    float* k,               // [S, num_kv_heads * head_dim]
    const float* q_norm_w,  // [head_dim]
    const float* k_norm_w,  // [head_dim]
    const float* cos_table, // [S, head_dim / 2]
    const float* sin_table, // [S, head_dim / 2]
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float eps);

// Naive FP32 GQA Attention (causal or bidirectional)
void gqa_attention_f32(
    const float* q,         // [S, num_heads * head_dim]
    const float* k,         // [S, num_kv_heads * head_dim]
    const float* v,         // [S, num_kv_heads * head_dim]
    float* out,             // [S, num_heads * head_dim]
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float scale,
    bool causal);

void swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    size_t n_elems);

void gelu_f32(
    const float* x,
    float* out,
    size_t n_elems,
    bool approximate_tanh);

// Vision 2D bilinear pos_embed interpolation + 2x2 merge block permutation (matches Qwen35VisionModel.fast_pos_embed_interpolate)
void vision_interpolate_pos_embed_f32(
    const uint16_t* pos_embed_bf16, // [num_pos, vis_hidden]
    int32_t num_pos,
    int32_t vis_hidden,
    int32_t spatial_merge_size,
    const std::vector<std::array<int32_t, 3>>& grid_thw,
    std::vector<float>& out_pos_f32);

// Vision 2D rotary cos/sin tables [total_patches, head_dim / 2] (matches Qwen35VisionModel.rot_pos_emb)
void vision_rotary_cos_sin_f32(
    int32_t head_dim,
    int32_t spatial_merge_size,
    float rope_theta,
    const std::vector<std::array<int32_t, 3>>& grid_thw,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out);

// Vision PatchMerger (pre-norm: norm on [N, hidden] then view [N/4, 4*hidden] -> fc1 -> exact GELU -> fc2)
// and DeepstackMerger (post-norm: view [N/4, 4*hidden] then norm on [4*hidden] -> fc1 -> exact GELU -> fc2)
void vision_merger_forward_f32(
    const float* x_patches,         // [N_patches, vis_hidden]
    int32_t n_patches,
    int32_t vis_hidden,
    int32_t merge_dim,
    int32_t out_hidden,
    bool post_shuffle_norm,
    const float* norm_w,
    const float* norm_b,
    const float* fc1_w,
    const float* fc1_b,
    const float* fc2_w,
    const float* fc2_b,
    float eps,
    std::vector<float>& out_merged);

// Run embed_tokens -> LM Layer `layer_idx` purely on CPU directly from read-only SafetensorsMmap.
// Supports both simulated INT8 ConvRot dynamic activation quantization (`use_int8_act_quant=true`)
// and exact FP32 dequantized reference (`use_int8_act_quant=false`).
bool run_real_weights_embed_and_layer_cpu(
    const SafetensorsMmap& st,
    const Qwen3VLConfig& cfg,
    const std::vector<int32_t>& token_ids,
    const int64_t* position_ids_3xs,
    int32_t layer_idx,
    bool use_int8_act_quant,
    float rope_theta,
    std::vector<float>& out_hidden_f32,
    std::string* err = nullptr);

} // namespace cpu_ref

// ============================================================================
// Qwen3VLEncoder: Stage A VmmPool-backed 32B INT8 ConvRot Multimodal Encoder
// ============================================================================
class Qwen3VLEncoder {
public:
    Qwen3VLEncoder() = default;
    ~Qwen3VLEncoder() { prefix_kv_cache_.release_gpu(); }

    Qwen3VLEncoder(const Qwen3VLEncoder&) = delete;
    Qwen3VLEncoder& operator=(const Qwen3VLEncoder&) = delete;

    // Open read-only mmap, dynamically probe all 50 LM + 27 Vision + 3 DeepStack tensors,
    // reject INT4 / non-ConvRot formats, and compute Stage A VmmPool ledger (pure CPU).
    bool open_and_probe(
        const std::string& safetensors_path,
        const Qwen3VLEncoderLimits& limits = Qwen3VLEncoderLimits{},
        std::string* err = nullptr);

    // Pure CPU Stage A VRAM ledger planner (verifies < 29.0 GiB ceiling and 2 MiB VMM alignment).
    static bool plan_stage_a_ledger(
        const SafetensorsMmap& st,
        const Qwen3VLConfig& cfg,
        const Qwen3VLEncoderLimits& limits,
        Qwen3VLStageALedger& out_ledger,
        std::string* err = nullptr);

    // Allocate Stage A from VmmPool, upload all 1,602 tensors in ascending physical file-offset order
    // over real dual-stream (dma_stream -> compute_stream with hipEvent handoff, preswizzled INT8 B-tiles),
    // and bind activation / attention / BlasLt scratch buffers without any extra hipMalloc.
    // If dma_stream == nullptr, automatically binds gpu_backend_dma_stream_0() when linked.
    bool load_stage_a(
        VmmPool& pool,
        hipStream_t stream,
        std::string* err = nullptr,
        hipStream_t dma_stream = nullptr);

    // Unbind device pointers, release transient PrefixKvCache VRAM, and release Stage A physical pages.
    void release_stage_a(VmmPool& pool);

    void set_drop_pagecache_on_release(bool enable) noexcept { drop_pagecache_on_release_ = enable; }
    void advise_drop_pagecache() noexcept;

    // Single-asset disk Vision feature cache (default: r9700::default_cache_dir("asset_vision"), 8 GiB LRU).
    void set_asset_vision_cache(Qwen3VLAssetVisionCache* external_cache) noexcept { external_asset_cache_ = external_cache; }
    void set_asset_vision_cache_enabled(bool enable) noexcept { asset_vision_cache_enabled_ = enable; }
    bool asset_vision_cache_enabled() const noexcept { return asset_vision_cache_enabled_; }
    AssetVisionCacheStats asset_vision_cache_stats() const {
        return active_asset_cache() ? active_asset_cache()->stats() : AssetVisionCacheStats{};
    }

    // Transient in-VRAM 50-layer causal PrefixKvCache (NEVER written to disk; 100% freed on release_stage_a/dtor).
    void set_prefix_kv_cache_enabled(bool enable) noexcept {
        prefix_kv_cache_enabled_ = enable;
        if (!enable) prefix_kv_cache_.release_gpu();
    }
    bool prefix_kv_cache_enabled() const noexcept { return prefix_kv_cache_enabled_; }
    void clear_prefix_kv_cache() noexcept { prefix_kv_cache_.release_gpu(); }
    PrefixKvCacheStats prefix_kv_cache_stats() const noexcept { return prefix_kv_cache_.stats(); }

    // Full GPU forward pass: Vision Tower (27 blocks + 3 DeepStack mergers + PatchMerger)
    // + Token Embedding + Vision scatter + 50-layer Qwen3 LM (no final RMSNorm).
    bool encode(
        const H3EncodedPrompt& prompt,
        Qwen3VLEncoderOutput& out,
        hipStream_t stream,
        std::string* err = nullptr,
        bool populate_hidden_f32 = true);

    bool is_probed() const { return probed_; }
    bool is_stage_loaded() const { return stage_loaded_; }
    const Qwen3VLConfig& config() const { return cfg_; }
    const Qwen3VLEncoderLimits& limits() const { return limits_; }
    const Qwen3VLStageALedger& ledger() const { return ledger_; }
    const SafetensorsMmap& safetensors() const { return st_; }

private:
    Qwen3VLAssetVisionCache* active_asset_cache() noexcept {
        if (!asset_vision_cache_enabled_) return nullptr;
        return external_asset_cache_ ? external_asset_cache_ : &default_asset_cache_;
    }
    const Qwen3VLAssetVisionCache* active_asset_cache() const noexcept {
        if (!asset_vision_cache_enabled_) return nullptr;
        return external_asset_cache_ ? external_asset_cache_ : &default_asset_cache_;
    }
    std::string compute_span_asset_key(const H3VisionSpanInfo& sp) const;
    bool run_vision_span_gpu(
        const H3VisionSpanInfo& sp,
        int32_t merged_offset,
        int32_t& out_merged_tokens,
        hipStream_t stream,
        std::string* err);
    bool run_vision_tower_gpu(
        const std::vector<H3VisionSpanInfo>& spans,
        const std::vector<std::string>& span_keys,
        int32_t& out_total_merged_tokens,
        hipStream_t stream,
        std::string* err);

    SafetensorsMmap st_;
    std::string model_signature_;
    Qwen3VLConfig cfg_{};
    Qwen3VLEncoderLimits limits_{};
    Qwen3VLStageALedger ledger_{};
    float lm_rope_theta_ = kQwen3VLMropeTheta;
    bool probed_ = false;
    bool stage_loaded_ = false;
    bool drop_pagecache_on_release_ = false;
    bool asset_vision_cache_enabled_ = true;
    bool prefix_kv_cache_enabled_ = true;
    Qwen3VLAssetVisionCache* external_asset_cache_ = nullptr;
    Qwen3VLAssetVisionCache default_asset_cache_{};
    Qwen3VLPrefixKvCache prefix_kv_cache_{};

    // Device weight views (all sub-allocated inside VmmPool Stage A)
    const __hip_bfloat16* d_embed_tokens_ = nullptr;
    const __hip_bfloat16* d_vis_patch_w_ = nullptr;
    const __hip_bfloat16* d_vis_patch_b_ = nullptr;
    const __hip_bfloat16* d_vis_pos_w_ = nullptr;
    const uint16_t* h_vis_pos_embed_bf16_ = nullptr; // Host mmap view for fast bilinear grid setup
    Qwen3VLMergerDeviceViews d_vis_merger_{};
    std::vector<Qwen3VLMergerDeviceViews> d_deepstack_mergers_;
    std::vector<Qwen3VLVisionBlockDeviceViews> d_vis_blocks_;
    std::vector<Qwen3VLLayerDeviceViews> d_lm_layers_;

    // Device activation & workspace pointers (all inside VmmPool Stage A)
    float* d_hidden_f32_ = nullptr;            // [max_seq, hidden] FP32 residual stream
    __hip_bfloat16* d_norm_buf_ = nullptr;     // [max_seq, hidden]
    int8_t* d_quant_a_ = nullptr;              // [M_pad, max(hidden, q_dim, intermediate)]
    float* d_quant_scale_ = nullptr;           // [M_pad] or [M_pad * (max_K / 256)] for G=256 grouped quant
    __hip_bfloat16* d_qkv_fused_ = nullptr;    // [max_seq, q_dim + 2 * kv_dim] fused QKV output
    __hip_bfloat16* d_q_ = nullptr;            // [max_seq, q_dim]
    __hip_bfloat16* d_k_ = nullptr;            // [max_seq, kv_dim]
    __hip_bfloat16* d_v_ = nullptr;            // [max_seq, kv_dim]
    __hip_bfloat16* d_attn_out_ = nullptr;     // [max_seq, q_dim]
    __hip_bfloat16* d_proj_out_ = nullptr;     // [max_seq, hidden]
    __hip_bfloat16* d_mlp_gate_ = nullptr;     // [max_seq, intermediate]
    __hip_bfloat16* d_mlp_up_ = nullptr;       // [max_seq, intermediate]
    __hip_bfloat16* d_mlp_act_ = nullptr;      // [max_seq, intermediate]
    int32_t* d_token_ids_ = nullptr;           // [max_seq]
    int32_t* d_vis_positions_ = nullptr;       // [max_seq]
    int64_t* d_pos_ids_3xs_ = nullptr;         // [3, max_seq]
    float* d_rope_cos_ = nullptr;              // [max_seq, head_dim / 2]
    float* d_rope_sin_ = nullptr;              // [max_seq, head_dim / 2]
    void* d_attn_workspace_ = nullptr;

    // Vision tower device scratch buffers (FP32 activations + BF16 WMMA attention)
    float* d_vis_w_f32_ = nullptr;             // Shared FP32 weight dequant scratch
    float* d_vis_b_f32_ = nullptr;             // Shared FP32 bias dequant scratch
    float* d_vis_in_f32_ = nullptr;            // [max_patches, patch_dim]
    float* d_vis_x_f32_ = nullptr;             // [max_patches, vis_hidden]
    float* d_vis_norm_f32_ = nullptr;          // [max_patches, vis_hidden] (== [max_patches/4, merge_dim])
    float* d_vis_qkv_f32_ = nullptr;           // [max_patches, 3 * vis_hidden] (also merger fc2 F32 out)
    float* d_vis_mlp_mid_f32_ = nullptr;       // [max(max_patches * vis_inter, max_patches/4 * merge_dim)]
    __hip_bfloat16* d_vis_qkv_bf16_ = nullptr; // Aliases d_vis_mlp_mid_f32_ ([max_patches, 3 * vis_hidden])
    __hip_bfloat16* d_vis_attn_out_ = nullptr; // [max_patches, vis_hidden]
    float* d_vis_merged_ = nullptr;            // [max_patches / 4, hidden] FP32
    std::vector<float*> d_deepstack_feats_;    // 3x [max_patches / 4, hidden] FP32
    float* d_vis_cos_ = nullptr;               // [max_patches, vis_head_dim / 2]
    float* d_vis_sin_ = nullptr;               // [max_patches, vis_head_dim / 2]
    int32_t* d_vis_cu_seqlens_ = nullptr;      // [max_seq + 1]

#ifndef R9700_QWEN3VL_CPU_ONLY
    kernels::BlasLtContext blas_;
#endif
};

} // namespace r9700::codecs::qwen3vl
